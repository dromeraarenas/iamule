//! The chat request to the node's API and the reading of its streamed answer.
//!
//! The app asks as the panel does (its `Origin` and the installation's local token):
//! the API then treats the chat as the
//! person's own, with no key, no entry in the agents' activity and `iamule.notice` events.

use std::io::{BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::Value;

use crate::chats::{Message, Usage};
use crate::search;

/// Tokens an answer may take. Without a limit the node reserves the whole context
/// of the model for the turn, more memory than a small PC frees.
pub const MAX_TOKENS: u32 = 1024;

pub(crate) const NO_ANSWER: &str = "the API did not answer";
/// Texts a node or the API gives when it refuses a turn only because it is still
/// starting (see `admission.rs`, `coordinate.rs` and `api.rs` of the `iamule` crate;
/// `no-room-memory` is `NO_ROOM_MEMORY` of `iamule-net/src/protocol.rs`).
pub(crate) const STARTING: [&str; 4] = [
    "the API is still starting",
    "no-room-memory",
    "this PC has ",
    "no node is connected yet",
];
pub(crate) const CUT_OFF: &str = "the answer was cut off";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// `auto` or a library id.
    pub model: String,
    pub messages: Vec<Message>,
    /// The id of the chat: the nodes reuse the cache of a conversation they know.
    pub conversation: u64,
    /// The system message of the chat; empty for none.
    pub system: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The model answering now (the `model` of a chunk), when it changes.
    Model(String),
    Text(String),
    /// Why the answer waits, as the API says it (`iamule.notice`).
    Notice(String),
    Usage(Usage),
    /// The answer failed: the API's message, or "the API did not answer".
    Failed(Failure),
    Done,
}

/// Why an answer failed: the API's message and, if it names one, its `code`.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    pub message: String,
    pub code: Option<String>,
}

impl Failure {
    /// What the `error` of an API body says, if it says something.
    fn of(body: &Value) -> Option<Self> {
        let error = &body["error"];
        Some(Self {
            message: error["message"].as_str()?.to_string(),
            code: error["code"].as_str().map(str::to_string),
        })
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self {
            message,
            code: None,
        }
    }
}

impl From<&str> for Failure {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

/// Whether `why` (a `Failed` text) is a refusal that goes away once the node has loaded
/// the model, so the app waits and asks again instead of failing.
pub fn loading(why: &str) -> bool {
    why == NO_ANSWER || STARTING.iter().any(|prefix| why.starts_with(prefix))
}

/// What the model is told at the start of a chat: where it is, which model it is and,
/// if the person allows it, which PC it runs on and, if they allow it, the web search
/// tool. English: it is for the model.
pub fn system_prompt(model: Option<&str>, hardware: Option<&str>, search: bool) -> String {
    let model = model.map_or_else(
        || "The model answering is chosen automatically by IAMule.".to_string(),
        |id| format!("The model answering is {id}."),
    );
    let mut prompt = format!(
        "You are the assistant in the chat of IAMule, a peer-to-peer network that runs open AI \
         models on the PCs of the people who share them. {model} Answer in the language the \
         person writes in."
    );
    if let Some(hardware) = hardware {
        prompt.push_str(&format!(" This PC: {hardware}."));
    }
    if search {
        prompt.push_str(&search::tool_prompt());
    }
    prompt
}

/// The JSON body of `request`: `stream: true`, `max_tokens: MAX_TOKENS`. A saved search
/// goes as the call the model made and the results it got, in plain turns: the API does
/// not write `tools` into the template, so the text is the same for every model.
pub fn body(request: &Request) -> String {
    let system = (!request.system.is_empty())
        .then(|| serde_json::json!({ "role": "system", "content": request.system }));
    let turns = request.messages.iter().flat_map(|m| match &m.search {
        Some(found) => vec![
            serde_json::json!({ "role": "assistant", "content": search::call_text(&found.query) }),
            serde_json::json!({ "role": "user", "content": search::tool_response(found) }),
        ],
        _ => vec![serde_json::json!({ "role": m.role, "content": m.content })],
    });
    let messages: Vec<Value> = system.into_iter().chain(turns).collect();
    serde_json::json!({
        "model": request.model,
        "messages": messages,
        "stream": true,
        "max_tokens": MAX_TOKENS,
        "conversation": request.conversation,
    })
    .to_string()
}

/// Reads the lines of an SSE answer into events.
#[derive(Default)]
pub struct Reader {
    /// The `event:` of the message being read, if it named one.
    event: Option<String>,
    model: String,
    done: bool,
}

impl Reader {
    pub fn line(&mut self, line: &str) -> Vec<Event> {
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            self.event = None;
            return Vec::new();
        }
        if let Some(name) = line.strip_prefix("event:") {
            self.event = Some(name.trim().to_string());
            return Vec::new();
        }
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return Vec::new(); // comment (keep-alive) or a field the app does not use
        };
        if data == "[DONE]" {
            self.done = true;
            return vec![Event::Done];
        }
        let Ok(json) = serde_json::from_str::<Value>(data) else {
            return Vec::new();
        };
        if self.event.as_deref() == Some("iamule.notice") {
            return json["text"]
                .as_str()
                .map(|text| Event::Notice(text.to_string()))
                .into_iter()
                .collect();
        }
        if let Some(failure) = Failure::of(&json) {
            return vec![Event::Failed(failure)];
        }
        self.chunk(&json)
    }

    /// The events of a `chat.completion.chunk`.
    fn chunk(&mut self, json: &Value) -> Vec<Event> {
        let mut events = Vec::new();
        if let Some(model) = json["model"].as_str()
            && model != self.model
        {
            self.model = model.to_string();
            events.push(Event::Model(self.model.clone()));
        }
        if let Some(text) = json["choices"][0]["delta"]["content"]
            .as_str()
            .filter(|text| !text.is_empty())
        {
            events.push(Event::Text(text.to_string()));
        }
        if json["usage"].is_object() {
            let count = |value: &Value| value.as_u64().unwrap_or(0);
            events.push(Event::Usage(Usage {
                prompt_tokens: count(&json["usage"]["prompt_tokens"]),
                completion_tokens: count(&json["usage"]["completion_tokens"]),
                cached_tokens: count(&json["usage"]["prompt_tokens_details"]["cached_tokens"]),
            }));
        }
        events
    }

    /// What to say when the stream ends: nothing after `[DONE]`, else a failure.
    pub fn end(&self) -> Option<Event> {
        (!self.done).then(|| Event::Failed(CUT_OFF.into()))
    }
}

/// An agent for the chat: only the connection has a limit. An answer can take minutes
/// (the API keeps the stream alive with comments), so no global timeout.
fn http() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(3)))
        .build();
    ureq::Agent::new_with_config(config)
}

/// Asks and calls `on` with each event, until the answer ends, fails or `cancel` is set.
/// The last event is always `Done` or `Failed`, unless it was cancelled.
pub fn stream(
    api: &str,
    origin: &str,
    local_token: &str,
    request: &Request,
    cancel: &AtomicBool,
    on: &mut dyn FnMut(Event),
) {
    let sent = (http().post(format!("http://{api}/v1/chat/completions")))
        .header("content-type", "application/json")
        .header("origin", origin)
        .header(iamule_control::LOCAL_TOKEN_HEADER, local_token)
        .send(body(request));
    let Ok(mut response) = sent else {
        return on(Event::Failed(NO_ANSWER.into()));
    };
    if !response.status().is_success() {
        let status = response.status();
        let mut text = String::new();
        let _ = (response.body_mut().as_reader().take(1 << 20)).read_to_string(&mut text);
        let failure = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|json| Failure::of(&json));
        return on(Event::Failed(
            failure.unwrap_or_else(|| format!("the API answered {status}").into()),
        ));
    }
    let mut reader = Reader::default();
    for line in BufReader::new(response.body_mut().as_reader()).lines() {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        let Ok(line) = line else { break };
        for event in reader.line(&line) {
            let last = matches!(event, Event::Done | Event::Failed(_));
            on(event);
            if last {
                return;
            }
        }
    }
    if !cancel.load(Ordering::Relaxed)
        && let Some(end) = reader.end()
    {
        on(end);
    }
}

/// What of an answer is shown and kept: without its `<think>…</think>` block.
/// Second: whether the model is still thinking (the block is open).
pub fn visible(raw: &str) -> (&str, bool) {
    let Some(thought) = raw.trim_start().strip_prefix(THINK_OPEN) else {
        return (raw, false);
    };
    match thought.split_once(THINK_CLOSE) {
        Some((_, answer)) => (answer.trim_start(), false),
        None => ("", true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testserver::{http, serve_seen};

    const CHUNK: &str = r#"data: {"model":"qwen3-4b","choices":[{"index":0,"delta":{"content":"Mad"},"finish_reason":null}]}"#;
    const PANEL: &str = "http://127.0.0.1:4666";
    /// The local token of the tests: never the real one.
    const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn request() -> Request {
        Request {
            model: "auto".into(),
            messages: vec![Message {
                role: "user".into(),
                content: "hi".into(),
                model: String::new(),
                ..Message::default()
            }],
            conversation: 1765000000000,
            system: String::new(),
        }
    }

    fn events_of(addr: &str) -> Vec<Event> {
        let mut events = Vec::new();
        let cancel = AtomicBool::new(false);
        stream(addr, PANEL, TOKEN, &request(), &cancel, &mut |e| {
            events.push(e)
        });
        events
    }

    fn sse(body: &str) -> &'static str {
        let text = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
        );
        Box::leak(text.into_boxed_str())
    }

    #[test]
    fn the_system_message_goes_first_and_only_if_there_is_one() {
        let mut request = request();
        let first: Value = serde_json::from_str(&body(&request)).unwrap();
        assert_eq!(first["messages"][0]["role"], "user");
        request.system = "You are IAMule.".into();
        let body: Value = serde_json::from_str(&body(&request)).unwrap();
        assert_eq!(
            body["messages"][0],
            serde_json::json!({"role": "system", "content": "You are IAMule."})
        );
        assert_eq!(body["messages"][1]["role"], "user");
    }

    #[test]
    fn the_system_prompt_says_iamule_the_model_and_the_hardware_only_if_given() {
        let fixed = system_prompt(Some("qwen3-4b"), None, false);
        assert!(fixed.contains("IAMule") && fixed.contains("qwen3-4b"));
        assert!(!fixed.contains("This PC"));
        assert!(system_prompt(None, None, false).contains("chosen automatically"));
        let pc = "Windows 11, CPU X (8 threads), 15.9 GiB RAM";
        assert!(system_prompt(None, Some(pc), false).contains(&format!("This PC: {pc}")));
    }

    #[test]
    fn the_system_prompt_offers_the_search_only_if_asked() {
        assert!(!system_prompt(None, None, false).contains(search::TOOL_MARK));
        assert!(!system_prompt(None, None, false).contains("web_search"));
        let with = system_prompt(Some("qwen3-4b"), None, true);
        assert!(with.starts_with(&system_prompt(Some("qwen3-4b"), None, false)));
        assert!(with.ends_with(&search::tool_prompt()));
    }

    #[test]
    fn a_saved_search_is_sent_as_the_call_and_its_results() {
        use crate::chats::{Search, Source};
        let mut request = request();
        let found = Search {
            query: "iamule".into(),
            sources: vec![Source {
                title: "T".into(),
                url: "https://example.org/".into(),
                snippet: "s".into(),
            }],
        };
        request.messages.push(Message {
            role: "search".into(),
            search: Some(found.clone()),
            ..Message::default()
        });
        request.messages.push(Message {
            role: "assistant".into(),
            content: "ok".into(),
            ..Message::default()
        });
        let body: Value = serde_json::from_str(&body(&request)).unwrap();
        let sent = body["messages"].as_array().unwrap();
        let roles: Vec<&str> = sent.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["user", "assistant", "user", "assistant"]);
        assert_eq!(sent[1]["content"], search::call_text("iamule"));
        assert_eq!(sent[2]["content"], search::tool_response(&found));
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn startup_refusals_are_loading_and_real_failures_are_not() {
        for why in [
            "the API is still starting; try again shortly",
            "no-room-memory: the turn needs 943718400 bytes of cache and this node can free 0; \
             ask for fewer response tokens (max_tokens) or a shorter prompt",
            "this PC has 1.2 GiB free, and coordinating qwen3-4b takes 2.5 GiB or more",
            "no node is connected yet: start `iamule` on a machine that runs qwen3-4b",
            "the API did not answer",
        ] {
            assert!(loading(why), "{why}");
        }
        for why in [
            "This model's maximum context length is 40960 tokens.",
            "no-room-quota: the turn needs 5 bytes more",
            "the answer was cut off",
        ] {
            assert!(!loading(why), "{why}");
        }
    }

    #[test]
    fn the_body_streams_caps_the_answer_and_names_the_conversation() {
        let body: Value = serde_json::from_str(&body(&request())).unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(body["max_tokens"], 1024);
        assert_eq!(body["conversation"], 1765000000000u64);
        assert_eq!(body["model"], "auto");
        assert_eq!(
            body["messages"][0],
            serde_json::json!({"role": "user", "content": "hi"})
        );
    }

    #[test]
    fn chunks_give_the_model_once_and_the_text() {
        let mut reader = Reader::default();
        assert_eq!(
            reader.line(CHUNK),
            [Event::Model("qwen3-4b".into()), Event::Text("Mad".into())]
        );
        assert_eq!(reader.line(CHUNK), [Event::Text("Mad".into())]);
    }

    #[test]
    fn the_last_chunk_gives_the_usage_and_done_ends_it() {
        let mut reader = Reader::default();
        let last = r#"data: {"model":"qwen3-4b","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":8}}}"#;
        assert!(reader.line(last).contains(&Event::Usage(Usage {
            prompt_tokens: 12,
            completion_tokens: 3,
            cached_tokens: 8
        })));
        assert_eq!(reader.line("data: [DONE]"), [Event::Done]);
        assert_eq!(reader.end(), None);
    }

    #[test]
    fn a_notice_event_gives_its_text_and_comments_are_ignored() {
        let mut reader = Reader::default();
        assert!(reader.line(": keep-alive").is_empty());
        assert!(reader.line("event: iamule.notice").is_empty());
        assert_eq!(
            reader.line(r#"data: {"kind":"waiting","text":"writing on this machine"}"#),
            [Event::Notice("writing on this machine".into())]
        );
        assert!(reader.line("").is_empty());
    }

    #[test]
    fn an_error_inside_the_stream_is_failed_with_its_message() {
        let mut reader = Reader::default();
        assert_eq!(
            reader.line(
                r#"data: {"error":{"message":"no node runs layers 13..36","type":"server_error"}}"#
            ),
            [Event::Failed("no node runs layers 13..36".into())]
        );
    }

    #[test]
    fn a_stream_cut_without_done_is_failed() {
        let mut reader = Reader::default();
        reader.line(CHUNK);
        assert_eq!(
            reader.end(),
            Some(Event::Failed("the answer was cut off".into()))
        );
    }

    #[test]
    fn a_refusal_before_the_stream_is_failed_with_the_message() {
        let refusal = r#"{"error":{"message":"This model's maximum context length is 40960 tokens.","code":"context_length_exceeded"}}"#;
        let (addr, _) = serve_seen(http("400 Bad Request", refusal));
        assert_eq!(
            events_of(&addr),
            [Event::Failed(Failure {
                message: "This model's maximum context length is 40960 tokens.".into(),
                code: Some("context_length_exceeded".into()),
            })]
        );
    }

    #[test]
    fn a_closed_port_is_failed_not_a_panic() {
        let addr = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().to_string()
        };
        assert_eq!(events_of(&addr), [Event::Failed(NO_ANSWER.into())]);
    }

    #[test]
    fn the_request_carries_the_panel_origin_and_token_and_no_key() {
        let (addr, seen) = serve_seen(sse("data: [DONE]\n\n"));
        events_of(&addr);
        let request = seen.recv().unwrap().to_lowercase();
        assert!(request.starts_with("post /v1/chat/completions http/1.1"));
        assert!(
            request.contains("origin: http://127.0.0.1:4666"),
            "{request}"
        );
        assert!(
            request.contains(&format!("x-iamule-local: {TOKEN}")),
            "{request}"
        );
        assert!(!request.contains("authorization"), "{request}");
    }

    #[test]
    fn a_whole_stream_ends_with_done() {
        let last = r#"data: {"model":"qwen3-4b","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":3}}"#;
        let role =
            r#"data: {"model":"qwen3-4b","choices":[{"delta":{"role":"assistant","content":""}}]}"#;
        let (addr, _) = serve_seen(sse(&format!(
            "{role}\n\n{CHUNK}\n\n{last}\n\ndata: [DONE]\n\n"
        )));
        assert_eq!(
            events_of(&addr),
            [
                Event::Model("qwen3-4b".into()),
                Event::Text("Mad".into()),
                Event::Usage(Usage {
                    prompt_tokens: 12,
                    completion_tokens: 3,
                    cached_tokens: 0
                }),
                Event::Done
            ]
        );
    }

    #[test]
    fn a_stream_that_just_ends_is_failed() {
        let (addr, _) = serve_seen(sse(&format!("{CHUNK}\n\n")));
        let events = events_of(&addr);
        assert_eq!(
            events.last(),
            Some(&Event::Failed("the answer was cut off".into()))
        );
    }

    #[test]
    fn cancelling_stops_reading() {
        let (addr, _) = serve_seen(sse(&format!("{CHUNK}\n\ndata: [DONE]\n\n")));
        let cancel = AtomicBool::new(true);
        let mut events = Vec::new();
        stream(&addr, PANEL, TOKEN, &request(), &cancel, &mut |e| {
            events.push(e)
        });
        assert!(events.is_empty(), "{events:?}");
    }

    #[test]
    fn the_think_block_is_not_shown() {
        assert_eq!(
            visible("<think>\nhm\n</think>\n\nMadrid"),
            ("Madrid", false)
        );
        assert_eq!(visible("<think>still"), ("", true));
        assert_eq!(visible("Madrid"), ("Madrid", false));
        assert_eq!(
            visible("a <think> in the text"),
            ("a <think> in the text", false)
        );
    }
}
