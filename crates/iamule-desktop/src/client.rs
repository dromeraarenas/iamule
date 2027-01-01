//! One reading of the node's API.

use std::io::Read;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Duration;

use iamule_control::Level;
use serde::de::DeserializeOwned;

use crate::agents::{ActivityReply, Agent, AgentsReply, Entry};
use crate::downloads::Downloads;
use crate::i18n::tr;
use crate::library::Library;
use crate::questions::{Question, Questions, Reply as Answer, Sent};
use crate::scope::{self, OwnPeers};
use crate::status::Status;

/// What asking the API gave.
#[derive(Debug)]
pub enum Fetch {
    /// A 200 with a status.
    Ok(Box<Status>),
    /// It answered, but not with a status (a 503 while it starts, or garbage).
    Starting,
    /// Nobody answered.
    Down,
}

/// Bigger than any status; a runaway answer is cut off.
const MAX_BODY: u64 = 8 << 20;

pub fn agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(3)))
        // The API is on this PC: a proxy of the environment would only read the token.
        .proxy(None)
        .build();
    ureq::Agent::new_with_config(config)
}

/// What a JSON read gave.
enum Reply<T> {
    Ok(T),
    /// It answered, but not with what was asked for.
    Odd,
    /// Nobody answered.
    Down,
}

/// Reads a body up to [`MAX_BODY`]; `None` if it cannot be read.
fn read_text(response: &mut ureq::http::Response<ureq::Body>) -> Option<String> {
    let mut text = String::new();
    (response.body_mut().as_reader().take(MAX_BODY))
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

impl<T> Reply<T> {
    /// What was read, or `None` if the API was down or answered something else.
    fn ok(self) -> Option<T> {
        match self {
            Self::Ok(value) => Some(value),
            Self::Odd | Self::Down => None,
        }
    }
}

/// `request` as the panel: the API asks it for the agents and the model orders.
fn as_panel<B>(request: ureq::RequestBuilder<B>, local_token: &str) -> ureq::RequestBuilder<B> {
    (request.header("origin", iamule_control::PANEL_ORIGIN))
        .header(iamule_control::LOCAL_TOKEN_HEADER, local_token)
}

/// `request`, parsed as `T` if it is a 200.
fn get_json<T: DeserializeOwned>(
    request: ureq::RequestBuilder<ureq::typestate::WithoutBody>,
) -> Reply<T> {
    let Ok(mut response) = request.call() else {
        return Reply::Down;
    };
    if response.status().as_u16() != 200 {
        return Reply::Odd;
    }
    match read_text(&mut response).map(|text| serde_json::from_str(&text)) {
        Some(Ok(value)) => Reply::Ok(value),
        _ => Reply::Odd,
    }
}

/// Polls the API on two threads until each closure says to stop: `status`, which tells
/// whether the API is up, on one of its own, so that no other request delays it; then
/// `rest`, told that. Both run every `every`, and `status` twice as often while `hurry`
/// is set. One thread asks the status, so an older answer never follows a newer one.
pub fn poll(
    every: Duration,
    hurry: Arc<AtomicBool>,
    mut status: impl FnMut() -> Option<bool> + Send + 'static,
    mut rest: impl FnMut(bool) -> bool + Send + 'static,
) {
    // 0 not asked yet, 1 down, 2 up, 3 over.
    let seen = Arc::new(AtomicU8::new(0));
    let told = seen.clone();
    std::thread::spawn(move || {
        while let Some(up) = status() {
            told.store(1 + u8::from(up), Ordering::Release);
            std::thread::sleep(every / 2);
            if !hurry.load(Ordering::Acquire) {
                std::thread::sleep(every / 2);
            }
        }
        // Over: the other thread must not wait for an answer that will not come.
        told.store(3, Ordering::Release);
    });
    std::thread::spawn(move || {
        loop {
            let up = match seen.load(Ordering::Acquire) {
                0 => {
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
                3 => break,
                seen => seen == 2,
            };
            if !rest(up) {
                break;
            }
            std::thread::sleep(every);
        }
    });
}

/// `GET http://{api}/api/status`, as the panel: only then does it say the level.
pub fn fetch(agent: &ureq::Agent, api: &str, local_token: &str) -> Fetch {
    let request = agent.get(format!("http://{api}/api/status"));
    match get_json(as_panel(request, local_token)) {
        Reply::Ok(status) => Fetch::Ok(Box::new(status)),
        Reply::Odd => Fetch::Starting,
        Reply::Down => Fetch::Down,
    }
}

/// `GET http://{api}/api/agents`; `None` if the API is down, starting or not JSON.
pub fn agents(agent: &ureq::Agent, api: &str, local_token: &str) -> Option<AgentsReply> {
    let request = agent.get(format!("http://{api}/api/agents"));
    get_json(as_panel(request, local_token)).ok()
}

/// `GET http://{api}/api/agents/activity`, the newest first.
pub fn activity(agent: &ureq::Agent, api: &str, local_token: &str) -> Option<Vec<Entry>> {
    let request = agent.get(format!("http://{api}/api/agents/activity"));
    let reply: ActivityReply = get_json(as_panel(request, local_token)).ok()?;
    Some(reply.entries)
}

/// `GET http://{api}/api/models`, the catalogue; `None` if the API is down, starting or not JSON.
pub fn library(agent: &ureq::Agent, api: &str) -> Option<Library> {
    get_json(agent.get(format!("http://{api}/api/models"))).ok()
}

/// `GET http://{api}/api/downloads`, every transfer; `None` if the API is down, still
/// starting or older than this app (it has no such route).
pub fn downloads(agent: &ureq::Agent, api: &str) -> Option<Downloads> {
    get_json(agent.get(format!("http://{api}/api/downloads"))).ok()
}

/// `GET http://{api}/api/own-peers`; `None` if the API is down, starting or older
/// than this app.
pub fn own_peers(agent: &ureq::Agent, api: &str, local_token: &str) -> Option<OwnPeers> {
    let request = agent.get(format!("http://{api}/api/own-peers"));
    get_json(as_panel(request, local_token)).ok()
}

/// `GET http://{api}/api/questions`, the calls waiting for the person; `None` if
/// the API did not give them.
pub fn questions(agent: &ureq::Agent, api: &str, local_token: &str) -> Option<Vec<Question>> {
    let request = agent.get(format!("http://{api}/api/questions"));
    let reply: Questions = get_json(as_panel(request, local_token)).ok()?;
    Some(reply.questions)
}

/// `POST http://{api}/api/questions/{id}`, the person's answer.
pub fn answer(agent: &ureq::Agent, api: &str, local_token: &str, answer: &Answer) -> Sent {
    let url = format!("http://{api}/api/questions/{}", answer.id);
    let request = agent.post(url).header("content-type", "application/json");
    let body = serde_json::to_string(answer).unwrap_or_default();
    let Ok(mut response) = as_panel(request, local_token).send(body) else {
        return Sent::Failed(NO_ANSWER.into());
    };
    let status = response.status();
    match status.as_u16() {
        200 => Sent::Taken,
        404 => Sent::Gone,
        _ => Sent::Failed(answer_refusal(status, read_text(&mut response).as_deref())),
    }
}

/// Why an answer was not taken, in the person's language when the API says which
/// case it is.
fn answer_refusal(status: ureq::http::StatusCode, text: Option<&str>) -> String {
    match error_field(text, "code").as_deref() {
        Some(iamule_control::FOLDER_NOT_COVERING_CODE) => tr(
            "That folder does not cover everything the agent wants to do. Choose one that does, or allow it only once.",
        ),
        Some(iamule_control::FOLDER_REFUSED_CODE) => tr(
            "That folder cannot be given to an agent: it is too broad, or it holds settings or secrets. Choose another one.",
        ),
        Some(iamule_control::CALLS_NOT_SHOWN_CODE) => {
            tr("It cannot be allowed like this, because it is not shown whole.")
        }
        _ => refusal(status, text),
    }
}

/// A text field of the `error` of an API body, if it says one.
fn error_field(text: Option<&str>, field: &str) -> Option<String> {
    let body = serde_json::from_str::<serde_json::Value>(text?).ok()?;
    body["error"][field].as_str().map(str::to_string)
}

/// Why the API refused: its own message, or the status.
fn refusal(status: ureq::http::StatusCode, text: Option<&str>) -> String {
    error_field(text, "message").unwrap_or_else(|| format!("the API answered {status}"))
}

/// An order of the person for the API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Order {
    Create(String),
    Revoke(String),
    /// Removes the agent and its key from the book.
    DeleteAgent(String),
    Rename {
        id: String,
        name: String,
    },
    SetModel {
        id: String,
        model: String,
    },
    /// "Only agents with a key". The reply `{"require_key": …}` parses as a default
    /// [`Agent`] (every field has a default); the caller only needs to know it went well.
    RequireKey(bool),
    /// Fixes the network's model by its id; `auto` goes back to following the network.
    Choose(String),
    Download(String),
    /// Only what asking the model over the network needs.
    DownloadClient(String),
    /// A stopped download, again as it was ordered (what is on disk is kept).
    Resume(String),
    Delete(String),
    /// Whether the dangerous calls of an agent are held for the person.
    SetBrake {
        id: String,
        brake: bool,
    },
    /// Takes back a folder an agent may change files in without being asked.
    RemoveFolder {
        id: String,
        folder: String,
    },
    /// Who may receive the questions.
    /// The level, and the number of the choice (see `scope::Choice`).
    SetLevel(Level, u64),
    /// Lists a PC of the person in a group, by its code.
    AddPeer {
        id: String,
        name: String,
        group: u64,
    },
    /// Takes a PC off a group.
    RemovePeer {
        id: String,
        group: u64,
    },
    /// A code for another PC to join a group with; it comes as the id of the answer.
    Invite(u64),
    /// A new group; its id comes as the id of the answer.
    CreateGroup(String),
    RenameGroup {
        group: u64,
        name: String,
    },
    /// Whether the questions may go to the PCs of a group.
    SwitchGroup {
        group: u64,
        on: bool,
    },
    RemoveGroup(u64),
}

impl Order {
    /// The route and the JSON body (if any) of the order.
    fn request(&self) -> (String, Option<String>) {
        // The person confirmed in the app: the API asks for `confirm` all the same.
        let confirmed = |path: &str, id: &str| {
            (
                path.to_string(),
                Some(serde_json::json!({ "id": id, "confirm": true }).to_string()),
            )
        };
        match self {
            Self::Create(name) => (
                "/api/agents".into(),
                Some(serde_json::json!({ "name": name }).to_string()),
            ),
            Self::Revoke(id) => (format!("/api/agents/{id}/revoke"), None),
            // A `?<kind>` row is the programs without a key of that kind.
            Self::DeleteAgent(id) => match id.strip_prefix('?') {
                Some(kind) => (format!("/api/agents/_unknown/{kind}"), None),
                None => (format!("/api/agents/{id}"), None),
            },
            Self::Rename { id, name } => (
                format!("/api/agents/{id}/name"),
                Some(serde_json::json!({ "name": name }).to_string()),
            ),
            Self::SetModel { id, model } => (
                format!("/api/agents/{id}/model"),
                Some(serde_json::json!({ "model": model }).to_string()),
            ),
            Self::RequireKey(on) => (
                "/api/agents/settings".into(),
                Some(serde_json::json!({ "require_key": on }).to_string()),
            ),
            Self::Choose(id) => (
                "/api/model".into(),
                Some(serde_json::json!({ "id": id }).to_string()),
            ),
            Self::Download(id) => confirmed("/api/download", id),
            Self::DownloadClient(id) => (
                "/api/download".into(),
                Some(
                    serde_json::json!({ "id": id, "confirm": true, "client_only": true })
                        .to_string(),
                ),
            ),
            Self::Resume(id) => (
                "/api/download".into(),
                Some(serde_json::json!({ "id": id, "confirm": true, "resume": true }).to_string()),
            ),
            Self::Delete(id) => confirmed("/api/delete", id),
            Self::SetBrake { id, brake } => (
                format!("/api/agents/{id}/brake"),
                Some(serde_json::json!({ "brake": brake }).to_string()),
            ),
            Self::RemoveFolder { id, folder } => (
                format!("/api/agents/{id}/folders/remove"),
                Some(serde_json::json!({ "folder": folder }).to_string()),
            ),
            Self::SetLevel(level, _) => (
                "/api/scope".into(),
                Some(serde_json::json!({ "level": level.as_str() }).to_string()),
            ),
            Self::AddPeer { id, name, group } => (
                "/api/own-peers".into(),
                Some(serde_json::json!({ "id": id, "name": name, "group": group }).to_string()),
            ),
            Self::Invite(group) => (
                "/api/own-peers/invite".into(),
                Some(serde_json::json!({ "group": group }).to_string()),
            ),
            // A code is letters and digits: anything else is kept out of the path.
            Self::RemovePeer { id, group } => {
                let id: String = id.chars().filter(char::is_ascii_alphanumeric).collect();
                (format!("/api/own-peers/{id}?group={group}"), None)
            }
            Self::CreateGroup(name) => (
                "/api/own-groups".into(),
                Some(serde_json::json!({ "name": name }).to_string()),
            ),
            Self::RenameGroup { group, name } => (
                format!("/api/own-groups/{group}"),
                Some(serde_json::json!({ "name": name }).to_string()),
            ),
            Self::SwitchGroup { group, on } => (
                format!("/api/own-groups/{group}"),
                Some(serde_json::json!({ "on": on }).to_string()),
            ),
            Self::RemoveGroup(group) => (format!("/api/own-groups/{group}"), None),
        }
    }

    /// Whether this is an order about who receives the questions.
    pub fn is_for_the_scope(&self) -> bool {
        matches!(
            self,
            Self::SetLevel(..)
                | Self::AddPeer { .. }
                | Self::RemovePeer { .. }
                | Self::Invite(_)
                | Self::CreateGroup(_)
                | Self::RenameGroup { .. }
                | Self::SwitchGroup { .. }
                | Self::RemoveGroup(_)
        )
    }

    /// Whether this is an order of the model screens: the library is read again after it.
    pub fn is_for_the_models(&self) -> bool {
        matches!(
            self,
            Self::Choose(_)
                | Self::Download(_)
                | Self::DownloadClient(_)
                | Self::Resume(_)
                | Self::Delete(_)
        )
    }
}

const NO_ANSWER: &str = "the API did not answer";

/// More than the API waits for the other PC.
const ADD_TIMEOUT: Duration = Duration::from_secs(25);

/// Sends `order`: the agent it created or changed, or why not (the API's own
/// message, or "the API did not answer"). Every order goes as the panel, with
/// `local_token`.
pub fn send(
    agent: &ureq::Agent,
    api: &str,
    order: &Order,
    local_token: &str,
) -> Result<Agent, String> {
    let sent = send_as_said(agent, api, order, local_token);
    match sent {
        // These say everything in the person's language.
        Err(why) if order.is_for_the_scope() && why == NO_ANSWER => {
            Err(tr("The IAMule API did not answer"))
        }
        sent => sent,
    }
}

fn send_as_said(
    agent: &ureq::Agent,
    api: &str,
    order: &Order,
    local_token: &str,
) -> Result<Agent, String> {
    let (path, body) = order.request();
    let url = format!("http://{api}{path}");
    let deletes = matches!(
        order,
        Order::DeleteAgent(_) | Order::RemovePeer { .. } | Order::RemoveGroup(_)
    );
    let mut response = if deletes {
        as_panel(agent.delete(url), local_token).call()
    } else {
        let request = agent.post(url).header("content-type", "application/json");
        let request = match order {
            // The API asks the other PC before it answers.
            Order::AddPeer { .. } => {
                let patience = Some(ADD_TIMEOUT);
                request.config().timeout_global(patience).build()
            }
            _ => request,
        };
        as_panel(request, local_token).send(body.unwrap_or_default())
    }
    .map_err(|_| NO_ANSWER.to_string())?;
    let status = response.status();
    let text = read_text(&mut response).ok_or(NO_ANSWER)?;
    if status.is_success() {
        return serde_json::from_str(&text).map_err(|_| NO_ANSWER.to_string());
    }
    if order.is_for_the_scope() {
        let code = error_field(Some(&text), "code");
        return Err(scope::order_refusal(status.as_u16(), code.as_deref()));
    }
    Err(refusal(status, Some(&text)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refused_answer_is_said_in_words_of_the_window() {
        let said = |code: &str| {
            let body = serde_json::json!({ "error": { "message": "raw", "code": code } });
            answer_refusal(ureq::http::StatusCode::BAD_REQUEST, Some(&body.to_string()))
        };
        for code in [
            iamule_control::FOLDER_NOT_COVERING_CODE,
            iamule_control::FOLDER_REFUSED_CODE,
            iamule_control::CALLS_NOT_SHOWN_CODE,
        ] {
            assert_ne!(said(code), "raw", "{code}");
        }
        assert_eq!(said("other"), "raw");
    }
    use crate::agents::Busy;
    use crate::testserver::{http, serve, serve_seen};

    #[test]
    fn a_slow_request_of_the_others_does_not_delay_the_status() {
        let (told, statuses) = std::sync::mpsc::channel();
        let (hold, held) = std::sync::mpsc::channel::<()>();
        poll(
            Duration::from_millis(10),
            Arc::default(),
            move || told.send(()).ok().map(|()| true),
            // As a request that does not come back.
            move |_| held.recv().is_ok(),
        );
        for _ in 0..5 {
            statuses
                .recv_timeout(Duration::from_secs(5))
                .expect("the status goes on");
        }
        drop(hold);
    }

    /// The local token of the tests: never the real one.
    const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn a_200_with_status_json_is_ok() {
        let addr = serve(http("200 OK", r#"{"model":{"chosen":"qwen3-4b"}}"#));
        match fetch(&agent(), &addr, TOKEN) {
            Fetch::Ok(status) => assert_eq!(status.model.chosen.as_deref(), Some("qwen3-4b")),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_503_starting_is_starting() {
        let addr = serve(http("503 Service Unavailable", "starting"));
        assert!(matches!(fetch(&agent(), &addr, TOKEN), Fetch::Starting));
    }

    #[test]
    fn broken_json_is_starting_not_a_panic() {
        let addr = serve(http("200 OK", "{"));
        assert!(matches!(fetch(&agent(), &addr, TOKEN), Fetch::Starting));
    }

    #[test]
    fn the_status_is_asked_for_with_the_local_token() {
        let (addr, seen) = serve_seen(http("200 OK", "{}"));
        assert!(matches!(fetch(&agent(), &addr, TOKEN), Fetch::Ok(_)));
        let request = seen.recv().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /api/status "), "{request}");
        let header = format!("{}: {TOKEN}", iamule_control::LOCAL_TOKEN_HEADER);
        assert!(request.contains(&header), "{request}");
    }

    #[test]
    fn a_closed_port_is_down() {
        assert!(matches!(
            fetch(&agent(), &closed_port(), TOKEN),
            Fetch::Down
        ));
    }

    fn fixture(name: &str) -> &'static str {
        let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        Box::leak(std::fs::read_to_string(path).unwrap().into_boxed_str())
    }

    #[test]
    fn the_downloads_of_the_fixture_parse() {
        let addr = serve(http("200 OK", fixture("downloads.json")));
        let downloads = downloads(&agent(), &addr).unwrap();
        assert!(downloads.active);
        assert_eq!(downloads.rows.len(), 6);
        assert_eq!(downloads.uploads.total, 4096);
        assert_eq!(downloads.last.state, "ready");
        assert_eq!(downloads.rows[4].http_status, Some(503));
        assert_eq!(downloads.rows[2].peers.len(), 2);
    }

    #[test]
    fn an_api_without_downloads_gives_none() {
        let addr = serve(http("404 Not Found", ""));
        assert!(downloads(&agent(), &addr).is_none());
        let addr = serve(http("503 Service Unavailable", "starting"));
        assert!(downloads(&agent(), &addr).is_none());
    }

    #[test]
    fn unknown_fields_and_missing_ones_still_parse() {
        let addr = serve(http("200 OK", "{}"));
        let empty = downloads(&agent(), &addr).unwrap();
        assert!(!empty.active && empty.rows.is_empty());
        let addr = serve(http(
            "200 OK",
            r#"{"new":1,"rows":[{"state":"later","extra":true}]}"#,
        ));
        assert_eq!(downloads(&agent(), &addr).unwrap().rows[0].state, "later");
    }

    fn closed_port() -> String {
        "127.0.0.1:1".into()
    }

    #[test]
    fn the_agents_reply_parses_the_fixture() {
        let addr = serve(http("200 OK", fixture("agents.json")));
        let reply = agents(&agent(), &addr, TOKEN).unwrap();
        assert_eq!(reply.agents.len(), 2);
        assert_eq!(reply.unknown[0].kind, "opencode");
        assert_eq!(reply.agents[0].requests, 3);
        assert_eq!(
            reply.agents[0].busy,
            Some(Busy {
                since: 1764999820,
                answering: true
            })
        );
        assert_eq!(reply.agents[1].busy, None);
        assert!(reply.agents[1].revoked);
    }

    #[test]
    fn the_activity_reply_parses_the_fixture() {
        let addr = serve(http("200 OK", fixture("activity.json")));
        let entries = activity(&agent(), &addr, TOKEN).unwrap();
        assert_eq!(entries.len(), 6);
        assert_eq!(entries[0].unavailable.as_deref(), Some("qwen3-14b"));
        assert_eq!(entries[3].agent, None);
    }

    #[test]
    fn a_503_or_a_closed_port_gives_no_agents() {
        let addr = serve(http("503 Service Unavailable", "starting"));
        assert_eq!(agents(&agent(), &addr, TOKEN), None);
        assert_eq!(activity(&agent(), &closed_port(), TOKEN), None);
        assert_eq!(agents(&agent(), &closed_port(), TOKEN), None);
    }

    #[test]
    fn creating_posts_the_name_and_returns_the_key() {
        let body = r#"{"id":"open-code","name":"Open Code","key":"iam-open-code-00"}"#;
        let (addr, seen) = serve_seen(http("201 Created", body));
        let made = send(&agent(), &addr, &Order::Create("Open Code".into()), TOKEN).unwrap();
        assert_eq!(made.key, "iam-open-code-00");
        let request = seen.recv().unwrap();
        assert!(
            request.starts_with("POST /api/agents HTTP/1.1"),
            "{request}"
        );
        assert!(request.ends_with(r#"{"name":"Open Code"}"#), "{request}");
    }

    #[test]
    fn fixing_a_model_posts_to_the_agent() {
        let (addr, seen) = serve_seen(http("200 OK", r#"{"id":"opencode"}"#));
        let order = Order::SetModel {
            id: "opencode".into(),
            model: "qwen3-4b".into(),
        };
        send(&agent(), &addr, &order, TOKEN).unwrap();
        let request = seen.recv().unwrap();
        assert!(
            request.starts_with("POST /api/agents/opencode/model "),
            "{request}"
        );
        assert!(request.ends_with(r#"{"model":"qwen3-4b"}"#), "{request}");
    }

    #[test]
    fn revoking_posts_to_the_agent() {
        let (addr, seen) = serve_seen(http("200 OK", r#"{"id":"opencode","revoked":true}"#));
        let revoked = send(&agent(), &addr, &Order::Revoke("opencode".into()), TOKEN).unwrap();
        assert!(revoked.revoked);
        let request = seen.recv().unwrap();
        assert!(
            request.starts_with("POST /api/agents/opencode/revoke "),
            "{request}"
        );
    }

    #[test]
    fn a_refusal_gives_the_message_of_the_api() {
        let refusal = r#"{"error":{"message":"an agent with this name already has access"}}"#;
        let addr = serve(http("409 Conflict", refusal));
        let why = send(&agent(), &addr, &Order::Create("a".into()), TOKEN).unwrap_err();
        assert_eq!(why, "an agent with this name already has access");
    }

    #[test]
    fn no_answer_is_an_error_not_a_panic() {
        let why = send(&agent(), &closed_port(), &Order::Create("a".into()), TOKEN).unwrap_err();
        assert_eq!(why, "the API did not answer");
    }

    #[test]
    fn an_agent_from_an_older_api_still_parses() {
        let addr = serve(http("200 OK", r#"{"agents":[{"id":"a"}]}"#));
        let reply = agents(&agent(), &addr, TOKEN).unwrap();
        assert_eq!(reply.agents[0].id, "a");
        assert_eq!(reply.agents[0].key, "");
        assert!(!reply.require_key);
    }

    #[test]
    fn the_model_orders_carry_the_panel_origin_and_confirm() {
        for (order, path, body) in [
            (
                Order::Choose("qwen3.5-0.8b".into()),
                "/api/model",
                r#"{"id":"qwen3.5-0.8b"}"#,
            ),
            (
                Order::Download("qwen3.5-0.8b".into()),
                "/api/download",
                r#"{"confirm":true,"id":"qwen3.5-0.8b"}"#,
            ),
            (
                Order::DownloadClient("qwen3.5-0.8b".into()),
                "/api/download",
                r#"{"client_only":true,"confirm":true,"id":"qwen3.5-0.8b"}"#,
            ),
            (
                Order::Resume("qwen3.5-0.8b".into()),
                "/api/download",
                r#"{"confirm":true,"id":"qwen3.5-0.8b","resume":true}"#,
            ),
            (
                Order::Delete("qwen3.5-0.8b".into()),
                "/api/delete",
                r#"{"confirm":true,"id":"qwen3.5-0.8b"}"#,
            ),
        ] {
            let (addr, seen) = serve_seen(http("200 OK", "{}"));
            send(&agent(), &addr, &order, TOKEN).unwrap();
            let request = seen.recv().unwrap();
            assert!(request.starts_with(&format!("POST {path} ")), "{request}");
            let origin = format!("origin: {}", iamule_control::PANEL_ORIGIN);
            assert!(request.to_ascii_lowercase().contains(&origin), "{request}");
            let token = format!("{}: {TOKEN}", iamule_control::LOCAL_TOKEN_HEADER);
            assert!(request.to_ascii_lowercase().contains(&token), "{request}");
            assert!(request.ends_with(body), "{request}");
        }
    }

    #[test]
    fn taking_programs_without_a_key_off_the_list_is_a_delete_of_their_kind() {
        let (addr, seen) = serve_seen(http("200 OK", r#"{"kind":"other","deleted":true}"#));
        send(&agent(), &addr, &Order::DeleteAgent("?other".into()), TOKEN).unwrap();
        let request = seen.recv().unwrap();
        assert!(
            request.starts_with("DELETE /api/agents/_unknown/other "),
            "{request}"
        );
    }

    #[test]
    fn deleting_an_agent_is_a_delete_and_renaming_posts_the_name() {
        let (addr, seen) = serve_seen(http("200 OK", r#"{"id":"a","deleted":true}"#));
        send(&agent(), &addr, &Order::DeleteAgent("a".into()), TOKEN).unwrap();
        let request = seen.recv().unwrap();
        assert!(request.starts_with("DELETE /api/agents/a "), "{request}");
        let (addr, seen) = serve_seen(http("200 OK", r#"{"id":"a","name":"Work PC"}"#));
        let order = Order::Rename {
            id: "a".into(),
            name: "Work PC".into(),
        };
        let renamed = send(&agent(), &addr, &order, TOKEN).unwrap();
        assert_eq!(renamed.name, "Work PC");
        let request = seen.recv().unwrap();
        assert!(request.starts_with("POST /api/agents/a/name "), "{request}");
        assert!(request.ends_with(r#"{"name":"Work PC"}"#), "{request}");
    }

    /// The API gives the keys and takes changes only from the panel and the app.
    #[test]
    fn every_agent_order_goes_as_the_panel() {
        for order in [Order::Revoke("a".into()), Order::DeleteAgent("a".into())] {
            let (addr, seen) = serve_seen(http("200 OK", r#"{"id":"a"}"#));
            send(&agent(), &addr, &order, TOKEN).unwrap();
            let request = seen.recv().unwrap().to_ascii_lowercase();
            let origin = format!("origin: {}", iamule_control::PANEL_ORIGIN);
            assert!(request.contains(&origin), "{request}");
            assert!(request.contains(TOKEN), "{request}");
        }
    }

    #[test]
    fn the_library_reply_parses_the_fixture() {
        let addr = serve(http("200 OK", fixture("library.json")));
        let library = library(&agent(), &addr).unwrap();
        assert_eq!(library.models.len(), 4);
        assert_eq!(library.selected, "qwen3-4b");
        assert!(!library.download.running);
        assert_eq!(library.models[1].id, "qwen3.5-0.8b");
        assert!(library.models[2].needs_network);
    }

    #[test]
    fn questions_are_asked_and_answered_as_the_panel() {
        let body = r#"{"questions":[{"id":"a1","expires_in":9}]}"#;
        let (addr, seen) = serve_seen(http("200 OK", body));
        let listed = questions(&agent(), &addr, TOKEN).unwrap();
        assert_eq!((listed[0].id.as_str(), listed[0].expires_in), ("a1", 9));
        let request = seen.recv().unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /api/questions "), "{request}");
        assert!(request.contains(TOKEN), "{request}");

        let reply = Answer {
            id: "a1".into(),
            allow: true,
            folder: None,
        };
        let (addr, seen) = serve_seen(http("200 OK", "{}"));
        assert_eq!(answer(&agent(), &addr, TOKEN, &reply), Sent::Taken);
        let request = seen.recv().unwrap();
        assert!(request.starts_with("POST /api/questions/a1 "), "{request}");
        assert!(request.ends_with(r#"{"allow":true}"#), "{request}");
        assert!(request.contains(TOKEN), "{request}");

        let addr = serve(http("404 Not Found", ""));
        assert_eq!(answer(&agent(), &addr, TOKEN, &reply), Sent::Gone);
        let why = r#"{"error":{"message":"an agent cannot be given this folder"}}"#;
        let addr = serve(http("400 Bad Request", why));
        assert_eq!(
            answer(&agent(), &addr, TOKEN, &reply),
            Sent::Failed("an agent cannot be given this folder".into())
        );
    }

    #[test]
    fn the_level_and_the_list_are_orders_of_the_panel() {
        let level = Order::SetLevel(Level::MyPcs, 1);
        assert_eq!(
            level.request(),
            ("/api/scope".into(), Some(r#"{"level":"my_pcs"}"#.into()))
        );
        let (path, body) = Order::AddPeer {
            id: "12D3a".into(),
            name: "desk".into(),
            group: 2,
        }
        .request();
        assert_eq!(path, "/api/own-peers");
        let body: serde_json::Value = serde_json::from_str(&body.unwrap()).unwrap();
        let added = serde_json::json!({ "id": "12D3a", "name": "desk", "group": 2 });
        assert_eq!(body, added);
        assert_eq!(
            Order::Invite(2).request(),
            (
                "/api/own-peers/invite".into(),
                Some(r#"{"group":2}"#.into())
            )
        );
        assert_eq!(
            Order::CreateGroup("home".into()).request(),
            ("/api/own-groups".into(), Some(r#"{"name":"home"}"#.into()))
        );
        assert_eq!(
            Order::SwitchGroup {
                group: 2,
                on: false
            }
            .request(),
            ("/api/own-groups/2".into(), Some(r#"{"on":false}"#.into()))
        );
        let (addr, seen) = serve_seen(http("200 OK", r#"{"removed":true}"#));
        assert!(send(&agent(), &addr, &Order::RemoveGroup(2), TOKEN).is_ok());
        let request = seen.recv().unwrap();
        assert!(
            request.starts_with("DELETE /api/own-groups/2 "),
            "{request}"
        );

        let (addr, seen) = serve_seen(http("200 OK", r#"{"removed":true}"#));
        let remove = Order::RemovePeer {
            id: "12D3a".into(),
            group: 2,
        };
        assert!(send(&agent(), &addr, &remove, TOKEN).is_ok());
        let request = seen.recv().unwrap();
        assert!(
            request.starts_with("DELETE /api/own-peers/12D3a?group=2 "),
            "{request}"
        );
        assert!(request.contains(TOKEN), "{request}");
    }

    #[test]
    fn a_refused_pc_is_said_in_words_of_the_window() {
        let why = r#"{"error":{"message":"that PC is listed already","code":"duplicate"}}"#;
        let addr = serve(http("409 Conflict", why));
        let add = Order::AddPeer {
            id: "12D3a".into(),
            name: String::new(),
            group: 1,
        };
        assert_eq!(
            send(&agent(), &addr, &add, TOKEN).unwrap_err(),
            "Ese equipo ya está en el grupo."
        );
    }

    #[test]
    fn the_list_of_pcs_is_read_as_the_panel() {
        let body = r#"{"me":null,"groups":[{"id":1,"name":"home","on":true,"peers":[{"id":"12D3a","name":"desk","added":1,"connected":true}]}],"peers":[],"max":31}"#;
        let (addr, seen) = serve_seen(http("200 OK", body));
        let listed = own_peers(&agent(), &addr, TOKEN).unwrap();
        assert_eq!(listed.me, None);
        assert_eq!(listed.groups[0].name, "home");
        assert_eq!(listed.groups[0].peers[0].name, "desk");
        assert!(listed.groups[0].peers[0].connected);
        assert!(seen.recv().unwrap().contains(TOKEN));
    }

    #[test]
    fn the_brake_and_the_folders_are_orders_of_an_agent() {
        let brake = Order::SetBrake {
            id: "a".into(),
            brake: false,
        };
        assert_eq!(
            brake.request(),
            (
                "/api/agents/a/brake".into(),
                Some(r#"{"brake":false}"#.into())
            )
        );
        let folder = Order::RemoveFolder {
            id: "a".into(),
            folder: "/p".into(),
        };
        assert_eq!(
            folder.request(),
            (
                "/api/agents/a/folders/remove".into(),
                Some(r#"{"folder":"/p"}"#.into())
            )
        );
    }

    #[test]
    fn requiring_keys_posts_the_agents_settings() {
        assert_eq!(
            Order::RequireKey(true).request(),
            (
                "/api/agents/settings".into(),
                Some(r#"{"require_key":true}"#.into())
            )
        );
    }
}
