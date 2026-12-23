//! One reading of the node's API.

use std::io::Read;
use std::time::Duration;

use serde::de::DeserializeOwned;

use crate::agents::{ActivityReply, Agent, AgentsReply, Entry};
use crate::downloads::Downloads;
use crate::library::Library;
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

/// `GET url`, parsed as `T` if it is a 200.
fn get_json<T: DeserializeOwned>(agent: &ureq::Agent, url: String) -> Reply<T> {
    let Ok(mut response) = agent.get(url).call() else {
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

/// `GET http://{api}/api/status`.
pub fn fetch(agent: &ureq::Agent, api: &str) -> Fetch {
    match get_json(agent, format!("http://{api}/api/status")) {
        Reply::Ok(status) => Fetch::Ok(Box::new(status)),
        Reply::Odd => Fetch::Starting,
        Reply::Down => Fetch::Down,
    }
}

/// `GET http://{api}/api/agents`; `None` if the API is down, starting or not JSON.
pub fn agents(agent: &ureq::Agent, api: &str) -> Option<AgentsReply> {
    get_json(agent, format!("http://{api}/api/agents")).ok()
}

/// `GET http://{api}/api/agents/activity`, the newest first.
pub fn activity(agent: &ureq::Agent, api: &str) -> Option<Vec<Entry>> {
    let reply: ActivityReply = get_json(agent, format!("http://{api}/api/agents/activity")).ok()?;
    Some(reply.entries)
}

/// `GET http://{api}/api/models`, the catalogue; `None` if the API is down, starting or not JSON.
pub fn library(agent: &ureq::Agent, api: &str) -> Option<Library> {
    get_json(agent, format!("http://{api}/api/models")).ok()
}

/// `GET http://{api}/api/downloads`, every transfer; `None` if the API is down, still
/// starting or older than this app (it has no such route).
pub fn downloads(agent: &ureq::Agent, api: &str) -> Option<Downloads> {
    get_json(agent, format!("http://{api}/api/downloads")).ok()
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
            Self::DeleteAgent(id) => (format!("/api/agents/{id}"), None),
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
        }
    }

    /// Whether this is an order of the model screens: the API only takes those from
    /// the panel (its origin and the installation's local token).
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

/// Sends `order`: the agent it created or changed, or why not (the API's own
/// message, or "the API did not answer"). The model orders go as the panel, with
/// `local_token`.
pub fn send(
    agent: &ureq::Agent,
    api: &str,
    order: &Order,
    local_token: &str,
) -> Result<Agent, String> {
    let (path, body) = order.request();
    let url = format!("http://{api}{path}");
    let mut response = if matches!(order, Order::DeleteAgent(_)) {
        agent.delete(url).call()
    } else {
        let mut request = agent.post(url).header("content-type", "application/json");
        if order.is_for_the_models() {
            request = (request.header("origin", iamule_control::PANEL_ORIGIN))
                .header(iamule_control::LOCAL_TOKEN_HEADER, local_token);
        }
        request.send(body.unwrap_or_default())
    }
    .map_err(|_| NO_ANSWER.to_string())?;
    let status = response.status();
    let text = read_text(&mut response).ok_or(NO_ANSWER)?;
    if status.is_success() {
        return serde_json::from_str(&text).map_err(|_| NO_ANSWER.to_string());
    }
    let message = serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|body| body["error"]["message"].as_str().map(str::to_string));
    Err(message.unwrap_or_else(|| format!("the API answered {status}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::Busy;
    use crate::testserver::{http, serve, serve_seen};

    /// The local token of the tests: never the real one.
    const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn a_200_with_status_json_is_ok() {
        let addr = serve(http("200 OK", r#"{"model":{"chosen":"qwen3-4b"}}"#));
        match fetch(&agent(), &addr) {
            Fetch::Ok(status) => assert_eq!(status.model.chosen.as_deref(), Some("qwen3-4b")),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_503_starting_is_starting() {
        let addr = serve(http("503 Service Unavailable", "starting"));
        assert!(matches!(fetch(&agent(), &addr), Fetch::Starting));
    }

    #[test]
    fn broken_json_is_starting_not_a_panic() {
        let addr = serve(http("200 OK", "{"));
        assert!(matches!(fetch(&agent(), &addr), Fetch::Starting));
    }

    #[test]
    fn a_closed_port_is_down() {
        assert!(matches!(fetch(&agent(), &closed_port()), Fetch::Down));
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
        let reply = agents(&agent(), &addr).unwrap();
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
        let entries = activity(&agent(), &addr).unwrap();
        assert_eq!(entries.len(), 6);
        assert_eq!(entries[0].unavailable.as_deref(), Some("qwen3-14b"));
        assert_eq!(entries[3].agent, None);
    }

    #[test]
    fn a_503_or_a_closed_port_gives_no_agents() {
        let addr = serve(http("503 Service Unavailable", "starting"));
        assert_eq!(agents(&agent(), &addr), None);
        assert_eq!(activity(&agent(), &closed_port()), None);
        assert_eq!(agents(&agent(), &closed_port()), None);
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
        let reply = agents(&agent(), &addr).unwrap();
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

    #[test]
    fn an_agent_order_carries_no_origin() {
        let (addr, seen) = serve_seen(http("200 OK", r#"{"id":"a","revoked":true}"#));
        send(&agent(), &addr, &Order::Revoke("a".into()), TOKEN).unwrap();
        let request = seen.recv().unwrap().to_ascii_lowercase();
        assert!(!request.contains("origin:"), "{request}");
        assert!(!request.contains(TOKEN), "{request}");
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
