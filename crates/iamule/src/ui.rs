//! IAMule local panel: a page that shows the network and the clients and that
//! starts or stops the two processes of this machine (node and API).
//!
//! No process starts by itself. The panel saves the chosen mode, but with the
//! Internet mode saved the first start order of each session asks for
//! confirmation again. The children are governed by `iamule_control::Supervisor`,
//! the same one the desktop app uses.

use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use axum::extract::State;
use axum::http::HeaderMap;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Args;
use iamule_control::{
    ControlError, DRAFT_FILE, Governance, MODEL_FILE, Mode, Owner, Supervisor, api_addr, beside,
    read_selected,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;

use crate::catalogue;
use crate::clients;
use crate::models_dir;
use crate::peers;
use crate::ui_status::{self, ConfirmedRequest, SelectionRequest, origin_ok, token_ok};

/// Address of the panel. On loopback: the panel controls processes of this machine.
const DEFAULT_HTTP: &str = "127.0.0.1:4666";

#[derive(Args)]
pub struct UiArgs {
    /// Address of the panel; only loopback is accepted.
    #[arg(long, default_value = DEFAULT_HTTP)]
    http: SocketAddr,

    /// Open the panel in the default browser.
    #[arg(long)]
    open: bool,
}

/// The command that opens `url` in the user's default browser.
fn browser_command(os: models_dir::Os, url: &str) -> (&'static str, Vec<String>) {
    let url = url.to_string();
    match os {
        models_dir::Os::Windows => ("cmd", vec!["/C".into(), "start".into(), String::new(), url]),
        models_dir::Os::Macos => ("open", vec![url]),
        models_dir::Os::Unix => ("xdg-open", vec![url]),
    }
}

/// Opens `url` in the browser; failing to do so is only reported, the panel still works.
fn open_browser(url: &str) {
    let (program, args) = browser_command(models_dir::Os::current(), url);
    if let Err(e) = std::process::Command::new(program).args(args).spawn() {
        eprintln!("could not open the browser: {e}; open {url} yourself");
    }
}

struct Ui {
    clients: PathBuf,
    model_file: PathBuf,
    draft_file: PathBuf,
    /// The page's origin and the installation's local token: what an order must carry.
    pass: Pass,
    /// The model chosen in the panel: one of the library, or empty to follow the network.
    selected: String,
    /// The small draft is chosen too; it does not change the network's model.
    draft: bool,
    /// Starts, finds and stops the node and the API, by PID.
    supervisor: Supervisor,
    /// Where the API of this machine listens (`IAMULE_API_ADDR` or the default).
    api_http: String,
}

impl Ui {
    fn new(identity: PathBuf, pass: Pass, api_http: String) -> Self {
        let model_file = beside(&identity, MODEL_FILE);
        let draft_file = beside(&identity, DRAFT_FILE);
        // Only a catalogue model can be chosen: anything else reads as Auto.
        let selected = Some(read_selected(&model_file))
            .filter(|id| matches!(catalogue::find(id), Some(Some(_))))
            .unwrap_or_default();
        let draft = read_draft(&draft_file);
        // Without its own path the start fails with a message, it does not panic.
        let exe = std::env::current_exe().unwrap_or_default();
        Self {
            clients: clients::file(&identity),
            model_file,
            draft_file,
            selected,
            draft,
            supervisor: Supervisor::new(
                identity,
                exe,
                pass.origin.clone(),
                api_http.clone(),
                Owner::Panel,
                false,
            ),
            pass,
            api_http,
        }
    }

    /// The `--model-id` of the choice, if the panel made one. The draft is
    /// chosen apart, so it never gets here.
    fn model(&self) -> Option<String> {
        (!self.selected.is_empty()).then(|| self.selected.clone())
    }

    fn running(&mut self) -> bool {
        matches!(self.supervisor.governance(), Governance::Running(_))
    }
}

type Shared = Arc<Mutex<Ui>>;

/// What the panel's page sends with every order, and the panel with every call to
/// the API: its `Origin` (against other sites) and the local token (against local
/// programs that only forge that header).
#[derive(Clone)]
struct Pass {
    origin: String,
    token: String,
}

impl Pass {
    fn carried_by(&self, headers: &HeaderMap) -> bool {
        origin_ok(headers, &self.origin) && token_ok(headers, &self.token)
    }
}

fn lock(state: &Shared) -> MutexGuard<'_, Ui> {
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Whether the draft was chosen: the file names it.
fn read_draft(file: &std::path::Path) -> bool {
    let id = fs::read_to_string(file).unwrap_or_default();
    catalogue::find(id.trim()) == Some(None)
}

/// The HTTP answer to a refused order. `mode_route` is the order that switches
/// the mode, which answers a missing confirmation with its own words.
fn control_refusal(error: &ControlError, mode_route: bool) -> Response {
    let (status, message) = match error {
        ControlError::NeedsConfirmation if mode_route => (
            StatusCode::BAD_REQUEST,
            "switching to Internet requires confirmation".to_string(),
        ),
        ControlError::NeedsConfirmation => (StatusCode::FORBIDDEN, error.to_string()),
        ControlError::Foreign | ControlError::AlreadyRunning => {
            (StatusCode::CONFLICT, error.to_string())
        }
        ControlError::Spawn { .. } | ControlError::Save(_) => {
            (StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
        }
    };
    refusal(status, message)
}

/// State the page polls every second: mode, whether confirmation is needed,
/// whether the children are alive (and who started them), what the node says
/// and who has asked.
fn status_value(ui: &mut Ui) -> Value {
    let owner = match ui.supervisor.governance() {
        Governance::Running(Owner::App) => Some("app"),
        Governance::Running(Owner::Panel) => Some("panel"),
        _ => None,
    };
    let node = peers::read_status_json(&peers::status_json_file(ui.supervisor.identity()))
        .unwrap_or(Value::Null);
    json!({
        "mode": ui.supervisor.mode(),
        "confirmation_pending": ui.supervisor.confirmation_pending(),
        "running": owner.is_some(),
        "owner": owner,
        "api": format!("http://{}/v1", ui.api_http),
        "selected": ui.selected,
        "node": node,
        "clients": clients::read(&ui.clients),
        "models_dir": models_dir::current(),
    })
}

fn refusal(status: StatusCode, message: impl Into<String>) -> Response {
    (status, message.into()).into_response()
}

/// The API's answer, with its status: a 403 or a 409 is forwarded as it is.
struct ApiReply {
    status: StatusCode,
    text: String,
}

/// One agent for every call. HTTP errors are read as answers, so the API's
/// 403/409 reaches the panel with its reason instead of becoming a transport
/// error. The API answers every call at once (a download is queued with a 202),
/// so a short timeout is enough.
static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| {
    let config = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(10)))
        .build();
    ureq::Agent::new_with_config(config)
});

fn api_post(api_http: &str, path: &str, body: &impl Serialize, pass: &Pass) -> Result<ApiReply> {
    let url = format!("http://{api_http}{path}");
    let mut response = AGENT
        .post(&url)
        .header("Origin", &pass.origin)
        .header(iamule_control::LOCAL_TOKEN_HEADER, &pass.token)
        .header("Content-Type", "application/json")
        .send(serde_json::to_string(body)?)?;
    Ok(ApiReply {
        status: StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
        text: response.body_mut().read_to_string()?,
    })
}

async fn api_status(api_http: String) -> Result<ui_status::Status> {
    let url = format!("http://{api_http}/api/status");
    tokio::task::spawn_blocking(move || -> Result<ui_status::Status> {
        // A non-200 answer fails to deserialize and falls back to the offline status.
        let mut response = AGENT.get(&url).call()?;
        Ok(serde_json::from_str(
            &response.body_mut().read_to_string()?,
        )?)
    })
    .await?
}

#[derive(Deserialize)]
struct ModeRequest {
    mode: Mode,
    #[serde(default)]
    confirm: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Action {
    Start,
    Stop,
}

#[derive(Deserialize)]
struct NodeRequest {
    action: Action,
    #[serde(default)]
    confirm: bool,
}

/// The panel answers only to its own name: a page whose name resolves to
/// 127.0.0.1 (DNS rebinding) reads neither the state nor the models folder.
async fn this_machine_only(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let host = request
        .headers()
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok());
    if crate::api::is_loopback_host(host) {
        next.run(request).await
    } else {
        (StatusCode::FORBIDDEN, "this panel is only for this machine").into_response()
    }
}

/// Where the page receives the local token.
const TOKEN_PLACEHOLDER: &str = "{{IAMULE_LOCAL_TOKEN}}";

/// The page, with the local token in its `iamule-local` meta. Safe to hand out: the
/// page is only served to this machine's own name (`this_machine_only`), and another
/// site's page cannot read it (same-origin policy) nor ask for it under a rebound name.
async fn index(State(state): State<Shared>) -> Html<String> {
    let token = lock(&state).pass.token.clone();
    Html(include_str!("../ui/index.html").replace(TOKEN_PLACEHOLDER, &token))
}

async fn favicon() -> ([(axum::http::HeaderName, &'static str); 1], &'static [u8]) {
    (
        [(axum::http::header::CONTENT_TYPE, "image/x-icon")],
        include_bytes!("../../../assets/icon/iamule.ico"),
    )
}

async fn status(State(state): State<Shared>) -> Json<Value> {
    let mut ui = lock(&state);
    Json(status_value(&mut ui))
}

/// The library comes from the API's snapshot; with the API stopped only the disk
/// is read, without repeating the computation of the states.
async fn models(State(state): State<Shared>) -> Json<Value> {
    let (panel_selected, draft) = {
        let ui = lock(&state);
        (ui.selected.clone(), ui.draft)
    };
    let api_http = lock(&state).api_http.clone();
    let api_label = api_http.clone();
    let reply = api_status(api_http).await;
    // The offline status and the views read the disk: built off the runtime.
    let (mut views, selected) = tokio::task::spawn_blocking(move || {
        let status = reply.unwrap_or_else(|_| ui_status::offline_status());
        // The panel's choice rules (the draft only exists here); with no choice, what
        // the network has chosen in the snapshot is highlighted.
        let selected = if panel_selected.is_empty() {
            status.model.chosen.clone().unwrap_or_default()
        } else {
            panel_selected
        };
        (ui_status::model_views(&status, &selected), selected)
    })
    .await
    .expect("the library views do not panic");
    if draft {
        for view in views
            .iter_mut()
            .filter(|v| v.role == ui_status::ModelRole::Draft)
        {
            view.selected = true;
        }
    }
    Json(json!({
        "models": views,
        "selected": selected,
        "api": format!("http://{api_label}"),
    }))
}

/// The pass, if `headers` carry it: an order from the panel's own page.
fn from_page(state: &Shared, headers: &HeaderMap) -> Option<Pass> {
    let pass = lock(state).pass.clone();
    pass.carried_by(headers).then_some(pass)
}

fn not_the_page() -> Response {
    refusal(StatusCode::FORBIDDEN, "origin not allowed")
}

/// Posts to the API without blocking the runtime and forwards its refusals
/// (403, 409...) as they are. `Ok` carries the API's JSON answer.
#[allow(clippy::result_large_err)] // the error is the response itself, returned as is
async fn forward(
    path: &'static str,
    body: impl Serialize + Send + 'static,
    pass: Pass,
    api_http: String,
) -> std::result::Result<Value, Response> {
    let reply =
        match tokio::task::spawn_blocking(move || api_post(&api_http, path, &body, &pass)).await {
            Ok(Ok(reply)) => reply,
            Ok(Err(e)) => {
                return Err(refusal(
                    StatusCode::BAD_GATEWAY,
                    format!("the API does not answer: {e}"),
                ));
            }
            Err(e) => return Err(refusal(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
        };
    if !reply.status.is_success() {
        return Err(refusal(reply.status, reply.text));
    }
    Ok(serde_json::from_str(&reply.text).unwrap_or(json!({})))
}

/// Choosing a network model is validated by the API; the draft is only saved
/// here (apart from the network choice), and so is any choice made while the panel's own API is not running
/// (it is passed as `--model-id` at the next start). An empty id or `auto`
/// goes back to following the network.
async fn set_model(
    State(state): State<Shared>,
    headers: HeaderMap,
    Json(request): Json<SelectionRequest>,
) -> Response {
    let Some(pass) = from_page(&state, &headers) else {
        return not_the_page();
    };
    let id = if ui_status::is_auto(&request.id) {
        String::new()
    } else {
        request.id
    };
    let draft = if id.is_empty() {
        false
    } else {
        match catalogue::find(&id) {
            None => return refusal(StatusCode::NOT_FOUND, format!("unknown model: {id}")),
            Some(model) => model.is_none(),
        }
    };
    if draft {
        // Only the draft's own file changes: the network choice stays as it was.
        let mut ui = lock(&state);
        if let Err(e) = crate::write_atomic(&ui.draft_file, &id) {
            return refusal(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("the choice could not be saved: {e}"),
            );
        }
        ui.draft = true;
        return Json(json!({ "selected": id, "draft": true, "pending": false })).into_response();
    }
    let (running, model_file, previous) = {
        let mut ui = lock(&state);
        let running = ui.running();
        (running, ui.model_file.clone(), ui.selected.clone())
    };
    // Saved before asking the API, so a failed write cannot leave the API with
    // the new model and the panel with the old one.
    if let Err(e) = crate::write_atomic(&model_file, &id) {
        return refusal(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the choice could not be saved: {e}"),
        );
    }
    let api_http = lock(&state).api_http.clone();
    if running {
        let sent = if id.is_empty() { "auto" } else { id.as_str() };
        let body = SelectionRequest { id: sent.into() };
        if let Err(response) = forward("/api/model", body, pass, api_http).await {
            // The API refused: put the saved choice back.
            let _ = crate::write_atomic(&model_file, &previous);
            return response;
        }
    }
    let mut ui = lock(&state);
    if id.is_empty() {
        // `auto` also drops the draft, the only way to deselect it.
        let _ = fs::remove_file(&ui.draft_file);
        ui.draft = false;
    }
    let body = json!({ "selected": id, "draft": false, "pending": !running });
    ui.selected = id;
    Json(body).into_response()
}

/// No download without `confirm:true` and the panel's pass (exact origin and local
/// token): both are
/// refused before talking to the API, so not a byte is written.
async fn download(
    State(state): State<Shared>,
    headers: HeaderMap,
    Json(request): Json<ConfirmedRequest>,
) -> Response {
    let Some(pass) = from_page(&state, &headers) else {
        return not_the_page();
    };
    if !request.confirm {
        return refusal(StatusCode::FORBIDDEN, "a download needs confirm:true");
    }
    let api_http = lock(&state).api_http.clone();
    match forward("/api/download", request, pass, api_http).await {
        Ok(value) => Json(value).into_response(),
        Err(response) => response,
    }
}

/// A deletion goes through the same two refusals as a download, then to the API.
async fn delete_model(
    State(state): State<Shared>,
    headers: HeaderMap,
    Json(request): Json<ConfirmedRequest>,
) -> Response {
    let Some(pass) = from_page(&state, &headers) else {
        return not_the_page();
    };
    if !request.confirm {
        return refusal(StatusCode::FORBIDDEN, "a deletion needs confirm:true");
    }
    let api_http = lock(&state).api_http.clone();
    match forward("/api/delete", request, pass, api_http).await {
        Ok(value) => Json(value).into_response(),
        Err(response) => response,
    }
}

async fn set_mode(
    State(state): State<Shared>,
    headers: HeaderMap,
    Json(request): Json<ModeRequest>,
) -> Response {
    if from_page(&state, &headers).is_none() {
        return not_the_page();
    }
    let mut ui = lock(&state);
    let model = ui.model();
    if let Err(e) = ui
        .supervisor
        .set_mode(request.mode, request.confirm, model.as_deref())
    {
        return control_refusal(&e, true);
    }
    Json(status_value(&mut ui)).into_response()
}

async fn node(
    State(state): State<Shared>,
    headers: HeaderMap,
    Json(request): Json<NodeRequest>,
) -> Response {
    if from_page(&state, &headers).is_none() {
        return not_the_page();
    }
    let mut ui = lock(&state);
    match request.action {
        Action::Start => {
            let model = ui.model();
            if let Err(e) = ui.supervisor.start(model.as_deref(), request.confirm) {
                return control_refusal(&e, false);
            }
        }
        Action::Stop => ui.supervisor.stop(),
    }
    Json(status_value(&mut ui)).into_response()
}

/// Serves the single page. It starts nothing: only the "Start" button does.
pub async fn run(args: UiArgs, identity: PathBuf) -> Result<()> {
    ensure!(
        args.http.ip().is_loopback(),
        "the panel must listen on loopback, not on {}",
        args.http
    );
    let listener = match TcpListener::bind(args.http).await {
        Ok(listener) => listener,
        // Another panel already runs there: `--open` just shows it.
        Err(e) if args.open && e.kind() == std::io::ErrorKind::AddrInUse => {
            let url = format!("http://{}", args.http);
            eprintln!("the panel is already running at {url}");
            open_browser(&url);
            return Ok(());
        }
        Err(e) => {
            return Err(e).with_context(|| format!("listening on {}", args.http));
        }
    };
    // With port 0 the system picks one: the Origin must use the real one.
    let origin = format!(
        "http://{}",
        listener
            .local_addr()
            .with_context(|| "reading the panel's address")?
    );
    let api_http = api_addr().map_err(anyhow::Error::msg)?;
    let token = iamule_control::local_token().context("reading the local token")?;
    let pass = Pass {
        origin: origin.clone(),
        token,
    };
    let state = Arc::new(Mutex::new(Ui::new(identity, pass, api_http.to_string())));
    let app = Router::new()
        .route("/", get(index))
        .route("/favicon.ico", get(favicon))
        .route("/ui/status", get(status))
        .route("/ui/models", get(models))
        .route("/ui/model", post(set_model))
        .route("/ui/download", post(download))
        .route("/ui/delete", post(delete_model))
        .route("/ui/mode", post(set_mode))
        .route("/ui/node", post(node))
        .layer(axum::middleware::from_fn(this_machine_only))
        .with_state(state.clone());
    eprintln!("\nIAMule panel at {origin}\nPress Ctrl+C to close it.\n");

    let shutdown = state.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            let mut ui = lock(&shutdown);
            // Only what this panel started: the app's children are not its to stop.
            if ui.supervisor.governance() == Governance::Running(Owner::Panel) {
                ui.supervisor.stop();
            }
        })
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::header::ORIGIN;
    use iamule_control::{API_HTTP, MODE_FILE, read_mode};
    use serde_json::json;
    use std::path::Path;

    const PANEL: &str = "http://127.0.0.1:4666";
    /// The local token of the tests' panels: never the real one.
    const TEST_TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn test_pass(origin: &str) -> Pass {
        Pass {
            origin: origin.into(),
            token: TEST_TOKEN.into(),
        }
    }

    #[tokio::test]
    async fn the_panel_answers_only_to_its_own_name() {
        use axum::body::Body;
        use tower::util::ServiceExt;
        let app = Router::new()
            .route("/ui/status", get(|| async { "state" }))
            .layer(axum::middleware::from_fn(this_machine_only));
        let status = |host: &'static str| {
            let request = axum::http::Request::builder()
                .uri("/ui/status")
                .header("host", host)
                .body(Body::empty())
                .unwrap();
            let app = app.clone();
            async move { app.oneshot(request).await.unwrap().status() }
        };
        assert_eq!(status("127.0.0.1:4666").await, StatusCode::OK);
        assert_eq!(status("localhost:4666").await, StatusCode::OK);
        assert_eq!(status("evil.example:4666").await, StatusCode::FORBIDDEN);
    }

    fn state(dir: &Path) -> Shared {
        Arc::new(Mutex::new(Ui::new(
            dir.join("iamule-ui.key"),
            test_pass(PANEL),
            API_HTTP.into(),
        )))
    }

    /// `origin` and the tests' local token, as the panel's page sends them.
    fn with_origin(origin: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(ORIGIN, origin.parse().unwrap());
        headers.insert(
            iamule_control::LOCAL_TOKEN_HEADER,
            TEST_TOKEN.parse().unwrap(),
        );
        headers
    }

    fn panel_origin() -> String {
        format!("http://{DEFAULT_HTTP}")
    }

    fn mode_body(mode: Mode, confirm: bool) -> Json<ModeRequest> {
        Json(
            serde_json::from_value(json!({
                "mode": mode.as_str(),
                "confirm": confirm,
            }))
            .unwrap(),
        )
    }

    fn node_body(action: &str) -> Json<NodeRequest> {
        Json(serde_json::from_value(json!({ "action": action })).unwrap())
    }

    /// Writes a node status for the identity in `dir`, as a node started with `control` would.
    fn write_node_status(dir: &Path, updated: u64, control: Option<&str>) {
        let file = peers::status_json_file(&dir.join("iamule-ui.key"));
        fs::write(
            file,
            json!({ "updated": updated, "control": control }).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn start_is_refused_while_a_foreign_node_is_alive() {
        // Started by hand (no token) and started by someone else's token: both are foreign.
        for control in [None, Some("zz")] {
            let dir = tempfile::tempdir().unwrap();
            write_node_status(dir.path(), crate::unix_now(), control);
            let state = state(dir.path());
            let mut ui = lock(&state);
            let error = ui.supervisor.start(None, false).unwrap_err();
            assert_eq!(error, ControlError::Foreign);
            assert!(
                error
                    .to_string()
                    .contains("already running outside this panel"),
                "{error}"
            );
            assert!(!ui.running(), "nothing was started");
        }
    }

    #[tokio::test]
    async fn the_panel_status_says_where_the_models_are() {
        let dir = tempfile::tempdir().unwrap();
        let status = status(State(state(dir.path()))).await.0;
        assert!(status["models_dir"]["path"].is_string(), "{status}");
        let source = status["models_dir"]["source"].as_str().unwrap();
        assert!(["env", "config", "legacy", "default"].contains(&source));
    }

    #[tokio::test]
    async fn our_own_just_stopped_node_does_not_block_the_panel() {
        let dir = tempfile::tempdir().unwrap();
        // The node we stopped still has a fresh status for a while, with our token.
        iamule_control::Registry {
            token: "t".into(),
            children: None,
        }
        .write(&dir.path().join(iamule_control::CHILDREN_FILE))
        .unwrap();
        write_node_status(dir.path(), crate::unix_now(), Some("t"));
        let value = status(State(state(dir.path()))).await.0;
        assert_eq!(value["running"], false, "{value}");
        assert!(value["owner"].is_null(), "{value}");
    }

    #[tokio::test]
    async fn the_panel_status_names_no_owner_while_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let value = status(State(state(dir.path()))).await.0;
        assert_eq!(value["running"], false);
        assert!(value["owner"].is_null());
    }

    #[tokio::test]
    async fn the_start_order_answers_conflict_while_a_foreign_node_is_alive() {
        let dir = tempfile::tempdir().unwrap();
        write_node_status(dir.path(), crate::unix_now(), None);
        let state = state(dir.path());
        let response = node(
            State(state.clone()),
            with_origin(&panel_origin()),
            node_body("start"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert!(!lock(&state).running());
    }

    #[test]
    fn the_page_wires_every_element_it_uses() {
        let page = include_str!("../ui/index.html");
        for id in [
            "status",
            "start",
            "stop",
            "notice",
            "network",
            "peerRows",
            "clientRows",
            "confirm",
            "confirmMessage",
            "cancel",
            "accept",
        ] {
            assert!(page.contains(&format!("id=\"{id}\"")), "no element {id}");
            assert!(page.contains(&format!("$('{id}')")), "{id} is never used");
        }
        assert!(page.contains("other: 'Other'"));
        assert!(page.contains("<html lang=\"en\">"));
    }

    #[tokio::test]
    async fn mode_changes_need_confirmation_and_our_origin() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let response = set_mode(
            State(state.clone()),
            HeaderMap::new(),
            mode_body(Mode::Internet, false),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);

        let response = set_mode(
            State(state.clone()),
            with_origin("http://127.0.0.1:9999"),
            mode_body(Mode::Internet, true),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);

        let response = set_mode(
            State(state.clone()),
            with_origin(&panel_origin()),
            mode_body(Mode::Internet, false),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let response = set_mode(
            State(state.clone()),
            with_origin(&panel_origin()),
            mode_body(Mode::Internet, true),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(lock(&state).supervisor.mode(), Mode::Internet);
        assert_eq!(
            read_mode(&beside(&dir.path().join("iamule-ui.key"), MODE_FILE)),
            Mode::Internet
        );

        // Going back to Local needs no confirmation and is saved.
        let response = set_mode(
            State(state.clone()),
            with_origin(&panel_origin()),
            mode_body(Mode::Local, false),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(lock(&state).supervisor.mode(), Mode::Local);
    }

    #[tokio::test]
    async fn node_orders_need_our_origin() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let response = node(
            State(state),
            with_origin("http://127.0.0.1:9999"),
            node_body("stop"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }

    #[test]
    fn the_api_and_the_chat_origin_are_on_loopback() {
        let api: SocketAddr = API_HTTP.parse().unwrap();
        assert!(api.ip().is_loopback(), "{API_HTTP}");
        let panel: SocketAddr = DEFAULT_HTTP.parse().unwrap();
        assert_eq!(format!("http://{panel}"), iamule_control::PANEL_ORIGIN);
    }

    #[tokio::test]
    async fn run_rejects_non_loopback_before_listening() {
        let dir = tempfile::tempdir().unwrap();
        let err = run(
            UiArgs {
                http: "0.0.0.0:4666".parse().unwrap(),
                open: false,
            },
            dir.path().join("iamule-ui.key"),
        )
        .await
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("loopback"), "{msg}");
        assert!(msg.contains("0.0.0.0:4666"), "{msg}");
    }

    #[test]
    fn the_browser_command_follows_the_system() {
        let url = "http://127.0.0.1:4666";
        for (os, program) in [
            (models_dir::Os::Windows, "cmd"),
            (models_dir::Os::Macos, "open"),
            (models_dir::Os::Unix, "xdg-open"),
        ] {
            let (name, args) = browser_command(os, url);
            assert_eq!(name, program);
            assert_eq!(args.last().map(String::as_str), Some(url));
        }
        let (_, args) = browser_command(models_dir::Os::Windows, url);
        assert_eq!(args[..3], ["/C", "start", ""]);
    }

    #[tokio::test]
    async fn a_second_panel_without_open_still_fails_on_a_taken_port() {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = taken.local_addr().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let err = run(
            UiArgs {
                http: addr,
                open: false,
            },
            dir.path().join("iamule-ui.key"),
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains(&addr.to_string()), "{err:#}");
    }

    #[tokio::test]
    async fn start_on_internet_without_confirmation_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        crate::write_atomic(
            &beside(&dir.path().join("iamule-ui.key"), MODE_FILE),
            "internet",
        )
        .unwrap();
        let state = state(dir.path());
        let response = node(
            State(state.clone()),
            with_origin(&panel_origin()),
            node_body("start"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let mut ui = lock(&state);
        assert!(!ui.running(), "nothing must start");
        assert!(
            ui.supervisor.confirmation_pending(),
            "a refusal does not confirm the session"
        );
    }

    #[tokio::test]
    async fn toggling_internet_local_internet_requires_confirmation_again() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let origin = with_origin(&panel_origin());

        let response = set_mode(
            State(state.clone()),
            origin.clone(),
            mode_body(Mode::Internet, true),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);

        let response = set_mode(
            State(state.clone()),
            origin.clone(),
            mode_body(Mode::Local, false),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(lock(&state).supervisor.mode(), Mode::Local);
        assert!(!lock(&state).supervisor.confirmation_pending());

        let response = set_mode(
            State(state.clone()),
            origin.clone(),
            mode_body(Mode::Internet, false),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let response = set_mode(
            State(state.clone()),
            origin.clone(),
            mode_body(Mode::Internet, true),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(lock(&state).supervisor.mode(), Mode::Internet);

        // The mode persists, but the confirmation is only for this session: when
        // the panel is opened again, the first start asks for it again.
        let new_session = Arc::new(Mutex::new(Ui::new(
            dir.path().join("iamule-ui.key"),
            test_pass(&panel_origin()),
            API_HTTP.into(),
        )));
        let status_now = status(State(new_session.clone())).await.0;
        assert_eq!(status_now["mode"].as_str(), Some("internet"));
        assert_eq!(status_now["confirmation_pending"].as_bool(), Some(true));
        let response = node(State(new_session.clone()), origin, node_body("start")).await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        assert!(!lock(&new_session).running());
    }

    #[tokio::test]
    async fn only_the_panel_can_choose_a_draft_and_it_is_saved() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let draft = |id: &str| Json(SelectionRequest { id: id.into() });

        let denied = set_model(
            State(state.clone()),
            with_origin("http://127.0.0.1:9999"),
            draft("qwen3-0.6b"),
        )
        .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);

        let unknown = set_model(State(state.clone()), with_origin(PANEL), draft("other")).await;
        assert_eq!(unknown.status(), StatusCode::NOT_FOUND);

        let chosen = set_model(
            State(state.clone()),
            with_origin(PANEL),
            draft("qwen3-0.6b"),
        )
        .await;
        assert_eq!(chosen.status(), StatusCode::OK);
        assert!(lock(&state).draft);
        assert_eq!(lock(&state).selected, "");
        let file = beside(&dir.path().join("iamule-ui.key"), MODEL_FILE);
        assert!(read_draft(&beside(
            &dir.path().join("iamule-ui.key"),
            DRAFT_FILE
        )));

        // With the API stopped a network choice is kept for the next start,
        // and `auto` clears it.
        let kept = set_model(
            State(state.clone()),
            with_origin("http://127.0.0.1:4666"),
            draft("qwen3-14b"),
        )
        .await;
        assert_eq!(kept.status(), StatusCode::OK);
        assert_eq!(read_selected(&file), "qwen3-14b");
        let auto = set_model(
            State(state.clone()),
            with_origin("http://127.0.0.1:4666"),
            draft("auto"),
        )
        .await;
        assert_eq!(auto.status(), StatusCode::OK);
        assert_eq!(lock(&state).selected, "");
        assert_eq!(read_selected(&file), "");
        // `auto` also deselects the draft, in memory and on disk.
        assert!(!lock(&state).draft);
        assert!(!read_draft(&lock(&state).draft_file));
    }

    #[tokio::test]
    async fn choosing_the_draft_keeps_the_model_id() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let choose = |id: &str| Json(SelectionRequest { id: id.into() });
        set_model(
            State(state.clone()),
            with_origin(PANEL),
            choose("qwen3-14b"),
        )
        .await;
        let chosen = set_model(
            State(state.clone()),
            with_origin(PANEL),
            choose("qwen3-0.6b"),
        )
        .await;
        assert_eq!(chosen.status(), StatusCode::OK);

        let ui = lock(&state);
        assert_eq!(ui.selected, "qwen3-14b");
        assert!(ui.draft);
        assert_eq!(ui.model().as_deref(), Some("qwen3-14b"));
        // The next start reads both files back.
        assert_eq!(read_selected(&ui.model_file), "qwen3-14b");
        assert!(read_draft(&ui.draft_file));
    }

    #[tokio::test]
    async fn downloading_without_confirmation_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let download_request = |confirm| {
            Json(ConfirmedRequest {
                id: "qwen3-4b".into(),
                confirm,
                client_only: false,
                resume: false,
            })
        };

        let denied = download(
            State(state.clone()),
            with_origin("http://127.0.0.1:9999"),
            download_request(true),
        )
        .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);

        let denied = download(State(state), with_origin(PANEL), download_request(false)).await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            read_selected(&beside(&dir.path().join("iamule-ui.key"), MODEL_FILE)),
            ""
        );
    }

    #[tokio::test]
    async fn the_favicon_is_the_icon_served_as_an_ico() {
        let (headers, body) = favicon().await;
        assert_eq!(
            headers[0],
            (axum::http::header::CONTENT_TYPE, "image/x-icon")
        );
        assert_eq!(&body[..4], [0, 0, 1, 0]);
    }

    #[tokio::test]
    async fn the_page_links_its_favicon() {
        let dir = tempfile::tempdir().unwrap();
        let Html(page) = index(State(state(dir.path()))).await;
        assert!(page.contains(r#"<link rel="icon" href="/favicon.ico">"#));
    }

    #[tokio::test]
    async fn the_page_gets_the_local_token_and_sends_it() {
        let dir = tempfile::tempdir().unwrap();
        let Html(page) = index(State(state(dir.path()))).await;
        assert!(
            page.contains(&format!(
                r#"<meta name="iamule-local" content="{TEST_TOKEN}">"#
            )),
            "the token replaces the placeholder"
        );
        assert!(!page.contains(TOKEN_PLACEHOLDER));
        let source = include_str!("../ui/index.html");
        assert!(source.contains(TOKEN_PLACEHOLDER));
        assert!(source.contains("'X-IAMule-Local': localToken"));
    }

    #[test]
    fn the_panel_forwards_its_origin_and_token_to_the_api() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut seen = Vec::new();
            let mut buf = [0u8; 4096];
            // The whole request, body included (`{"id":"auto"}`): closing with
            // unread bytes would reset the connection.
            while !seen.ends_with(b"}") {
                let n = stream.read(&mut buf).unwrap();
                seen.extend_from_slice(&buf[..n]);
            }
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
            String::from_utf8_lossy(&seen).to_ascii_lowercase()
        });
        let reply = api_post(
            &addr,
            "/api/model",
            &json!({ "id": "auto" }),
            &test_pass(PANEL),
        )
        .unwrap();
        assert_eq!(reply.status, StatusCode::OK);
        let request = server.join().unwrap();
        assert!(request.contains(&format!("origin: {PANEL}")), "{request}");
        assert!(
            request.contains(&format!("x-iamule-local: {TEST_TOKEN}")),
            "{request}"
        );
    }

    #[tokio::test]
    async fn the_panel_origin_without_the_local_token_orders_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let origin_only = || {
            let mut headers = HeaderMap::new();
            headers.insert(ORIGIN, PANEL.parse().unwrap());
            headers
        };
        let mut wrong_token = origin_only();
        wrong_token.insert(
            iamule_control::LOCAL_TOKEN_HEADER,
            "f".repeat(64).parse().unwrap(),
        );
        for headers in [origin_only(), wrong_token] {
            let response = set_mode(
                State(state.clone()),
                headers.clone(),
                mode_body(Mode::Internet, true),
            )
            .await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
            let response = node(State(state.clone()), headers.clone(), node_body("stop")).await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
            let response = set_model(
                State(state.clone()),
                headers.clone(),
                Json(SelectionRequest {
                    id: "qwen3-14b".into(),
                }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
            let response = download(
                State(state.clone()),
                headers,
                Json(ConfirmedRequest {
                    id: "qwen3-4b".into(),
                    confirm: true,
                    client_only: false,
                    resume: false,
                }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
        }
        assert_eq!(
            lock(&state).supervisor.mode(),
            Mode::Local,
            "nothing changed"
        );
        assert_eq!(lock(&state).selected, "");
    }
}
