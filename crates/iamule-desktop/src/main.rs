//! `iamule-app`: the desktop window. It has no console: whatever goes wrong goes to
//! `iamule-app.log` beside the identity, and to the window.
#![windows_subsystem = "windows"]

use std::cell::{Cell, RefCell};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use iamule_control::{
    ControlError, Governance, MODEL_FILE, Mode, Owner, PANEL_ORIGIN, Supervisor, api_addr, beside,
    config_dir, default_identity, read_selected, read_status_json, status_json_file, write_switch,
};
use iamule_desktop::agent_config;
use iamule_desktop::agents::{Agent, AgentsReply, Entry};
use iamule_desktop::bridge::Models;
use iamule_desktop::chat::{self, Event};
use iamule_desktop::chats::ChatStore;
use iamule_desktop::client::{self, Fetch, Order};
use iamule_desktop::connection::{Connection, NodeFacts, connection};
use iamule_desktop::control::{
    Switch, THEME_FILE, TRAY_FILE, control_view, node_exe, page_named, parse_args, read_theme,
    read_tray, starts_on_open, switch_internet,
};
use iamule_desktop::instance::{self, Command};
use iamule_desktop::library::Library;
use iamule_desktop::session::ChatSession;
use iamule_desktop::settings::{
    FolderError, folder_locked, folder_notice, models_folder, restart_notice, save_models_folder,
    switch_share, write_theme,
};
use iamule_desktop::status::Status;
use iamule_desktop::{AppWindow, Tray};
use slint::{CloseRequestResponse, ComponentHandle, Timer, TimerMode};

const LOG_FILE: &str = "iamule-app.log";
/// How often the node's API is asked.
const POLL: Duration = Duration::from_secs(2);
/// The catalogue is read one poll in this many: it changes only with an order of the
/// person (read at once) or a download (read every poll while it runs).
const LIBRARY_EVERY: u32 = 5;

fn main() {
    let args = parse_args(std::env::args().skip(1));
    let given = args.as_ref().ok().and_then(|args| args.identity.clone());
    // Without an identity there is nowhere to write: that is the only silent exit.
    let Some(identity) = given.or_else(|| default_identity().ok()) else {
        return;
    };
    let log = beside(&identity, LOG_FILE);
    install_panic_log(log.clone());
    let args = match args {
        Ok(args) => args,
        Err(e) => {
            append_log(&log, &format!("bad arguments: {e}"));
            return;
        }
    };
    let (instance_addr, api_http) = match (instance::instance_addr(), api_addr()) {
        (Ok(instance), Ok(api)) => (instance.to_string().leak(), api.to_string().leak()),
        (Err(message), _) | (_, Err(message)) => {
            append_log(&log, &message);
            return;
        }
    };
    if args.quit {
        // No app answers (it crashed, or was killed): its children would stay and keep
        // the executables locked, so those it started are stopped here.
        if !instance::send(instance_addr, Command::Quit, &identity) {
            stop_orphans(&identity, api_http);
        }
        return;
    }
    if instance::send(instance_addr, Command::Show, &identity) {
        return;
    }
    if let Err(e) = run(
        &identity,
        args.no_start,
        args.page.as_deref(),
        api_http,
        instance_addr,
    ) {
        append_log(&log, &format!("the app stopped: {e:#}"));
    }
}

/// Stops the node and the API a dead app left running, by PID. Those of the web
/// panel, or of someone else, are not touched.
fn stop_orphans(identity: &Path, api_http: &str) {
    let Ok(app_exe) = std::env::current_exe() else {
        return;
    };
    let mut supervisor = supervisor(identity, &app_exe, api_http);
    if matches!(supervisor.governance(), Governance::Running(Owner::App)) {
        supervisor.stop();
    }
}

/// The supervisor of the app: its children get no window.
fn supervisor(identity: &Path, app_exe: &Path, api_http: &str) -> Supervisor {
    Supervisor::new(
        identity.to_path_buf(),
        node_exe(app_exe),
        PANEL_ORIGIN.into(),
        api_http.into(),
        Owner::App,
        true,
    )
}

/// Without a console a panic would be silent: it goes to the log.
fn install_panic_log(log: PathBuf) {
    std::panic::set_hook(Box::new(move |info| {
        append_log(&log, &format!("panic: {info}"))
    }));
}

fn append_log(file: &Path, line: &str) {
    if let Ok(mut log) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
    {
        let _ = writeln!(log, "{line}");
    }
}

/// Where OpenCode keeps its configuration, from this process's environment.
fn opencode_file() -> Option<PathBuf> {
    agent_config::opencode_file(&|name| std::env::var_os(name).map(PathBuf::from))
}

/// The notice for an order that failed. `why` is the English text of the code or the
/// API; the known ones are said in Spanish, any other goes as it came.
fn failure(why: &str) -> String {
    const KNOWN: [(&str, &str); 7] = [
        (
            "the OpenCode configuration is not plain JSON",
            "la configuración de OpenCode no es JSON simple: cópiala a mano",
        ),
        (
            "choose an agent with access first",
            "elige primero un agente con acceso: no hay clave que escribir",
        ),
        ("the API did not answer", "la API de IAMule no contestó"),
        (
            "the agent needs a name",
            "el agente necesita un nombre con letras o números, de 64 caracteres como máximo",
        ),
        (
            "an agent with this name already has access",
            "ya hay un agente con ese nombre y con acceso",
        ),
        ("unknown agent", "ese agente ya no existe"),
        ("could not write", "no se pudo escribir el fichero"),
    ];
    let said = KNOWN
        .iter()
        .find(|(english, _)| why.starts_with(english))
        .map_or(why, |(_, spanish)| spanish);
    format!("No se pudo: {said}")
}

/// What reaches the interface thread from the others.
enum FromApi {
    Status(Instant, Fetch),
    /// The agents and their activity; `None` if the API did not give them.
    Agents(Option<(AgentsReply, Vec<Entry>)>),
    /// The catalogue of models; `None` if the API did not give it.
    Library(Option<Library>),
    /// The answer to an order of the person.
    Ordered(Result<Agent, String>, Order),
    /// An event of the answer of a chat generation.
    Chat(u64, Event),
    /// The models directory as reported by `iamule models --dir`.
    Folder(Option<String>),
}

fn poll_folder(node_exe: PathBuf, tx: mpsc::Sender<FromApi>) {
    std::thread::spawn(move || {
        let folder = models_folder(&node_exe);
        let _ = tx.send(FromApi::Folder(folder));
    });
}

fn pick_folder(start: &Path) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new().set_title("Carpeta de modelos");
    if start.is_absolute() {
        dialog = dialog.set_directory(start);
    }
    dialog.pick_folder()
}

/// The agents and their activity, as the API gave them.
fn read_agents(agent: &ureq::Agent, api_http: &str) -> Option<(AgentsReply, Vec<Entry>)> {
    Some((
        client::agents(agent, api_http)?,
        client::activity(agent, api_http)?,
    ))
}

/// What the interface thread shares between its callbacks.
struct State {
    supervisor: RefCell<Supervisor>,
    /// The last order that failed, for the notice; cleared by the next one that works.
    error: RefCell<Option<ControlError>>,
    api_up: Cell<bool>,
    /// When the API was last taken down by us: a poll that started before is stale.
    api_down_at: Cell<Option<Instant>>,
    /// The last agents and activity the API gave, and the last status (for the
    /// model options), to show again when the selection changes without asking the API.
    agents: RefCell<Option<(AgentsReply, Vec<Entry>)>>,
    status: RefCell<Option<Status>>,
    /// An agent just created: selected as soon as the list has it.
    wanted: RefCell<Option<String>>,
    /// The open chat and the answer being written into it.
    session: RefCell<ChatSession>,
    /// Set to stop the thread that reads the answer in flight.
    cancel: RefCell<Arc<AtomicBool>>,
    /// The internet dialog was opened by the switch, not by "Iniciar nodo".
    switch_pending: Cell<bool>,
    /// When the node's status file was first seen fresh; `None` while there is none.
    node_seen: Cell<Option<Instant>>,
    /// The tray icon, if any.
    tray: RefCell<Option<Tray>>,
}

fn unix_now() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

impl State {
    fn new(supervisor: Supervisor, session: ChatSession) -> Self {
        Self {
            supervisor: RefCell::new(supervisor),
            error: RefCell::new(None),
            api_up: Cell::new(false),
            api_down_at: Cell::new(None),
            agents: RefCell::new(None),
            status: RefCell::new(None),
            wanted: RefCell::new(None),
            session: RefCell::new(session),
            cancel: RefCell::default(),
            switch_pending: Cell::new(false),
            node_seen: Cell::new(None),
            tray: RefCell::new(None),
        }
    }

    fn hides_on_close(&self) -> bool {
        self.tray.borrow().is_some()
    }

    fn restart_children(&self) -> String {
        let model = self.model();
        let restarted = self.supervisor.borrow_mut().restart(model.as_deref());
        if let Ok(true) = restarted {
            self.mark_api_down();
        }
        restart_notice(&restarted.map(|r| Switch::Changed { restarted: r }))
    }

    fn share(&self, on: bool, read_only: bool) -> String {
        let model = self.model();
        let result = switch_share(
            &mut self.supervisor.borrow_mut(),
            on,
            read_only,
            model.as_deref(),
        );
        if let Ok(Switch::Changed { restarted: true }) = result {
            self.mark_api_down();
        }
        restart_notice(&result)
    }

    /// Writes into the window the chats, the open chat and its model selector.
    fn show_chat(&self, window: &AppWindow, models: &Models) {
        let now = unix_now().as_secs();
        let session = self.session.borrow();
        models.show_chat(window, &session, self.status.borrow().as_ref(), now);
    }

    /// The session changed: if no answer counts any more the thread that may still be
    /// reading one is stopped, and the window shows the result. An answer that still
    /// counts keeps its thread: cancelling it would leave the input blocked forever.
    fn chat_changed(&self, window: &AppWindow, models: &Models) {
        if !self.session.borrow().busy() {
            self.cancel_answer();
        }
        self.show_chat(window, models);
    }

    /// Stops reading the answer in flight, if any; the session decides what is kept.
    fn cancel_answer(&self) {
        self.cancel.borrow().store(true, Ordering::Relaxed);
    }

    /// The person moved the internet switch. Failures go to the notice; the children
    /// that restarted took the API down with them.
    fn switch(&self, on: bool, confirmed: bool) -> Switch {
        let read_only = {
            let governance = self.supervisor.borrow_mut().governance();
            control_view(governance, self.api_up.get(), None).read_only
        };
        let model = self.model();
        let result = switch_internet(
            &mut self.supervisor.borrow_mut(),
            on,
            confirmed,
            read_only,
            model.as_deref(),
        );
        match result {
            Ok(Switch::Changed { restarted }) => {
                if restarted {
                    self.mark_api_down();
                }
                self.record(Ok(()));
                Switch::Changed { restarted }
            }
            Ok(other) => other,
            Err(e) => {
                self.record(Err(e));
                Switch::Ignored
            }
        }
    }

    /// Writes into the window the agents, and the selected one's activity and connection.
    fn show_agents(&self, window: &AppWindow, models: &Models) {
        let agents = self.agents.borrow();
        let Some((reply, entries)) = agents.as_ref() else {
            return;
        };
        let wanted = self.wanted.borrow().clone();
        if let Some(id) = wanted.filter(|id| reply.agents.iter().any(|agent| agent.id == *id)) {
            window.set_selected_agent(id.into());
            *self.wanted.borrow_mut() = None;
        }
        let now = unix_now().as_secs();
        models.show_agents(window, reply, entries, self.status.borrow().as_ref(), now);
    }

    /// The API is down from now on, whatever the last poll said: the window must not
    /// read the old answer as an API of someone else.
    fn mark_api_down(&self) {
        self.api_up.set(false);
        self.api_down_at.set(Some(Instant::now()));
        *self.agents.borrow_mut() = None;
    }

    /// Takes a poll answer, unless it was asked before the API went down.
    fn api_answer(&self, asked: Instant, fetch: &Fetch) -> bool {
        if self.api_down_at.get().is_some_and(|down| asked < down) {
            return false;
        }
        self.api_up.set(!matches!(fetch, Fetch::Down));
        true
    }

    /// A poll status arrived: updates whether the API answers and, if it is down
    /// or starting, clears what was known of the agents so the window will not
    /// show or accept a stale key requirement.
    fn on_status(&self, asked: Instant, fetch: &Fetch, window: &AppWindow) -> bool {
        if matches!(fetch, Fetch::Down | Fetch::Starting) {
            window.set_require_key_known(false);
            *self.agents.borrow_mut() = None;
        }
        self.api_answer(asked, fetch)
    }

    /// The agents arrived from the API: if present, stores them and enables the
    /// key requirement switch; if missing, disables it until a valid answer comes.
    fn on_agents(
        &self,
        agents: Option<(AgentsReply, Vec<Entry>)>,
        window: &AppWindow,
        models: &Models,
    ) {
        match agents {
            Some(read) => {
                window.set_require_key(read.0.require_key);
                window.set_require_key_known(true);
                *self.agents.borrow_mut() = Some(read);
                self.show_agents(window, models);
            }
            None => {
                window.set_require_key_known(false);
                *self.agents.borrow_mut() = None;
            }
        }
    }

    fn model(&self) -> Option<String> {
        let file = beside(self.supervisor.borrow().identity(), MODEL_FILE);
        Some(read_selected(&file)).filter(|id| !id.is_empty())
    }

    fn record(&self, result: Result<(), ControlError>) {
        *self.error.borrow_mut() = result.err();
    }

    fn stop(&self) {
        self.supervisor.borrow_mut().stop();
        self.mark_api_down();
        self.record(Ok(()));
    }

    fn start(&self, confirm: bool) {
        // `model` borrows the supervisor too: read it before borrowing mutably.
        let model = self.model();
        let result = self
            .supervisor
            .borrow_mut()
            .start(model.as_deref(), confirm);
        self.record(result);
    }

    /// The step of the connection, from the node's status file.
    fn connection_step(&self, governance: Governance) -> Connection {
        // A stopped node leaves its file behind (with our token): it must not count, nor
        // start the clock of a node that is started later.
        let facts = (governance != Governance::Stopped)
            .then(|| {
                let supervisor = self.supervisor.borrow();
                read_status_json(&status_json_file(supervisor.identity()))
                    .ok()
                    .filter(|status| {
                        governance == Governance::Foreign || supervisor.owns_status(status)
                    })
                    .map(|status| NodeFacts::from_json(&status))
            })
            .flatten();
        if facts.is_none() {
            self.node_seen.set(None);
        } else if self.node_seen.get().is_none() {
            self.node_seen.set(Some(Instant::now()));
        }
        let up_for = self
            .node_seen
            .get()
            .map_or(Duration::ZERO, |seen| seen.elapsed());
        connection(governance != Governance::Stopped, facts, up_for)
    }

    /// Writes into the window what the controls allow now.
    fn refresh(&self, window: &AppWindow) {
        let governance = self.supervisor.borrow_mut().governance();
        let view = control_view(governance, self.api_up.get(), self.error.borrow().as_ref());
        window.set_running(view.running);
        window.set_can_start(view.can_start);
        window.set_can_stop(view.can_stop);
        window.set_read_only(view.read_only);
        window.set_notice(view.notice.into());
        window.set_internet(self.supervisor.borrow().mode() == Mode::Internet);
        window.set_share(self.supervisor.borrow().share());
        let step = self.connection_step(governance);
        window.set_connection(step.text().into());
        window.set_connecting(step.in_progress());
        if !self.api_up.get() || self.agents.borrow().is_none() {
            window.set_require_key_known(false);
        }
    }

    /// Quits the app. Only children this app started go with it: the node of the
    /// web panel (or of someone else) keeps running.
    fn quit(&self) {
        self.cancel_answer();
        self.tray.borrow_mut().take();
        let mut supervisor = self.supervisor.borrow_mut();
        if supervisor.runs_for_owner() {
            supervisor.stop();
        }
        drop(supervisor);
        let _ = slint::quit_event_loop();
    }
}

fn run(
    identity: &Path,
    no_start: bool,
    page: Option<&str>,
    api_http: &'static str,
    instance_addr: &'static str,
) -> anyhow::Result<()> {
    let app_exe = std::env::current_exe()?;
    let session = ChatSession::new(ChatStore::beside(identity), unix_now().as_millis() as u64);
    let state = Rc::new(State::new(
        supervisor(identity, &app_exe, api_http),
        session,
    ));

    let log = beside(identity, LOG_FILE);
    // Other instances and the poller talk to this thread through channels: the
    // models of the window are not `Send`.
    let (commands_tx, commands) = mpsc::channel();
    // Without the port the app still works: it just cannot be told to show itself.
    if let Err(e) = instance::listen(instance_addr, identity.to_path_buf(), move |command| {
        let _ = commands_tx.send(command);
    }) {
        append_log(&log, &format!("single instance is off: {e:#}"));
    }
    let (from_api_tx, from_api) = mpsc::channel();
    let polled = from_api_tx.clone();
    let chat_tx = from_api_tx.clone();
    // Whether a download runs: the poller reads the catalogue every poll while it does,
    // and the orders thread sets it as soon as a download was accepted.
    let downloading = Arc::new(AtomicBool::new(false));
    let poll_downloading = downloading.clone();
    std::thread::spawn(move || {
        let agent = client::agent();
        let mut round = 0u32;
        let downloading = poll_downloading;
        loop {
            let asked = Instant::now();
            let fetch = client::fetch(&agent, api_http);
            let up = matches!(fetch, Fetch::Ok(_));
            if polled.send(FromApi::Status(asked, fetch)).is_err() {
                break;
            }
            if up
                && polled
                    .send(FromApi::Agents(read_agents(&agent, api_http)))
                    .is_err()
            {
                break;
            }
            if !up || downloading.load(Ordering::Acquire) || round.is_multiple_of(LIBRARY_EVERY) {
                let library = up.then(|| client::library(&agent, api_http)).flatten();
                let running = library.as_ref().is_some_and(|l| l.download.running);
                downloading.store(running, Ordering::Release);
                if polled.send(FromApi::Library(library)).is_err() {
                    break;
                }
            }
            round = round.wrapping_add(1);
            std::thread::sleep(POLL);
        }
    });
    // The orders of the person run here, never on the interface thread: a request
    // that waits for the API would freeze the window.
    let (orders_tx, orders) = mpsc::channel::<Order>();
    let orders_feedback = from_api_tx.clone();
    std::thread::spawn(move || {
        let agent = client::agent();
        while let Ok(order) = orders.recv() {
            let done = client::send(&agent, api_http, &order);
            let for_the_models = order.is_for_the_models();
            if done.is_ok() && matches!(order, Order::Download(_)) {
                downloading.store(true, Ordering::Release);
            }
            let sent = orders_feedback.send(FromApi::Ordered(done, order));
            // Read again at once, so the list does not wait for the next poll.
            let reread = if for_the_models {
                FromApi::Library(client::library(&agent, api_http))
            } else {
                FromApi::Agents(read_agents(&agent, api_http))
            };
            if sent.is_err() || orders_feedback.send(reread).is_err() {
                break;
            }
        }
    });

    let window = AppWindow::new()?;
    window.set_theme(read_theme(&beside(identity, THEME_FILE)).into());
    window.set_keep_in_tray(read_tray(&beside(identity, TRAY_FILE)));
    window.set_models_folder_locked(folder_locked(&|name| {
        std::env::var_os(name).map(PathBuf::from)
    }));
    window.set_version(env!("CARGO_PKG_VERSION").into());
    if let Some(page) = page.and_then(page_named) {
        window.set_page(page);
    }
    let models = Rc::new(Models::attach(&window, api_http));
    state.show_chat(&window, &models);
    models.show_summary(None);
    window.set_opencode_path(
        opencode_file()
            .map_or_else(String::new, |file| file.display().to_string())
            .into(),
    );

    let node_exe_path = node_exe(&app_exe);
    poll_folder(node_exe_path.clone(), from_api_tx.clone());

    let weak = window.as_weak();
    // The icon in the tray, if the person wants one and the system has one: with no
    // icon, closing the window must quit, not hide it where nobody can bring it back.
    if read_tray(&beside(identity, TRAY_FILE)) {
        show_tray(&state, &weak, &log);
    }
    window.on_start_clicked({
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            let Some(window) = weak.upgrade() else { return };
            if state.supervisor.borrow().confirmation_pending() {
                window.set_confirm_offers_local(true);
                window.set_confirm_internet(true);
            } else {
                state.start(false);
            }
            state.refresh(&window);
        }
    });
    window.on_internet_confirmed({
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            if state.switch_pending.take() {
                state.switch(true, true);
            } else {
                state.start(true);
            }
            if let Some(window) = weak.upgrade() {
                state.refresh(&window);
            }
        }
    });
    window.on_internet_cancelled({
        let state = state.clone();
        move || state.switch_pending.set(false)
    });
    window.on_internet_toggled({
        let (state, weak) = (state.clone(), weak.clone());
        move |on| {
            let Some(window) = weak.upgrade() else { return };
            if state.switch(on, false) == Switch::Confirm {
                state.switch_pending.set(true);
                window.set_confirm_offers_local(false);
                window.set_confirm_internet(true);
            }
            state.refresh(&window);
        }
    });
    window.on_local_chosen({
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            state.switch_pending.set(false);
            let model = state.model();
            let changed =
                state
                    .supervisor
                    .borrow_mut()
                    .set_mode(Mode::Local, false, model.as_deref());
            if changed.is_ok() {
                // The old API went down with the restart, whatever the last poll said.
                state.mark_api_down();
                // A running node was already restarted in the new mode by `set_mode`.
                let stopped = matches!(
                    state.supervisor.borrow_mut().governance(),
                    Governance::Stopped
                );
                if stopped {
                    state.start(false);
                }
            } else {
                state.record(changed);
            }
            if let Some(window) = weak.upgrade() {
                state.refresh(&window);
            }
        }
    });
    window.on_stop_clicked({
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            state.stop();
            if let Some(window) = weak.upgrade() {
                state.refresh(&window);
            }
        }
    });
    // A new selection or format changes the activity and the connection text only,
    // so what is already known is shown again without asking the API.
    let show_again = {
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move || {
            if let Some(window) = weak.upgrade() {
                state.show_agents(&window, &models);
            }
        }
    };
    window.on_agent_selected({
        let show_again = show_again.clone();
        move |_| show_again()
    });
    window.on_config_kind_chosen(move |_| show_again());
    window.on_chat_send({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |text| {
            let Some(window) = weak.upgrade() else { return };
            let sent = state.session.borrow_mut().send(&text, unix_now().as_secs());
            if let Some((generation, request)) = sent {
                let cancel = Arc::new(AtomicBool::new(false));
                *state.cancel.borrow_mut() = cancel.clone();
                // One thread per answer: reading it must never block the window.
                let events = chat_tx.clone();
                std::thread::spawn(move || {
                    let mut on = |event| {
                        let _ = events.send(FromApi::Chat(generation, event));
                    };
                    chat::stream(api_http, PANEL_ORIGIN, &request, &cancel, &mut on);
                });
            }
            state.show_chat(&window, &models);
        }
    });
    window.on_chat_stop({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move || {
            state.session.borrow_mut().stop(unix_now().as_secs());
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_chat_new({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move || {
            let now_ms = unix_now().as_millis() as u64;
            state.session.borrow_mut().new_chat(now_ms);
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_chat_selected({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |id| {
            if let Ok(id) = id.parse() {
                state.session.borrow_mut().select(id, unix_now().as_secs());
            }
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_chat_delete({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |id| {
            let now_ms = unix_now().as_millis() as u64;
            let deleted = match id.parse() {
                Ok(id) => state.session.borrow_mut().delete(id, now_ms),
                Err(_) => Ok(()),
            };
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
                if let Err(why) = deleted {
                    window.set_chat_notice(failure(&why).into());
                }
            }
        }
    });
    window.on_chat_model_chosen({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |model| {
            // The selector says "Auto"; no fixed model is `None`.
            let fixed = (model != "Auto").then(|| model.to_string());
            state.session.borrow_mut().set_model(fixed);
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_agent_create({
        let orders = orders_tx.clone();
        move |name| {
            let _ = orders.send(Order::Create(name.to_string()));
        }
    });
    window.on_agent_model_chosen({
        let orders = orders_tx.clone();
        move |id, model| {
            let _ = orders.send(Order::SetModel {
                id: id.to_string(),
                // The selector says "Auto"; the API says `auto`.
                model: if model == "Auto" {
                    "auto".into()
                } else {
                    model.to_string()
                },
            });
        }
    });
    window.on_agent_revoke({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::Revoke(id.to_string()));
        }
    });
    let model_order = |make: fn(String) -> Order| {
        let orders = orders_tx.clone();
        move |id: slint::SharedString| {
            let _ = orders.send(make(id.to_string()));
        }
    };
    window.on_model_chosen(model_order(Order::Choose));
    window.on_model_download(model_order(Order::Download));
    window.on_model_delete(model_order(Order::Delete));
    window.on_opencode_configure({
        let weak = weak.clone();
        move || {
            let Some(window) = weak.upgrade() else { return };
            let key = window.get_agent_key();
            let file = opencode_file();
            let base_url = agent_config::base_url(api_http);
            let done = file
                .ok_or_else(|| "no se encuentra la carpeta personal".to_string())
                .and_then(|file| {
                    agent_config::write_opencode(&file, &base_url, &key).map(|()| {
                        format!("Configuración de OpenCode escrita en {}.", file.display())
                    })
                });
            window.set_agents_notice(
                match done {
                    Ok(text) => text,
                    Err(why) => failure(&why),
                }
                .into(),
            );
        }
    });

    window.on_share_toggled({
        let (state, weak) = (state.clone(), weak.clone());
        move |on| {
            let Some(window) = weak.upgrade() else { return };
            let notice = state.share(on, window.get_read_only());
            window.set_settings_notice(notice.into());
            state.refresh(&window);
        }
    });

    window.on_tray_toggled({
        let (state, weak) = (state.clone(), weak.clone());
        let identity = identity.to_path_buf();
        let log = log.clone();
        move |on| {
            let Some(window) = weak.upgrade() else { return };
            let file = beside(&identity, TRAY_FILE);
            if let Err(e) = write_switch(&file, on) {
                window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
                return;
            }
            window.set_keep_in_tray(on);
            if on {
                if state.tray.borrow().is_none() {
                    if show_tray(&state, &weak, &log) {
                        window.set_settings_notice("".into());
                    } else {
                        window.set_settings_notice(
                            "Este sistema no tiene bandeja: cerrar la ventana sale de IAMule."
                                .into(),
                        );
                    }
                }
            } else {
                state.tray.borrow_mut().take();
                window.set_settings_notice("".into());
            }
        }
    });

    window.on_theme_chosen({
        let weak = weak.clone();
        let identity = identity.to_path_buf();
        move |theme| {
            let Some(window) = weak.upgrade() else { return };
            window.set_theme(theme.clone());
            let file = beside(&identity, THEME_FILE);
            if let Err(e) = write_theme(&file, &theme) {
                window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
            } else {
                window.set_settings_notice("".into());
            }
        }
    });

    window.on_require_key_toggled({
        let orders = orders_tx.clone();
        let weak = weak.clone();
        move |on| {
            if weak.upgrade().is_some_and(|w| !w.get_require_key_known()) {
                return;
            }
            let _ = orders.send(Order::RequireKey(on));
        }
    });

    window.on_models_folder_chosen({
        let (state, weak) = (state.clone(), weak.clone());
        let node_exe_path = node_exe_path.clone();
        let folder_tx = from_api_tx.clone();
        move |text| {
            let Some(window) = weak.upgrade() else { return };
            if window.get_read_only() {
                return;
            }
            let locked = window.get_models_folder_locked();
            let config_dir = match config_dir() {
                Ok(dir) => dir,
                Err(e) => {
                    window.set_settings_notice(
                        folder_notice(&FolderError::Write(e.to_string())).into(),
                    );
                    return;
                }
            };
            match save_models_folder(&config_dir, &text, locked) {
                Err(err) => {
                    window.set_settings_notice(folder_notice(&err).into());
                }
                Ok(folder) => {
                    window.set_folder_text(folder.display().to_string().into());
                    window.set_settings_notice(state.restart_children().into());
                    poll_folder(node_exe_path.clone(), folder_tx.clone());
                    state.refresh(&window);
                }
            }
        }
    });
    // The dialog has no parent window and runs a nested message loop, so clicks made while it
    // is open reach this callback again: `picking` keeps it to one dialog.
    let picking = Rc::new(Cell::new(false));
    window.on_pick_models_folder({
        let weak = weak.clone();
        move || {
            let Some(window) = weak.upgrade() else { return };
            if picking.get() || window.get_read_only() || window.get_models_folder_locked() {
                return;
            }
            picking.set(true);
            let start = PathBuf::from(window.get_models_folder().as_str());
            let chosen = pick_folder(&start);
            picking.set(false);
            if let Some(folder) = chosen {
                window.invoke_models_folder_chosen(folder.display().to_string().into());
            }
        }
    });

    window.window().on_close_requested({
        let state = state.clone();
        move || {
            // With no tray icon, closing the window quits the app.
            if !state.hides_on_close() {
                state.quit();
            }
            CloseRequestResponse::HideWindow
        }
    });

    // Everything that arrives from other threads, and the controls once a second.
    let timer = Timer::default();
    let mut last_refresh = Instant::now() - Duration::from_secs(1);
    timer.start(TimerMode::Repeated, Duration::from_millis(250), {
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            let Some(window) = weak.upgrade() else { return };
            while let Ok(command) = commands.try_recv() {
                match command {
                    Command::Show => {
                        let _ = window.show();
                    }
                    Command::Quit => state.quit(),
                }
            }
            let mut changed = false;
            let mut chat_changed = false;
            while let Ok(message) = from_api.try_recv() {
                match message {
                    FromApi::Status(asked, fetch) => {
                        if state.on_status(asked, &fetch, &window) {
                            models.show(&window, &fetch);
                            if let Fetch::Ok(status) = fetch {
                                models.show_summary(Some(&status));
                                *state.status.borrow_mut() = Some(*status);
                                // The model selector depends on what the network serves.
                                chat_changed = true;
                            }
                            changed = true;
                        }
                    }
                    FromApi::Agents(agents) => {
                        state.on_agents(agents, &window, &models);
                    }
                    FromApi::Library(library) => {
                        models.show_library(&window, library.as_ref());
                    }
                    FromApi::Chat(generation, event) => {
                        let now = unix_now().as_secs();
                        let taken = state.session.borrow_mut().on_event(generation, event, now);
                        chat_changed |= taken;
                    }
                    FromApi::Ordered(done, order) => match order {
                        ref model_order if model_order.is_for_the_models() => {
                            let notice = match done {
                                Ok(_) => String::new(),
                                Err(why) => failure(&why),
                            };
                            window.set_catalogue_notice(notice.into());
                        }
                        Order::RequireKey(_) => {
                            let notice = match done {
                                Ok(_) => String::new(),
                                Err(why) => failure(&why),
                            };
                            window.set_settings_notice(notice.into());
                        }
                        other_order => {
                            window.set_agents_notice(
                                match (done, other_order) {
                                    (Ok(agent), Order::Create(_)) => {
                                        *state.wanted.borrow_mut() = Some(agent.id);
                                        format!("Clave creada para {}.", agent.name)
                                    }
                                    (Ok(_), _) => String::new(),
                                    (Err(why), _) => failure(&why),
                                }
                                .into(),
                            );
                        }
                    },
                    FromApi::Folder(folder) => {
                        if let Some(folder) = folder {
                            window.set_models_folder(folder.clone().into());
                            window.set_folder_text(folder.into());
                        }
                    }
                }
            }
            if chat_changed {
                state.show_chat(&window, &models);
            }
            if changed || last_refresh.elapsed() >= Duration::from_secs(1) {
                state.refresh(&window);
                last_refresh = Instant::now();
            }
        }
    });

    state.refresh(&window);
    window.show()?;
    // Internet saved by the switch is the person's consent: no dialog on opening.
    let governance = state.supervisor.borrow_mut().governance();
    if starts_on_open(no_start, governance) {
        state.start(true);
        state.refresh(&window);
    }
    slint::run_event_loop_until_quit()?;
    state.tray.borrow_mut().take();
    Ok(())
}

/// Shows the tray icon and stores it in `state.tray`. Returns true if successful.
fn show_tray(state: &Rc<State>, weak: &slint::Weak<AppWindow>, log: &Path) -> bool {
    match tray(state, weak) {
        Ok(t) => {
            *state.tray.borrow_mut() = Some(t);
            true
        }
        Err(e) => {
            append_log(log, &format!("no tray icon: {e:#}"));
            false
        }
    }
}

/// The icon in the tray, with "open" and "quit".
fn tray(state: &Rc<State>, window: &slint::Weak<AppWindow>) -> anyhow::Result<Tray> {
    let tray = Tray::new()?;
    tray.on_open({
        let window = window.clone();
        move || {
            if let Some(window) = window.upgrade() {
                let _ = window.show();
            }
        }
    });
    tray.on_quit({
        let state = state.clone();
        move || state.quit()
    });
    tray.show()?;
    Ok(tray)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_failures_are_said_in_spanish() {
        assert_eq!(
            failure("the API did not answer"),
            "No se pudo: la API de IAMule no contestó"
        );
        assert!(failure("unknown agent: x").contains("ya no existe"));
        assert_eq!(failure("something else"), "No se pudo: something else");
    }

    #[test]
    fn starting_the_node_does_not_borrow_the_supervisor_twice() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        // The node binary does not exist: the order fails, but it must not panic.
        state.start(false);
        assert!(state.error.borrow().is_some());
    }

    /// A state whose node binary does not exist: nothing it starts ever runs.
    fn state_in(dir: &tempfile::TempDir) -> State {
        let identity = dir.path().join("identity.key");
        let session = ChatSession::new(ChatStore::beside(&identity), 1_765_000_000_000);
        State::new(
            supervisor(
                &identity,
                &dir.path().join("iamule-app.exe"),
                iamule_control::API_HTTP,
            ),
            session,
        )
    }

    #[test]
    fn a_status_left_by_an_earlier_node_reads_as_starting() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let status = serde_json::json!({ "updated": now, "control": "old", "peers": [{}] });
        std::fs::write(
            status_json_file(&dir.path().join("identity.key")),
            status.to_string(),
        )
        .unwrap();
        let step = state.connection_step(Governance::Running(Owner::App));
        assert_eq!(step.text(), "Arrancando el nodo…");
        assert!(state.node_seen.get().is_none());
    }

    #[test]
    fn a_stopped_node_leaves_no_clock_for_the_next_start() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        iamule_control::Registry {
            token: "t".into(),
            children: None,
        }
        .write(&dir.path().join(iamule_control::CHILDREN_FILE))
        .unwrap();
        let status = serde_json::json!({ "updated": now, "control": "t", "peers": [] });
        std::fs::write(
            status_json_file(&dir.path().join("identity.key")),
            status.to_string(),
        )
        .unwrap();
        state.connection_step(Governance::Running(Owner::App));
        assert!(state.node_seen.get().is_some());
        let step = state.connection_step(Governance::Stopped);
        assert_eq!(step.text(), "Nodo parado");
        assert!(state.node_seen.get().is_none());
    }

    #[test]
    fn a_stopped_node_reads_as_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        state.refresh(&window);
        assert_eq!(window.get_connection().as_str(), "Nodo parado");
        assert!(!window.get_connecting());
    }

    #[test]
    fn the_switch_off_marks_the_api_down_only_if_it_restarted() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        assert_eq!(state.switch(true, false), Switch::Confirm);
        assert_eq!(
            state.switch(true, true),
            Switch::Changed { restarted: false }
        );
        assert_eq!(
            state.switch(false, false),
            Switch::Changed { restarted: false }
        );
        // Nothing was running, so nothing went down.
        assert_eq!(state.api_down_at.get(), None);
        assert!(state.error.borrow().is_none());
    }

    #[test]
    fn an_unknown_chat_failure_is_said_as_it_came() {
        assert_eq!(
            failure("the answer was cut off"),
            "No se pudo: the answer was cut off"
        );
    }

    #[test]
    fn without_a_tray_icon_closing_quits() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        assert!(!state.hides_on_close());
    }

    #[test]
    fn turning_sharing_off_while_stopped_marks_nothing_down() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let notice = state.share(false, false);
        assert!(notice.is_empty());
        assert!(state.error.borrow().is_none());
        assert!(state.api_down_at.get().is_none());
        assert!(!state.supervisor.borrow().share());
    }

    #[test]
    fn the_failure_of_the_key_order_is_said_in_spanish() {
        assert_eq!(
            failure("the API did not answer"),
            "No se pudo: la API de IAMule no contestó"
        );
    }

    #[test]
    fn refresh_blocks_key_switch_until_api_has_valid_agents() {
        i_slint_backend_testing::init_no_event_loop();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let window = AppWindow::new().unwrap();
        window.set_require_key_known(true);
        state.refresh(&window);
        assert!(!window.get_require_key_known());
    }

    #[test]
    fn starting_or_down_api_disables_key_switch_and_clears_agents() {
        i_slint_backend_testing::init_no_event_loop();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let window = AppWindow::new().unwrap();
        let models = Models::attach(&window, iamule_control::API_HTTP);
        let reply = AgentsReply {
            require_key: true,
            ..Default::default()
        };
        state.on_agents(Some((reply, vec![])), &window, &models);
        assert!(window.get_require_key_known());
        assert!(window.get_require_key());

        // A starting API must disable the key switch and clear agents.
        state.on_status(Instant::now(), &Fetch::Starting, &window);
        assert!(!window.get_require_key_known());
        assert!(state.agents.borrow().is_none());

        // Restore known agents
        let reply = AgentsReply {
            require_key: true,
            ..Default::default()
        };
        state.on_agents(Some((reply, vec![])), &window, &models);
        assert!(window.get_require_key_known());

        // A down API must also disable the key switch and clear agents.
        state.on_status(Instant::now(), &Fetch::Down, &window);
        assert!(!window.get_require_key_known());
        assert!(state.agents.borrow().is_none());
    }
}
