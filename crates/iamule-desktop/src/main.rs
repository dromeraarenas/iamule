//! `iamule-app`: the desktop window. It has no console: whatever goes wrong goes to
//! `iamule-app.log` beside the identity, and to the window.
#![windows_subsystem = "windows"]

use std::cell::{Cell, OnceCell, RefCell};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use iamule_control::{
    ControlError, DOWNLOAD_FILE, Governance, MODEL_FILE, Mode, Owner, PANEL_ORIGIN, Supervisor,
    UPGRADE_FILE, api_addr, beside, config_dir, default_identity, read_saved_download,
    read_selected, read_startup, read_status_json, status_json_file, write_atomic, write_switch,
};
use iamule_desktop::agent_config;
use iamule_desktop::agents::{Agent, AgentsReply, Entry};
use iamule_desktop::bridge::{Models, set_order_notice};
use iamule_desktop::chat::{self, Event, Request};
use iamule_desktop::chats::{ChatStore, Source};
use iamule_desktop::client::{self, Fetch, Order};
use iamule_desktop::connection::{Connection, NodeFacts, Reach, connection, reach_notice};
use iamule_desktop::control::{
    HARDWARE_FILE, LANGUAGE_FILE, SEARCH_FILE, SEARXNG_FILE, Switch, THEME_FILE, TRAY_FILE,
    control_view, explain, node_exe, page_named, parse_args, read_on, read_searxng, read_theme,
    read_tray, shows_welcome, starts_on_open, switch_internet,
};
use iamule_desktop::cuda::{self, Cuda};
use iamule_desktop::downloads::Downloads;
use iamule_desktop::hardware::Pc;
use iamule_desktop::i18n::{self, fill, tr};
use iamule_desktop::instance::{self, Command};
use iamule_desktop::library::Library;
use iamule_desktop::search::{self, Engine};
use iamule_desktop::session::ChatSession;
use iamule_desktop::settings::{
    FolderError, UPGRADE_ASKED_FILE, clean_searxng, folder_locked, folder_notice, language_options,
    left_behind_notice, memory_notice, models_folders, read_declined, read_language,
    read_memory_shares, restart_notice, save_memory_shares, save_models_folders, shares_fixed,
    switch_download, switch_share, upgrade_question, with_folder_added, with_folder_raised,
    with_folder_removed, write_declined, write_language, write_theme,
};
use iamule_desktop::startup::{Seen, Splash};
use iamule_desktop::status::Status;
use iamule_desktop::update::{
    ASKED_FILE, CHECKED_FILE, Checked, UPDATES_FILE, check_failed_text, due, failure_text,
    notes_summary, offered, open_page, read_asked, read_checked, result_text, status_text,
    step_text, to_ask, write_asked, write_checked,
};
use iamule_desktop::view;
use iamule_desktop::{AppWindow, ChatModelState, Page, StartupRow, Tray};
use iamule_update::{InstallerOptions, Release, Step, Version, release_page};
use slint::{
    CloseRequestResponse, ComponentHandle, Model, ModelRc, SharedString, Timer, TimerMode, VecModel,
};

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

/// The installation's local token, read once it can be: the app sends it beside the
/// panel's `Origin`. Without it the API takes the app for any other client, and the
/// next call tries to read it again.
fn local_token() -> String {
    static TOKEN: OnceLock<String> = OnceLock::new();
    if let Some(token) = TOKEN.get() {
        return token.clone();
    }
    match iamule_control::local_token() {
        Ok(token) => TOKEN.get_or_init(|| token).clone(),
        Err(e) => {
            eprintln!("no local token ({e:#}): the API will not take the app for the panel");
            String::new()
        }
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

/// The failures that have a translated text: `(start of the English reason, msgid)`.
const KNOWN_FAILURES: [(&str, &str); 7] = [
    (
        "the OpenCode configuration is not plain JSON",
        "the OpenCode configuration is not plain JSON: copy it by hand",
    ),
    (
        "choose an agent with access first",
        "choose an agent with access first: there is no key to write",
    ),
    ("the API did not answer", "the IAMule API did not answer"),
    (
        "the agent needs a name",
        "the agent needs a name with letters or numbers, 64 characters at most",
    ),
    (
        "an agent with this name already has access",
        "an agent with this name already has access",
    ),
    ("unknown agent", "that agent no longer exists"),
    ("could not write", "the file could not be written"),
];

/// The notice for an order that failed. `why` is the English text of the code or the
/// API; the known ones are said in the person's language, any other goes as it came.
fn failure(why: &str) -> String {
    let said = KNOWN_FAILURES
        .iter()
        .find(|(prefix, _)| why.starts_with(prefix))
        .map_or_else(|| why.to_string(), |(_, msgid)| tr(msgid));
    fill(&tr("Could not: {}"), &[&said])
}

/// What reaches the interface thread from the others.
/// How the last poll of the API ended.
#[derive(Clone, Copy)]
enum Poll {
    Up,
    Starting,
    Down,
}

enum FromApi {
    Status(Instant, Fetch),
    /// The agents and their activity; `None` if the API did not give them.
    Agents(Option<(AgentsReply, Vec<Entry>)>),
    /// The catalogue of models; `None` if the API did not give it.
    Library(Option<Library>),
    /// Every transfer of the node and the API; `None` if the API did not give them.
    Downloads(Option<Downloads>),
    /// The answer to an order of the person.
    Ordered(Result<Agent, String>, Order),
    /// An event of the answer of a chat generation.
    Chat(u64, Event),
    /// The models directory as reported by `iamule models --dir`.
    Folder(Option<Vec<PathBuf>>),
    /// What the web search of a chat generation found.
    Searched(u64, Result<Vec<Source>, String>),
    /// GitHub's latest release; `None` if it could not be asked.
    Latest(Option<Release>),
    /// How the update to a release is going.
    Updating(Version, Step),
    /// The release is downloaded, verified and extracted, and its installer runs: it waits
    /// for this app to quit.
    UpdateStarted,
    /// The update stopped, and why.
    UpdateFailed(iamule_update::Error),
    /// What the node's executable says of llama.cpp's CUDA libraries; `None` if it could
    /// not be asked.
    CudaOffer(Option<cuda::Offer>),
    /// Their download: bytes done.
    CudaProgress(u64),
    /// Their download ended (or their removal did), and why not if it failed.
    CudaDone(Result<(), String>),
}

/// How a change to the models folders turns the current list into the new one.
type FolderEdit<'a> = dyn Fn(&[PathBuf]) -> Result<Vec<PathBuf>, FolderError> + 'a;

fn poll_folder(node_exe: PathBuf, tx: mpsc::Sender<FromApi>) {
    std::thread::spawn(move || {
        let folder = models_folders(&node_exe);
        let _ = tx.send(FromApi::Folder(folder));
    });
}

fn poll_cuda(node_exe: PathBuf, tx: mpsc::Sender<FromApi>) {
    std::thread::spawn(move || {
        let _ = tx.send(FromApi::CudaOffer(cuda::check(&node_exe)));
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

/// The model asked about, and what the chat had before it was picked in the selector;
/// `None` if the question came up on its own.
type Asking = (String, Option<Option<String>>);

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
    /// What the last poll said, to say it again in another language.
    last_poll: RefCell<Option<Poll>>,
    /// The last catalogue the API gave, drawn again when the language changes.
    library: RefCell<Option<Library>>,
    /// A model picked in the chat that was not ready: the node is told to choose it once it is.
    choose_when_ready: RefCell<Option<String>>,
    /// The model the chat last ordered what it needs for (see `prepare_chat_model`), so a
    /// reopened or restarted chat, which never went through the selector, does it once.
    chat_picked: RefCell<Option<String>>,
    /// The model whose download is being asked about, and what the chat had before it.
    asking: RefCell<Option<Asking>>,
    /// What the last poll said is being transferred.
    downloads: RefCell<Option<Downloads>>,
    /// The model whose question the person answered: not asked again on its own.
    answered: RefCell<Option<String>>,
    /// An agent just created: selected as soon as the list has it.
    wanted: RefCell<Option<String>>,
    /// The open chat and the answer being written into it.
    session: RefCell<ChatSession>,
    /// The startup screen, while it is over the window.
    splash: RefCell<Option<Splash>>,
    /// Set to stop the thread that reads the answer in flight.
    cancel: RefCell<Arc<AtomicBool>>,
    /// The internet dialog was opened by the switch, not by "Iniciar nodo".
    switch_pending: Cell<bool>,
    /// When the node's status file was first seen fresh; `None` while there is none.
    node_seen: Cell<Option<Instant>>,
    /// What the node's status file said of its links, the last time it was read.
    node_facts: Cell<Option<NodeFacts>>,
    /// The person asked to try opening the port again, with this node.
    port_tried: Cell<bool>,
    /// Since when the banner says the try worked.
    port_open_since: Cell<Option<Instant>>,
    /// The tray icon, if any.
    tray: RefCell<Option<Tray>>,
    /// Whether the chat tells the model about this PC, and what this PC is.
    tell_hardware: Cell<bool>,
    /// Whether the chat may search the web, and where.
    search: Cell<bool>,
    engine: RefCell<Engine>,
    /// Read the first time a chat that tells the model about it needs it.
    this_pc: OnceCell<Pc>,
    /// Whether the app may ask GitHub for updates, and what it said last.
    updates: Cell<bool>,
    checked: Cell<Option<Checked>>,
    /// The check running was asked for by hand, and one was at some point in this run
    /// (what it found is offered even with the switch off).
    check_by_hand: Cell<bool>,
    checked_by_hand: Cell<bool>,
    /// The version already answered about, not to ask again on its own.
    update_answered: Cell<Option<Version>>,
    /// A question to GitHub in flight.
    checking: Cell<bool>,
    /// The release being downloaded and verified, if any.
    updating: Cell<Option<Version>>,
    /// The newest version a node about announced that GitHub was asked about: each one
    /// moves a check up once, so a node cannot make the app ask over and over.
    hint_asked: Cell<Option<Version>>,
    /// What the update line says over the usual one (how the last update went, why one
    /// failed, its progress); empty for the usual one.
    update_notice: RefCell<String>,
    /// Where llama.cpp's CUDA libraries stand, for Settings.
    cuda: RefCell<Cuda>,
    /// A download or a removal runs: a check that ends meanwhile says nothing new.
    cuda_working: Cell<bool>,
    /// The node ran when a removal stopped it (it holds the libraries open): start it again.
    cuda_resume: Cell<bool>,
    /// Whether `update_notice` says an update failed.
    update_failed: Cell<bool>,
    /// The summary of the notes of the release GitHub gave last (kept in memory only).
    release_notes: RefCell<String>,
    /// The bigger model the window is asking about, by id.
    upgrade_asked: RefCell<Option<String>>,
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
            last_poll: RefCell::new(None),
            library: RefCell::new(None),
            choose_when_ready: RefCell::new(None),
            chat_picked: RefCell::new(None),
            asking: RefCell::new(None),
            downloads: RefCell::default(),
            answered: RefCell::default(),
            wanted: RefCell::new(None),
            session: RefCell::new(session),
            splash: RefCell::new(None),
            cancel: RefCell::default(),
            switch_pending: Cell::new(false),
            node_seen: Cell::new(None),
            node_facts: Cell::new(None),
            port_tried: Cell::new(false),
            port_open_since: Cell::default(),
            tray: RefCell::new(None),
            tell_hardware: Cell::new(false),
            search: Cell::new(false),
            engine: RefCell::new(Engine::DuckDuckGo),
            this_pc: OnceCell::new(),
            updates: Cell::new(false),
            checked: Cell::new(None),
            check_by_hand: Cell::new(false),
            checked_by_hand: Cell::new(false),
            update_answered: Cell::new(None),
            checking: Cell::new(false),
            updating: Cell::new(None),
            hint_asked: Cell::new(None),
            update_notice: RefCell::default(),
            cuda: RefCell::default(),
            cuda_working: Cell::new(false),
            cuda_resume: Cell::new(false),
            update_failed: Cell::new(false),
            release_notes: RefCell::default(),
            upgrade_asked: RefCell::default(),
        }
    }

    /// Asks GitHub for the latest release on its own thread, when it is time to (never
    /// with the switch off). A newer version a node about announces makes it sooner.
    fn check_updates(&self, tx: &mpsc::Sender<FromApi>) {
        if self.checking.get() || self.updating.get().is_some() {
            return;
        }
        let hint = (self.status.borrow().as_ref())
            .and_then(|s| Version::parse(s.versions.newer_app.as_deref()?))
            .filter(|h| self.hint_asked.get().is_none_or(|asked| *h > asked));
        let now = unix_now().as_secs();
        if !due(self.updates.get(), self.checked.get(), now, hint) {
            return;
        }
        if hint.is_some() {
            self.hint_asked.set(hint);
        }
        self.ask_github(tx);
    }

    /// The person pressed "Check now": no daily limit, whatever the switch says. A check
    /// already running answers for it.
    fn check_now(&self, tx: &mpsc::Sender<FromApi>) {
        if self.updating.get().is_some() {
            return;
        }
        self.check_by_hand.set(true);
        self.checked_by_hand.set(true);
        self.update_notice.borrow_mut().clear();
        self.update_failed.set(false);
        if !self.checking.get() {
            self.ask_github(tx);
        }
    }

    fn ask_github(&self, tx: &mpsc::Sender<FromApi>) {
        self.checking.set(true);
        let tx = tx.clone();
        std::thread::spawn(move || {
            let release = iamule_update::latest(&iamule_update::agent()).ok();
            let _ = tx.send(FromApi::Latest(release));
        });
    }

    /// The person answered the offer of `version`: it is not asked again by itself.
    fn remember_update_answer(&self, version: Version, file: &Path) {
        self.update_answered.set(Some(version));
        let _ = write_asked(file, version);
    }

    /// GitHub answered (or not). With no answer nothing is saved: it is asked again at
    /// the next start, a day later, or sooner if a node announces a newer version.
    fn on_latest(&self, release: Option<Release>, file: &Path) {
        self.checking.set(false);
        // With a release found, the usual line says it.
        if self.check_by_hand.get() && release.is_none() {
            *self.update_notice.borrow_mut() = check_failed_text();
            self.update_failed.set(true);
        }
        let now = unix_now().as_secs();
        let checked = match release {
            Some(release) => {
                let checked = Checked {
                    at: now,
                    latest: Some(release.version),
                };
                *self.release_notes.borrow_mut() = notes_summary(&release.notes);
                let _ = write_checked(file, checked);
                checked
            }
            None => Checked {
                at: now,
                latest: self.checked.get().and_then(|c| c.latest),
            },
        };
        self.checked.set(Some(checked));
    }

    /// The release to offer: what GitHub last said, unless updates are off and nobody
    /// asked by hand.
    fn offer(&self) -> Option<Version> {
        offered(self.checked.get()).filter(|_| self.updates.get() || self.checked_by_hand.get())
    }

    /// Writes into the window the update switch, the release offered and its line.
    fn show_update(&self, window: &AppWindow) {
        let enabled = self.updates.get();
        window.set_check_updates(enabled);
        let offered = self.offer();
        window.set_update_checking(self.checking.get());
        let shown = self.updating.get().or(offered);
        window.set_update_version(shown.map(|v| v.to_string()).unwrap_or_default().into());
        window.set_update_busy(self.updating.get().is_some());
        let notice = self.update_notice.borrow();
        let line = if notice.is_empty() {
            status_text(enabled || self.checked_by_hand.get(), self.checked.get())
        } else {
            notice.clone()
        };
        window.set_update_status(line.into());
        window.set_update_failed(self.update_failed.get());
        let notes = self.release_notes.borrow();
        window.set_update_notes(
            if offered.is_some() {
                notes.as_str()
            } else {
                ""
            }
            .into(),
        );
        window.set_update_page(release_page(shown).into());
        // A newer network with no release to install: the icon still says so.
        let status = self.status.borrow();
        let network = (status.as_ref())
            .and_then(|s| s.versions.newer_network.as_deref())
            .filter(|_| enabled && shown.is_none());
        window.set_update_network(network.unwrap_or_default().into());
    }

    /// Writes into the window the line and the button about llama.cpp's CUDA libraries.
    fn show_cuda(&self, window: &AppWindow) {
        let cuda = self.cuda.borrow();
        let (status, button) = cuda.texts();
        window.set_cuda_status(status.into());
        window.set_cuda_button(button.into());
        window.set_cuda_busy(cuda.busy());
    }

    /// The system message of a chat that starts now, for the model fixed in it (`None`
    /// is Auto: the one the node has chosen, if any).
    fn system_for(&self, fixed: Option<&str>) -> String {
        let status = self.status.borrow();
        let chosen = status.as_ref().and_then(|s| s.model.chosen.as_deref());
        let hardware = self.tell_hardware.get().then(|| {
            let device = status.as_ref().map(|s| s.nodes.local.device.as_str());
            let gpu = device.filter(|d| !matches!(*d, "" | "cpu" | "unknown"));
            self.this_pc.get_or_init(Pc::read).describe(gpu)
        });
        chat::system_prompt(fixed.or(chosen), hardware.as_deref(), self.search.get())
    }

    /// Gives the session the system message for the chats that start from now on.
    fn update_system(&self) {
        let mut session = self.session.borrow_mut();
        let system = self.system_for(session.open().model.as_deref());
        session.set_system(system);
    }

    /// Whether the node may still be loading its model, so that a refusal for lack of
    /// room is waited out: the node is running and its API is not up yet, it has no
    /// status, the status says pieces are being taken, or the node was only just seen.
    fn warming(&self) -> bool {
        const FRESH: Duration = Duration::from_secs(120);
        // A stopped node is not loading anything: the refusal is final.
        let starting = self.switch_pending.get()
            || self.supervisor.borrow_mut().governance() != Governance::Stopped;
        starting
            && (!self.api_up.get()
                || self.status.borrow().as_ref().is_none_or(Status::loading)
                || self
                    .node_seen
                    .get()
                    .is_some_and(|seen| seen.elapsed() < FRESH))
    }

    /// Reads the answer to `request` on its own thread (reading it must never block the
    /// window); its events come back as `FromApi::Chat` of `generation`.
    fn ask(
        &self,
        generation: u64,
        request: Request,
        events: &mpsc::Sender<FromApi>,
        api: &'static str,
    ) {
        let cancel = Arc::new(AtomicBool::new(false));
        *self.cancel.borrow_mut() = cancel.clone();
        let events = events.clone();
        std::thread::spawn(move || {
            let mut on = |event| {
                let _ = events.send(FromApi::Chat(generation, event));
            };
            chat::stream(
                api,
                PANEL_ORIGIN,
                &local_token(),
                &request,
                &cancel,
                &mut on,
            );
        });
    }

    fn hides_on_close(&self) -> bool {
        self.tray.borrow().is_some()
    }

    /// Restarts the running children; `Ok(true)` if they were running.
    fn restart(&self) -> Result<bool, ControlError> {
        let model = self.model();
        let restarted = self.supervisor.borrow_mut().restart(model.as_deref());
        if let Ok(true) = restarted {
            self.mark_api_down();
        }
        restarted
    }

    /// Stops the children if they run, and says whether they did.
    fn stop_for_cuda(&self) -> bool {
        let mut supervisor = self.supervisor.borrow_mut();
        let running = matches!(supervisor.governance(), Governance::Running(_));
        if running {
            supervisor.stop();
        }
        drop(supervisor);
        if running {
            self.mark_api_down();
        }
        running
    }

    /// Starts the children again after `stop_for_cuda`.
    fn resume(&self) {
        let model = self.model();
        let started = self.supervisor.borrow_mut().start(model.as_deref(), false);
        self.record(started);
        self.mark_api_down();
    }

    fn restart_children(&self) -> String {
        restart_notice(&self.restart().map(|r| Switch::Changed { restarted: r }))
    }

    fn share(&self, on: bool, read_only: bool) -> String {
        let model = self.model();
        let result = switch_share(
            &mut self.supervisor.borrow_mut(),
            on,
            read_only,
            model.as_deref(),
        );
        self.restarted_notice(result)
    }

    fn download(&self, on: bool, read_only: bool) -> String {
        let model = self.model();
        let result = switch_download(
            &mut self.supervisor.borrow_mut(),
            on,
            read_only,
            model.as_deref(),
        );
        self.restarted_notice(result)
    }

    /// What to say after a setting that may have restarted the children.
    fn restarted_notice(&self, result: std::result::Result<Switch, ControlError>) -> String {
        if let Ok(Switch::Changed { restarted: true }) = result {
            self.mark_api_down();
        }
        restart_notice(&result)
    }

    /// The person answered the question about a model that is not on this PC: 1 download it,
    /// 2 only ask it over the network, anything else leave the chat as it was.
    fn answer_download(&self, answer: i32, orders: &mpsc::Sender<Order>) {
        let Some((id, previous)) = self.asking.borrow_mut().take() else {
            return;
        };
        *self.answered.borrow_mut() = matches!(answer, 1 | 2).then(|| id.clone());
        match answer {
            1 => {
                *self.choose_when_ready.borrow_mut() = Some(id.clone());
                let _ = orders.send(Order::Download(id));
            }
            2 => {
                // Asked over the network as it is: the node is not told to choose it.
                *self.choose_when_ready.borrow_mut() = None;
                let _ = orders.send(Order::DownloadClient(id));
            }
            _ => match previous {
                Some(previous) => {
                    // The system message names the model: that of the one the chat goes back to.
                    let system = self.system_for(previous.as_deref());
                    let mut session = self.session.borrow_mut();
                    session.set_system(system);
                    session.set_model(previous);
                    drop(session);
                    self.forget_chat_orders();
                }
                // Asked on its own (sending, the poll): the chat keeps its model.
                None => {
                    self.session.borrow_mut().cancel_waiting();
                    *self.choose_when_ready.borrow_mut() = None;
                }
            },
        }
    }

    /// The model the open chat has to wait for: its fixed one while it is not ready, or
    /// what Auto picks while this PC lacks what asking it takes.
    fn chat_waits(&self) -> Option<String> {
        let session = self.session.borrow();
        let library = self.library.borrow();
        match session.open().model.as_deref() {
            Some(id) => (!view::chat_model_ready(library.as_ref(), id)).then(|| id.to_string()),
            None => view::auto_wait(library.as_ref(), self.status.borrow().as_ref(), || {
                self.supervisor.borrow().download()
            }),
        }
    }

    /// Orders what the chat needs of `id` (see `view::chat_model_step`): the download, the
    /// node's choice now or once it is downloaded, or a warning for a model that cannot be had.
    fn prepare_chat_model(&self, id: &str, orders: &mpsc::Sender<Order>) {
        // Auto does not ask about a model the node is bringing: looked at again next poll.
        if self.session.borrow().open().model.is_none()
            && view::chat_model_step(self.library.borrow().as_ref(), id) == view::ChatModelStep::Ask
            && view::node_fetching(
                self.status.borrow().as_ref(),
                self.downloads.borrow().as_ref(),
                id,
            )
        {
            *self.chat_picked.borrow_mut() = None;
            return;
        }
        *self.chat_picked.borrow_mut() = Some(id.to_string());
        let library = self.library.borrow();
        let step = view::chat_model_step(library.as_ref(), id);
        let waits = !view::chat_model_ready(library.as_ref(), id);
        drop(library);
        let later = match step {
            view::ChatModelStep::Ask if self.answered.borrow().as_deref() == Some(id) => false,
            view::ChatModelStep::Ask => {
                let mut asking = self.asking.borrow_mut();
                if asking.as_ref().is_none_or(|(asked, _)| asked != id) {
                    *asking = Some((id.to_string(), None));
                }
                false
            }
            view::ChatModelStep::Choose => {
                let _ = orders.send(Order::Choose(id.to_string()));
                false
            }
            view::ChatModelStep::Unavailable => {
                let text = tr("Does not fit and the network does not serve it");
                self.session.borrow_mut().set_notice(&text);
                false
            }
            view::ChatModelStep::Nothing => waits,
        };
        *self.choose_when_ready.borrow_mut() = later.then(|| id.to_string());
    }

    /// Another chat is open: what the last one ordered for its model is not this one's to do.
    fn forget_chat_orders(&self) {
        *self.asking.borrow_mut() = None;
        *self.answered.borrow_mut() = None;
        *self.choose_when_ready.borrow_mut() = None;
        *self.chat_picked.borrow_mut() = None;
    }

    /// Writes into the window the chats, the open chat and its model selector.
    fn show_chat(&self, window: &AppWindow, models: &Models) {
        let now = unix_now().as_secs();
        // A queued question that was dropped goes back to the text field.
        let restore = self.session.borrow_mut().take_discarded();
        window.set_chat_restore(restore.unwrap_or_default().into());
        let session = self.session.borrow();
        let library = self.library.borrow();
        models.show_chat(
            window,
            &session,
            self.status.borrow().as_ref(),
            library.as_ref(),
            now,
        );
        // The question stands while its chat is open and the model still needs it.
        let question = (self.asking.borrow().as_ref())
            .filter(|(id, _)| {
                session
                    .open()
                    .model
                    .as_ref()
                    .is_none_or(|fixed| fixed == id)
            })
            .and_then(|(id, _)| view::download_question(library.as_ref(), id));
        models.show_question(window, question);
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

    /// Starts the node with the startup screen over the window.
    fn start_with_splash(&self, confirm: bool) {
        self.start(confirm);
        *self.splash.borrow_mut() = Some(Splash::new(Instant::now()));
    }

    fn leave_startup(&self) {
        self.splash.borrow_mut().take();
    }

    /// Draws the startup screen while it is up, and leaves it once all is ready.
    fn show_startup(&self, window: &AppWindow) {
        if self.splash.borrow().is_none() {
            window.set_startup_visible(false);
            return;
        }
        let (phase, governance) = {
            let mut supervisor = self.supervisor.borrow_mut();
            let phase = read_startup(supervisor.identity());
            (phase, supervisor.governance())
        };
        let stopped = governance == Governance::Stopped;
        // With nothing running, a phase on disk is an earlier run's.
        let phase = phase.filter(|_| !stopped);
        let failed = stopped.then(|| {
            let error = self.error.borrow();
            error
                .as_ref()
                .map_or_else(|| tr("The node stopped. Its log says why."), explain)
        });
        let seen = Seen {
            phase: phase.as_ref(),
            api_answering: matches!(*self.last_poll.borrow(), Some(Poll::Up | Poll::Starting)),
            ready_api: self.status.borrow().is_some() && self.library.borrow().is_some(),
            failed: failed.as_deref(),
        };
        let view = {
            let mut splash = self.splash.borrow_mut();
            let Some(splash) = splash.as_mut() else {
                return;
            };
            let view = splash.view(&seen, Instant::now());
            if !view.enter && !splash.redraw(&view) {
                return;
            }
            view
        };
        if view.enter {
            self.leave_startup();
            window.set_startup_visible(false);
            return;
        }
        let loading = view.model.as_ref().map_or_else(
            || tr("Loading the model"),
            |name| format!("{} · {name}", tr("Loading the model")),
        );
        let labels = [
            tr("Starting"),
            tr("Looking for nodes"),
            loading,
            tr("Preparing it"),
        ];
        let mut rows: Vec<StartupRow> = labels
            .into_iter()
            .zip(view.marks)
            .map(|(label, mark)| StartupRow {
                label: label.into(),
                mark,
                note: SharedString::new(),
            })
            .collect();
        // Under the first step of the model: it speaks for both.
        rows[2].note = view.note.unwrap_or_default().into();
        window.set_startup_rows(ModelRc::new(VecModel::from(rows)));
        window.set_startup_problem(view.problem.unwrap_or_default().into());
        window.set_startup_visible(true);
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
        // A stop that was asked for is not a failed start.
        self.leave_startup();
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

    /// The first run's answers: saved, and the node started in the mode chosen. `false`
    /// if they could not be saved, and the question stays.
    fn first_choice(&self, internet: bool, download: bool, no_start: bool) -> bool {
        let mode = if internet {
            Mode::Internet
        } else {
            Mode::Local
        };
        let saved = self.supervisor.borrow_mut().first_choice(mode, download);
        let ok = saved.is_ok();
        self.record(saved);
        if ok && !no_start {
            self.start_with_splash(false);
        }
        ok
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
            .flatten()
            // The same figure as the "Nodos" row, not the file's list of links.
            .map(|facts| {
                let api = self.status.borrow();
                facts.counting(
                    api.as_ref()
                        .map(|status| (status.nodes.connected_count(), status.nodes.peers.len())),
                )
            });
        self.node_facts.set(facts);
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
        window.set_download(self.supervisor.borrow().download());
        let step = self.connection_step(governance);
        window.set_connection(step.text().into());
        window.set_connecting(step.in_progress());
        // A stopped node or Local mode ends the try.
        if governance == Governance::Stopped || !window.get_internet() {
            self.port_tried.set(false);
        }
        let reach = reach_notice(
            window.get_internet(),
            self.node_facts.get(),
            self.port_tried.get(),
        );
        let mut since = self.port_open_since.get();
        let reach = reach.fade(&mut since, Instant::now());
        self.port_open_since.set(since);
        // Said long enough: the try is over.
        if reach == Reach::Quiet && since.is_some() {
            self.port_tried.set(false);
        }
        window.set_reach_notice(reach.text().into());
        window.set_reach_checking(reach == Reach::Checking);
        window.set_reach_open(reach == Reach::Open);
        self.show_upgrade(window, governance);
        if !self.api_up.get() || self.agents.borrow().is_none() {
            window.set_require_key_known(false);
        }
    }

    /// The bigger model to ask about now: only of a node this app started, which is
    /// the one that waits for the answer.
    fn upgrade_to_ask(&self, governance: Governance) -> Option<String> {
        if governance != Governance::Running(Owner::App) || !self.api_up.get() {
            return None;
        }
        let supervisor = self.supervisor.borrow();
        let identity = supervisor.identity();
        let status = self.status.borrow();
        // Nothing to ask about: no file is read.
        let upgrade = status.as_ref()?.model.upgrade.as_deref()?;
        upgrade_question(
            Some(upgrade),
            &read_selected(&beside(identity, UPGRADE_FILE)),
            read_declined(&beside(identity, UPGRADE_ASKED_FILE)).as_ref(),
            supervisor.download(),
            unix_now().as_secs(),
        )
        .map(str::to_string)
    }

    /// Shows the question about a bigger model, by the name the library gives it.
    fn show_upgrade(&self, window: &AppWindow, governance: Governance) {
        let asked = self.upgrade_to_ask(governance);
        let library = self.library.borrow();
        let label = asked
            .as_deref()
            .map(|id| view::library_model(library.as_ref(), id).map_or(id, |m| m.label.as_str()));
        window.set_upgrade_model(label.unwrap_or_default().into());
        *self.upgrade_asked.borrow_mut() = asked;
    }

    /// The person answered the question about a bigger model: a yes is read by the
    /// node, a "not now" only by this app.
    fn answer_upgrade(&self, window: &AppWindow, yes: bool, log: &Path) {
        let Some(id) = self.upgrade_asked.borrow().clone() else {
            return;
        };
        let identity = self.supervisor.borrow().identity().to_path_buf();
        let saved = if yes {
            write_atomic(&beside(&identity, UPGRADE_FILE), &id)
        } else {
            write_declined(
                &beside(&identity, UPGRADE_ASKED_FILE),
                &id,
                unix_now().as_secs(),
            )
        };
        if let Err(e) = saved {
            append_log(log, &format!("the answer was not saved: {e:#}"));
        }
        self.refresh(window);
    }

    /// The language changed: shows again, in the new one, what the window got from
    /// Rust (the texts of Slint change by themselves).
    fn language_changed(&self, window: &AppWindow, models: &Models) {
        self.refresh(window);
        self.show_chat(window, models);
        self.show_agents(window, models);
        let poll = *self.last_poll.borrow();
        match (poll, self.status.borrow().as_ref()) {
            (Some(Poll::Up), Some(status)) => {
                models.show(window, &Fetch::Ok(Box::new(status.clone())));
                models.show_summary(Some(status));
            }
            (Some(Poll::Starting), _) => models.show(window, &Fetch::Starting),
            (Some(Poll::Down), _) => models.show(window, &Fetch::Down),
            _ => {}
        }
        models.show_library(window, self.library.borrow().as_ref());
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
    // Before anything says a word: `IAMULE_LANG` wins over the saved choice.
    let language = read_language(&beside(identity, LANGUAGE_FILE));
    let code = i18n::apply(&language, std::env::var("IAMULE_LANG").ok().as_deref());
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
    // Set by a language change: the next poll reads the catalogue again.
    let reread_library = downloading.clone();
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
            // Cheap (memory and a small file), so it is read on every round.
            let transfers = up.then(|| client::downloads(&agent, api_http)).flatten();
            let transferring = transfers.as_ref().is_some_and(|t| t.active);
            if polled.send(FromApi::Downloads(transfers)).is_err() {
                break;
            }
            if !up || downloading.load(Ordering::Acquire) || round.is_multiple_of(LIBRARY_EVERY) {
                let library = up.then(|| client::library(&agent, api_http)).flatten();
                let running = library.as_ref().is_some_and(|l| l.download.running);
                // The catalogue is read faster while something is being fetched, by
                // an order of the app or by the node.
                downloading.store(running || transferring, Ordering::Release);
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
            let done = client::send(&agent, api_http, &order, &local_token());
            let for_the_models = order.is_for_the_models();
            if done.is_ok()
                && matches!(
                    order,
                    Order::Download(_) | Order::DownloadClient(_) | Order::Resume(_)
                )
            {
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
    // Slint may pick the system language when the first window is created, over what
    // `apply` selected: select it again.
    i18n::select(code);
    window.set_theme(read_theme(&beside(identity, THEME_FILE)).into());
    show_languages(&window, &language);
    window.set_keep_in_tray(read_tray(&beside(identity, TRAY_FILE)));
    let tell_hardware = read_on(&beside(identity, HARDWARE_FILE));
    window.set_tell_hardware(tell_hardware);
    state.tell_hardware.set(tell_hardware);
    let web_search = read_on(&beside(identity, SEARCH_FILE));
    let searxng = read_searxng(&beside(identity, SEARXNG_FILE));
    window.set_web_search(web_search);
    let shown = searxng.clone().unwrap_or_default();
    window.set_searxng_url(shown.clone().into());
    window.set_searxng_text(shown.into());
    state.search.set(web_search);
    *state.engine.borrow_mut() = searxng.map_or(Engine::DuckDuckGo, Engine::SearxNg);
    state.session.borrow_mut().set_search(web_search);
    state.update_system();
    if let Ok(dir) = config_dir() {
        let shares = read_memory_shares(&dir);
        window.set_ram_share(shares.ram.into());
        window.set_gpu_share(shares.gpu.into());
    }
    let [ram_fixed, gpu_fixed] = shares_fixed(&|name| std::env::var(name).ok());
    window.set_ram_share_fixed(ram_fixed.into());
    window.set_gpu_share_fixed(gpu_fixed.into());
    window.set_models_folder_locked(folder_locked(&|name| {
        std::env::var_os(name).map(PathBuf::from)
    }));
    window.set_version(env!("CARGO_PKG_VERSION").into());
    state.updates.set(iamule_control::read_unless_off(&beside(
        identity,
        UPDATES_FILE,
    )));
    state
        .checked
        .set(read_checked(&beside(identity, CHECKED_FILE)));
    state
        .update_answered
        .set(read_asked(&beside(identity, ASKED_FILE)));
    if let Some(result) = iamule_update::take_result() {
        if let Err(why) = &result {
            append_log(&log, &format!("the update failed: {why}"));
        }
        *state.update_notice.borrow_mut() = result_text(&result);
        state.update_failed.set(result.is_err());
    }
    state.show_update(&window);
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
    poll_cuda(node_exe_path.clone(), from_api_tx.clone());

    // Asked before anything starts, and only while nothing was ever chosen.
    let governance = state.supervisor.borrow_mut().governance();
    window.set_welcome(shows_welcome(
        state.supervisor.borrow().mode_saved(),
        governance,
    ));
    let downloads = read_saved_download(&beside(identity, DOWNLOAD_FILE));
    window.set_welcome_download(downloads != Some(false));

    let weak = window.as_weak();
    // The icon in the tray, if the person wants one and the system has one: with no
    // icon, closing the window must quit, not hide it where nobody can bring it back.
    if read_tray(&beside(identity, TRAY_FILE)) {
        show_tray(&state, &weak, &log);
    }
    window.on_welcome_chosen({
        let (state, weak) = (state.clone(), weak.clone());
        move |internet, download| {
            let Some(window) = weak.upgrade() else { return };
            if !state.first_choice(internet, download, no_start) {
                window.set_welcome(true);
            }
            state.refresh(&window);
            state.show_startup(&window);
        }
    });
    window.on_startup_skip({
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            let Some(window) = weak.upgrade() else { return };
            state.leave_startup();
            state.show_startup(&window);
        }
    });
    window.on_port_retry({
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            let Some(window) = weak.upgrade() else { return };
            // Restarting the node asks the router for the port again.
            let restarted = state.restart();
            // The banner stays until the new node has its verdict.
            state.port_tried.set(matches!(restarted, Ok(true)));
            state.record(restarted.map(drop));
            state.refresh(&window);
        }
    });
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
        let (chat_tx, orders) = (chat_tx.clone(), orders_tx.clone());
        move |text| {
            let Some(window) = weak.upgrade() else { return };
            let now = unix_now().as_secs();
            let sent = if state.chat_waits().is_some() {
                // One question waits at a time: a second one goes back to the field.
                state.session.borrow_mut().queue_send(&text);
                // Its orders, if nobody gave them yet (the chat came from disk).
                if let Some(id) = state.chat_waits()
                    && state.chat_picked.borrow().as_deref() != Some(id.as_str())
                {
                    state.prepare_chat_model(&id, &orders);
                }
                None
            } else {
                state.session.borrow_mut().send(&text, now)
            };
            if let Some((generation, request)) = sent {
                state.ask(generation, request, &chat_tx, api_http);
            }
            state.show_chat(&window, &models);
        }
    });
    window.on_chat_retry({
        let (state, weak, models, chat_tx) =
            (state.clone(), weak.clone(), models.clone(), chat_tx.clone());
        move || {
            let Some(window) = weak.upgrade() else { return };
            let again = state.session.borrow_mut().retry(unix_now().as_secs());
            if let Some((generation, request)) = again {
                state.ask(generation, request, &chat_tx, api_http);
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
            state.forget_chat_orders();
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_chat_model_query({
        let models = models.clone();
        move |query| models.search_chat_models(&query)
    });
    window.on_chat_selected({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |id| {
            if let Ok(id) = id.parse() {
                state.session.borrow_mut().select(id, unix_now().as_secs());
            }
            state.forget_chat_orders();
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
            state.forget_chat_orders();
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
        let orders = orders_tx.clone();
        move |index| {
            // The selector shows labels with the state; the model is its id.
            let id = models.chat_model_id(index);
            let fixed = (id != "auto").then(|| id.clone());
            let previous = state.session.borrow().open().model.clone();
            let system = state.system_for(fixed.as_deref());
            {
                let mut session = state.session.borrow_mut();
                session.set_system(system);
                session.set_model(fixed.clone());
            }
            // After `set_model`, which drops the wait: the warning of a model that cannot be had
            // stays.
            state.forget_chat_orders();
            if let Some(id) = &fixed {
                state.prepare_chat_model(id, &orders);
                // Cancelling the question goes back to what the chat had.
                if let Some(asking) = state.asking.borrow_mut().as_mut() {
                    asking.1 = Some(previous);
                }
            } else if (state.library.borrow().as_ref()).is_some_and(|l| !l.selected.is_empty()) {
                // Back to Auto: the node stops holding the model chosen by hand.
                let _ = orders.send(Order::Choose("auto".into()));
            }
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
    window.on_agent_rename({
        let orders = orders_tx.clone();
        move |id, name| {
            let _ = orders.send(Order::Rename {
                id: id.to_string(),
                name: name.to_string(),
            });
        }
    });
    window.on_agent_delete({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::DeleteAgent(id.to_string()));
        }
    });
    window.on_download_resume({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::Resume(id.to_string()));
        }
    });
    window.on_model_delete({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::Delete(id.to_string()));
        }
    });
    window.global::<ChatModelState>().on_answer({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        let orders = orders_tx.clone();
        move |answer| {
            state.answer_download(answer, &orders);
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_opencode_configure({
        let weak = weak.clone();
        move || {
            let Some(window) = weak.upgrade() else { return };
            let key = window.get_agent_key();
            let file = opencode_file();
            let base_url = agent_config::base_url(api_http);
            let done = file
                .ok_or_else(|| tr("the personal folder was not found"))
                .and_then(|file| {
                    agent_config::write_opencode(&file, &base_url, &key).map(|()| {
                        fill(
                            &tr("OpenCode configuration written to {}."),
                            &[&file.display()],
                        )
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

    window.on_download_toggled({
        let (state, weak) = (state.clone(), weak.clone());
        move |on| {
            let Some(window) = weak.upgrade() else { return };
            let notice = state.download(on, window.get_read_only());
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
                            tr("This system has no tray: closing the window quits IAMule.").into(),
                        );
                    }
                }
            } else {
                state.tray.borrow_mut().take();
                window.set_settings_notice("".into());
            }
        }
    });

    window.on_hardware_toggled({
        let (state, weak) = (state.clone(), weak.clone());
        let identity = identity.to_path_buf();
        move |on| {
            let Some(window) = weak.upgrade() else { return };
            if let Err(e) = write_switch(&beside(&identity, HARDWARE_FILE), on) {
                window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
                return;
            }
            window.set_tell_hardware(on);
            state.tell_hardware.set(on);
            state.update_system();
            window.set_settings_notice("".into());
        }
    });

    window.on_updates_toggled({
        let (state, weak) = (state.clone(), weak.clone());
        let identity = identity.to_path_buf();
        move |on| {
            let Some(window) = weak.upgrade() else { return };
            if let Err(e) = write_switch(&beside(&identity, UPDATES_FILE), on) {
                window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
                return;
            }
            state.updates.set(on);
            state.checked_by_hand.set(false);
            state.update_notice.borrow_mut().clear();
            state.update_failed.set(false);
            state.show_update(&window);
            window.set_settings_notice("".into());
        }
    });

    window.on_update_page_opened(|url| open_page(&url));

    window.on_update_check_clicked({
        let (state, weak) = (state.clone(), weak.clone());
        let tx = from_api_tx.clone();
        move || {
            let Some(window) = weak.upgrade() else { return };
            state.check_now(&tx);
            state.show_update(&window);
        }
    });

    window.on_upgrade_answered({
        let (state, weak, log) = (state.clone(), weak.clone(), log.clone());
        move |yes| {
            if let Some(window) = weak.upgrade() {
                state.answer_upgrade(&window, yes, &log);
            }
        }
    });

    window.on_update_declined({
        let state = state.clone();
        let file = beside(identity, ASKED_FILE);
        move || {
            if let Some(version) = state.offer() {
                state.remember_update_answer(version, &file);
            }
        }
    });

    window.on_update_confirmed({
        let (state, weak) = (state.clone(), weak.clone());
        let tx = from_api_tx.clone();
        // The installer of an update replaces the program in this folder.
        let asked_file = beside(identity, ASKED_FILE);
        let app_dir = app_exe.parent().map(Path::to_path_buf).unwrap_or_default();
        move || {
            let Some(window) = weak.upgrade() else { return };
            let offered = state.offer();
            let Some(version) = offered.filter(|_| state.updating.get().is_none()) else {
                return;
            };
            state.remember_update_answer(version, &asked_file);
            state.updating.set(Some(version));
            state.update_failed.set(false);
            *state.update_notice.borrow_mut() = step_text(version, Step::Downloading(0, None));
            state.show_update(&window);
            let tx = tx.clone();
            let options = InstallerOptions {
                install_dir: app_dir.clone(),
                wait_pid: Some(std::process::id()),
                reopen: true,
                visible: false,
            };
            std::thread::spawn(move || {
                let agent = iamule_update::agent();
                let mut progress = |step| {
                    let _ = tx.send(FromApi::Updating(version, step));
                };
                // Signed, checked and extracted, then its installer started; the app quits
                // only once the installer says it runs.
                let done = iamule_update::prepare(&agent, version, &mut progress)
                    .and_then(|prepared| iamule_update::start_installer(&prepared, &options));
                let _ = tx.send(match done {
                    Ok(_) => FromApi::UpdateStarted,
                    Err(e) => FromApi::UpdateFailed(e),
                });
            });
        }
    });

    window.on_cuda_clicked({
        let (state, weak) = (state.clone(), weak.clone());
        let tx = from_api_tx.clone();
        let node_exe = node_exe(&app_exe);
        move || {
            let Some(window) = weak.upgrade() else { return };
            let offer = match &*state.cuda.borrow() {
                Cuda::Offered(offer) => offer.clone(),
                _ => return,
            };
            let removes = offer.installed;
            if removes {
                // Windows does not delete libraries a process has loaded.
                state.cuda_resume.set(state.stop_for_cuda());
                *state.cuda.borrow_mut() = Cuda::Removing(offer);
            } else {
                *state.cuda.borrow_mut() = Cuda::Downloading(offer, 0);
            }
            state.cuda_working.set(true);
            state.show_cuda(&window);
            let (node_exe, tx) = (node_exe.clone(), tx.clone());
            std::thread::spawn(move || {
                let done = if removes {
                    cuda::remove(&node_exe)
                } else {
                    cuda::get(&node_exe, |done, _| {
                        let _ = tx.send(FromApi::CudaProgress(done));
                    })
                };
                let _ = tx.send(FromApi::CudaDone(done));
                poll_cuda(node_exe, tx);
            });
        }
    });

    window.on_search_toggled({
        let (state, weak) = (state.clone(), weak.clone());
        let identity = identity.to_path_buf();
        move |on| {
            let Some(window) = weak.upgrade() else { return };
            if let Err(e) = write_switch(&beside(&identity, SEARCH_FILE), on) {
                window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
                return;
            }
            window.set_web_search(on);
            state.search.set(on);
            state.session.borrow_mut().set_search(on);
            state.update_system();
            window.set_settings_notice("".into());
        }
    });

    window.on_searxng_chosen({
        let (state, weak) = (state.clone(), weak.clone());
        let identity = identity.to_path_buf();
        move |text| {
            let Some(window) = weak.upgrade() else { return };
            let url = match clean_searxng(&text) {
                Ok(url) => url,
                Err(_) => {
                    window.set_settings_notice(
                        tr("Type the full address, starting with http:// or https://.").into(),
                    );
                    return;
                }
            };
            let shown = url.clone().unwrap_or_default();
            if let Err(e) = write_atomic(&beside(&identity, SEARXNG_FILE), &shown) {
                window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
                return;
            }
            window.set_searxng_url(shown.clone().into());
            window.set_searxng_text(shown.into());
            *state.engine.borrow_mut() = url.map_or(Engine::DuckDuckGo, Engine::SearxNg);
            window.set_settings_notice("".into());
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

    let choose_language = Rc::new({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        let identity = identity.to_path_buf();
        let reread_library = reread_library.clone();
        move |code: &str| {
            let Some(window) = weak.upgrade() else { return };
            if let Err(e) = write_language(&beside(&identity, LANGUAGE_FILE), code) {
                window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
                return;
            }
            // `IAMULE_LANG` forces the language at start only: a choice made here wins.
            i18n::select(i18n::resolve(
                code,
                None,
                i18n::system_language().as_deref(),
            ));
            show_languages(&window, code);
            // What Rust wrote in the old language is written again; the next poll
            // does the status and, forced, the catalogue.
            window.set_settings_notice("".into());
            reread_library.store(true, Ordering::Release);
            state.language_changed(&window, &models);
        }
    });
    window.on_language_chosen({
        let choose_language = choose_language.clone();
        move |code| choose_language(&code)
    });
    // The selector set by its name (accessibility): look up its code.
    window.on_language_named(move |name| {
        if let Some((code, _)) = language_options()
            .into_iter()
            .find(|(_, n)| n.as_str() == name.as_str())
        {
            choose_language(&code);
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

    // Adding, removing and raising a folder end the same way: save the list, restart
    // the node and ask it which folders it uses now.
    let edit_folders = {
        let (state, weak) = (state.clone(), weak.clone());
        let node_exe_path = node_exe_path.clone();
        let folder_tx = from_api_tx.clone();
        Rc::new(move |edit: &FolderEdit, note: Option<String>| {
            let Some(window) = weak.upgrade() else { return };
            if window.get_read_only() {
                return;
            }
            let current: Vec<PathBuf> = window
                .get_models_folders()
                .iter()
                .map(|folder| PathBuf::from(folder.as_str()))
                .collect();
            let locked = window.get_models_folder_locked();
            let saved = edit(&current).and_then(|folders| {
                let dir = config_dir().map_err(|e| FolderError::Write(e.to_string()))?;
                save_models_folders(&dir, &folders, locked)
            });
            match saved {
                Err(err) => window.set_settings_notice(folder_notice(&err).into()),
                Ok(()) => {
                    window.set_folder_text("".into());
                    let restart = state.restart_children();
                    let notice = match note {
                        Some(note) => format!("{restart} {note}"),
                        None => restart,
                    };
                    window.set_settings_notice(notice.into());
                    poll_folder(node_exe_path.clone(), folder_tx.clone());
                    state.refresh(&window);
                }
            }
        })
    };
    window.on_models_folder_chosen({
        let edit_folders = edit_folders.clone();
        move |text| edit_folders(&|folders| with_folder_added(folders, &text), None)
    });
    window.on_models_folder_removed({
        let edit_folders = edit_folders.clone();
        let weak = weak.clone();
        move |index| {
            let note = weak.upgrade().and_then(|window| {
                let folder = window.get_models_folders().row_data(index as usize)?;
                left_behind_notice(Path::new(folder.as_str()))
            });
            edit_folders(
                &|folders| Ok(with_folder_removed(folders, index as usize)),
                note,
            )
        }
    });
    window.on_models_folder_raised(move |index| {
        edit_folders(
            &|folders| Ok(with_folder_raised(folders, index as usize)),
            None,
        )
    });
    window.on_memory_shares_chosen({
        let (state, weak) = (state.clone(), weak.clone());
        move |ram, gpu| {
            let Some(window) = weak.upgrade() else { return };
            if window.get_read_only() {
                return;
            }
            let saved = config_dir().and_then(|dir| save_memory_shares(&dir, ram, gpu));
            match saved {
                Err(e) => {
                    window.set_settings_notice(failure(&format!("could not write: {e:#}")).into());
                }
                Ok(shares) => {
                    window.set_ram_share(shares.ram.into());
                    window.set_gpu_share(shares.gpu.into());
                    // A value clamped into range shows what was saved.
                    window.set_ram_draft(shares.ram.into());
                    window.set_gpu_draft(shares.gpu.into());
                    window.set_settings_notice(memory_notice(state.restart()).into());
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
        let (state, weak) = (state.clone(), weak.clone());
        move || {
            // With no tray icon, closing the window quits the app. So does closing it
            // without answering the first question: nothing is running to keep.
            let unanswered = weak.upgrade().is_some_and(|w| w.get_welcome());
            if unanswered || !state.hides_on_close() {
                state.quit();
            }
            CloseRequestResponse::HideWindow
        }
    });

    // Everything that arrives from other threads, and the controls once a second.
    let timer = Timer::default();
    let mut last_refresh = Instant::now() - Duration::from_secs(1);
    timer.start(TimerMode::Repeated, Duration::from_millis(250), {
        let (state, weak, chat_tx) = (state.clone(), weak.clone(), chat_tx.clone());
        let (identity, log, update_tx) = (identity.to_path_buf(), log.clone(), from_api_tx.clone());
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
            state.session.borrow_mut().set_warming(state.warming());
            while let Ok(message) = from_api.try_recv() {
                match message {
                    FromApi::Status(asked, fetch) => {
                        if state.on_status(asked, &fetch, &window) {
                            *state.last_poll.borrow_mut() = Some(match fetch {
                                Fetch::Ok(_) => Poll::Up,
                                Fetch::Starting => Poll::Starting,
                                Fetch::Down => Poll::Down,
                            });
                            models.show(&window, &fetch);
                            if let Fetch::Ok(status) = fetch {
                                models.show_summary(Some(&status));
                                *state.status.borrow_mut() = Some(*status);
                                state.update_system();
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
                        if library.is_some() {
                            *state.library.borrow_mut() = library;
                        }
                    }
                    FromApi::Downloads(downloads) => {
                        state.downloads.borrow_mut().clone_from(&downloads);
                        models.show_downloads(&window, downloads);
                    }
                    FromApi::Chat(generation, event) => {
                        let now = unix_now().as_secs();
                        let taken = state.session.borrow_mut().on_event(generation, event, now);
                        chat_changed |= taken;
                    }
                    FromApi::Searched(generation, found) => {
                        let now = unix_now().as_secs();
                        let asked = state.session.borrow_mut().on_search(generation, found, now);
                        if let Some((generation, request)) = asked {
                            state.ask(generation, request, &chat_tx, api_http);
                        }
                        chat_changed = true;
                    }
                    FromApi::Ordered(done, order) => match order {
                        ref model_order if model_order.is_for_the_models() => {
                            let notice = match done {
                                Ok(_) => String::new(),
                                Err(why) => failure(&why),
                            };
                            set_order_notice(&window, &notice);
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
                                        fill(&tr("Key created for {}."), &[&agent.name])
                                    }
                                    (Ok(_), _) => String::new(),
                                    (Err(why), _) => failure(&why),
                                }
                                .into(),
                            );
                        }
                    },
                    FromApi::Folder(folders) => {
                        if let Some(folders) = folders {
                            let shown: Vec<SharedString> = (folders.iter())
                                .map(|folder| folder.display().to_string().into())
                                .collect();
                            window.set_models_folder(shown[0].clone());
                            window.set_models_folders(ModelRc::new(VecModel::from(shown)));
                        }
                    }
                    FromApi::CudaOffer(offer) => {
                        if !state.cuda_working.get() {
                            *state.cuda.borrow_mut() = Cuda::from_offer(offer);
                            state.show_cuda(&window);
                        }
                    }
                    FromApi::CudaProgress(done) => {
                        let offer = match &*state.cuda.borrow() {
                            Cuda::Downloading(offer, _) => offer.clone(),
                            _ => continue,
                        };
                        *state.cuda.borrow_mut() = Cuda::Downloading(offer, done);
                        state.show_cuda(&window);
                    }
                    FromApi::CudaDone(done) => {
                        state.cuda_working.set(false);
                        let resume = state.cuda_resume.take();
                        // Until the check that follows says how they stand now, the page
                        // keeps what it showed: after a failure as it was before, after
                        // a success still busy.
                        if done.is_err() {
                            let before = std::mem::take(&mut *state.cuda.borrow_mut());
                            *state.cuda.borrow_mut() = before.settled();
                        }
                        state.show_cuda(&window);
                        let notice = match (done, resume) {
                            (Err(why), resume) => {
                                if resume {
                                    state.resume();
                                }
                                failure(&fill(
                                    &tr("The CUDA libraries were not changed: {}"),
                                    &[&why],
                                ))
                            }
                            // The node loads its libraries when it starts. A node that
                            // was stopped stays stopped.
                            (Ok(()), true) => {
                                state.resume();
                                tr("The node restarted to load the CUDA libraries again.")
                            }
                            (Ok(()), false) => match state.restart() {
                                Ok(true) => {
                                    tr("The node restarted to load the CUDA libraries again.")
                                }
                                _ => String::new(),
                            },
                        };
                        window.set_settings_notice(notice.into());
                    }
                    FromApi::Latest(release) => {
                        let answered = release.is_some();
                        state.on_latest(release, &beside(&identity, CHECKED_FILE));
                        // By hand it asks again, even if "not now" was said before.
                        let by_hand = state.check_by_hand.replace(false);
                        state.show_update(&window);
                        if by_hand && answered && state.offer().is_some() {
                            window.set_confirm_update(true);
                        }
                    }
                    FromApi::Updating(version, step) => {
                        // A tick of progress can arrive after the update failed.
                        if state.updating.get() == Some(version) {
                            *state.update_notice.borrow_mut() = step_text(version, step);
                            state.show_update(&window);
                        }
                    }
                    FromApi::UpdateStarted => {
                        // Its installer waits for this app to quit (and stop its node),
                        // replaces the program and opens it again.
                        *state.update_notice.borrow_mut() =
                            tr("Closing IAMule to install the update…");
                        state.show_update(&window);
                        state.quit();
                    }
                    FromApi::UpdateFailed(error) => {
                        append_log(&log, &format!("the update failed: {error}"));
                        state.updating.set(None);
                        state.update_failed.set(true);
                        *state.update_notice.borrow_mut() = failure_text(&error);
                        state.show_update(&window);
                    }
                }
            }
            let searching = state.session.borrow_mut().due_search();
            if let Some((generation, query)) = searching {
                // The only place that searches the web, and never on this thread.
                let engine = state.engine.borrow().clone();
                let tx = chat_tx.clone();
                std::thread::spawn(move || {
                    // A panic must not leave the chat waiting for a search that never ends.
                    let found = std::panic::catch_unwind(|| search::run(&engine, &query))
                        .unwrap_or_else(|_| Err("the search failed".into()));
                    let _ = tx.send(FromApi::Searched(generation, found));
                });
            }
            let waiting = state.chat_waits();
            let fixed = state.session.borrow().open().model.clone();
            // A question waits in the chat on screen for a model that is not ready (the chat was
            // reopened, or the app restarted, so nobody chose it from the selector): its orders
            // are given now. A chat nobody is asking never overrules the model the node serves.
            // Once the model is not pending any more the memory of it goes, so a later return
            // to this chat (the node may serve another model by then) gives them again.
            let question = !state.session.borrow().pending().is_empty();
            let on_screen = window.get_page() == Page::Home;
            let pending = match fixed.as_deref() {
                Some(id) => on_screen.then(|| id.to_string()).filter(|id| {
                    view::chat_orders_due(state.library.borrow().as_ref(), id, question)
                }),
                None => waiting.clone().filter(|_| on_screen && question),
            };
            match pending.as_deref() {
                Some(id) if state.chat_picked.borrow().as_deref() != Some(id) => {
                    state.prepare_chat_model(id, &orders_tx);
                    chat_changed = true;
                }
                Some(_) => {}
                None => *state.chat_picked.borrow_mut() = None,
            }
            // The download the chat asked for is done: now the node chooses it, if this chat
            // is still the one that asked.
            let choose = state.choose_when_ready.borrow().clone();
            if let Some(id) = choose {
                let step = view::chat_model_step(state.library.borrow().as_ref(), &id);
                let same_chat = fixed.as_deref() == Some(id.as_str());
                let answered = state.answered.borrow().as_deref() == Some(id.as_str());
                match view::follow_up(step, same_chat, answered) {
                    view::FollowUp::Choose => {
                        *state.choose_when_ready.borrow_mut() = None;
                        let _ = orders_tx.send(Order::Choose(id));
                    }
                    view::FollowUp::Ask => {
                        // The layers it waited for are there now.
                        state.asking.borrow_mut().get_or_insert((id, None));
                        chat_changed = true;
                    }
                    view::FollowUp::Drop => *state.choose_when_ready.borrow_mut() = None,
                    view::FollowUp::Wait => {}
                }
            }
            let sent = {
                let mut session = state.session.borrow_mut();
                match &waiting {
                    Some(id) => {
                        let progress = view::prepare_progress(state.library.borrow().as_ref(), id);
                        chat_changed |= session.set_waiting_notice(&progress);
                        None
                    }
                    None => {
                        chat_changed |= session.is_waiting();
                        session.finish_waiting(unix_now().as_secs())
                    }
                }
            };
            if let Some((generation, request)) = sent {
                state.ask(generation, request, &chat_tx, api_http);
            }
            let due = state.session.borrow_mut().due_retry(unix_now().as_secs());
            if let Some((generation, request)) = due {
                state.ask(generation, request, &chat_tx, api_http);
            }
            if chat_changed {
                state.show_chat(&window, &models);
            }
            state.show_startup(&window);
            if changed || last_refresh.elapsed() >= Duration::from_secs(1) {
                state.refresh(&window);
                // Nothing goes to the internet before the person answers.
                if !window.get_welcome() {
                    state.check_updates(&update_tx);
                }
                state.show_update(&window);
                let idle = !window.get_welcome() && state.updating.get().is_none();
                if idle && to_ask(state.offer(), state.update_answered.get()).is_some() {
                    window.set_confirm_update(true);
                }
                state.show_cuda(&window);
                last_refresh = Instant::now();
            }
        }
    });

    state.refresh(&window);
    window.show()?;
    // Internet saved by the switch is the person's consent: no dialog on opening.
    let governance = state.supervisor.borrow_mut().governance();
    if !window.get_welcome() && starts_on_open(no_start, governance) {
        state.start_with_splash(true);
        state.refresh(&window);
        state.show_startup(&window);
    }
    slint::run_event_loop_until_quit()?;
    state.tray.borrow_mut().take();
    Ok(())
}

/// Fills the language selector and points it at the saved choice.
fn show_languages(window: &AppWindow, saved: &str) {
    let options = language_options();
    let index = options
        .iter()
        .position(|(code, _)| code == saved)
        .unwrap_or(0);
    let (codes, names): (Vec<SharedString>, Vec<SharedString>) = options
        .into_iter()
        .map(|(code, name)| (code.into(), name.into()))
        .unzip();
    window.set_language_codes(ModelRc::new(VecModel::from(codes)));
    window.set_language_names(ModelRc::new(VecModel::from(names)));
    window.set_language_index(index as i32);
    window.set_language_current(crate::i18n::current().into());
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

    /// The strings these tests look for are Spanish.
    fn spanish() {
        iamule_desktop::i18n::select("es");
    }

    #[test]
    fn every_known_failure_is_translated_in_every_language() {
        for (code, _) in iamule_desktop::i18n::CATALOGUES {
            for (_, msgid) in KNOWN_FAILURES {
                assert!(
                    iamule_desktop::i18n::has_message(code, msgid),
                    "{code}: no translation of {msgid:?}"
                );
            }
        }
    }

    #[test]
    fn known_failures_are_said_in_spanish() {
        spanish();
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
        spanish();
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
    fn the_startup_page_shows_only_when_the_app_starts_the_node() {
        spanish();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        spanish();
        // Started by hand, or a first choice that starts nothing: no screen.
        state.start(false);
        assert!(state.first_choice(false, false, true));
        state.show_startup(&window);
        assert!(!window.get_startup_visible());
        // The app starts it: the screen, and the reason it did not start.
        let identity = dir.path().join("identity.key");
        iamule_control::write_startup(&identity, &iamule_control::Startup::Ready);
        assert!(state.first_choice(false, false, false));
        state.show_startup(&window);
        assert!(window.get_startup_visible());
        assert_eq!(window.get_startup_rows().row_count(), 4);
        assert!(!window.get_startup_problem().is_empty());
        // Nothing runs: a phase left by an earlier run marks no step.
        let done = iamule_desktop::StartupMark::Done;
        assert!(window.get_startup_rows().iter().all(|row| row.mark != done));
        // Stopping the node is asked for, not a failure: the screen goes.
        state.stop();
        state.show_startup(&window);
        assert!(!window.get_startup_visible());
        assert!(state.first_choice(false, false, false));
        state.show_startup(&window);
        state.leave_startup();
        state.show_startup(&window);
        assert!(!window.get_startup_visible());
    }

    #[test]
    fn a_stopped_node_is_not_warming() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        assert_eq!(
            state.supervisor.borrow_mut().governance(),
            Governance::Stopped
        );
        assert!(!state.warming());
        state.switch_pending.set(true);
        assert!(state.warming());
    }

    #[test]
    fn a_stopped_node_leaves_no_clock_for_the_next_start() {
        spanish();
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
        spanish();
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
        spanish();
        assert_eq!(
            failure("the answer was cut off"),
            "No se pudo: the answer was cut off"
        );
    }

    #[test]
    fn the_first_choice_is_saved_and_starts_unless_told_not_to() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        assert!(state.first_choice(true, true, true));
        assert!(state.error.borrow().is_none(), "--no-start starts nothing");
        assert_eq!(state.supervisor.borrow().mode(), Mode::Internet);
        assert!(state.first_choice(false, false, false));
        assert_eq!(state.supervisor.borrow().mode(), Mode::Local);
        assert!(!state.supervisor.borrow().download());
        // It tried to start: there is no node binary here.
        assert!(state.error.borrow().is_some());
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
        spanish();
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
