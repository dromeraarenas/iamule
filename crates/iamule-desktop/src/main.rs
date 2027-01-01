//! `iamule-app`: the desktop window. It has no console: whatever goes wrong goes to
//! `iamule-app.log` beside the identity, and to the window.
#![windows_subsystem = "windows"]

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use iamule_control::{
    ControlError, DOWNLOAD_FILE, Governance, LOAN_SECS, Level, Loan, MODEL_FILE, Mode, Owner,
    PANEL_ORIGIN, Startup, Supervisor, UPGRADE_FILE, answer_unpinned, api_addr, beside, config_dir,
    default_identity, end_loan, expire_loan, last_lent, lend, read_loan, read_saved_download,
    read_selected, read_startup, read_status_json, release_old_pin, status_json_file,
    unpinned_notice, write_atomic, write_switch,
};
use iamule_desktop::agent_config;
use iamule_desktop::agents::{Agent, AgentsReply, Entry};
use iamule_desktop::attach::{self, Readers, TEXT_EXTENSIONS};
use iamule_desktop::autostart;
use iamule_desktop::bridge::{Draft, Models, set_order_notice};
use iamule_desktop::chat::{self, Event, Request};
use iamule_desktop::chats::{Attachment, ChatStore, Source};
use iamule_desktop::client::{self, Fetch, Order};
use iamule_desktop::connection::{
    Connection, NodeFacts, Reach, connection, offline_notice, reach_notice,
};
use iamule_desktop::control::{
    HARDWARE_FILE, LANGUAGE_FILE, Opening, SEARCH_FILE, SEARXNG_FILE, Switch, THEME_FILE,
    TRAY_FILE, control_view, explain, node_exe, opening, page_named, parse_args, read_on,
    read_search, read_searxng, read_theme, read_tray, shows_welcome, starts_on_open,
    switch_internet, system_has_tray,
};
use iamule_desktop::cuda::{self, Cuda};
use iamule_desktop::downloads::Downloads;
use iamule_desktop::drops::{Change, DROP_SETTLE, Drops};
use iamule_desktop::export;
use iamule_desktop::hardware::Pc;
use iamule_desktop::i18n::{self, fill, tr};
use iamule_desktop::instance::{self, Command};
use iamule_desktop::library::Library;
use iamule_desktop::markdown;
use iamule_desktop::media::{self, Kind, MediaReader};
use iamule_desktop::pdf;
use iamule_desktop::pdftext::{self, PdfReader};
use iamule_desktop::preview;
use iamule_desktop::questions::{self, Prompt};
use iamule_desktop::scope::{self, OwnPeers, OwnScope};
use iamule_desktop::search::{self, Engine};
use iamule_desktop::season;
use iamule_desktop::session::ChatSession;
use iamule_desktop::settings::{
    ATTACH_TOLD_FILE, FolderError, clean_searxng, first_attach, folder_locked, folder_notice,
    language_options, left_behind_notice, memory_notice, models_folders, read_language,
    read_memory_shares, restart_notice, save_memory_shares, save_models_folders, shares_fixed,
    switch_download, switch_share, upgrade_question, welcome_download, with_folder_added,
    with_folder_raised, with_folder_removed, write_language, write_theme,
};
use iamule_desktop::startup::{Seen, Splash};
use iamule_desktop::status::Status;
use iamule_desktop::update::{
    ASKED_FILE, CHECKED_FILE, Checked, UPDATES_FILE, check_failed_text, due, failure_text,
    notes_summary, offered, open_page, read_asked, read_checked, result_text, status_text,
    step_text, to_ask, write_asked, write_checked,
};
use iamule_desktop::view;
use iamule_desktop::{AppWindow, ChatModelState, OwnPcs, Page, StartupRow, Tray};
use iamule_update::{InstallerOptions, Release, Step, Version, release_page};
use slint::winit_030::winit::event::WindowEvent;
use slint::winit_030::{EventResult, WinitWindowAccessor};
use slint::{
    CloseRequestResponse, ComponentHandle, Model, ModelRc, SharedString, Timer, TimerMode, VecModel,
};

const LOG_FILE: &str = "iamule-app.log";
/// How often the node's API is asked.
const POLL: Duration = Duration::from_secs(2);
/// The catalogue is read one poll in this many. What changes it is read sooner: an order
/// of the person (at once), a download (every poll while it runs), and a change of
/// language or of loan (the next poll).
const LIBRARY_EVERY: u32 = 5;

fn main() {
    // Before anything of the app: this process only reads one PDF for the one that did.
    let mut raw = std::env::args_os().skip(1);
    if raw.next().is_some_and(|arg| arg == pdftext::CHILD_ARG) {
        let code = raw
            .next()
            .map_or(1, |path| pdftext::child(std::path::Path::new(&path)));
        std::process::exit(code);
    }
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
    let ask = if args.background {
        Command::Ping
    } else {
        Command::Show
    };
    if instance::send(instance_addr, ask, &identity) {
        return;
    }
    if args.background {
        // Started by the system, maybe from its own folders: as from the shortcut.
        if let Some(home) = std::env::home_dir() {
            let _ = std::env::set_current_dir(home);
        }
    }
    if cfg!(target_os = "macos")
        && args.identity.is_none()
        && let Err(e) = register_login()
    {
        append_log(&log, &format!("the app will not start on login: {e:#}"));
    }
    if let Err(e) = run(
        &identity,
        args.no_start,
        args.background,
        args.page.as_deref(),
        api_http,
        instance_addr,
    ) {
        append_log(&log, &format!("the app stopped: {e:#}"));
    }
}

fn register_login() -> anyhow::Result<()> {
    let home = std::env::home_dir().ok_or_else(|| anyhow::anyhow!("no home folder"))?;
    autostart::register_bundle(&std::env::current_exe()?, &home, &config_dir()?)?;
    Ok(())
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

/// Whether the node's phase file was written after `at`, in Unix seconds.
fn ready_since(identity: &Path, at: u64) -> bool {
    let written =
        std::fs::metadata(iamule_control::startup_file(identity)).and_then(|file| file.modified());
    written.is_ok_and(|written| {
        let since = written.duration_since(std::time::UNIX_EPOCH);
        since.is_ok_and(|since| since.as_secs() > at)
    })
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
const KNOWN_FAILURES: [(&str, &str); 9] = [
    (
        "another download is already running",
        "another download is already running",
    ),
    ("the download failed", "the download failed"),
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
    /// The person's own PCs; `None` if the API did not give them.
    OwnPeers(Option<OwnPeers>),
    /// What the calls held for the person are doing.
    Questions(questions::Event),
    /// The answer to an order of the person.
    Ordered(Result<Agent, String>, Order),
    /// An event of the answer of a chat generation.
    Chat(u64, Event),
    /// Why an answer could not be saved as PDF.
    PdfFailed(String),
    /// How far the reading of the files picked for the chat is.
    Reading(String),
    /// What reading the files picked for the chat gave.
    Attached(Vec<Result<Attachment, String>>),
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

/// The folder an agent may be allowed to change files in.
fn pick_agent_folder(start: &Path) -> Option<PathBuf> {
    pick_folder_titled(&tr("Folder for the agent"), start)
}

fn pick_folder(start: &Path) -> Option<PathBuf> {
    pick_folder_titled("Carpeta de modelos", start)
}

fn pick_folder_titled(title: &str, start: &Path) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new().set_title(title);
    if start.is_absolute() {
        dialog = dialog.set_directory(start);
    }
    dialog.pick_folder()
}

/// The agents and their activity, as the API gave them.
fn read_agents(agent: &ureq::Agent, api_http: &str) -> Option<(AgentsReply, Vec<Entry>)> {
    let token = local_token();
    Some((
        client::agents(agent, api_http, &token)?,
        client::activity(agent, api_http, &token)?,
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
    /// What this PC serves by the person's wish, as read on the last poll.
    duty: RefCell<view::Duty>,
    /// Whether no own PC was in a group that is on when last read.
    own_empty: Cell<Option<bool>>,
    /// Who receives the questions.
    level: RefCell<scope::Choice>,
    /// A model picked in the chat that was not ready: its orders go on once it is.
    choose_when_ready: RefCell<Option<String>>,
    /// The model the chat last ordered what it needs for (see `prepare_chat_model`), so a
    /// reopened or restarted chat, which never went through the selector, does it once.
    chat_picked: RefCell<Option<String>>,
    /// The model whose download is being asked about, and what the chat had before it.
    asking: RefCell<Option<Asking>>,
    /// What the last poll said is being transferred.
    downloads: RefCell<Option<Downloads>>,
    /// The model whose download the API took and has not ended.
    ordered: RefCell<Option<String>>,
    /// The model whose question the person answered: not asked again on its own.
    answered: RefCell<Option<String>>,
    /// An agent just created: selected as soon as the list has it.
    wanted: RefCell<Option<String>>,
    /// The open chat, the answer being written and the questions that wait.
    session: RefCell<ChatSession>,
    /// The startup screen, while it is over the window.
    splash: RefCell<Option<Splash>>,
    /// Set to stop the thread that reads the answer in flight.
    cancel: RefCell<Arc<AtomicBool>>,
    /// Set to stop the reading of the files picked for the chat.
    cancel_reading: RefCell<Arc<AtomicBool>>,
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
    /// The person moved that switch: until then it follows the mode.
    search_chosen: Cell<bool>,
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
    /// The models the person said "not now" to, until the app closes.
    upgrade_declined: RefCell<HashSet<String>>,
    /// Set to have the next poll read the catalogue again; the poller also keeps it set
    /// while something is being fetched.
    reread_library: Arc<AtomicBool>,
    /// A load or a question is waited for: the status is asked twice as often.
    hurry: Arc<AtomicBool>,
    /// When the person last changed, from this app, what this PC serves.
    duty_changed_at: Cell<Option<Instant>>,
    /// Why the last pin or return to Auto failed; empty once one works.
    duty_error: RefCell<String>,
    /// "Retry" was pressed on a question whose model is not ready: asked again once it is.
    retry_waits: Cell<bool>,
}

/// Whether the loan of `lent` is renewed now: a question to it was sent or its answer is
/// being written, and more than a minute has gone since the last time.
fn renews(lent: &Loan, asked: Option<&str>, busy: bool, now: u64) -> bool {
    busy && asked == Some(lent.id.as_str()) && now + LOAN_SECS > lent.until + 60
}

/// Whether a loan would be served.
fn can_lend(governance: Governance, share: bool) -> bool {
    matches!(governance, Governance::Running(_)) && share
}

/// How long a question waits for the catalogue, from the moment the node is seen.
const CATALOGUE_WAIT: Duration = Duration::from_secs(60);

/// Whether the node may not say yet what it serves: it runs and was first seen
/// (`seen_for`) a moment ago or not at all, or it is starting over (`phase`).
fn settling(governance: Governance, seen_for: Option<Duration>, phase: Option<&Startup>) -> bool {
    const FRESH: Duration = Duration::from_secs(45);
    governance != Governance::Stopped
        && (seen_for.is_none_or(|seen| seen < FRESH) || loading_phase(phase))
}

/// Whether the node is on its way to serving a model, or to another one.
fn loading_phase(phase: Option<&Startup>) -> bool {
    matches!(
        phase,
        Some(
            Startup::Switching
                | Startup::Starting
                | Startup::Reviewing
                | Startup::Loading { .. }
                | Startup::Warming { .. }
        )
    )
}

/// Whether the node has not got the model on loan up yet: it waits for the answers under
/// way before switching (`phase`), or does not serve it (`serves_it`) while it loads or
/// has only just been told (`told_for`).
fn loan_loading(serves_it: bool, phase: Option<&Startup>, told_for: Option<Duration>) -> bool {
    /// The node looks at the loan every couple of seconds.
    const NOTICED: Duration = Duration::from_secs(10);
    matches!(phase, Some(Startup::Switching))
        || (!serves_it && (loading_phase(phase) || told_for.is_some_and(|t| t < NOTICED)))
}

/// Whether "Back to Auto" can do anything now.
fn back_to_auto_ready(governance: Governance, api_up: bool, pinned: bool) -> bool {
    // A pin is changed through the API, or in its file while nothing runs.
    !pinned || api_up || governance == Governance::Stopped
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
            duty: RefCell::default(),
            level: RefCell::default(),
            own_empty: Cell::new(None),
            choose_when_ready: RefCell::new(None),
            chat_picked: RefCell::new(None),
            asking: RefCell::new(None),
            ordered: RefCell::default(),
            downloads: RefCell::default(),
            answered: RefCell::default(),
            wanted: RefCell::new(None),
            session: RefCell::new(session),
            splash: RefCell::new(None),
            cancel: RefCell::default(),
            cancel_reading: RefCell::default(),
            switch_pending: Cell::new(false),
            node_seen: Cell::new(None),
            node_facts: Cell::new(None),
            port_tried: Cell::new(false),
            port_open_since: Cell::default(),
            tray: RefCell::new(None),
            tell_hardware: Cell::new(false),
            search: Cell::new(false),
            search_chosen: Cell::new(false),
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
            upgrade_declined: RefCell::default(),
            reread_library: Arc::default(),
            hurry: Arc::default(),
            duty_changed_at: Cell::default(),
            duty_error: RefCell::default(),
            retry_waits: Cell::default(),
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

    /// The system message of a chat that starts now, for the model fixed in it. In
    /// Auto it names none: each turn goes to whichever is best then, and the message
    /// stays the same all the chat (the nodes' cache).
    fn system_for(&self, fixed: Option<&str>) -> String {
        chat::system_prompt(fixed, self.hardware().as_deref(), self.searches())
    }

    /// What the model is told of this PC, if the person lets it.
    fn hardware(&self) -> Option<String> {
        let status = self.status.borrow();
        self.tell_hardware.get().then(|| {
            let device = status.as_ref().map(|s| s.nodes.local.device.as_str());
            let gpu = device.filter(|d| !matches!(*d, "" | "cpu" | "unknown"));
            self.this_pc.get_or_init(Pc::read).describe(gpu)
        })
    }

    /// Whether the chat searches the web now: the switch of Settings, and never while
    /// the questions are limited to some PCs, which a search would leave.
    fn searches(&self) -> bool {
        self.search.get() && !scope::closed(self.level.borrow().shown())
    }

    /// Until the person moves the switch of Settings, the chat searches on Internet and
    /// not in Local mode, which promises to talk only to their network.
    fn search_by_mode(&self, window: &AppWindow, internet: bool) {
        if self.search_chosen.get() || self.search.get() == internet {
            return;
        }
        self.set_search(window, internet);
    }

    /// The chat searches the web or not from now on: the switch, and what follows from it.
    fn set_search(&self, window: &AppWindow, on: bool) {
        self.search.set(on);
        window.set_web_search(on);
        self.apply_level();
        self.update_system();
    }

    /// Gives the session who receives its questions, and what follows from that.
    fn apply_level(&self) {
        let (level, searches) = (self.level.borrow().shown(), self.searches());
        let mut session = self.session.borrow_mut();
        session.set_level(level);
        session.set_search(searches);
    }

    /// Saves `level` as who may answer the person. `false` if it already was.
    fn choose_level(&self, level: Level, orders: &mpsc::Sender<Order>) -> bool {
        let Some(number) = self.level.borrow_mut().choose(level) else {
            return false;
        };
        // One thread sends the orders, one at a time: they arrive as pressed.
        let _ = orders.send(Order::SetLevel(level, number));
        self.level_changed();
        true
    }

    /// The groups on are now `empty` or not. Followed only as that changes, so that a level
    /// chosen elsewhere stands; but with nobody in them, the first time too: the app may
    /// have closed before it said so, and no question would be answered.
    fn on_groups(&self, empty: bool, orders: &mpsc::Sender<Order>) {
        // Not noted while there is no level to change.
        if self.level.borrow().shown().is_none() {
            return;
        }
        let before = self.own_empty.replace(Some(empty));
        if before != Some(empty) && (empty || before.is_some()) {
            self.follow_list(empty, orders);
        }
    }

    /// With "only my groups" on, the level that goes with groups on that are now `empty` or
    /// not: a computer added may answer from then on.
    fn follow_list(&self, empty: bool, orders: &mpsc::Sender<Order>) {
        let (from, to) = match empty {
            true => (Level::MyPcs, Level::ThisPc),
            false => (Level::ThisPc, Level::MyPcs),
        };
        if self.level.borrow().shown() == Some(from) {
            self.choose_level(to, orders);
        }
    }

    /// The level changed from this window: all that depends on it, at once.
    fn level_changed(&self) {
        self.apply_level();
        self.update_system();
        self.read_duty();
    }

    /// Gives the session the system message for the chats that start from now on.
    fn update_system(&self) {
        let mut session = self.session.borrow_mut();
        let system = self.system_for(session.open().model.as_deref());
        session.set_system(system);
        session.set_hardware(self.hardware());
    }

    /// Whether the node may still be loading its model, so that a refusal for lack of
    /// room is waited out: the node is running and what it serves was just changed, or
    /// it says it is loading or switching, its API is not up yet, it has no status,
    /// the status says pieces are being taken, or the node was only just seen.
    fn warming(&self) -> bool {
        const FRESH: Duration = Duration::from_secs(120);
        // A stopped node is not loading anything: the refusal is final.
        let starting = self.switch_pending.get()
            || self.supervisor.borrow_mut().governance() != Governance::Stopped;
        let recent = |at: Instant| at.elapsed() < FRESH;
        starting
            && (self.duty_changed_at.get().is_some_and(recent)
                || !self.api_up.get()
                || self.status.borrow().as_ref().is_none_or(Status::loading)
                || self.node_seen.get().is_some_and(recent)
                // Last: it reads a file.
                || loading_phase(self.phase().as_ref()))
    }

    /// What the node says it is doing.
    fn phase(&self) -> Option<Startup> {
        read_startup(&self.identity())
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
        self.renew_loan();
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

    /// Tells the session which models see images, once the catalogue is known.
    fn read_sight(&self) {
        let library = self.library.borrow();
        if library.is_none() {
            return;
        }
        let sight = view::sight(library.as_ref(), self.status.borrow().as_ref());
        self.session.borrow_mut().set_sight(sight);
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
        // A node that stops sharing serves no loan: it ends, as with `stop`.
        if !on && matches!(result, Ok(Switch::Changed { .. })) {
            self.end_loan();
        }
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

    /// The person answered the question about a model: 1 download it, 2 only what it takes
    /// to ask it (over the network, or the file that is missing); anything else leaves the
    /// chat as it was.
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
                // Asked as it is once it is here.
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
                    session.cancel_model(&id);
                    drop(session);
                    self.forget_chat_orders();
                }
                // Asked on its own (sending, the poll): the chat keeps its model.
                None => {
                    if self.stop_takes_back() {
                        self.cancel_waiting();
                    }
                    *self.choose_when_ready.borrow_mut() = None;
                }
            },
        }
    }

    /// The model of the question about to be asked, of whatever chat; else the one
    /// chosen in the open chat. `None` is Auto.
    fn question_model(&self) -> Option<String> {
        let asked = {
            let session = self.session.borrow();
            match session.next_queued() {
                Some((_, model)) if !self.retry_waits.get() => model.map(str::to_string),
                _ => session.open().model.clone(),
            }
        };
        asked.or_else(|| self.auto_here())
    }

    /// What Auto is while only this PC may answer: a model it holds whole, or else the one
    /// it was lent to last, which it takes again. The network's, of which it may hold a
    /// part, would answer nothing.
    fn auto_here(&self) -> Option<String> {
        if self.level.borrow().shown() != Some(Level::ThisPc) {
            return None;
        }
        let duty = self.duty.borrow();
        let held = duty.allowed.as_ref()?;
        let last = last_lent(&self.identity());
        if held.is_empty() {
            return last.filter(|id| {
                view::library_model(self.library.borrow().as_ref(), id)
                    .is_some_and(|m| matches!(m.status.as_str(), "listo" | "en disco"))
            });
        }
        (last.filter(|id| held.contains(id))).or_else(|| held.first().cloned())
    }

    /// A question about to be sent in Auto names the model it waited for.
    fn note_auto_here(&self) {
        let here = self.auto_here();
        self.session.borrow_mut().set_auto_here(here);
    }

    /// As [`Self::question_model`], looking only at the questions of the open chat.
    fn screen_model(&self) -> Option<String> {
        if self.session.borrow().pending().is_empty() {
            self.session.borrow().open().model.clone()
        } else {
            self.question_model()
        }
    }

    /// The model that has to be waited for before asking (see `question_model`): a
    /// fixed one while it is not ready, or what Auto picks while this PC lacks what
    /// asking it takes.
    fn chat_waits(&self) -> Option<String> {
        let model = self.question_model();
        let library = self.library.borrow();
        // Held whole by PCs it may reach, it is asked at once.
        if self.answerable_now() {
            return None;
        }
        match model.as_deref() {
            Some(id) => (!view::chat_model_ready(library.as_ref(), &self.duty.borrow(), id))
                .then(|| id.to_string()),
            None => view::auto_wait(
                library.as_ref(),
                &self.duty.borrow(),
                self.status.borrow().as_ref(),
                || self.supervisor.borrow().download(),
            ),
        }
    }

    /// Orders what the chat needs of `id` (see `view::chat_model_step`): the question about
    /// a download. It never tells the node what to serve: that is `lend_for_question`.
    fn prepare_chat_model(&self, id: &str) {
        let auto = self.screen_model().is_none();
        let duty = self.duty.borrow().clone();
        let (step, ready) = {
            let library = self.library.borrow();
            let step = view::chat_model_step(library.as_ref(), &duty, id);
            (step, view::chat_model_ready(library.as_ref(), &duty, id))
        };
        // Auto does not ask about a model the node is bringing, nor keeps what it was
        // too soon to say: looked at again next poll.
        let bringing = || {
            step == view::ChatModelStep::Ask
                && view::node_fetching(
                    self.status.borrow().as_ref(),
                    self.downloads.borrow().as_ref(),
                    id,
                )
        };
        if auto && ((!ready && duty.may_be_getting(id)) || bringing()) {
            *self.chat_picked.borrow_mut() = None;
            return;
        }
        *self.chat_picked.borrow_mut() = Some(id.to_string());
        if matches!(step, view::ChatModelStep::Ask | view::ChatModelStep::File)
            && self.answered.borrow().as_deref() != Some(id)
        {
            let mut asking = self.asking.borrow_mut();
            if asking.as_ref().is_none_or(|(asked, _)| asked != id) {
                *asking = Some((id.to_string(), None));
            }
        }
        let later = step == view::ChatModelStep::Nothing && !ready;
        *self.choose_when_ready.borrow_mut() = later.then(|| id.to_string());
    }

    /// Whether a question, new or retried, is to be asked and waits for its model.
    fn question_waits(&self) -> bool {
        self.session.borrow().next_queued().is_some() || self.retry_waits.get()
    }

    /// Whether "Stop" takes back a question of the open chat that waits for its model.
    fn stop_takes_back(&self) -> bool {
        !self.session.borrow().pending().is_empty() || self.retry_waits.get()
    }

    /// Queues what was written in the open chat, and asks it if its turn and its model
    /// are there.
    fn send_question(&self, text: &str, now: u64) -> Option<(u64, Request)> {
        self.session.borrow_mut().queue_send(text, now);
        self.dispatch(now)
    }

    /// Asks the next question of the queues if its model is ready; else orders what
    /// it needs. A retried question that waits goes first.
    fn dispatch(&self, now: u64) -> Option<(u64, Request)> {
        if self.retry_waits.get() {
            return None;
        }
        self.session.borrow().next_queued()?;
        self.note_auto_here();
        match self.chat_waits() {
            Some(id) => {
                // Its orders, if nobody gave them yet (the chat came from disk).
                let here = !self.session.borrow().pending().is_empty();
                if here && self.chat_picked.borrow().as_deref() != Some(id.as_str()) {
                    self.prepare_chat_model(&id);
                }
                self.lend_for_question();
                None
            }
            None => self.session.borrow_mut().finish_waiting(now),
        }
    }

    /// Takes the loan a question needs, now that one is sent: looking at the selector takes
    /// nothing from the network, and an expired loan is taken again with no more ado.
    fn lend_for_question(&self) {
        if !self.question_waits() {
            return;
        }
        let Some(id) = self.question_model() else {
            return;
        };
        let step = view::chat_model_step(self.library.borrow().as_ref(), &self.duty.borrow(), &id);
        if step != view::ChatModelStep::Lend {
            return;
        }
        self.duty_changed_at.set(Some(Instant::now()));
        self.lend(&id);
        if !self.duty.borrow().serves(&id) {
            // It could not be written (the chat says why): nothing to wait for.
            self.cancel_waiting();
        }
    }

    /// "Retry": `Some` request to send now; a question whose model is not ready waits for it
    /// first, taking again a loan that expired.
    fn retry(&self, now: u64) -> Option<(u64, Request)> {
        if self.session.borrow().in_flight() {
            return None;
        }
        // Set before looking: what is waited for is the model of the retried question,
        // not that of a queued one.
        self.retry_waits.set(true);
        self.session.borrow_mut().note_retry();
        self.note_auto_here();
        match self.chat_waits() {
            Some(id) => {
                self.prepare_chat_model(&id);
                self.lend_for_question();
                None
            }
            None => {
                self.retry_waits.set(false);
                self.session.borrow_mut().retry(now)
            }
        }
    }

    /// The person chose `fixed` (`None` is Auto) in the chat's selector. It changes this
    /// chat only.
    fn choose_chat_model(&self, fixed: Option<String>) {
        let previous = self.session.borrow().open().model.clone();
        let system = self.system_for(fixed.as_deref());
        {
            let mut session = self.session.borrow_mut();
            session.set_system(system);
            session.set_model(fixed.clone());
        }
        // After `set_model`, which drops the wait.
        self.forget_chat_orders();
        if let Some(id) = &fixed {
            self.prepare_chat_model(id);
            // Cancelling the question goes back to what the chat had.
            if let Some(asking) = self.asking.borrow_mut().as_mut() {
                asking.1 = Some(previous);
            }
        } else if self.level.borrow().shown() != Some(Level::ThisPc)
            && previous.is_some()
            && previous == self.duty.borrow().loan.as_ref().map(|(id, _)| id.clone())
        {
            // The chat of the lent model goes back to Auto: the loan is over, once the
            // node finishes what it is answering. Another chat's choice leaves it alone.
            // With this PC alone to answer, Auto goes on with it (see `auto_here`).
            self.expire_loan();
        }
    }

    /// Reads, from the files the node reads, what this PC serves by the person's wish. A
    /// new pin answers the notice about the old one. `true` when what can be chosen in the
    /// chat may have changed.
    fn read_duty(&self) -> bool {
        let (governance, share, identity) = {
            let mut supervisor = self.supervisor.borrow_mut();
            (
                supervisor.governance(),
                supervisor.share(),
                supervisor.identity().to_path_buf(),
            )
        };
        let pinned = self.model();
        let phase = read_startup(&identity);
        let settling = settling(
            governance,
            self.node_seen.get().map(|seen| seen.elapsed()),
            phase.as_ref(),
        );
        let fetching = {
            let (status, downloads) = (self.status.borrow(), self.downloads.borrow());
            (self
                .library
                .borrow()
                .iter()
                .flat_map(|library| &library.models))
            .filter(|m| view::node_fetching(status.as_ref(), downloads.as_ref(), &m.id))
            .map(|m| m.id.clone())
            .collect()
        };
        if pinned.is_some() && unpinned_notice(&identity).is_some() {
            let _ = answer_unpinned(&identity);
        }
        let now = unix_now().as_secs();
        let loan = read_loan(&identity, now).map(|loan| (loan.id, loan.until - now));
        let lent = |loan: &Option<(String, u64)>| loan.as_ref().map(|(id, _)| id.clone());
        if lent(&self.duty.borrow().loan) != lent(&loan) {
            // The catalogue says what this PC serves.
            self.reread_library.store(true, Ordering::Release);
        }
        let can_lend = can_lend(governance, share);
        let loading = can_lend
            && loan.as_ref().is_some_and(|(id, _)| {
                let serves_it = view::library_model(self.library.borrow().as_ref(), id)
                    .is_some_and(|m| m.serving_here);
                let told = self.duty_changed_at.get().map(|at| at.elapsed());
                loan_loading(serves_it, phase.as_ref(), told)
            });
        // The same as what renews the loan: see `renews`.
        let in_use = loan
            .as_ref()
            .is_some_and(|(id, _)| self.session.borrow().writing_model() == Some(id.as_str()));
        let allowed = {
            let level = self.level.borrow().shown();
            let status = self.status.borrow();
            let own = status.as_ref().and_then(|status| status.own_scope.as_ref());
            own.zip(level)
                .filter(|(_, level)| scope::closed(Some(*level)))
                .map(|(own, level)| own.coverage(level).held().cloned().collect())
        };
        let duty = view::Duty {
            allowed,
            in_use,
            down: (!self.api_up.get()).then(|| {
                if governance == Governance::Stopped {
                    view::Down::Stopped
                } else {
                    view::Down::Silent
                }
            }),
            download: self.supervisor.borrow().download(),
            pinned,
            loan,
            can_lend,
            settling,
            fetching,
            loading,
            catalogue_overdue: (self.node_seen.get())
                .is_some_and(|seen| seen.elapsed() >= CATALOGUE_WAIT),
            just_ready: false,
        };
        // The seconds left of a loan change all the time.
        let steady = |d: &view::Duty| view::Duty {
            loan: d.loan.as_ref().map(|(id, _)| (id.clone(), 0)),
            ..d.clone()
        };
        let changed = steady(&self.duty.borrow()) != steady(&duty);
        *self.duty.borrow_mut() = duty;
        changed
    }

    /// Writes into the window the bands about what this PC serves, and the rows of its
    /// disk that say it.
    fn show_duty(&self, window: &AppWindow, models: &Models) {
        let duty = self.duty.borrow();
        let library = self.library.borrow();
        window.set_has_duty(duty.pinned.is_some() || duty.loan.is_some());
        window.set_duty_pinned(duty.pinned.is_some());
        let governance = self.supervisor.borrow_mut().governance();
        let ready = back_to_auto_ready(governance, self.api_up.get(), duty.pinned.is_some());
        window.set_can_back_to_auto(ready);
        let status = self.status.borrow();
        let now = view::Now {
            library: library.as_ref(),
            status: status.as_ref(),
            stopped: governance == Governance::Stopped && !self.api_up.get(),
            api_up: self.api_up.get(),
        };
        let phase = self.phase();
        // The node may say it is ready before it writes what it serves.
        let just_ready = matches!(phase, Some(Startup::Ready))
            && status.as_ref().is_some_and(|status| {
                let written = status.contribution.node_status_at;
                written.is_some_and(|at| ready_since(&self.identity(), at))
            });
        let settled = (status.as_ref()).filter(|_| just_ready).map(view::settled);
        let now = view::Now {
            status: settled.as_ref().or(status.as_ref()),
            ..now
        };
        let duty = view::Duty {
            just_ready,
            ..duty.clone()
        };
        window.set_this_pc_line(view::this_pc_line(now, &duty, phase.as_ref()).into());
        window.set_network_line(view::network_line(now, window.get_internet()).into());
        drop(status);
        window.set_duty_error(self.duty_error.borrow().as_str().into());
        let notice = unpinned_notice(&self.identity())
            .map_or_else(String::new, |id| view::unpinned_text(library.as_ref(), &id));
        window.set_unpinned_text(notice.into());
        window.set_can_pin_again(self.api_up.get());
        drop(library);
        models.show_duty(window, &duty);
    }

    fn identity(&self) -> PathBuf {
        self.supervisor.borrow().identity().to_path_buf()
    }

    /// A failure to change the loan: to the log and to the chat.
    fn loan_failed(&self, identity: &Path, e: anyhow::Error) {
        let why = format!("{e:#}");
        append_log(&beside(identity, LOG_FILE), &format!("the loan: {why}"));
        self.session.borrow_mut().set_notice(&failure(&why));
    }

    /// Lends this PC to `id`, or renews the loan.
    fn lend(&self, id: &str) {
        let identity = self.identity();
        if let Err(e) = lend(&identity, id, unix_now().as_secs()) {
            self.loan_failed(&identity, e);
        }
        self.read_duty();
    }

    fn end_loan(&self) {
        let identity = self.identity();
        if read_loan(&identity, unix_now().as_secs()).is_some() {
            self.duty_changed_at.set(Some(Instant::now()));
        }
        if let Err(e) = end_loan(&identity) {
            self.loan_failed(&identity, e);
        }
        self.read_duty();
    }

    /// The chat went back to Auto: the node sees the loan lapse, and finishes first.
    fn expire_loan(&self) {
        let identity = self.identity();
        self.duty_changed_at.set(Some(Instant::now()));
        if let Err(e) = expire_loan(&identity, unix_now().as_secs()) {
            self.loan_failed(&identity, e);
        }
        self.read_duty();
    }

    /// Keeps the loan alive while a question to its model is sent or answered.
    fn renew_loan(&self) {
        let now = unix_now().as_secs();
        let Some(lent) = read_loan(&self.identity(), now) else {
            return;
        };
        let (asked, busy) = {
            let session = self.session.borrow();
            let model = session.writing_model().map(str::to_string);
            (model, session.in_flight())
        };
        if renews(&lent, asked.as_deref(), busy, now) {
            self.lend(&lent.id);
        }
    }

    /// Draws the bar of the load `phase` tells of: on the startup screen, and under the
    /// chat if it waits for that model.
    fn show_loading(&self, window: &AppWindow, models: &Models, phase: Option<&Startup>) {
        let splash = phase.and_then(view::loading_progress);
        let (line, fraction) = splash.unwrap_or_default();
        window.set_startup_load(line.into());
        window.set_startup_fraction(fraction);
        models.show_loading(window, phase.and_then(|phase| self.chat_loading(phase)));
    }

    /// The bar of the load of the model the chat waits for; `None` if it waits for none
    /// or `phase` is of another.
    fn chat_loading(&self, phase: &Startup) -> Option<(String, f32)> {
        // Another PC answering: this one's load is not what is waited for.
        if self.answerable_now() {
            return None;
        }
        let model = if self.question_waits() {
            self.question_model()
        } else {
            let session = self.session.borrow();
            // Until the first word, the node may be loading what answers.
            if !session.busy() || session.wait().is_none() {
                return None;
            }
            session.writing_model().map(str::to_string)
        };
        let status = self.status.borrow();
        let library = self.library.borrow();
        // Auto with nothing chosen yet: whatever the node loads is what it will ask.
        let label = match view::chat_model_of(model.as_deref(), status.as_ref()) {
            Some(id) => Some(view::library_model(library.as_ref(), id)?.label.as_str()),
            None => None,
        };
        let model = match phase {
            Startup::Loading { model, .. } | Startup::Warming { model } => model.clone(),
            _ => return None,
        };
        view::loading_bar(phase, label).map(|fraction| (model, fraction))
    }

    /// Whether other PCs, or this one already, can answer what the chat asks: the load
    /// of this PC is then not what a question waits for.
    fn answerable_now(&self) -> bool {
        let model = self.question_model();
        let status = self.status.borrow();
        view::chat_model_of(model.as_deref(), status.as_ref()).is_some_and(|id| {
            let library = self.library.borrow();
            view::answerable(library.as_ref(), status.as_ref(), &self.duty.borrow(), id)
        })
    }

    /// The phase of a node that loads; a stopped one leaves its last behind.
    fn loading_now(&self, phase: Option<Startup>) -> Option<Startup> {
        let phase = phase?;
        let loads = matches!(phase, Startup::Loading { .. } | Startup::Warming { .. })
            && self.supervisor.borrow_mut().governance() != Governance::Stopped;
        loads.then_some(phase)
    }

    /// What the chat does while its model is not ready, and once it is. `true` when what
    /// it shows changed, with the question to ask now, if one was waiting.
    fn show_wait(&self, waiting: Option<&str>, now: u64) -> (bool, Option<(u64, Request)>) {
        let asked = self.question_waits();
        let another = asked && self.session.borrow().next_changes_model();
        self.note_auto_here();
        let mut session = self.session.borrow_mut();
        match waiting {
            // Nothing is being prepared until a question is sent.
            Some(id)
                if !asked
                    && (self.duty.borrow().may_be_getting(id)
                        || match view::chat_model_step(
                            self.library.borrow().as_ref(),
                            &self.duty.borrow(),
                            id,
                        ) {
                            view::ChatModelStep::Lend => true,
                            // Nobody was asked, or said no: nothing is on its way.
                            view::ChatModelStep::Ask | view::ChatModelStep::File => {
                                self.choose_when_ready.borrow().is_none()
                            }
                            _ => false,
                        }) =>
            {
                (session.clear_waiting_notice(), None)
            }
            Some(id) => {
                let library = self.library.borrow();
                let changed =
                    match view::waiting_text(library.as_ref(), &self.duty.borrow(), id, asked) {
                        Some(text) => session.set_waiting_text(text),
                        None => {
                            let progress = view::prepare_progress(library.as_ref(), id);
                            match view::next_model_text(library.as_ref(), id).filter(|_| another) {
                                Some(line) => session.set_waiting_text(
                                    format!("{line} {progress}").trim_end().to_string(),
                                ),
                                None => session.set_waiting_notice(&progress),
                            }
                        }
                    };
                let loads = view::prepare_loads(library.as_ref(), &self.duty.borrow(), id);
                let relabelled = session.set_waiting_loads(loads);
                (changed || relabelled, None)
            }
            // The retried question goes before the queue.
            None if self.retry_waits.get() => (session.clear_waiting_notice(), None),
            None => (session.is_waiting(), session.finish_waiting(now)),
        }
    }

    /// Drops what waits for a model that does not need it any more; `true` when a
    /// question left the window.
    fn settle_waits(&self) -> bool {
        let library = self.library.borrow();
        let duty = self.duty.borrow();
        let ready = (self.choose_when_ready.borrow().as_deref())
            .is_some_and(|id| view::chat_model_ready(library.as_ref(), &duty, id));
        if ready {
            *self.choose_when_ready.borrow_mut() = None;
        }
        let answered = self.asking.borrow().as_ref().is_some_and(|(id, _)| {
            !matches!(
                view::chat_model_step(library.as_ref(), &duty, id),
                view::ChatModelStep::Ask | view::ChatModelStep::File
            )
        });
        if answered {
            let closed = self.asking.borrow_mut().take();
            if let Some((id, _)) = closed.filter(|(id, _)| duty.may_be_getting(id)) {
                *self.chat_picked.borrow_mut() = None;
                *self.choose_when_ready.borrow_mut() = Some(id);
            }
        }
        answered
    }

    /// The person wants this PC back in Auto. `true` when it was done here, with no order.
    fn back_to_auto(&self, orders: &mpsc::Sender<Order>) -> bool {
        if self.duty.borrow().pinned.is_none() {
            self.give_question_back();
            self.chat_to_auto();
            self.end_loan();
            return true;
        }
        let governance = self.supervisor.borrow_mut().governance();
        if !back_to_auto_ready(governance, self.api_up.get(), true) {
            return false;
        }
        self.give_question_back();
        if governance != Governance::Stopped || self.api_up.get() {
            let _ = orders.send(Order::Choose("auto".into()));
            self.chat_to_auto();
            return false;
        }
        self.chat_to_auto();
        // Nobody to ask: the file the node will read is written here.
        let identity = self.identity();
        match write_atomic(&beside(&identity, MODEL_FILE), "") {
            Ok(()) => {
                self.duty_error.borrow_mut().clear();
                self.duty_changed_at.set(Some(Instant::now()));
                self.end_loan();
            }
            Err(e) => *self.duty_error.borrow_mut() = failure(&format!("{e:#}")),
        }
        true
    }

    /// The open chat asks on Auto again, as its selector says.
    fn chat_to_auto(&self) {
        if self.session.borrow().open().model.is_some() {
            self.choose_chat_model(None);
        }
    }

    /// The person is only asked about a download for the chat on screen. If the next
    /// question is of another one and needs a download nobody is bringing, its queue
    /// waits for "Continue", so that the others go on.
    fn hold_unopened(&self) {
        if self.retry_waits.get() {
            return;
        }
        let chat = {
            let session = self.session.borrow();
            match session.next_queued() {
                Some((chat, _)) if chat != session.open().id => chat,
                _ => return,
            }
        };
        let Some(id) = self.chat_waits() else {
            return;
        };
        let step = view::chat_model_step(self.library.borrow().as_ref(), &self.duty.borrow(), &id);
        let coming = self.duty.borrow().may_be_getting(&id)
            || self.ordered.borrow().as_deref() == Some(id.as_str())
            || view::node_fetching(
                self.status.borrow().as_ref(),
                self.downloads.borrow().as_ref(),
                &id,
            );
        if matches!(step, view::ChatModelStep::Ask | view::ChatModelStep::File) && !coming {
            self.session.borrow_mut().pause(chat);
        }
    }

    /// One pass of the poll over what waits in the chat, `on_screen` if the chat is the
    /// page shown: whether what it shows changed, and the requests to send now.
    fn chat_pass(&self, on_screen: bool, now: u64) -> (bool, Vec<(u64, Request)>) {
        let (mut chat_changed, mut due) = (false, Vec::new());
        // A question waiting for a model this PC is to serve: its loan is taken.
        self.lend_for_question();
        self.hold_unopened();
        let waiting = self.chat_waits();
        let fixed = self.screen_model();
        // A question waits in the chat on screen for a model that is not ready (the chat was
        // reopened, or the app restarted, so nobody chose it from the selector): its orders
        // are given now. A chat nobody is asking never overrules the model the node serves.
        // Once the model is not pending any more the memory of it goes, so a later return
        // to this chat (the node may serve another model by then) gives them again.
        let question = !self.session.borrow().pending().is_empty();
        let pending = waiting.clone().filter(|_| on_screen && question);
        match pending.as_deref() {
            Some(id) if self.chat_picked.borrow().as_deref() != Some(id) => {
                self.prepare_chat_model(id);
                chat_changed = true;
            }
            Some(_) => {}
            None => *self.chat_picked.borrow_mut() = None,
        }
        // The download the chat asked for is done: its orders go on, if this chat is
        // still the one that asked.
        let choose = self.choose_when_ready.borrow().clone();
        if let Some(id) = choose {
            let step =
                view::chat_model_step(self.library.borrow().as_ref(), &self.duty.borrow(), &id);
            let same_chat = fixed.as_deref() == Some(id.as_str());
            let answered = self.answered.borrow().as_deref() == Some(id.as_str());
            match view::follow_up(step, same_chat, answered) {
                view::FollowUp::Ask => {
                    // The layers it waited for are there now.
                    self.asking.borrow_mut().get_or_insert((id, None));
                    chat_changed = true;
                }
                view::FollowUp::Drop => *self.choose_when_ready.borrow_mut() = None,
                view::FollowUp::Wait => {}
            }
        }
        // A long answer must not lose its model half way.
        if self.session.borrow().in_flight() {
            self.renew_loan();
        }
        let (shown, sent) = self.show_wait(waiting.as_deref(), now);
        chat_changed |= shown;
        chat_changed |= self.settle_waits();
        due.extend(sent);
        if waiting.is_none() && self.retry_waits.replace(false) {
            let again = self.session.borrow_mut().retry(now);
            chat_changed |= again.is_some();
            due.extend(again);
        }
        // The wait for a node that is switching does not use up the chat's patience.
        if self.session.borrow().in_flight() && matches!(self.phase(), Some(Startup::Switching)) {
            self.session.borrow_mut().hold_patience();
        }
        due.extend(self.session.borrow_mut().due_retry(now));
        (chat_changed, due)
    }

    /// A reading of the downloads: the one ordered may have ended.
    fn on_downloads(&self, downloads: Option<Downloads>) {
        let ended = downloads.as_ref().and_then(|downloads| {
            let id = downloads.last.id.as_deref()?;
            let ours = self.ordered.borrow().as_deref() == Some(id);
            let ended = matches!(downloads.last.state.as_str(), "ready" | "failed");
            (ours && ended).then(|| (id.to_string(), downloads.last.state == "failed"))
        });
        *self.downloads.borrow_mut() = downloads;
        if let Some((id, failed)) = ended {
            *self.ordered.borrow_mut() = None;
            if failed {
                self.download_failed(&id, "the download failed");
            }
        }
    }

    /// The API answered an order: whether it took it.
    fn on_ordered(&self, order: &Order, done: Result<(), &str>) {
        let (Order::Download(id) | Order::DownloadClient(id)) = order else {
            return;
        };
        match done {
            Ok(()) => *self.ordered.borrow_mut() = Some(id.clone()),
            Err(why) => self.download_failed(id, why),
        }
    }

    /// The download of `id` did not happen: if the chat accepted it, its question
    /// stops waiting, and the person can try again.
    fn download_failed(&self, id: &str, why: &str) {
        if self.answered.borrow().as_deref() != Some(id) {
            return;
        }
        if self.stop_takes_back() {
            self.cancel_waiting();
        }
        self.forget_chat_orders();
        self.session.borrow_mut().set_notice(&failure(why));
    }

    /// The person will not wait, or what it waited for will not come: the queued
    /// question goes back to the field and nothing is asked for on its behalf.
    fn give_question_back(&self) {
        self.cancel_waiting();
        self.forget_chat_orders();
    }

    /// Takes back what is really waiting: the retried question, which goes before the
    /// queues and is only dropped, else the next one of the queues.
    fn cancel_waiting(&self) {
        if self.retry_waits.replace(false) {
            self.session.borrow_mut().clear_waiting_notice();
        } else {
            self.session.borrow_mut().cancel_waiting();
        }
    }

    /// Another chat is open: what the last one ordered for its model is not this one's to do.
    fn forget_chat_orders(&self) {
        *self.asking.borrow_mut() = None;
        *self.answered.borrow_mut() = None;
        *self.choose_when_ready.borrow_mut() = None;
        *self.chat_picked.borrow_mut() = None;
        self.retry_waits.set(false);
    }

    /// Another chat is about to open: a download still asked about in this one holds
    /// only its own questions, not those of every chat.
    fn leave_chat(&self) {
        if let Some((id, _)) = self.asking.borrow().as_ref() {
            self.session.borrow_mut().hold_for(id);
        }
    }

    /// "Stop": ends the answer of the open chat and pauses its queue, or takes back
    /// its question that waits for the model.
    fn stop_chat(&self, now: u64) {
        // Only the retried question is taken back: the queued ones stay where they are.
        if self.retry_waits.get() {
            self.forget_chat_orders();
            self.session.borrow_mut().pause_open();
            return;
        }
        if self.stop_takes_back() {
            self.forget_chat_orders();
        }
        self.session.borrow_mut().stop(now);
    }

    /// Writes into the window the chats, the open chat and its model selector.
    fn show_chat(&self, window: &AppWindow, models: &Models) {
        let now = unix_now().as_secs();
        // A queued question that was dropped goes back to the text field. The chat takes
        // it from there and empties it, once it is on screen: until then it stays.
        if let Some(mut text) = self.session.borrow_mut().take_discarded() {
            let uncollected = window.get_chat_restore();
            if !uncollected.is_empty() {
                text = format!("{uncollected}\n{text}");
            }
            window.set_chat_restore(text.into());
        }
        window.set_chat_queued(self.stop_takes_back());
        let session = self.session.borrow();
        let library = self.library.borrow();
        models.show_chat(
            window,
            &session,
            self.status.borrow().as_ref(),
            library.as_ref(),
            now,
            &self.duty.borrow(),
        );
        let fixed = session.open().model.clone().or_else(|| self.auto_here());
        models.show_level(
            window,
            &self.level.borrow(),
            self.status.borrow().as_ref(),
            library.as_ref(),
            &self.duty.borrow(),
            Draft {
                fixed: fixed.as_deref(),
                pictured: session.pictured(),
            },
        );
        // The question stands while its chat is open and the model still needs it.
        let question = (self.asking.borrow().as_ref())
            .filter(|(id, _)| {
                let open = session.open();
                open.model.as_ref().is_none_or(|fixed| fixed == id)
                    || (session.next_queued()).is_some_and(|(chat, model)| {
                        chat == open.id && model.is_none_or(|model| model == id.as_str())
                    })
            })
            .and_then(|(id, _)| view::download_question(library.as_ref(), &self.duty.borrow(), id));
        models.show_question(window, question);
    }

    /// The session changed: if no answer counts any more the thread that may still be
    /// reading one is stopped, and the window shows the result. An answer that still
    /// counts keeps its thread: cancelling it would leave the input blocked forever.
    fn chat_changed(&self, window: &AppWindow, models: &Models) {
        if !self.session.borrow().in_flight() {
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
        self.show_startup_of(window, self.phase());
    }

    /// As [`Self::show_startup`], with what the node says already read.
    fn show_startup_of(&self, window: &AppWindow, phase: Option<Startup>) {
        if self.splash.borrow().is_none() {
            window.set_startup_visible(false);
            return;
        }
        let governance = self.supervisor.borrow_mut().governance();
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
        let labels = [
            tr("Starting"),
            tr("Looking for nodes"),
            tr("Loading the model"),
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
        // Of the first step of the model, for both: its name, or why none is loaded.
        rows[2].note = view.note.or(view.model).unwrap_or_default().into();
        window.set_startup_rows(ModelRc::new(VecModel::from(rows)));
        window.set_startup_problem(view.problem.unwrap_or_default().into());
        window.set_startup_stopped(view.stopped);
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
        // A stopped node serves nobody, and would not keep the loan on its next start.
        self.end_loan();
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
    fn first_choice(&self, internet: bool, download: Option<bool>, no_start: bool) -> bool {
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
        window
            .global::<ChatModelState>()
            .set_can_start(view.can_start);
        window.set_can_stop(view.can_stop);
        window.set_read_only(view.read_only);
        window.set_notice(view.notice.into());
        let internet = self.supervisor.borrow().mode() == Mode::Internet;
        window.set_internet(internet);
        // A node opened elsewhere may be in another mode than the saved one.
        self.search_by_mode(window, internet && governance != Governance::Foreign);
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
        let offline = offline_notice(window.get_internet(), self.node_facts.get());
        window.set_offline_notice(offline.as_str().into());
        window.set_reach_notice(reach.text().into());
        window.set_reach_checking(reach == Reach::Checking);
        window.set_reach_open(reach == Reach::Open);
        self.show_upgrade(window, governance);
        if !self.api_up.get() || self.agents.borrow().is_none() {
            window.set_require_key_known(false);
        }
    }

    /// The model to ask about now: only of a node this app started, which is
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
            &self.upgrade_declined.borrow(),
            supervisor.download(),
        )
        .map(str::to_string)
    }

    /// Shows the question about a model, by the name the library gives it, with what
    /// is left to download of it.
    fn show_upgrade(&self, window: &AppWindow, governance: Governance) {
        let asked = self.upgrade_to_ask(governance);
        let library = self.library.borrow();
        let model = asked
            .as_deref()
            .and_then(|id| view::library_model(library.as_ref(), id));
        let label = model.map_or(asked.as_deref(), |m| Some(m.label.as_str()));
        // The whole of what is left: the node fetches its layers too, though it may
        // take only part of the model.
        let size = model
            .filter(|m| m.total.bytes > m.downloaded.bytes)
            .map(view::missing_size);
        window.set_upgrade_model(label.unwrap_or_default().into());
        window.set_upgrade_size(size.unwrap_or_default().into());
        *self.upgrade_asked.borrow_mut() = asked;
    }

    /// The person answered the question about a model: a yes is read by the node, a
    /// "not now" is kept by this app until it closes.
    fn answer_upgrade(&self, window: &AppWindow, yes: bool, log: &Path) {
        let Some(id) = self.upgrade_asked.borrow().clone() else {
            return;
        };
        let identity = self.supervisor.borrow().identity().to_path_buf();
        if !yes {
            self.upgrade_declined.borrow_mut().insert(id);
        } else if let Err(e) = write_atomic(&beside(&identity, UPGRADE_FILE), &id) {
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
                models.show_summary(window, Some(status));
                models.show_computers(window, Some(status));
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
        self.session.borrow_mut().save_in_flight();
        self.cancel_answer();
        self.tray.borrow_mut().take();
        // Before the node stops, and also when it is not ours to stop.
        self.end_loan();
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
    background: bool,
    page: Option<&str>,
    api_http: &'static str,
    instance_addr: &'static str,
) -> anyhow::Result<()> {
    let app_exe = std::env::current_exe()?;
    // The pages opened from the chat in earlier runs.
    preview::clean();
    // Before anything says a word: `IAMULE_LANG` wins over the saved choice.
    let language = read_language(&beside(identity, LANGUAGE_FILE));
    let code = i18n::apply(&language, std::env::var("IAMULE_LANG").ok().as_deref());
    let session = {
        let store = ChatStore::beside(identity);
        store.close_to_others();
        ChatSession::new(store, unix_now().as_millis() as u64)
    };
    let state = Rc::new(State::new(
        supervisor(identity, &app_exe, api_http),
        session,
    ));

    let log = beside(identity, LOG_FILE);
    // Before anything reads the pin or starts a child.
    match release_old_pin(identity) {
        Ok(Some(id)) => append_log(&log, &format!("back to Auto: this PC was pinned to {id}")),
        Ok(None) => {}
        Err(e) => append_log(&log, &format!("could not go back to Auto: {e:#}")),
    }
    state.read_duty();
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
    let downloading = state.reread_library.clone();
    let poll_downloading = downloading.clone();
    // Set by a change of language or of loan: the next poll reads the catalogue again.
    let reread_library = downloading.clone();
    let status_tx = polled.clone();
    let status_agent = client::agent();
    let agent = client::agent();
    let mut round = 0u32;
    let mut was_up = false;
    client::poll(
        POLL,
        state.hurry.clone(),
        move || {
            let asked = Instant::now();
            let fetch = client::fetch(&status_agent, api_http, &local_token());
            let up = matches!(fetch, Fetch::Ok(_));
            status_tx
                .send(FromApi::Status(asked, fetch))
                .ok()
                .map(|()| up)
        },
        move |up| {
            if up
                && polled
                    .send(FromApi::Agents(read_agents(&agent, api_http)))
                    .is_err()
            {
                return false;
            }
            // Cheap (memory and a small file), so it is read on every round.
            let transfers = up.then(|| client::downloads(&agent, api_http)).flatten();
            let transferring = transfers.as_ref().is_some_and(|t| t.active);
            if polled.send(FromApi::Downloads(transfers)).is_err() {
                return false;
            }
            // Changes seldom: an order of this window and opening the page that shows
            // it read it at once.
            if !up || !was_up || round.is_multiple_of(LIBRARY_EVERY) {
                let own = up
                    .then(|| client::own_peers(&agent, api_http, &local_token()))
                    .flatten();
                if polled.send(FromApi::OwnPeers(own)).is_err() {
                    return false;
                }
            }
            was_up = up;
            if !up
                || poll_downloading.load(Ordering::Acquire)
                || round.is_multiple_of(LIBRARY_EVERY)
            {
                let library = up.then(|| client::library(&agent, api_http)).flatten();
                let running = library.as_ref().is_some_and(|l| l.download.running);
                // The catalogue is read faster while something is being fetched, by
                // an order of the app or by the node.
                poll_downloading.store(running || transferring, Ordering::Release);
                if polled.send(FromApi::Library(library)).is_err() {
                    return false;
                }
            }
            round = round.wrapping_add(1);
            true
        },
    );
    // The orders of the person run here, never on the interface thread: a request
    // that waits for the API would freeze the window.
    let (orders_tx, orders) = mpsc::channel::<Order>();
    let orders_feedback = from_api_tx.clone();
    std::thread::spawn(move || {
        let agent = client::agent();
        // Sends an order and reads again what it changed; `false`: the window is gone.
        let carry = move |order: Order| {
            let done = client::send(&agent, api_http, &order, &local_token());
            let for_the_models = order.is_for_the_models();
            let for_the_scope = order.is_for_the_scope();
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
            } else if for_the_scope {
                FromApi::OwnPeers(client::own_peers(&agent, api_http, &local_token()))
            } else {
                FromApi::Agents(read_agents(&agent, api_http))
            };
            sent.is_ok() && orders_feedback.send(reread).is_ok()
        };
        while let Ok(order) = orders.recv() {
            // It waits for another PC: turning a group off must not wait for it.
            if matches!(order, Order::AddPeer { .. }) {
                let carry = carry.clone();
                std::thread::spawn(move || carry(order));
            } else if !carry(order) {
                break;
            }
        }
    });

    let window = AppWindow::new()?;
    // Slint may pick the system language when the first window is created, over what
    // `apply` selected: select it again.
    i18n::select(code);
    window.set_theme(read_theme(&beside(identity, THEME_FILE)).into());
    season::dress(&window);
    show_languages(&window, &language);
    window.set_keep_in_tray(read_tray(&beside(identity, TRAY_FILE)));
    let tell_hardware = read_on(&beside(identity, HARDWARE_FILE));
    window.set_tell_hardware(tell_hardware);
    state.tell_hardware.set(tell_hardware);
    let chosen = read_search(&beside(identity, SEARCH_FILE));
    state.search_chosen.set(chosen.is_some());
    // Not chosen: `refresh` sets it from the mode.
    let web_search = chosen.unwrap_or(false);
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
    // The calls held for the person have a thread of their own: the API denies
    // them when nobody looks, so nothing else may hold the poll back. It ends
    // when the prompt, which holds the sender, is dropped.
    let (replies_tx, replies) = mpsc::channel();
    let prompt = Prompt::new(replies_tx, Box::new(pick_agent_folder));
    prompt.set_theme(&window.get_theme());
    let asked = from_api_tx.clone();
    std::thread::spawn(move || {
        questions::link(replies, api_http, local_token, |event| {
            asked.send(FromApi::Questions(event)).is_ok()
        });
    });
    let models = Rc::new(Models::attach(&window, api_http));
    state.show_chat(&window, &models);
    models.show_summary(&window, None);
    models.show_computers(&window, None);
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
            let download =
                welcome_download(internet, download, window.get_welcome_download_touched());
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
                window.set_confirm_starts_downloads(false);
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
                window.set_confirm_starts_downloads(
                    state.supervisor.borrow().internet_starts_downloads(),
                );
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
        let chat_tx = chat_tx.clone();
        move |text| {
            let Some(window) = weak.upgrade() else { return };
            let now = unix_now().as_secs();
            // A loan may have just expired.
            state.read_duty();
            if let Some((generation, request)) = state.send_question(&text, now) {
                state.ask(generation, request, &chat_tx, api_http);
            }
            state.show_chat(&window, &models);
        }
    });
    window.on_chat_continue({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        let chat_tx = chat_tx.clone();
        move || {
            let Some(window) = weak.upgrade() else { return };
            state.read_duty();
            state.session.borrow_mut().resume();
            if let Some((generation, request)) = state.dispatch(unix_now().as_secs()) {
                state.ask(generation, request, &chat_tx, api_http);
            }
            state.show_chat(&window, &models);
        }
    });
    window.on_chat_queue_editing({
        let state = state.clone();
        move |id| state.session.borrow_mut().set_editing(id.parse().ok())
    });
    window.on_chat_queue_edit({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |id, text| {
            if let Ok(id) = id.parse() {
                state.session.borrow_mut().edit_queued(id, &text);
            }
            if let Some(window) = weak.upgrade() {
                state.show_chat(&window, &models);
            }
        }
    });
    window.on_chat_queue_remove({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |id| {
            if let Ok(id) = id.parse() {
                state.session.borrow_mut().remove_queued(id);
            }
            if let Some(window) = weak.upgrade() {
                state.show_chat(&window, &models);
            }
        }
    });
    window.on_chat_retry({
        let (state, weak, models, chat_tx) =
            (state.clone(), weak.clone(), models.clone(), chat_tx.clone());
        move || {
            let Some(window) = weak.upgrade() else { return };
            state.read_duty();
            let again = state.retry(unix_now().as_secs());
            if let Some((generation, request)) = again {
                state.ask(generation, request, &chat_tx, api_http);
            }
            state.show_chat(&window, &models);
        }
    });
    // As the folder dialog: it has no parent window, so clicks reach these again while it
    // is open.
    let chat_dialog = Rc::new(Cell::new(false));
    // Where the person says to save a file, proposing the name the app makes.
    let ask_path = {
        let picking = chat_dialog.clone();
        Rc::new(move |name: String| {
            if picking.replace(true) {
                return None;
            }
            let path = rfd::FileDialog::new().set_file_name(name).save_file();
            picking.set(false);
            path
        })
    };
    // Saves `text` there.
    let save_as = {
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        let ask_path = ask_path.clone();
        Rc::new(move |name: String, text: &str| {
            if let Some(path) = ask_path(name)
                && let Err(why) = export::write(&path, text)
                && let Some(window) = weak.upgrade()
            {
                state.session.borrow_mut().set_notice(&why);
                state.show_chat(&window, &models);
            }
        })
    };
    window.on_chat_save_block({
        let (state, save_as) = (state.clone(), save_as.clone());
        move |number, lang, text| {
            let title = state.session.borrow().open().title.clone();
            save_as(export::block_name(&title, number as usize, &lang), &text);
        }
    });
    window.on_chat_save_answer({
        let state = state.clone();
        move |text| {
            let title = state.session.borrow().open().title.clone();
            save_as(export::answer_name(&title, "md"), &text);
        }
    });
    window.on_chat_save_pdf({
        let (state, failed) = (state.clone(), chat_tx.clone());
        move |text| {
            let title = state.session.borrow().open().title.clone();
            let Some(path) = ask_path(export::answer_name(&title, "pdf")) else {
                return;
            };
            // Reading the fonts of the PC takes a while: never on this thread.
            let failed = failed.clone();
            std::thread::spawn(move || {
                let made = pdf::guarded(|| {
                    let (bytes, lost) = pdf::render(&markdown::blocks(&text), &title)?;
                    export::write(&path, bytes)?;
                    // Saved, but not whole: it is said in the same place.
                    lost.map_or(Ok(()), Err)
                });
                if let Err(why) = made {
                    let _ = failed.send(FromApi::PdfFailed(why));
                }
            });
        }
    });
    window.on_chat_open_block({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |lang, text| {
            let opened = preview::open(&text, lang.eq_ignore_ascii_case("svg"));
            if let (Err(why), Some(window)) = (opened, weak.upgrade()) {
                state.session.borrow_mut().set_notice(&why);
                state.show_chat(&window, &models);
            }
        }
    });
    // Reads files on a thread of its own and attaches them to the open chat.
    let read_files = {
        let (state, models) = (state.clone(), models.clone());
        let read = chat_tx.clone();
        let app_exe = app_exe.clone();
        Rc::new(move |window: &AppWindow, paths: Vec<PathBuf>| {
            state.read_sight();
            state.session.borrow_mut().set_reading(true);
            state.show_chat(window, &models);
            let readers = {
                let session = state.session.borrow();
                let sight = session.sight();
                Readers {
                    pdf: PdfReader::new(app_exe.clone()),
                    media: MediaReader::new(node_exe(&app_exe)),
                    sees: sight.sees(session.open().model.as_deref()),
                    seeing: sight.names.clone(),
                    listed: sight.listed,
                    used: attach::images_of(session.attached()),
                }
            };
            let cancel = Arc::new(AtomicBool::new(false));
            *state.cancel_reading.borrow_mut() = cancel.clone();
            // A big or strange file takes a while: never on this thread.
            let read = read.clone();
            std::thread::spawn(move || {
                let progress = read.clone();
                let files = attach::read_picked(&paths, &readers, &cancel, &mut |text| {
                    let _ = progress.send(FromApi::Reading(text));
                });
                let _ = read.send(FromApi::Attached(files));
            });
        })
    };
    // Picks files of one kind, or of any.
    let pick_files = {
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        let picking = chat_dialog.clone();
        let read_files = read_files.clone();
        Rc::new(move |only: Option<Kind>| {
            let Some(window) = weak.upgrade() else {
                return;
            };
            if !may_read(&state, &window, &models) || picking.replace(true) {
                return;
            }
            let dialog = rfd::FileDialog::new().set_title(tr("Attach files"));
            let text = [&TEXT_EXTENSIONS[..], &["pdf"]].concat();
            let images = &media::IMAGE_EXTENSIONS[..];
            let audio = &media::AUDIO_EXTENSIONS[..];
            let video = &media::VIDEO_EXTENSIONS[..];
            let dialog = match only {
                Some(Kind::Image) => dialog.add_filter(tr("Images"), images),
                Some(Kind::Audio) => dialog.add_filter(tr("Audio"), audio),
                Some(Kind::Video) => dialog.add_filter(tr("Video"), video),
                _ => dialog
                    .add_filter(
                        tr("All files that can be attached"),
                        &[text.as_slice(), images, audio, video].concat(),
                    )
                    .add_filter(tr("Text, code and PDF files"), &text)
                    .add_filter(tr("Images"), images)
                    .add_filter(tr("Audio"), audio)
                    .add_filter(tr("Video"), video),
            };
            let picked = dialog.pick_files();
            picking.set(false);
            if let Some(paths) = picked {
                read_files(&window, paths);
            }
        })
    };
    window.on_chat_attach({
        let pick_files = pick_files.clone();
        move || pick_files(None)
    });
    window
        .global::<ChatModelState>()
        .on_attach_only(move |kind| {
            pick_files(Some(if kind == 1 { Kind::Image } else { Kind::Audio }))
        });
    window.global::<ChatModelState>().on_cancel_reading({
        let state = state.clone();
        move || state.cancel_reading.borrow().store(true, Ordering::Relaxed)
    });
    // Files dropped on the window are attached as the ones picked with the button.
    let drops = Rc::new(RefCell::new(Drops::default()));
    let on_drop_end = {
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        let picking = chat_dialog.clone();
        let drops = drops.clone();
        Rc::new(move || {
            if let Some(window) = weak.upgrade() {
                let picking = picking.get();
                attach_dropped(&state, &window, &models, &drops, picking, |w, paths| {
                    read_files(w, paths)
                });
            }
        })
    };
    window.window().on_winit_window_event({
        let weak = weak.clone();
        move |_, event| {
            if let Some(window) = weak.upgrade()
                && on_drag(&drops, &window, event)
            {
                // One event per file: wait for the rest of the drop.
                let on_drop_end = on_drop_end.clone();
                slint::Timer::single_shot(DROP_SETTLE, move || on_drop_end());
            }
            EventResult::Propagate
        }
    });
    window.on_chat_detach({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |at| {
            state.session.borrow_mut().detach(at as usize);
            if let Some(window) = weak.upgrade() {
                state.show_chat(&window, &models);
            }
        }
    });
    window.on_chat_detach_failed({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |message, at| {
            state
                .session
                .borrow_mut()
                .detach_from_failed(message as usize, at as usize);
            if let Some(window) = weak.upgrade() {
                state.show_chat(&window, &models);
            }
        }
    });
    window.on_chat_stop({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move || {
            state.stop_chat(unix_now().as_secs());
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_chat_new({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move || {
            let now_ms = unix_now().as_millis() as u64;
            state.leave_chat();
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
                if state.session.borrow().open().id != id {
                    state.leave_chat();
                }
                state.session.borrow_mut().select(id);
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
            let mut open = false;
            let deleted = match id.parse() {
                Ok(id) => {
                    open = state.session.borrow().open().id == id;
                    if state.session.borrow().reading_chat() == Some(id) {
                        state.cancel_reading.borrow().store(true, Ordering::Relaxed);
                    }
                    state.session.borrow_mut().delete(id, now_ms)
                }
                Err(_) => Ok(()),
            };
            // What was ordered for the open chat stays if another one is deleted.
            if open {
                state.forget_chat_orders();
            }
            if let Err(why) = deleted {
                state.session.borrow_mut().set_notice(&failure(&why));
            }
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    // What changes the pin or the loan is shown at once, without waiting for the poll.
    let duty_changed = {
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move || {
            if let Some(window) = weak.upgrade() {
                state.read_duty();
                state.show_duty(&window, &models);
            }
        }
    };
    window.on_model_pin({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::Choose(id.to_string()));
        }
    });
    window.on_back_to_auto({
        let (state, orders) = (state.clone(), orders_tx.clone());
        let (duty_changed, weak, models) = (duty_changed.clone(), weak.clone(), models.clone());
        move || {
            if state.back_to_auto(&orders) {
                duty_changed();
            }
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.on_pin_again({
        let (state, orders) = (state.clone(), orders_tx.clone());
        move || {
            // Answered once the pin is saved (`read_duty`): a failed order keeps the notice.
            if let Some(id) = unpinned_notice(&state.identity()) {
                let _ = orders.send(Order::Choose(id));
            }
        }
    });
    window.on_unpinned_seen({
        let (state, duty_changed) = (state.clone(), duty_changed.clone());
        move || {
            let identity = state.identity();
            if let Err(e) = answer_unpinned(&identity) {
                append_log(&beside(&identity, LOG_FILE), &format!("the notice: {e:#}"));
            }
            duty_changed();
        }
    });
    window.on_chat_model_chosen({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        move |index| {
            // The selector shows labels with the state; the model is its id.
            let id = models.chat_model_id(index);
            state.read_duty();
            state.choose_chat_model((id != "auto").then_some(id));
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
    window.on_agent_brake_chosen({
        let orders = orders_tx.clone();
        move |id, brake| {
            let _ = orders.send(Order::SetBrake {
                id: id.to_string(),
                brake,
            });
        }
    });
    window.on_agent_folder_removed({
        let orders = orders_tx.clone();
        move |id, folder| {
            let _ = orders.send(Order::RemoveFolder {
                id: id.to_string(),
                folder: folder.to_string(),
            });
        }
    });
    window.on_download_resume({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::Resume(id.to_string()));
        }
    });
    window.on_model_download({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::Download(id.to_string()));
        }
    });
    window.on_model_delete({
        let orders = orders_tx.clone();
        move |id| {
            let _ = orders.send(Order::Delete(id.to_string()));
        }
    });
    window.global::<OwnPcs>().on_level_chosen({
        let (state, weak, models) = (state.clone(), weak.clone(), models.clone());
        let orders = orders_tx.clone();
        move |index| {
            let Some(level) = scope::level_at(index) else {
                return;
            };
            if !state.choose_level(level, &orders) {
                return;
            }
            if let Some(window) = weak.upgrade() {
                state.chat_changed(&window, &models);
            }
        }
    });
    window.global::<OwnPcs>().on_add({
        let orders = orders_tx.clone();
        let weak = window.as_weak();
        move |group, id, name| {
            let Ok(group) = group.parse() else {
                return;
            };
            let sent = orders.send(Order::AddPeer {
                id: id.trim().to_string(),
                name: name.trim().to_string(),
                group,
            });
            if let (Ok(()), Some(window)) = (sent, weak.upgrade()) {
                window.global::<OwnPcs>().set_adding_now(true);
            }
        }
    });
    window.global::<OwnPcs>().on_invite({
        let orders = orders_tx.clone();
        move |group| {
            if let Ok(group) = group.parse() {
                let _ = orders.send(Order::Invite(group));
            }
        }
    });
    window.global::<OwnPcs>().on_remove({
        let orders = orders_tx.clone();
        move |group, id| {
            if let Ok(group) = group.parse() {
                let id = id.to_string();
                let _ = orders.send(Order::RemovePeer { id, group });
            }
        }
    });
    window.global::<OwnPcs>().on_create_group({
        let orders = orders_tx.clone();
        move |name| {
            let _ = orders.send(Order::CreateGroup(name.trim().to_string()));
        }
    });
    window.global::<OwnPcs>().on_rename_group({
        let orders = orders_tx.clone();
        move |group, name| {
            if let Ok(group) = group.parse() {
                let name = name.trim().to_string();
                let _ = orders.send(Order::RenameGroup { group, name });
            }
        }
    });
    window.global::<OwnPcs>().on_switch_group({
        let orders = orders_tx.clone();
        move |group, on| {
            if let Ok(group) = group.parse() {
                let _ = orders.send(Order::SwitchGroup { group, on });
            }
        }
    });
    window.global::<OwnPcs>().on_remove_group({
        let orders = orders_tx.clone();
        move |group| {
            if let Ok(group) = group.parse() {
                let _ = orders.send(Order::RemoveGroup(group));
            }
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
            state.search_chosen.set(true);
            state.set_search(&window, on);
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
        let prompt = prompt.clone();
        move |theme| {
            let Some(window) = weak.upgrade() else { return };
            window.set_theme(theme.clone());
            prompt.set_theme(&theme);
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
        let told = beside(&identity, ATTACH_TOLD_FILE);
        let prompt = prompt.clone();
        let mut shown_page = window.get_page();
        move || {
            let Some(window) = weak.upgrade() else { return };
            while let Ok(command) = commands.try_recv() {
                match command {
                    Command::Show => bring_up(&window),
                    Command::Ping => {}
                    Command::Quit => state.quit(),
                }
            }
            let mut changed = false;
            let mut chat_changed = false;
            prompt.tick(Instant::now());
            // Only an answer in flight asks: at rest no file is read for it.
            if state.session.borrow().in_flight() {
                let warming = state.warming();
                state.session.borrow_mut().set_warming(warming);
            }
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
                                let own = status.own_scope.as_ref();
                                let level = own.and_then(OwnScope::level);
                                state.level.borrow_mut().read(level, asked);
                                models.show_summary(&window, Some(&status));
                                models.show_computers(&window, Some(&status));
                                *state.status.borrow_mut() = Some(*status);
                                state.apply_level();
                                state.read_sight();
                                state.update_system();
                                // The model selector depends on what the network serves.
                                chat_changed = true;
                            }
                            changed = true;
                        }
                    }
                    FromApi::Questions(event) => prompt.on_event(event, Instant::now()),
                    FromApi::OwnPeers(listed) => {
                        if let Some(listed) = &listed {
                            let names = (listed.computers().iter())
                                .map(|pc| (pc.id.clone(), pc.shown()))
                                .collect();
                            state.session.borrow_mut().set_own_names(names);
                            // Also when another PC joined it with an invitation.
                            state.on_groups(listed.none_on(), &orders_tx);
                        }
                        models.show_own_pcs(&window, listed.as_ref());
                    }
                    FromApi::Agents(agents) => {
                        state.on_agents(agents, &window, &models);
                    }
                    FromApi::Library(library) => {
                        models.show_library(&window, library.as_ref());
                        if library.is_some() {
                            *state.library.borrow_mut() = library;
                            state.read_sight();
                        }
                    }
                    FromApi::Downloads(downloads) => {
                        state.on_downloads(downloads.clone());
                        models.show_downloads(&window, downloads);
                    }
                    FromApi::Chat(generation, event) => {
                        let now = unix_now().as_secs();
                        let taken = state.session.borrow_mut().on_event(generation, event, now);
                        chat_changed |= taken;
                    }
                    // Only its text: the rest of the chat is as it was.
                    FromApi::Reading(note) => {
                        window
                            .global::<ChatModelState>()
                            .set_reading_text(note.as_str().into());
                        state.session.borrow_mut().set_reading_note(note);
                    }
                    FromApi::Attached(files) => {
                        let added = state.session.borrow_mut().add_files(files);
                        if added && first_attach(&told) {
                            window.set_chat_file_warning(true);
                        }
                        chat_changed = true;
                    }
                    FromApi::PdfFailed(why) => {
                        state.session.borrow_mut().set_notice(&why);
                        chat_changed = true;
                    }
                    FromApi::Searched(generation, found) => {
                        let now = unix_now().as_secs();
                        let asked = state.session.borrow_mut().on_search(generation, found, now);
                        if let Some((generation, request)) = asked {
                            state.ask(generation, request, &chat_tx, api_http);
                        }
                        chat_changed = true;
                    }
                    FromApi::Ordered(done, order) => {
                        let taken = done.as_ref().map(|_| ()).map_err(String::as_str);
                        state.on_ordered(&order, taken);
                        chat_changed = true;
                        match order {
                            ref model_order if model_order.is_for_the_models() => {
                                let notice = match done {
                                    Ok(_) => String::new(),
                                    Err(why) => failure(&why),
                                };
                                set_order_notice(&window, &notice);
                                if matches!(model_order, Order::Choose(_)) {
                                    if notice.is_empty() {
                                        state.duty_changed_at.set(Some(Instant::now()));
                                    }
                                    *state.duty_error.borrow_mut() = notice;
                                }
                                // A pin or a return to Auto shows at once.
                                state.read_duty();
                                state.show_duty(&window, &models);
                            }
                            Order::RequireKey(_) => {
                                let notice = match done {
                                    Ok(_) => String::new(),
                                    Err(why) => failure(&why),
                                };
                                window.set_settings_notice(notice.into());
                            }
                            Order::SetLevel(level, number) => {
                                let now = Instant::now();
                                state.level.borrow_mut().done(number, level, taken, now);
                                state.level_changed();
                            }
                            Order::AddPeer { id, .. } => {
                                let pcs = window.global::<OwnPcs>();
                                pcs.set_adding_now(false);
                                // Another may be being typed since.
                                if done.is_ok() && pcs.get_new_code().trim() == id {
                                    pcs.set_new_code("".into());
                                    pcs.set_new_name("".into());
                                    pcs.set_adding(false);
                                }
                                pcs.set_notice(done.err().unwrap_or_default().into());
                            }
                            Order::Invite(group) => {
                                let pcs = window.global::<OwnPcs>();
                                match done {
                                    Ok(invited) => {
                                        pcs.set_notice("".into());
                                        pcs.set_invited_group(group.to_string().into());
                                        pcs.set_invited(invited.id.into());
                                    }
                                    Err(why) => pcs.set_notice(why.into()),
                                }
                            }
                            Order::CreateGroup(_) => {
                                let pcs = window.global::<OwnPcs>();
                                if let Ok(made) = &done {
                                    pcs.set_new_group("".into());
                                    pcs.set_creating(false);
                                    pcs.set_adding(false);
                                    pcs.set_open(made.id.as_str().into());
                                }
                                pcs.set_notice(done.err().unwrap_or_default().into());
                            }
                            Order::RenameGroup { .. } => {
                                let pcs = window.global::<OwnPcs>();
                                if done.is_ok() {
                                    pcs.set_editing("".into());
                                }
                                pcs.set_notice(done.err().unwrap_or_default().into());
                            }
                            Order::RemovePeer { .. }
                            | Order::SwitchGroup { .. }
                            | Order::RemoveGroup(_) => {
                                let why = done.err().unwrap_or_default();
                                window.global::<OwnPcs>().set_notice(why.into());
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
                        }
                    }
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
            // Settings and Network show the person's PCs: read as they open, off this thread.
            let page = window.get_page();
            if std::mem::replace(&mut shown_page, page) != page
                && matches!(page, Page::Settings | Page::Network)
                && state.api_up.get()
            {
                let tx = chat_tx.clone();
                std::thread::spawn(move || {
                    let own = client::own_peers(&client::agent(), api_http, &local_token());
                    let _ = tx.send(FromApi::OwnPeers(own));
                });
            }
            let on_screen = window.get_page() == Page::Home;
            // The field of an edited question goes with the chat panel.
            if !on_screen || !window.get_selected_agent().is_empty() {
                state.session.borrow_mut().set_editing(None);
            }
            let (moved, due) = state.chat_pass(on_screen, unix_now().as_secs());
            chat_changed |= moved;
            for (generation, request) in due {
                state.ask(generation, request, &chat_tx, api_http);
            }
            if chat_changed {
                state.show_chat(&window, &models);
            }
            let refresh = changed || last_refresh.elapsed() >= Duration::from_secs(1);
            // What the node says is in a file: read once a turn while starting up or a
            // question waits, which shows its load, and once a second otherwise.
            if refresh
                || state.splash.borrow().is_some()
                || state.question_waits()
                || state.session.borrow().in_flight()
            {
                let phase = state.phase();
                state.show_startup_of(&window, phase.clone());
                let loading = state.loading_now(phase);
                state.show_loading(&window, &models, loading.as_ref());
                let waited = loading.is_some()
                    || state.question_waits()
                    || state.session.borrow().wait().is_some();
                state.hurry.store(waited, Ordering::Release);
            }
            if refresh {
                state.refresh(&window);
                // An answer lost with the connection says so on its question.
                let offline = !window.get_offline_notice().is_empty();
                let now = unix_now().as_secs();
                let relabelled = state.session.borrow_mut().set_offline(offline, now);
                // The selector says what can be chosen.
                if state.read_duty() || relabelled {
                    state.show_chat(&window, &models);
                }
                state.show_duty(&window, &models);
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
                season::dress(&window);
                last_refresh = Instant::now();
            }
        }
    });

    state.refresh(&window);
    // Only a background start asks: on Linux the answer costs a process.
    let tray = background && state.hides_on_close() && system_has_tray();
    match opening(background, window.get_welcome(), tray) {
        Opening::Window => window.show()?,
        Opening::Minimized => {
            window.show()?;
            // Once the event loop has created the window: before, the order is lost.
            let weak = weak.clone();
            Timer::single_shot(Duration::from_millis(100), move || {
                if let Some(window) = weak.upgrade() {
                    window.window().set_minimized(true);
                }
            });
        }
        Opening::Tray => {}
    }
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

/// Shows the window, also if it was left minimized.
fn bring_up(window: &AppWindow) {
    let _ = window.show();
    window.window().set_minimized(false);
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
                bring_up(&window);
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

/// Whether files can be read now: only one reading runs at a time. Says so when the one
/// in progress is of another chat.
fn may_read(state: &State, window: &AppWindow, models: &Models) -> bool {
    let (busy, here) = {
        let session = state.session.borrow();
        (session.reading_anywhere(), session.reading())
    };
    if busy && !here {
        state.session.borrow_mut().set_file_notice(&tr(
            "Files of another chat are still being read: wait for it to end.",
        ));
        state.show_chat(window, models);
    }
    !busy
}

/// Feeds a window event to `drops` and shows or hides the highlight of the chat.
/// `true` when a drop started: its files are due after `DROP_SETTLE`.
fn on_drag(drops: &RefCell<Drops>, window: &AppWindow, event: &WindowEvent) -> bool {
    let Some(change) = drops.borrow_mut().on_event(event) else {
        return false;
    };
    let over = change == Change::Hover(true) && window.get_chat_takes_drops();
    window.global::<ChatModelState>().set_drop_hover(over);
    change == Change::Dropped
}

/// The files of the drop that ended; none if the chat is not what is on screen.
fn dropped_on_chat(drops: &RefCell<Drops>, window: &AppWindow) -> Vec<PathBuf> {
    let paths = drops.borrow_mut().take();
    if window.get_chat_takes_drops() {
        paths
    } else {
        Vec::new()
    }
}

/// Hands the files of the drop that ended to `read`, as a click on the paperclip would:
/// not with its dialog open (`picking`) nor while other files are read.
fn attach_dropped(
    state: &State,
    window: &AppWindow,
    models: &Models,
    drops: &RefCell<Drops>,
    picking: bool,
    read: impl FnOnce(&AppWindow, Vec<PathBuf>),
) {
    let paths = dropped_on_chat(drops, window);
    if !paths.is_empty() && !picking && may_read(state, window, models) {
        read(window, paths);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use i_slint_backend_testing::ElementHandle;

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

    fn drag(name: &str) -> WindowEvent {
        WindowEvent::HoveredFile(name.into())
    }

    fn let_go(name: &str) -> WindowEvent {
        WindowEvent::DroppedFile(name.into())
    }

    #[test]
    fn files_over_the_chat_highlight_it_and_a_drop_gives_them_all() {
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        window.set_page(Page::Home);
        let drops = RefCell::new(Drops::default());
        let lit = || window.global::<ChatModelState>().get_drop_hover();
        assert!(!on_drag(&drops, &window, &drag("a.txt")));
        assert!(lit());
        assert!(on_drag(&drops, &window, &let_go("a.txt")));
        assert!(!on_drag(&drops, &window, &let_go("b.pdf")));
        assert!(!lit());
        let names: Vec<PathBuf> = ["a.txt", "b.pdf"].map(PathBuf::from).into();
        assert_eq!(dropped_on_chat(&drops, &window), names);
        assert!(dropped_on_chat(&drops, &window).is_empty());
    }

    #[test]
    fn files_dropped_off_the_chat_are_not_attached() {
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        window.set_page(Page::Settings);
        let drops = RefCell::new(Drops::default());
        let lit = || window.global::<ChatModelState>().get_drop_hover();
        on_drag(&drops, &window, &drag("a.txt"));
        assert!(!lit());
        assert!(on_drag(&drops, &window, &let_go("a.txt")));
        assert!(dropped_on_chat(&drops, &window).is_empty());
        // Nothing is kept for later: back on the chat there is no file waiting.
        window.set_page(Page::Home);
        assert!(dropped_on_chat(&drops, &window).is_empty());
        // Dragged over the chat, then the page changes before letting go.
        on_drag(&drops, &window, &drag("b.txt"));
        assert!(lit());
        window.set_page(Page::Network);
        on_drag(&drops, &window, &let_go("b.txt"));
        assert!(!lit());
        assert!(dropped_on_chat(&drops, &window).is_empty());
    }

    #[test]
    fn a_drop_while_files_are_read_starts_no_second_reading() {
        spanish();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        let models = Models::attach(&window, iamule_control::API_HTTP);
        window.set_page(Page::Home);
        let drops = RefCell::new(Drops::default());
        let read = Cell::new(0);
        let let_go_now = |picking| {
            on_drag(&drops, &window, &let_go("a.txt"));
            attach_dropped(&state, &window, &models, &drops, picking, |_, _| {
                read.set(read.get() + 1)
            });
        };
        let_go_now(false);
        assert_eq!(read.get(), 1);
        // With the file dialog of the chat open.
        let_go_now(true);
        assert_eq!(read.get(), 1);
        state.session.borrow_mut().set_reading(true);
        let_go_now(false);
        assert_eq!(read.get(), 1);
    }

    #[test]
    fn a_bigger_model_is_asked_about_with_downloads_allowed_and_a_yes_is_saved() {
        spanish();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        assert!(state.first_choice(true, Some(true), true));
        assert!(state.supervisor.borrow().download());
        let mut status = Status::default();
        status.model.upgrade = Some("qwen3.5-9b".into());
        *state.status.borrow_mut() = Some(status);
        state.api_up.set(true);
        state.show_upgrade(&window, Governance::Running(Owner::App));
        assert_eq!(window.get_upgrade_model(), "qwen3.5-9b");
        state.answer_upgrade(&window, true, &dir.path().join("app.log"));
        let answer = beside(&dir.path().join("identity.key"), UPGRADE_FILE);
        assert_eq!(read_selected(&answer), "qwen3.5-9b");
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
        assert_eq!(step.text(), "Arrancando…");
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
        assert!(state.first_choice(false, Some(false), true));
        state.show_startup(&window);
        assert!(!window.get_startup_visible());
        // The app starts it: the screen, and the reason it did not start.
        let identity = dir.path().join("identity.key");
        iamule_control::write_startup(&identity, &iamule_control::Startup::Ready);
        assert!(state.first_choice(false, Some(false), false));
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
        assert!(state.first_choice(false, Some(false), false));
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
        assert_eq!(step.text(), "Parado");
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
        assert_eq!(window.get_connection().as_str(), "Parado");
        assert!(!window.get_connecting());
    }

    #[test]
    fn the_chat_searches_on_internet_and_in_local_mode_only_if_chosen() {
        i_slint_backend_testing::init_no_event_loop();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let window = AppWindow::new().unwrap();
        let in_mode = |internet| {
            assert!(state.first_choice(internet, Some(false), true));
            state.refresh(&window);
            assert_eq!(window.get_web_search(), state.search.get());
            state.search.get()
        };
        assert!(in_mode(true));
        assert!(!in_mode(false));
        // What the person chose stays in both modes.
        state.search_chosen.set(true);
        assert!(!in_mode(true));
        state.set_search(&window, true);
        assert!(in_mode(false));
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
        assert!(state.first_choice(true, Some(true), true));
        assert!(state.error.borrow().is_none(), "--no-start starts nothing");
        assert_eq!(state.supervisor.borrow().mode(), Mode::Internet);
        assert!(state.first_choice(false, Some(false), false));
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

    #[test]
    fn a_chat_nobody_has_asked_does_not_say_it_is_preparing() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.session.borrow_mut().set_model(Some(id.clone()));
        state.session.borrow_mut().set_waiting_notice("");
        let (changed, sent) = state.show_wait(Some(&id), now());
        assert!(changed && sent.is_none());
        assert_eq!(state.session.borrow().action(), "");
        // A queued question says it waits, and stays queued.
        state.session.borrow_mut().queue_send("hola", now());
        state.show_wait(Some(&id), now());
        assert_ne!(state.session.borrow().action(), "");
        assert_eq!(state.session.borrow().pending(), "hola");
    }

    #[test]
    fn what_waits_for_a_model_is_dropped_once_it_needs_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        *state.choose_when_ready.borrow_mut() = Some(id.clone());
        state.library.borrow_mut().as_mut().unwrap().models[0].status = "no disponible".into();
        *state.asking.borrow_mut() = Some((id.clone(), None));
        assert!(!state.settle_waits(), "still to be asked");
        assert!(state.choose_when_ready.borrow().is_some());
        // It is here and somebody serves it now.
        {
            let mut library = state.library.borrow_mut();
            let model = &mut library.as_mut().unwrap().models[0];
            model.status = "listo".into();
            model.network_covers = true;
        }
        assert!(state.settle_waits());
        assert!(state.asking.borrow().is_none());
        assert!(state.choose_when_ready.borrow().is_none());
    }

    #[test]
    fn a_change_of_duty_made_here_is_waited_out() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.switch_pending.set(true);
        state.api_up.set(true);
        *state.status.borrow_mut() = Some(Status::default());
        assert!(!state.warming());
        state.session.borrow_mut().set_model(Some(id));
        state.session.borrow_mut().queue_send("hola", now());
        state.lend_for_question();
        assert!(state.warming());
        assert!(state.reread_library.load(Ordering::Acquire), "read again");
    }

    #[test]
    fn a_node_that_is_switching_or_loading_is_warming() {
        let dir = tempfile::tempdir().unwrap();
        let (state, _) = state_that_can_lend(&dir);
        state.switch_pending.set(true);
        state.api_up.set(true);
        *state.status.borrow_mut() = Some(Status::default());
        // Long after the change was made, the node is still finishing an answer.
        iamule_control::write_startup(&state.identity(), &Startup::Switching);
        assert!(state.warming());
        iamule_control::write_startup(&state.identity(), &Startup::Ready);
        assert!(!state.warming());
    }

    #[test]
    fn a_loan_on_its_way_is_waited_for() {
        let ready = Some(&Startup::Ready);
        let loading = Startup::Loading {
            model: "x".into(),
            progress: None,
        };
        let old = Some(Duration::from_secs(60));
        let new = Some(Duration::from_secs(1));
        // Not served yet: just told, or loading.
        assert!(loan_loading(false, ready, new));
        assert!(loan_loading(false, Some(&loading), old));
        // Settled, whether it serves it or could not: the question goes.
        assert!(!loan_loading(false, ready, old));
        assert!(!loan_loading(false, ready, None));
        assert!(!loan_loading(true, Some(&loading), new));
        // Finishing the answers of the model before.
        assert!(loan_loading(true, Some(&Startup::Switching), old));
    }

    #[test]
    fn a_question_takes_the_loan_once_and_is_sent_by_itself() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let identity = dir.path().join("identity.key");
        state.session.borrow_mut().set_model(Some(id.clone()));
        // Looking takes nothing.
        state.lend_for_question();
        assert_eq!(read_loan(&identity, now()), None);
        state.session.borrow_mut().queue_send("hola", now());
        state.lend_for_question();
        let loan = read_loan(&identity, now()).expect("lent with no question asked");
        assert_eq!(loan.id, id);
        assert!(state.asking.borrow().is_none());
        state.lend_for_question();
        assert_eq!(read_loan(&identity, now()), Some(loan), "not taken again");
        // The node has it: the question goes.
        let lent = Some((id.clone(), 900));
        *state.duty.borrow_mut() = view::Duty {
            loan: lent,
            can_lend: true,
            ..view::Duty::default()
        };
        assert_eq!(state.chat_waits(), None);
        let (_, sent) = state.show_wait(None, now());
        assert!(sent.is_some());
        assert_eq!(state.session.borrow().pending(), "");
    }

    #[test]
    fn a_download_accepted_is_followed_by_the_loan_and_the_question() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let (orders, sent) = mpsc::channel();
        state.library.borrow_mut().as_mut().unwrap().models[0].status = "no disponible".into();
        state.choose_chat_model(Some(id.clone()));
        assert!(
            state.asking.borrow().is_some(),
            "the download is asked about"
        );
        state.session.borrow_mut().queue_send("hola", now());
        state.answer_download(1, &orders);
        assert!(matches!(sent.try_recv(), Ok(Order::Download(_))));
        state.lend_for_question();
        let identity = dir.path().join("identity.key");
        assert_eq!(read_loan(&identity, now()), None, "not downloaded yet");
        state.library.borrow_mut().as_mut().unwrap().models[0].status = "listo".into();
        state.lend_for_question();
        assert_eq!(read_loan(&identity, now()).map(|l| l.id), Some(id));
        assert!(state.asking.borrow().is_none(), "no second question");
        assert_eq!(state.session.borrow().pending(), "hola");
    }

    #[test]
    fn a_missing_file_is_downloaded_only_with_a_yes() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let (orders, sent) = mpsc::channel();
        state.library.borrow_mut().as_mut().unwrap().models[0]
            .to_download
            .bytes = 11 << 20;
        state.session.borrow_mut().set_model(Some(id.clone()));
        state.session.borrow_mut().queue_send("hola", now());
        state.lend_for_question();
        state.prepare_chat_model(&id);
        assert!(state.asking.borrow().is_some());
        assert_eq!(
            read_loan(&dir.path().join("identity.key"), now()),
            None,
            "nothing is loaded before the file is there"
        );
        assert!(sent.try_recv().is_err());
        state.answer_download(2, &orders);
        assert!(matches!(sent.try_recv(), Ok(Order::DownloadClient(_))));
        assert_eq!(state.session.borrow().pending(), "hola");
    }

    /// Asks `text` in the open chat of `state` and makes it fail.
    fn fail_a_question(state: &State, text: &str) {
        let asked = state.session.borrow_mut().send(text, now());
        let (generation, _) = asked.expect("sent");
        let failed = chat::Event::Failed("no".into());
        state
            .session
            .borrow_mut()
            .on_event(generation, failed, now());
    }

    #[test]
    fn a_chat_not_on_screen_that_needs_a_download_does_not_block_the_others() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.library.borrow_mut().as_mut().unwrap().models[0].status = "no disponible".into();
        let first = state.session.borrow().open().id;
        {
            let mut session = state.session.borrow_mut();
            session.set_model(Some(id.clone()));
            session.queue_send("needs a download", now());
            session.new_chat(1);
            session.queue_send("goes on", now());
        }
        // Accepted, and on its way.
        *state.ordered.borrow_mut() = Some(id);
        let (_, due) = state.chat_pass(true, now());
        assert!(due.is_empty(), "waits for it");
        *state.ordered.borrow_mut() = None;
        let (_, due) = state.chat_pass(true, now());
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].1.conversation, 1);
        let mut session = state.session.borrow_mut();
        assert!(session.select(first));
        assert!(session.paused());
    }

    #[test]
    fn the_download_of_a_queued_auto_question_is_asked_about() {
        let (window, models) = chat_window();
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.library.borrow_mut().as_mut().unwrap().models[0].status = "no disponible".into();
        state.session.borrow_mut().queue_send("hola", now());
        // Another model is chosen for what comes next.
        state.session.borrow_mut().set_model(Some("another".into()));
        *state.asking.borrow_mut() = Some((id, None));
        state.show_chat(&window, &models);
        let asked = window.global::<iamule_desktop::ChatModelState>();
        assert_ne!(asked.get_ask_title(), "");
    }

    #[test]
    fn retrying_looks_at_the_model_of_the_retried_chat() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.session.borrow_mut().set_model(Some(id.clone()));
        fail_a_question(&state, "hola");
        let retried = state.session.borrow().open().id;
        {
            let mut session = state.session.borrow_mut();
            session.new_chat(1);
            session.set_model(Some("another".into()));
            session.queue_send("waits", now());
            assert!(session.select(retried));
        }
        assert!(state.retry(now()).is_none(), "waits for its own model");
        assert!(state.retry_waits.get());
        let identity = dir.path().join("identity.key");
        assert_eq!(read_loan(&identity, now()).map(|l| l.id), Some(id));
    }

    #[test]
    fn declining_the_download_of_a_retry_leaves_other_queues_alone() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let first = state.session.borrow().open().id;
        {
            let mut session = state.session.borrow_mut();
            session.queue_send("waits", now());
            session.new_chat(1);
        }
        state.retry_waits.set(true);
        *state.asking.borrow_mut() = Some((id, None));
        let (orders, _sent) = mpsc::channel();
        state.answer_download(0, &orders);
        assert!(!state.retry_waits.get());
        let mut session = state.session.borrow_mut();
        assert!(session.select(first));
        assert!(!session.paused());
        assert_eq!(session.queued().count(), 1);
    }

    #[test]
    fn a_question_sent_while_a_retry_waits_is_queued_behind_it() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.session.borrow_mut().set_model(Some(id));
        fail_a_question(&state, "hola");
        assert!(state.retry(now()).is_none(), "waits for the model");
        assert!(state.send_question("next", now()).is_none());
        assert!(state.retry_waits.get());
        {
            let mut library = state.library.borrow_mut();
            let model = &mut library.as_mut().unwrap().models[0];
            model.status = "listo".into();
            model.network_covers = true;
        }
        let (_, due) = state.chat_pass(true, now());
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].1.messages.last().unwrap().content, "hola");
        assert_eq!(state.session.borrow().queued().count(), 1);
    }

    #[test]
    fn retrying_with_an_expired_loan_takes_it_again() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.session.borrow_mut().set_model(Some(id.clone()));
        let asked = state.session.borrow_mut().send("hola", now());
        let (generation, _) = asked.expect("sent");
        let failed = chat::Event::Failed("no".into());
        state
            .session
            .borrow_mut()
            .on_event(generation, failed, now());
        assert!(state.retry(now()).is_none(), "waits for the model");
        assert!(state.retry_waits.get());
        let identity = dir.path().join("identity.key");
        assert_eq!(read_loan(&identity, now()).map(|l| l.id), Some(id));
    }

    #[test]
    fn only_a_node_that_runs_is_lent() {
        assert!(can_lend(Governance::Running(Owner::App), true));
        assert!(!can_lend(Governance::Running(Owner::App), false));
        assert!(!can_lend(Governance::Stopped, true));
        assert!(!can_lend(Governance::Foreign, true));
    }

    #[test]
    fn a_node_that_just_started_has_not_said_what_it_serves() {
        let running = Governance::Running(Owner::App);
        let old = Some(Duration::from_secs(60));
        let ready = Some(&Startup::Ready);
        assert!(settling(running, None, ready));
        assert!(settling(running, Some(Duration::from_secs(10)), ready));
        assert!(!settling(running, old, ready));
        assert!(!settling(running, old, None));
        // It starts over with another model, or a bigger one.
        for phase in [
            Startup::Starting,
            Startup::Reviewing,
            Startup::Loading {
                model: "x".into(),
                progress: None,
            },
            Startup::Warming { model: "x".into() },
        ] {
            assert!(settling(running, old, Some(&phase)), "{phase:?}");
        }
        assert!(!settling(
            Governance::Stopped,
            None,
            Some(&Startup::Starting)
        ));
    }

    #[test]
    fn back_to_auto_works_with_the_node_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let identity = dir.path().join("identity.key");
        let pin = beside(&identity, MODEL_FILE);
        std::fs::write(&pin, "qwen3-4b").unwrap();
        iamule_control::lend(&identity, "qwen3-4b", now()).unwrap();
        state.read_duty();
        let (orders, sent) = mpsc::channel();
        assert!(state.back_to_auto(&orders), "done here");
        assert!(sent.try_recv().is_err(), "no API to ask");
        assert_eq!(std::fs::read_to_string(&pin).unwrap(), "");
        assert_eq!(read_loan(&identity, now()), None);
        assert_eq!(state.duty.borrow().pinned, None);
        // While the node starts and its API does not answer yet there is nothing to do.
        let running = Governance::Running(Owner::App);
        assert!(!back_to_auto_ready(running, false, true));
        assert!(back_to_auto_ready(running, true, true));
        assert!(back_to_auto_ready(running, false, false));
        assert!(back_to_auto_ready(Governance::Stopped, false, true));
    }

    fn now() -> u64 {
        unix_now().as_secs()
    }

    #[test]
    fn a_loan_is_renewed_once_a_minute_while_its_model_is_asked() {
        let lent = Loan {
            id: "qwen3-4b".into(),
            until: 1000 + LOAN_SECS,
        };
        let asked = Some("qwen3-4b");
        // Just lent.
        assert!(!renews(&lent, asked, true, 1000));
        assert!(!renews(&lent, asked, true, 1060));
        assert!(renews(&lent, asked, true, 1061));
        // Nothing sent nor being written.
        assert!(!renews(&lent, asked, false, 1061));
        // A question to another model, or an Auto one.
        assert!(!renews(&lent, Some("hy3"), true, 1061));
        assert!(!renews(&lent, None, true, 1061));
    }

    #[test]
    fn the_loan_is_renewed_for_the_chat_answered_not_the_one_on_screen() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let identity = dir.path().join("identity.key");
        state.session.borrow_mut().set_model(Some(id.clone()));
        assert!(state.session.borrow_mut().send("hola", now()).is_some());
        state.session.borrow_mut().new_chat(1);
        iamule_control::lend(&identity, &id, now() - 120).unwrap();
        state.renew_loan();
        let loan = read_loan(&identity, now()).expect("still lent");
        assert!(loan.until + 5 >= now() + LOAN_SECS, "renewed");
    }

    /// A state whose library has its first model on disk, served by nobody, and
    /// whose node would serve a loan.
    fn state_that_can_lend(dir: &tempfile::TempDir) -> (State, String) {
        let state = state_in(dir);
        let mut library: Library =
            serde_json::from_str(include_str!("../tests/fixtures/library.json")).unwrap();
        let model = &mut library.models[0];
        model.status = "en disco".into();
        model.network_covers = false;
        model.needs_network = false;
        model.downloading = false;
        let id = model.id.clone();
        *state.library.borrow_mut() = Some(library);
        *state.duty.borrow_mut() = view::Duty {
            can_lend: true,
            ..view::Duty::default()
        };
        (state, id)
    }

    #[test]
    fn a_load_shows_a_bar_at_startup_and_in_the_chat_that_waits_for_it() {
        spanish();
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        spanish();
        let models = Models::attach(&window, iamule_control::API_HTTP);
        let label = state.library.borrow().as_ref().unwrap().models[0]
            .label
            .clone();
        let phase = |model: &str, done| Startup::Loading {
            model: model.into(),
            progress: Some(iamule_control::LoadProgress {
                done,
                total: 4,
                eta_secs: None,
            }),
        };
        let chat = window.global::<iamule_desktop::ChatModelState>();
        // At startup, nobody asking: the splash only.
        state.show_loading(&window, &models, Some(&phase(&label, 1)));
        assert_eq!(window.get_startup_fraction(), 0.25);
        assert!(window.get_startup_load().ends_with("25 %"));
        assert_eq!(chat.get_progress(), "");
        state.session.borrow_mut().set_model(Some(id));
        state.session.borrow_mut().queue_send("hola", now());
        state.show_loading(&window, &models, Some(&phase(&label, 2)));
        assert_eq!(chat.get_fraction(), 0.5);
        assert_eq!(chat.get_progress(), "Cargando modelo");
        // Another model loading is not what the chat waits for.
        state.show_loading(&window, &models, Some(&phase("other", 3)));
        assert_eq!(chat.get_progress(), "");
        // A load that gives no figures still shows, moving.
        let silent = Startup::Loading {
            model: label.clone(),
            progress: None,
        };
        state.show_loading(&window, &models, Some(&silent));
        assert!(chat.get_fraction() < 0.0);
        assert_eq!(chat.get_progress(), "Cargando modelo");
        // With no data there is no bar.
        state.show_loading(&window, &models, None);
        assert_eq!(window.get_startup_load(), "");
        assert_eq!(chat.get_progress(), "");
    }

    #[test]
    fn groups_with_nobody_leave_this_pc_from_the_first_reading() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let (orders, sent) = mpsc::channel();
        let read = |level| state.level.borrow_mut().read(Some(level), Instant::now());
        // Nothing is lost while the level is not known.
        state.on_groups(true, &orders);
        read(Level::MyPcs);
        state.on_groups(true, &orders);
        assert_eq!(state.level.borrow().shown(), Some(Level::ThisPc));
        state.on_groups(true, &orders);
        assert_eq!(sent.try_iter().count(), 1);
        // The other way it is not known who chose this PC alone.
        state.own_empty.set(None);
        state.on_groups(false, &orders);
        assert_eq!(state.level.borrow().shown(), Some(Level::ThisPc));
        assert!(sent.try_recv().is_err());
    }

    #[test]
    fn only_my_computers_follows_the_list() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let (orders, sent) = mpsc::channel();
        let level = |state: &State| state.level.borrow().shown();
        // With the switch off, a list that changes means nothing.
        state
            .level
            .borrow_mut()
            .read(Some(Level::Network), Instant::now());
        state.follow_list(false, &orders);
        state.follow_list(true, &orders);
        assert!(sent.try_recv().is_err());
        // On with nobody else: the computer added may answer, and with it gone, none.
        state.choose_level(Level::ThisPc, &orders);
        state.follow_list(false, &orders);
        assert_eq!(level(&state), Some(Level::MyPcs));
        state.follow_list(true, &orders);
        assert_eq!(level(&state), Some(Level::ThisPc));
        assert_eq!(sent.try_iter().count(), 3);
    }

    #[test]
    fn choosing_in_the_chat_never_pins_this_pc() {
        spanish();
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let identity = dir.path().join("identity.key");
        state.choose_chat_model(Some(id.clone()));
        assert!(state.asking.borrow().is_none(), "nothing to ask");
        assert_eq!(read_loan(&identity, now()), None, "not before a question");
        state.session.borrow_mut().queue_send("hola", now());
        state.lend_for_question();
        assert_eq!(read_loan(&identity, now()).map(|loan| loan.id), Some(id));
        // Back to Auto lets the loan lapse: the node finishes first.
        state.choose_chat_model(None);
        assert_eq!(read_loan(&identity, now()), None);
        assert!(iamule_control::has_loan(&identity));
        assert!(!beside(&identity, MODEL_FILE).exists());
    }

    #[test]
    fn a_cancelled_download_gives_the_question_back() {
        spanish();
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let (orders, sent) = mpsc::channel();
        state.library.borrow_mut().as_mut().unwrap().models[0].status = "no disponible".into();
        state.choose_chat_model(Some(id));
        state.session.borrow_mut().queue_send("hola", now());
        state.answer_download(0, &orders);
        let mut session = state.session.borrow_mut();
        assert_eq!(session.open().model, None);
        assert_eq!(session.take_discarded().as_deref(), Some("hola"));
        assert!(sent.try_recv().is_err());
    }

    #[test]
    fn quitting_ends_the_loan_even_of_a_node_that_is_not_ours() {
        i_slint_backend_testing::init_no_event_loop();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let identity = dir.path().join("identity.key");
        iamule_control::lend(&identity, "qwen3-4b", now()).unwrap();
        state.quit();
        assert_eq!(read_loan(&identity, now()), None);
    }

    #[test]
    fn to_stop_sharing_ends_the_loan() {
        spanish();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let identity = dir.path().join("identity.key");
        iamule_control::lend(&identity, "qwen3-4b", now()).unwrap();
        state.share(false, false);
        assert_eq!(read_loan(&identity, now()), None);
    }

    #[test]
    fn a_new_pin_answers_the_notice() {
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let identity = dir.path().join("identity.key");
        std::fs::write(beside(&identity, MODEL_FILE), "qwen3-14b").unwrap();
        release_old_pin(&identity).unwrap();
        state.read_duty();
        assert_eq!(unpinned_notice(&identity).as_deref(), Some("qwen3-14b"));
        std::fs::write(beside(&identity, MODEL_FILE), "qwen3-4b").unwrap();
        state.read_duty();
        assert_eq!(state.duty.borrow().pinned.as_deref(), Some("qwen3-4b"));
        assert_eq!(unpinned_notice(&identity), None);
    }

    #[test]
    fn back_to_auto_gives_the_waiting_question_back() {
        for retry in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let (state, id) = state_that_can_lend(&dir);
            let identity = dir.path().join("identity.key");
            state.session.borrow_mut().set_model(Some(id));
            if retry {
                state.retry_waits.set(true);
            } else {
                state.session.borrow_mut().queue_send("hola", now());
            }
            state.lend_for_question();
            assert!(read_loan(&identity, now()).is_some(), "lent");
            let (orders, _sent) = mpsc::channel();
            assert!(state.back_to_auto(&orders));
            assert_eq!(state.session.borrow().open().model, None, "the selector");
            // The node runs: it could be lent again.
            *state.duty.borrow_mut() = view::Duty {
                can_lend: true,
                ..view::Duty::default()
            };
            let (_, due) = state.chat_pass(true, now());
            assert_eq!(read_loan(&identity, now()), None, "not lent again");
            assert!(due.is_empty());
            assert!(!state.retry_waits.get());
            assert_eq!(state.session.borrow().pending(), "");
            let back = state.session.borrow_mut().take_discarded();
            assert_eq!(back.as_deref(), (!retry).then_some("hola"));
        }
    }

    #[test]
    fn the_download_notice_says_what_the_whole_model_still_takes() {
        i_slint_backend_testing::init_no_event_loop();
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        // It may download, and nothing starts.
        assert!(state.first_choice(false, Some(true), true));
        let window = AppWindow::new().unwrap();
        {
            let mut library = state.library.borrow_mut();
            let model = &mut library.as_mut().unwrap().models[0];
            model.total.bytes = 3 << 30;
            model.downloaded.bytes = 1 << 30;
            model.to_download.bytes = 11 << 20;
        }
        let mut status = Status::default();
        status.model.upgrade = Some(id);
        *state.status.borrow_mut() = Some(status);
        state.api_up.set(true);
        state.show_upgrade(&window, Governance::Running(Owner::App));
        let whole = view::size(&iamule_desktop::status::Memory { bytes: 2 << 30 });
        assert_eq!(window.get_upgrade_size().as_str(), whole);
    }

    #[test]
    fn a_download_that_fails_gives_the_question_back() {
        for refused in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let (state, id) = state_that_can_lend(&dir);
            let (orders, sent) = mpsc::channel();
            state.library.borrow_mut().as_mut().unwrap().models[0].status = "no disponible".into();
            state.choose_chat_model(Some(id.clone()));
            state.session.borrow_mut().queue_send("hola", now());
            state.answer_download(1, &orders);
            let order = sent.try_recv().unwrap();
            if refused {
                state.on_ordered(&order, Err("another download is already running"));
            } else {
                state.on_ordered(&order, Ok(()));
                let mut downloads = Downloads::default();
                downloads.last.id = Some(id.clone());
                downloads.last.state = "failed".into();
                state.on_downloads(Some(downloads));
            }
            assert_eq!(state.session.borrow().pending(), "", "{refused}");
            let back = state.session.borrow_mut().take_discarded();
            assert_eq!(back.as_deref(), Some("hola"), "{refused}");
            assert!(state.answered.borrow().is_none(), "asked about again");
            assert!(state.chat_picked.borrow().is_none());
            state.chat_pass(true, now());
            assert!(state.asking.borrow().is_none(), "not by itself");
            assert_eq!(
                state.session.borrow().action(),
                "",
                "nothing is being prepared"
            );
        }
    }

    #[test]
    fn auto_with_this_pc_alone_goes_on_with_the_model_lent() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let identity = dir.path().join("identity.key");
        let level = |level| state.level.borrow_mut().read(Some(level), Instant::now());
        level(Level::ThisPc);
        iamule_control::lend(&identity, &id, now()).unwrap();
        state.read_duty();
        state.session.borrow_mut().set_model(Some(id.clone()));
        state.choose_chat_model(None);
        assert_eq!(read_loan(&identity, now()).map(|l| l.id), Some(id.clone()));
        // Lapsed since, a question takes it again; another model it holds is as good.
        iamule_control::expire_loan(&identity, now()).unwrap();
        assert_eq!(read_loan(&identity, now()), None);
        let holds = |held: &[&str]| {
            state.duty.borrow_mut().allowed = Some(held.iter().map(|id| id.to_string()).collect());
        };
        holds(&[]);
        assert_eq!(state.question_model(), Some(id.clone()));
        holds(&["other"]);
        assert_eq!(state.question_model().as_deref(), Some("other"));
        // With more PCs to answer, Auto is the network's, and the loan is over with it.
        level(Level::Network);
        assert_eq!(state.question_model(), None);
        iamule_control::lend(&identity, &id, now()).unwrap();
        state.read_duty();
        state.session.borrow_mut().set_model(Some(id));
        state.choose_chat_model(None);
        assert_eq!(read_loan(&identity, now()), None);
    }

    #[test]
    fn auto_with_this_pc_alone_asks_by_name_the_model_it_holds() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        (state.level.borrow_mut()).read(Some(Level::ThisPc), Instant::now());
        {
            let mut library = state.library.borrow_mut();
            let model = &mut library.as_mut().unwrap().models[0];
            model.status = "listo".into();
            model.network_covers = true;
        }
        state.duty.borrow_mut().allowed = Some([id.clone()].into());
        let (_, asked) = state.send_question("hola", now()).expect("it is ready");
        assert_eq!(asked.model, id);
        assert_eq!(state.session.borrow().open().model, None, "still in Auto");
    }

    #[test]
    fn choosing_auto_in_another_chat_leaves_the_loan_alone() {
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        let identity = dir.path().join("identity.key");
        iamule_control::lend(&identity, &id, now()).unwrap();
        state.read_duty();
        state.session.borrow_mut().set_model(Some("another".into()));
        state.choose_chat_model(None);
        assert_eq!(read_loan(&identity, now()).map(|loan| loan.id), Some(id));
    }

    /// A window on the chat page, in Spanish.
    fn chat_window() -> (AppWindow, Models) {
        i_slint_backend_testing::init_no_event_loop();
        let window = AppWindow::new().unwrap();
        // After the window: building it picks the system's language.
        spanish();
        let models = Models::attach(&window, iamule_control::API_HTTP);
        window.set_page(Page::Home);
        (window, models)
    }

    fn labelled(window: &AppWindow, label: &str) -> Option<ElementHandle> {
        ElementHandle::find_by_accessible_label(window, label).next()
    }

    /// What the message field holds, once the pending `changed` callbacks ran.
    fn field(window: &AppWindow) -> String {
        slint::platform::update_timers_and_animations();
        let field = labelled(window, "Mensaje").expect("the message field");
        field.accessible_value().unwrap_or_default().to_string()
    }

    #[test]
    fn a_question_given_back_reaches_the_field_through_two_redraws() {
        let (window, models) = chat_window();
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        state.session.borrow_mut().set_model(Some(id));
        state.session.borrow_mut().queue_send("hola", now());
        state.show_chat(&window, &models);
        assert_eq!(field(&window), "");
        state.give_question_back();
        // As the poll does: the downloads ended and what this PC serves changed.
        state.show_chat(&window, &models);
        state.show_chat(&window, &models);
        assert_eq!(field(&window), "hola");
        state.show_chat(&window, &models);
        assert_eq!(field(&window), "hola", "put back once");
    }

    #[test]
    fn a_question_given_back_waits_for_the_chat_to_be_on_screen() {
        let (window, models) = chat_window();
        let dir = tempfile::tempdir().unwrap();
        let (state, id) = state_that_can_lend(&dir);
        window.set_page(Page::Downloads);
        assert!(labelled(&window, "Mensaje").is_none(), "no panel");
        state.session.borrow_mut().set_model(Some(id));
        state.session.borrow_mut().queue_send("hola", now());
        state.give_question_back();
        state.show_chat(&window, &models);
        slint::platform::update_timers_and_animations();
        state.show_chat(&window, &models);
        window.set_page(Page::Home);
        assert_eq!(field(&window), "hola");
        window.set_page(Page::Downloads);
        assert!(labelled(&window, "Mensaje").is_none());
        window.set_page(Page::Home);
        assert_eq!(field(&window), "", "put back once");
    }

    #[test]
    fn stop_takes_back_a_question_that_waits() {
        let (window, models) = chat_window();
        // The retried one first: it leaves the field empty.
        for retry in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let (state, id) = state_that_can_lend(&dir);
            state.session.borrow_mut().set_model(Some(id));
            if retry {
                state.retry_waits.set(true);
            } else {
                state.session.borrow_mut().queue_send("hola", now());
            }
            *state.choose_when_ready.borrow_mut() = Some("x".into());
            state.show_chat(&window, &models);
            assert!(labelled(&window, "Detener").is_some(), "{retry}");
            state.stop_chat(now());
            state.show_chat(&window, &models);
            assert_eq!(field(&window), if retry { "" } else { "hola" });
            assert_eq!(state.session.borrow().pending(), "");
            assert!(!state.retry_waits.get());
            assert!(state.choose_when_ready.borrow().is_none());
            assert!(labelled(&window, "Detener").is_none(), "{retry}");
        }
    }

    #[test]
    fn a_catalogue_that_never_comes_is_not_waited_for_past_a_minute() {
        i_slint_backend_testing::init_no_event_loop();
        let dir = tempfile::tempdir().unwrap();
        let state = state_in(&dir);
        let seen = |secs| Instant::now().checked_sub(Duration::from_secs(secs));
        state.node_seen.set(seen(5));
        state.read_duty();
        assert!(!state.duty.borrow().catalogue_overdue);
        state.node_seen.set(seen(61));
        assert!(state.read_duty(), "the chat looks again");
        assert!(state.duty.borrow().catalogue_overdue);
        let duty = view::Duty {
            can_lend: true,
            ..state.duty.borrow().clone()
        };
        assert!(view::chat_model_ready(None, &duty, "qwen3-4b"));
    }
}
