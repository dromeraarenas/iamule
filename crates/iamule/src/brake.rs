//! The brake on an agent's dangerous orders. The model that answers may run on a
//! stranger's computer, and the agent runs what it asks for: a call that is not
//! known to be harmless is held until the person allows it, in the app or in
//! the terminal the API runs in. Nothing here runs a call: it is judged by its
//! name and arguments, and whatever cannot be told for certain is asked about.

use std::io::IsTerminal;
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use iamule_control::visible;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;

use crate::agents::{Agent, Agents};
use crate::node::lock;
use crate::tools::{Call, Json};

/// How long the person has to answer a question once it is shown.
const ANSWER_LIMIT: Duration = Duration::from_secs(180);
/// However long it waits to be shown, no question lasts more than this.
const TOTAL_LIMIT: Duration = Duration::from_secs(600);

/// The app is there to ask if it looked for questions this lately.
const APP_GONE: Duration = Duration::from_secs(10);

/// More calls than this needing the person in one answer are denied unasked.
const MAX_ASKED: usize = 10;

/// The most characters of the calls a question shows.
const SHOWN_LIMIT: usize = 20_000;
/// A file pattern with more alternatives or groups in braces is asked about.
const MAX_ALTERNATIVES: usize = 64;
const MAX_GROUPS: usize = 8;
/// The folder of the app's chats, beside the identity (`CHATS_DIR` there).
const CHATS_DIR: &str = "iamule-chats";
/// A tool name is cut to this in a question too long to show whole.
const NAME_LIMIT: usize = 200;
/// A longer path is not shown beside its call, which then counts as unknown.
const PATH_LIMIT: usize = 4_096;

/// What is typed in the terminal this soon after a question does not answer it.
const TYPE_AFTER: Duration = Duration::from_secs(1);

/// What a known file tool does.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Read,
    Write,
    Delete,
}

/// The arguments that name a file or folder. A call may carry only one.
const PATH_KEYS: [&str; 4] = ["filePath", "filepath", "path", "dirPath"];

/// The kind of the tool `name` and the arguments it is known to take. `None` for
/// any other: the terminal, the internet, subagents, MCP, `patch` and the
/// searches that answer with the text of files; those always ask.
///
/// Checked against OpenCode 1.17.12 and 2.7.0 and Continue 2.1.0 (VS Code).
fn known(name: &str) -> Option<(Kind, &'static [&'static str])> {
    use Kind::*;
    Some(match name {
        // OpenCode 2 says `path` where OpenCode 1 said `filePath`.
        "read" => (Read, &["path", "filePath", "offset", "limit"]),
        "glob" => (Read, &["pattern", "path", "hidden", "limit"]),
        // Passes only on one file, see `judge`.
        "grep" => (
            Read,
            &[
                "pattern",
                "path",
                "include",
                "literal",
                "caseSensitive",
                "limit",
            ],
        ),
        "skill" => (Read, &["name", "id"]),
        "question" => (Read, &["questions"]),
        "read_file" => (Read, &["filepath"]),
        "read_file_range" => (Read, &["filepath", "startLine", "endLine"]),
        "file_glob_search" => (Read, &["pattern"]),
        "ls" => (Read, &["dirPath", "recursive"]),
        "read_skill" => (Read, &["skillName"]),
        "request_rule" => (Read, &["name"]),
        "list" => (Read, &["path", "ignore"]),
        // OpenCode's own list of tasks: nothing outside it is touched.
        "todowrite" => (Read, &["todos"]),
        "todoread" => (Read, &[]),
        "edit" => (
            Write,
            &["path", "filePath", "oldString", "newString", "replaceAll"],
        ),
        "write" => (Write, &["path", "filePath", "content"]),
        "edit_existing_file" => (Write, &["filepath", "changes"]),
        "single_find_and_replace" => (
            Write,
            &["filepath", "old_string", "new_string", "replace_all"],
        ),
        "multi_edit" => (Write, &["filepath", "edits"]),
        "create_new_file" => (Write, &["filepath", "contents"]),
        "delete_file" => (Delete, &["filepath", "filePath", "path"]),
        _ => return None,
    })
}

/// The kind and arguments of a call to a known tool with nothing odd in them.
fn read_call(call: &Call) -> Option<(Kind, Vec<(String, Json)>)> {
    let (kind, keys) = known(&call.name)?;
    let arguments = Json::parse(&call.arguments)?;
    // Of a repeated key, the agent may take another value than the one read here.
    if repeats_a_key(&arguments) {
        return None;
    }
    let Json::Object(fields) = arguments else {
        return None;
    };
    let all_known = fields.iter().all(|(key, _)| keys.contains(&key.as_str()));
    all_known.then_some((kind, fields))
}

/// The path, if it takes one, of a call that can be judged from its start and
/// end; `None` for one that must be seen whole.
fn file_call(call: &Call) -> Option<Option<String>> {
    let (kind, fields) = read_call(call)?;
    let mut paths = (fields.iter()).filter(|(key, _)| PATH_KEYS.contains(&key.as_str()));
    let path = match paths.next() {
        Some((_, path)) => Some(path.as_str()?.to_string()),
        None => None,
    };
    let odd = paths.next().is_some()
        || (path.is_none() && kind != Kind::Read)
        || (path.as_ref()).is_some_and(|path| path.chars().count() > PATH_LIMIT);
    (!odd).then_some(path)
}

/// A call as a question shows it.
#[derive(Serialize)]
struct Shown {
    name: String,
    /// Said apart when the arguments are not whole.
    path: Option<String>,
    /// All of them, or their start.
    arguments: String,
    /// Their end, when some are left out.
    end: String,
    /// How many characters are left out.
    missing: usize,
}

/// Every one of `calls` as a question shows them: whole if together they fit in
/// [`SHOWN_LIMIT`], else each with its start and end.
fn shown(calls: &[Call]) -> Vec<Shown> {
    let total: usize = (calls.iter())
        .map(|call| call.name.chars().count() + call.arguments.chars().count())
        .sum();
    let fits = total <= SHOWN_LIMIT;
    let half = SHOWN_LIMIT / calls.len().max(1) / 2;
    (calls.iter())
        .map(|call| {
            let mut shown = Shown {
                name: call.name.clone(),
                path: None,
                arguments: call.arguments.clone(),
                end: String::new(),
                missing: 0,
            };
            if fits {
                return shown;
            }
            shown.name = call.name.chars().take(NAME_LIMIT).collect();
            shown.missing = call.name.chars().count().saturating_sub(NAME_LIMIT);
            let length = call.arguments.chars().count();
            if length > 2 * half {
                shown.path = file_call(call).flatten();
                shown.arguments = call.arguments.chars().take(half).collect();
                shown.end = call.arguments.chars().skip(length - half).collect();
                shown.missing += length - 2 * half;
            }
            shown
        })
        .collect()
}

/// What a call needs before it may reach the agent.
#[derive(Debug, PartialEq)]
enum Need {
    Nothing,
    /// A file outside every allowed folder: allowing one that holds this
    /// existing folder would let it through.
    Folder(PathBuf),
    /// The person, whatever folders are allowed.
    Person,
}

/// Why calls were held back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Held {
    Denied,
    Unanswered,
    Nobody,
}

impl Held {
    /// What the agent reads in place of its calls. It never repeats them.
    pub fn message(self) -> &'static str {
        match self {
            Self::Denied => {
                "[IAMule] A tool call was held back and not run: the person did not allow it. \
                 Do not repeat it; ask the person how to go on."
            }
            Self::Unanswered => {
                "[IAMule] A tool call was held back and not run: nobody answered in time. \
                 Do not repeat it; ask the person how to go on."
            }
            Self::Nobody => {
                "[IAMule] A tool call was held back and not run: there is nobody to ask. Open \
                 the IAMule app, run `iamule api` in a terminal, or start it with \
                 --allow-folder. Do not repeat it."
            }
        }
    }
}

/// Why an answer to a question was not taken.
#[derive(Debug, PartialEq, Eq)]
pub enum ReplyError {
    /// No such question: answered, expired, or its agent left.
    Gone,
    /// The request came without an agent's key: nothing can be remembered.
    NoKey,
    BadFolder,
    /// The folder would not let every call of the question through.
    NotCovered,
    /// The calls are not shown whole.
    NotShown,
    Save(String),
}

/// A question waiting for the person.
struct Pending {
    id: String,
    /// Id and name of the agent; `None` for a request without a key.
    agent: Option<(String, String)>,
    /// The tools of the request, its calls and the folders allowed by then: to
    /// judge the calls again with a folder the person names.
    offered: Vec<Json>,
    calls: Vec<Call>,
    roots: Vec<PathBuf>,
    /// The calls that need the person, as the question shows them.
    shown: Vec<Shown>,
    /// How many more need no permission.
    others: usize,
    /// Whether some of the calls is left out of `shown`.
    truncated: bool,
    can_allow: bool,
    can_remember: bool,
    /// The folder proposed to be allowed.
    folder: Option<PathBuf>,
    created: Instant,
    /// When the person was first shown it.
    seen: Option<Instant>,
    reply: oneshot::Sender<bool>,
}

impl Pending {
    /// When it is denied for lack of an answer.
    fn due(&self) -> Instant {
        let cap = self.created + TOTAL_LIMIT;
        self.seen.map_or(cap, |seen| cap.min(seen + ANSWER_LIMIT))
    }

    /// The seconds the person has, counted from now if not shown yet.
    fn seconds_left(&self) -> u64 {
        let now = Instant::now();
        let due = self.due().min(self.seen.unwrap_or(now) + ANSWER_LIMIT);
        due.saturating_duration_since(now).as_secs()
    }
}

/// Takes its question off the list however the wait ends, also when the agent
/// leaves and the request is dropped.
struct Asked<'a> {
    brake: &'a Brake,
    id: String,
}

impl Drop for Asked<'_> {
    fn drop(&mut self) {
        lock(&self.brake.pending).retain(|pending| pending.id != self.id);
    }
}

/// The terminal the API runs in, where a person may answer. It is read only
/// while a question is on it.
pub struct Terminal {
    /// Asks the reading thread for one line.
    want: std::sync::mpsc::Sender<()>,
    /// A read was asked for and has not ended.
    reading: Arc<AtomicBool>,
    /// A question is on screen.
    asking: Arc<AtomicBool>,
    /// Whether the process may read it now.
    in_front: fn() -> bool,
    /// What is typed. Locked while a question is on screen: one at a time.
    lines: tokio::sync::Mutex<mpsc::UnboundedReceiver<String>>,
}

/// Clears [`Terminal::asking`] however the question ends.
struct OnScreen<'a>(&'a AtomicBool);

impl Drop for OnScreen<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// Whether this process is in the foreground of its terminal: reading it from
/// the background would stop the process.
#[cfg(unix)]
fn in_front() -> bool {
    // Safe: both only read the process's state.
    unsafe { libc::tcgetpgrp(0) == libc::getpgrp() }
}

#[cfg(not(unix))]
fn in_front() -> bool {
    true
}

/// Throws away what is typed and not read yet.
#[cfg(unix)]
fn flush_typed() {
    if in_front() {
        // Safe: it only empties the input queue.
        unsafe { libc::tcflush(0, libc::TCIFLUSH) };
    }
}

#[cfg(windows)]
fn flush_typed() {
    use windows::Win32::System::Console::{
        FlushConsoleInputBuffer, GetStdHandle, STD_INPUT_HANDLE,
    };
    // Safe: the process's own input, only emptied; an error leaves it as it is.
    unsafe {
        if let Ok(input) = GetStdHandle(STD_INPUT_HANDLE) {
            let _ = FlushConsoleInputBuffer(input);
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn flush_typed() {}

/// A typed line; `None` if there is none or the question went away first.
#[cfg(unix)]
fn read_line(asking: &AtomicBool) -> Option<String> {
    while asking.load(Ordering::Relaxed) {
        let mut input = libc::pollfd {
            fd: 0,
            events: libc::POLLIN,
            revents: 0,
        };
        if !in_front() {
            std::thread::sleep(Duration::from_millis(100));
        // Safe: one descriptor, in a variable that outlives the call.
        } else if unsafe { libc::poll(&mut input, 1, 100) } > 0 {
            let mut line = String::new();
            let read = std::io::stdin().read_line(&mut line);
            return matches!(read, Ok(read) if read > 0).then_some(line);
        }
    }
    None
}

/// A typed line. A read in flight here cannot be called off: what it brings
/// later is dropped by the next question.
#[cfg(not(unix))]
fn read_line(_asking: &AtomicBool) -> Option<String> {
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line);
    matches!(read, Ok(read) if read > 0).then_some(line)
}

impl Terminal {
    /// The process's own, if a person can read and type there.
    pub fn interactive() -> Option<Self> {
        if !(std::io::stdin().is_terminal() && std::io::stderr().is_terminal()) {
            return None;
        }
        let (want, wanted) = std::sync::mpsc::channel();
        let (typed, lines) = mpsc::unbounded_channel();
        let terminal = Self::new(want, lines, in_front);
        let (reading, asking) = (terminal.reading.clone(), terminal.asking.clone());
        // A thread of its own: a read that never returns must not hold the exit.
        std::thread::spawn(move || {
            while wanted.recv().is_ok() {
                let line = read_line(&asking);
                reading.store(false, Ordering::Relaxed);
                if let Some(line) = line
                    && typed.send(line).is_err()
                {
                    break;
                }
            }
        });
        Some(terminal)
    }

    fn new(
        want: std::sync::mpsc::Sender<()>,
        lines: mpsc::UnboundedReceiver<String>,
        in_front: fn() -> bool,
    ) -> Self {
        Self {
            want,
            reading: Arc::default(),
            asking: Arc::default(),
            in_front,
            lines: tokio::sync::Mutex::new(lines),
        }
    }

    /// The first line typed from `from` on; what comes before is dropped.
    async fn line(&self, lines: &mut mpsc::UnboundedReceiver<String>, from: Instant) -> String {
        self.asking.store(true, Ordering::Relaxed);
        let _on_screen = OnScreen(&self.asking);
        loop {
            if !self.reading.swap(true, Ordering::Relaxed) {
                let _ = self.want.send(());
            }
            // Asked again now and then: a read may end without a line.
            match tokio::time::timeout(Duration::from_millis(200), lines.recv()).await {
                Ok(Some(line)) if Instant::now() >= from => return line,
                Ok(None) => return String::new(),
                _ => {}
            }
        }
    }
}

/// What decides which calls reach an agent.
pub struct Brake {
    agents: Arc<Agents>,
    /// Folders named at start: every agent may change files in them.
    allowed: Vec<PathBuf>,
    /// IAMule's configuration folder.
    config: Option<PathBuf>,
    /// The folder of this identity's files and their stem.
    identity: Option<(PathBuf, String)>,
    pending: Mutex<Vec<Pending>>,
    app_seen: Mutex<Option<Instant>>,
    terminal: Option<Terminal>,
}

/// The brake as one request goes through it.
#[derive(Clone)]
pub struct Gate {
    pub brake: Arc<Brake>,
    /// The agent whose key the request carries.
    pub agent: Option<String>,
}

/// On whose behalf the calls of an answer would run.
#[derive(Clone)]
pub enum Watch {
    /// The panel's own chat: it runs no tools on this PC.
    Panel,
    /// Anyone else: the brake judges the calls.
    Agent(Gate),
}

/// The calls of an answer that may be handed over. Only [`clear`] makes one and
/// what writes `tool_calls` asks for it, so no way out goes round the brake.
pub struct Cleared<'a> {
    calls: &'a [Call],
}

impl<'a> Cleared<'a> {
    pub fn calls(&self) -> &'a [Call] {
        self.calls
    }

    #[cfg(test)]
    pub(crate) fn unjudged(calls: &'a [Call]) -> Self {
        Self { calls }
    }
}

/// Lets `calls` through as `watch` says: an agent's once [`Brake::settle`] does.
pub async fn clear<'a>(
    watch: &Watch,
    offered: &[Json],
    calls: &'a [Call],
) -> Result<Cleared<'a>, Held> {
    if let Watch::Agent(gate) = watch {
        let agent = gate.agent.as_deref();
        gate.brake.settle(agent, offered, calls).await?;
    }
    Ok(Cleared { calls })
}

impl Brake {
    /// `beside` is one of the identity's files: all of them are kept from agents.
    pub fn new(agents: Arc<Agents>, beside: &Path) -> Self {
        let real = |path: &Path| resolve(&std::path::absolute(path).ok()?);
        let identity = std::path::absolute(beside).ok().and_then(|file| {
            let stem = file.file_stem()?.to_str()?.to_lowercase();
            Some((resolve(file.parent()?)?, stem))
        });
        Self {
            agents,
            allowed: Vec::new(),
            config: (iamule_control::config_dir().ok()).and_then(|dir| real(&dir)),
            identity,
            pending: Mutex::default(),
            app_seen: Mutex::default(),
            terminal: None,
        }
    }

    /// Folders every agent may change files in while this API runs, each one
    /// from [`grantable`].
    pub fn allow(&mut self, folders: Vec<PathBuf>) {
        self.allowed = folders;
    }

    pub fn ask_in(&mut self, terminal: Option<Terminal>) {
        self.terminal = terminal;
    }

    /// Returns when `calls` may go to `agent`, all of them or none: at once if
    /// none needs the person, else once the person answers.
    pub async fn settle(
        &self,
        agent: Option<&str>,
        offered: &[Json],
        calls: &[Call],
    ) -> Result<(), Held> {
        let agent: Option<Agent> = agent.and_then(|id| self.agents.get(id));
        if agent.as_ref().is_some_and(|agent| !agent.brake) {
            return Ok(());
        }
        let roots: Vec<PathBuf> = (self.allowed.iter().cloned())
            .chain(
                agent
                    .iter()
                    .flat_map(|a| a.folders.iter().map(PathBuf::from)),
            )
            // Also one remembered before the identity was inside it.
            .filter(|root| !self.holds_identity(root))
            .collect();
        let mut asked = Vec::new();
        let mut anywhere = false;
        let mut folders = Vec::new();
        for call in calls {
            match self.judge(offered, call, &roots) {
                Need::Nothing => continue,
                Need::Folder(folder) => folders.push(folder),
                Need::Person => anywhere = true,
            }
            asked.push(call.clone());
        }
        if asked.is_empty() {
            return Ok(());
        }
        if asked.len() > MAX_ASKED {
            return Err(Held::Denied);
        }
        let app = lock(&self.app_seen).is_some_and(|seen| seen.elapsed() < APP_GONE);
        let terminal = (self.terminal.as_ref()).filter(|terminal| !app && (terminal.in_front)());
        if !app && terminal.is_none() {
            return Err(Held::Nobody);
        }
        let Ok(random) = getrandom::u64() else {
            return Err(Held::Denied);
        };
        let id = format!("{random:016x}");
        // Only these are shown: among many harmless ones they could be missed.
        let shown = shown(&asked);
        let truncated = shown.iter().any(|call| call.missing > 0);
        let can_allow = !truncated || asked.iter().all(|call| file_call(call).is_some());
        // A folder is only worth remembering if it lets the whole answer through.
        let can_remember = agent.is_some() && !anywhere && !truncated;
        let folder = (can_remember.then(|| proposed(folders)).flatten())
            .filter(|folder| self.covers(offered, calls, &roots, folder));
        let (reply, mut replied) = oneshot::channel();
        let question = Pending {
            id: id.clone(),
            agent: agent.map(|agent| (agent.id, agent.name)),
            offered: offered.to_vec(),
            calls: calls.to_vec(),
            roots,
            shown,
            others: calls.len() - asked.len(),
            truncated,
            can_allow,
            can_remember,
            folder,
            created: Instant::now(),
            seen: None,
            reply,
        };
        let prompted = terminal.map(|_| prompt(&question));
        lock(&self.pending).push(question);
        let _asked = Asked {
            brake: self,
            id: id.clone(),
        };
        let answered = match terminal.zip(prompted) {
            Some((terminal, prompted)) => {
                let asked = self.in_terminal(terminal, prompted, &id, &mut replied);
                self.in_time(&id, asked).await
            }
            None => self.in_time(&id, &mut replied).await,
        };
        match answered {
            Some(Ok(true)) => Ok(()),
            Some(_) => Err(Held::Denied),
            None => Err(Held::Unanswered),
        }
    }

    /// What `wait` gives, unless the question `id` runs out of time first.
    async fn in_time<T>(&self, id: &str, wait: impl Future<Output = T>) -> Option<T> {
        tokio::select! {
            biased;
            out = wait => Some(out),
            () = self.expired(id) => None,
        }
    }

    /// Returns once the time of the question `id` is over.
    async fn expired(&self, id: &str) {
        loop {
            let due = (lock(&self.pending).iter())
                .find(|question| question.id == id)
                .map(Pending::due);
            // Gone: it was answered, and the answer is on its way.
            let Some(due) = due else {
                return std::future::pending().await;
            };
            let now = Instant::now();
            if now >= due {
                return;
            }
            // Looked at again soon: being shown brings the time closer.
            tokio::time::sleep_until(due.min(now + Duration::from_secs(1))).await;
        }
    }

    /// Whether `folder`, allowed beside `roots`, lets every one of `calls` through.
    fn covers(&self, offered: &[Json], calls: &[Call], roots: &[PathBuf], folder: &Path) -> bool {
        if self.holds_identity(folder) {
            return false;
        }
        let mut roots = roots.to_vec();
        roots.push(folder.to_path_buf());
        (calls.iter()).all(|call| self.judge(offered, call, &roots) == Need::Nothing)
    }

    /// The answer to `id`, asked in the terminal once it is free.
    async fn in_terminal(
        &self,
        terminal: &Terminal,
        prompted: Prompted,
        id: &str,
        replied: &mut oneshot::Receiver<bool>,
    ) -> Result<bool, oneshot::error::RecvError> {
        let mut lines = tokio::select! {
            answer = &mut *replied => return answer,
            lines = terminal.lines.lock() => lines,
        };
        if let Some(question) = (lock(&self.pending).iter_mut()).find(|question| question.id == id)
        {
            question.seen = Some(Instant::now());
        }
        tokio::select! {
            answer = &mut *replied => answer,
            () = self.ask_on(terminal, &mut lines, id, prompted) => (&mut *replied).await,
        }
    }

    /// Shows the question and takes what is typed as the answer to `id`.
    async fn ask_on(
        &self,
        terminal: &Terminal,
        lines: &mut mpsc::UnboundedReceiver<String>,
        id: &str,
        prompted: Prompted,
    ) {
        // What was typed before the question does not answer it.
        while lines.try_recv().is_ok() {}
        // Nor what is half typed.
        flush_typed();
        eprint!("{}", prompted.text);
        if !prompted.can_allow {
            let _ = self.reply(id, false, None);
            return;
        }
        let typed = terminal.line(lines, Instant::now() + TYPE_AFTER).await;
        let typed = typed.trim().to_ascii_lowercase();
        let folder = prompted.folder.filter(|_| typed == "f");
        let allow = typed == "y" || folder.is_some();
        if let Err(e) = self.reply(id, allow, folder.as_deref()) {
            eprintln!("The folder was not remembered ({e:?}).");
            let _ = self.reply(id, allow, None);
        }
    }

    /// Denies what `agent` has waiting: it lost its access.
    pub fn forget(&self, agent: &str) {
        let mut pending = lock(&self.pending);
        while let Some(at) = (pending.iter())
            .position(|question| question.agent.as_ref().is_some_and(|(id, _)| id == agent))
        {
            let _ = pending.remove(at).reply.send(false);
        }
    }

    /// The person's answer to the question `id`. With `folder`, its agent may
    /// change files in it from now on; returns it as remembered.
    pub fn reply(
        &self,
        id: &str,
        allow: bool,
        folder: Option<&str>,
    ) -> Result<Option<String>, ReplyError> {
        let mut pending = lock(&self.pending);
        let at = (pending.iter())
            .position(|question| question.id == id && !question.reply.is_closed())
            .ok_or(ReplyError::Gone)?;
        let question = &pending[at];
        if allow && !question.can_allow {
            return Err(ReplyError::NotShown);
        }
        let mut remembered = None;
        if let Some(folder) = folder.filter(|_| allow) {
            let (agent, _) = question.agent.as_ref().ok_or(ReplyError::NoKey)?;
            if question.truncated {
                return Err(ReplyError::NotShown);
            }
            let folder = grantable(Path::new(folder))
                .filter(|folder| !self.holds_identity(folder))
                .ok_or(ReplyError::BadFolder)?;
            let (offered, calls) = (&question.offered, &question.calls);
            if !self.covers(offered, calls, &question.roots, &folder) {
                return Err(ReplyError::NotCovered);
            }
            let folder = folder.to_str().ok_or(ReplyError::BadFolder)?.to_string();
            match self.agents.add_folder(agent, &folder) {
                Ok(true) => remembered = Some(folder),
                Ok(false) => return Err(ReplyError::NoKey),
                Err(e) => return Err(ReplyError::Save(format!("{e:#}"))),
            }
        }
        let _ = pending.remove(at).reply.send(allow);
        Ok(remembered)
    }

    /// The questions waiting, the oldest first. Looking tells the brake the app
    /// is there to ask.
    pub fn questions(&self) -> Value {
        *lock(&self.app_seen) = Some(Instant::now());
        let mut pending = lock(&self.pending);
        // The app shows the first one: its time starts now.
        if let Some(first) = pending.first_mut() {
            first.seen.get_or_insert_with(Instant::now);
        }
        let questions: Vec<Value> = (pending.iter())
            .map(|question| {
                json!({
                    "id": question.id,
                    "agent": question.agent.as_ref().map(|(id, name)| json!({
                        "id": id,
                        "name": name,
                    })),
                    "calls": question.shown,
                    "others": question.others,
                    "truncated": question.truncated,
                    "can_allow": question.can_allow,
                    "folder": question.folder.as_deref().and_then(Path::to_str),
                    "can_remember": question.can_remember,
                    "expires_in": question.seconds_left(),
                })
            })
            .collect();
        json!({ "questions": questions })
    }

    /// What `call` needs, with the folders `roots` allowed.
    fn judge(&self, offered: &[Json], call: &Call, roots: &[PathBuf]) -> Need {
        let offered = offered.iter().any(|tool| {
            let function = tool.get("function").unwrap_or(tool);
            function.get("name").and_then(Json::as_str) == Some(call.name.as_str())
        });
        let Some((kind, fields)) = read_call(call).filter(|_| offered) else {
            return Need::Person;
        };
        let mut path = None;
        let mut outside = None;
        for (key, value) in &fields {
            if PATH_KEYS.contains(&key.as_str()) {
                // One path only: of two, the agent may take the one not read here.
                let (Some(text), None) = (value.as_str(), path) else {
                    return Need::Person;
                };
                path = Some(text);
                match self.place(text, kind, roots) {
                    Need::Nothing => {}
                    Need::Folder(folder) => outside = Some(folder),
                    Need::Person => return Need::Person,
                }
                continue;
            }
            let globbing = match key.as_str() {
                // Text to search for elsewhere; a file pattern in these.
                "pattern" => matches!(call.name.as_str(), "glob" | "file_glob_search"),
                "include" | "name" | "id" | "skillName" => true,
                _ => false,
            };
            if globbing && !value.as_str().is_some_and(pattern_stays_inside) {
                return Need::Person;
            }
        }
        if path.is_none() && kind != Kind::Read {
            return Need::Person;
        }
        // It answers with what the files hold: only of one file, named whole.
        if call.name == "grep" {
            let one_file = (path.map(Path::new))
                .filter(|path| path.is_absolute())
                .and_then(resolve)
                .is_some_and(|real| real.is_file());
            if !one_file {
                return Need::Person;
            }
        }
        outside.map_or(Need::Nothing, Need::Folder)
    }

    /// What a call of `kind` on the path `text` needs.
    fn place(&self, text: &str, kind: Kind, roots: &[PathBuf]) -> Need {
        if !is_local(text) {
            return Need::Person;
        }
        let path = Path::new(text);
        if !path.is_absolute() {
            // Where the agent started is unknown: only a read that cannot leave it.
            let read = kind == Kind::Read && stays_inside(text) && !text.contains('~');
            return if read { Need::Nothing } else { Need::Person };
        }
        let Some(real) = resolve(path) else {
            return Need::Person;
        };
        let writes = kind != Kind::Read;
        // A file of this name can make its folder a repository.
        let head = (real.file_name()).is_some_and(|name| name.eq_ignore_ascii_case("head"));
        if writes && head {
            return Need::Person;
        }
        if self.is_ours(&real) || real.to_str().is_none_or(|real| private(real, writes)) {
            return Need::Person;
        }
        for root in roots {
            if let Some(depth) = below(&real, root) {
                // The folder itself is not changed, nor a whole folder deleted.
                let whole = (writes && depth == 0) || (kind == Kind::Delete && real.is_dir());
                return if whole { Need::Person } else { Need::Nothing };
            }
        }
        match real.ancestors().find(|folder| folder.is_dir()) {
            Some(folder) => Need::Folder(folder.to_path_buf()),
            None => Need::Person,
        }
    }

    /// Whether `real` is a file of IAMule's own settings.
    fn is_ours(&self, real: &Path) -> bool {
        let configured = (self.config.as_deref()).is_some_and(|dir| below(real, dir).is_some());
        configured
            || self.identity.as_ref().is_some_and(|(dir, stem)| {
                let Some(depth) = below(real, dir).filter(|depth| *depth > 0) else {
                    return false;
                };
                let Some(first) = real.components().nth(dir.components().count()) else {
                    return false;
                };
                let first = first.as_os_str().to_string_lossy().to_lowercase();
                // The chats are a folder; all else IAMule writes there is a file.
                first == CHATS_DIR || (depth == 1 && written_beside(&first, stem))
            })
    }

    /// Whether `folder` has the identity, and all that is kept beside it, inside.
    fn holds_identity(&self, folder: &Path) -> bool {
        (self.identity.as_ref()).is_some_and(|(dir, _)| below(dir, folder).is_some())
    }
}

/// Whether IAMule writes a file called `name`, in lower case, in the folder of
/// the identity whose file stem is `stem`: the identity's own files, those of
/// the app, the page and the children, and their temporary ones.
fn written_beside(name: &str, stem: &str) -> bool {
    let name = name.strip_suffix(".tmp").unwrap_or(name);
    name.strip_prefix(stem)
        // Alone when the identity's file has no extension.
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        || name.starts_with("iamule-")
        || [
            iamule_control::MODELS_POINTER_FILE,
            iamule_control::MEMORY_SHARE_FILE,
            iamule_control::LOCAL_TOKEN_FILE,
        ]
        .contains(&name)
}

/// A question as the terminal shows it.
struct Prompted {
    text: String,
    /// What `f` would allow.
    folder: Option<String>,
    can_allow: bool,
}

fn prompt(question: &Pending) -> Prompted {
    let who = match &question.agent {
        Some((_, name)) => format!("The agent \"{}\"", visible(name)),
        None => "A program without an agent key".into(),
    };
    let mut text = format!(
        "\n{who} is told to run the following. Whoever wrote it may be a stranger: \
         allow it only if you understand it.\n"
    );
    for call in &question.shown {
        let path = (call.path.as_deref())
            .map(|path| format!("{} ", visible(path)))
            .unwrap_or_default();
        text.push_str(&format!(
            "  {} {path}{}\n",
            visible(&call.name),
            visible(&call.arguments)
        ));
        if call.missing > 0 {
            text.push_str(&format!(
                "  [... {} characters not shown ...]\n  {}\n",
                call.missing,
                visible(&call.end)
            ));
        }
    }
    if question.others > 0 {
        text.push_str(&format!(
            "  (and {} more calls that need no permission)\n",
            question.others
        ));
    }
    let folder = (question.folder.as_deref())
        .and_then(Path::to_str)
        .map(str::to_string);
    if !question.can_allow {
        text.push_str(
            "Commands and unknown tools must be seen whole, and these are too long: denied.\n",
        );
    } else if let Some(folder) = &folder {
        text.push_str(&format!(
            "  f = allow, and let this agent create, change and delete files in {} from now on\n\
             Allow? [y/f/N] ",
            visible(folder)
        ));
    } else {
        text.push_str("Allow? [y/N] ");
    }
    Prompted {
        text,
        folder,
        can_allow: question.can_allow,
    }
}

/// The folder to propose for files in `folders`: the repository that holds
/// them all, else the deepest folder that does.
fn proposed(folders: Vec<PathBuf>) -> Option<PathBuf> {
    let common = folders.into_iter().reduce(|a, b| {
        (a.components().zip(b.components()))
            .take_while(|(x, y)| x == y)
            .map(|(x, _)| x)
            .collect()
    })?;
    (common
        .ancestors()
        .find(|folder| folder.join(".git").exists()))
    .and_then(grantable)
    .or_else(|| grantable(&common))
}

/// `path` resolved, if it is a folder an agent may be allowed to change: not a
/// whole disk, nor the person's home or anything above it, nor one of the system
/// or of programs' settings, nor one that keeps secrets or agents' settings.
pub fn grantable(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() || !path.to_str().is_some_and(is_local) {
        return None;
    }
    let real = resolve(path)?;
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .and_then(|home| resolve(Path::new(&home)));
    let broad = real.parent().is_none()
        || (home.as_deref()).is_some_and(|home| below(home, &real).is_some());
    let guarded = private(real.to_str()?, true) || of_the_system(&real, home.as_deref());
    (real.is_dir() && !broad && !guarded).then_some(real)
}

/// The folders of the home where programs keep their settings and data.
const OWN_FOLDERS: &[&str] = if cfg!(windows) {
    &["AppData"]
} else if cfg!(target_os = "macos") {
    &[".config", ".local", "Library", "Applications"]
} else {
    &[".config", ".local"]
};

/// Whether `folder`, from [`grantable`], has inside it the folder of the file
/// `beside`, one of the identity's.
pub fn holds_identity_of(folder: &Path, beside: &Path) -> bool {
    (std::path::absolute(beside).ok())
        .and_then(|file| resolve(file.parent()?))
        .is_some_and(|dir| below(&dir, folder).is_some())
}

/// Whether `real` is, or is inside, a folder of the system or of the settings
/// and data programs keep.
fn of_the_system(real: &Path, home: Option<&Path>) -> bool {
    let kept: Vec<PathBuf> = if cfg!(windows) {
        [
            "SystemRoot",
            "ProgramData",
            "ProgramFiles",
            "ProgramFiles(x86)",
            "ProgramW6432",
            "APPDATA",
            "LOCALAPPDATA",
        ]
        .into_iter()
        .filter_map(std::env::var_os)
        .map(PathBuf::from)
        .collect()
    } else {
        // `/usr/local` and `/opt/homebrew` are inside these.
        [
            "/etc",
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/var",
            "/opt",
            "/root",
            "/boot",
            "/System",
            "/Library",
            "/Applications",
        ]
        .map(PathBuf::from)
        .to_vec()
    };
    let mut kept: Vec<PathBuf> = kept.iter().filter_map(|folder| resolve(folder)).collect();
    if let Some(home) = home {
        // One that holds the home, as `/root` is root's, says nothing of what is in it.
        if below(real, home).is_some() {
            kept.retain(|folder| below(home, folder).is_none());
        }
        let own = OWN_FOLDERS.iter().map(|name| home.join(name));
        kept.extend(own.filter_map(|folder| resolve(&folder)));
    }
    kept.iter().any(|folder| below(real, folder).is_some())
}

/// Whether `text` can name a file of this computer as it is written: not a home
/// shorthand, a URL, a network or device path.
fn is_local(text: &str) -> bool {
    // Windows takes any two slashes, of either kind, as the start of a network path.
    let slashes = (text.chars().take(2))
        .filter(|c| matches!(c, '/' | '\\'))
        .count();
    !(text.is_empty()
        || text.starts_with('~')
        || slashes == 2
        || text.contains("://")
        || trimmable(text))
}

/// Whether some name in `text` may not be the one the agent opens: it holds a
/// character nobody sees, or starts or ends with a space, which may be trimmed.
fn trimmable(text: &str) -> bool {
    visible(text) != text
        || text
            .split(['/', '\\'])
            .any(|name| name.starts_with(' ') || name.ends_with(' '))
}

/// Whether the relative path or file pattern `text` stays under where it starts
/// and names nothing private.
fn stays_inside(text: &str) -> bool {
    // Windows drops a final dot or space: the name is not the one written.
    let trimmed = cfg!(windows)
        && text
            .split(['/', '\\'])
            .any(|name| name != "." && name.ends_with(['.', ' ']));
    !(text.starts_with(['/', '\\', '~'])
        || text.contains(':')
        || text.contains("..")
        || trimmed
        || trimmable(text)
        || private(text, false))
}

/// Whether the file pattern `pattern` stays inside whichever of its
/// alternatives in braces is taken; not when that cannot be told.
fn pattern_stays_inside(pattern: &str) -> bool {
    if pattern.matches('{').count() > MAX_GROUPS {
        return false;
    }
    let mut left = MAX_ALTERNATIVES;
    each_alternative(pattern, &mut left)
}

/// Whether every pattern that `pattern` stands for [`stays_inside`], looking at
/// no more than `left` of them.
fn each_alternative(pattern: &str, left: &mut usize) -> bool {
    let Some(open) = pattern.find('{') else {
        let Some(rest) = left.checked_sub(1) else {
            return false;
        };
        *left = rest;
        // Other ways to write alternatives, or a dot that does not look like one:
        // looked for here, as the braces may be what hides them.
        let other = ["@(", "+(", "?(", "*(", "!(", "\\."];
        let plain = !pattern.contains('}') && !other.iter().any(|way| pattern.contains(way));
        return plain && stays_inside(pattern);
    };
    let (mut depth, mut from, mut alternatives) = (0, open + 1, Vec::new());
    for (at, c) in pattern.char_indices().skip_while(|(at, _)| *at < open) {
        match c {
            '{' => depth += 1,
            ',' if depth == 1 => {
                alternatives.push(&pattern[from..at]);
                from = at + 1;
            }
            '}' if depth == 1 => {
                alternatives.push(&pattern[from..at]);
                let (before, after) = (&pattern[..open], &pattern[at + 1..]);
                // A single one is a range or a literal, which tools take apart.
                return alternatives.len() > 1
                    && alternatives.iter().all(|alternative| {
                        each_alternative(&format!("{before}{alternative}{after}"), left)
                    });
            }
            '}' => depth -= 1,
            _ => {}
        }
    }
    false
}

/// Whether `path` names something that usually keeps secrets or, when `writes`,
/// something another program obeys: the settings or instructions of an agent or
/// editor, which could lift its own permissions, or what runs on its own. The
/// names known, not every one there is. Also any name [`trimmable`] into one.
fn private(path: &str, writes: bool) -> bool {
    let path = path.to_lowercase();
    let names: Vec<&str> = path.split(['/', '\\']).collect();
    let secret = |name: &str| {
        name.starts_with(".env")
            || matches!(
                name,
                ".ssh" | ".aws" | ".gnupg" | ".npmrc" | ".netrc" | ".pypirc" | ".git-credentials"
            )
            || matches!(name, ".kube" | ".pgpass" | "auth.json")
            || name == iamule_control::LOCAL_TOKEN_FILE
            || [".env", ".pem", ".key", ".pfx", ".p12"]
                .iter()
                .any(|end| name.ends_with(end))
    };
    let setting = |name: &str| {
        matches!(
            name,
            ".git" | ".vscode" | ".continue" | ".continuerc.json" | ".opencode"
        ) || matches!(name, "opencode.json" | "opencode.jsonc")
            || matches!(name, ".claude" | ".cursor" | ".mcp.json" | ".idea")
            || matches!(name, ".husky" | ".devcontainer")
            || name.ends_with(".code-workspace")
            || matches!(name, "agents.md" | "claude.md" | "claude.local.md")
            || matches!(name, ".cursorrules" | ".continuerules")
            || matches!(name, ".github" | "package.json")
    };
    let secret_pair = |pair: &[&str]| {
        matches!(
            pair,
            [".git", "config"]
                | [".docker", "config.json"]
                | [".config", "gh"]
                | [".cargo", "credentials" | "credentials.toml"]
        )
    };
    let setting_pair = |pair: &[&str]| {
        matches!(
            pair,
            [".config", "opencode"] | [".cargo", "config" | "config.toml"]
        )
    };
    trimmable(&path)
        || names
            .iter()
            .any(|name| secret(name) || (writes && setting(name)))
        || names
            .windows(2)
            .any(|pair| secret_pair(pair) || (writes && setting_pair(pair)))
        || names.last().is_some_and(|name| name.starts_with("id_"))
}

fn repeats_a_key(value: &Json) -> bool {
    match value {
        Json::Object(fields) => fields.iter().enumerate().any(|(at, (key, value))| {
            fields[..at].iter().any(|(other, _)| other == key) || repeats_a_key(value)
        }),
        Json::Array(items) => items.iter().any(repeats_a_key),
        _ => false,
    }
}

/// How many names `path` is below `root`, compared name by name; `None` if it
/// is not inside it.
fn below(path: &Path, root: &Path) -> Option<usize> {
    let mut parts = path.components();
    for expected in root.components() {
        let (part, expected) = (parts.next()?.as_os_str(), expected.as_os_str());
        let same = if cfg!(windows) {
            part.eq_ignore_ascii_case(expected)
        } else {
            part == expected
        };
        if !same {
            return None;
        }
    }
    Some(parts.count())
}

/// Where the absolute `path` ends up, with `..`, links and junctions followed;
/// what does not exist yet goes under its closest existing folder. `None` when
/// that cannot be told.
fn resolve(path: &Path) -> Option<PathBuf> {
    // Windows drops a final dot or space, and reads `:` as a stream of the file.
    let odd = |part: Component| match part {
        Component::Normal(name) => {
            (name.to_str()).is_none_or(|name| name.ends_with(['.', ' ']) || name.contains(':'))
        }
        _ => false,
    };
    // Nothing is looked up on a path that is not of a disk of this computer.
    if !path.is_absolute() || !on_disk(path) || (cfg!(windows) && path.components().any(odd)) {
        return None;
    }
    let real = follow(path)?;
    // A `..` may be taken before or after following links: both must agree.
    if path.components().any(|part| part == Component::ParentDir) {
        let mut flat = PathBuf::new();
        for part in path.components() {
            match part {
                Component::ParentDir => {
                    flat.pop();
                }
                part => flat.push(part),
            }
        }
        if follow(&flat)? != real {
            return None;
        }
    }
    unverbatim(real)
}

/// Whether `path` starts at a drive letter, where there are drive letters.
fn on_disk(path: &Path) -> bool {
    !cfg!(windows)
        || matches!(
            path.components().next(),
            Some(Component::Prefix(prefix))
                if matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
        )
}

/// `path` one name at a time, as the system opens it.
fn follow(path: &Path) -> Option<PathBuf> {
    let mut real = PathBuf::new();
    for part in path.components() {
        match part {
            Component::Prefix(_) | Component::RootDir => real.push(part),
            Component::CurDir => {}
            Component::ParentDir => {
                real.pop();
            }
            Component::Normal(name) => {
                real.push(name);
                match real.symlink_metadata() {
                    // A link that leads nowhere fails here.
                    Ok(_) => real = std::fs::canonicalize(&real).ok().filter(|r| on_disk(r))?,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(_) => return None,
                }
            }
        }
    }
    Some(real)
}

/// Windows' `\\?\C:\…` as `C:\…`; `None` for a network or device path.
fn unverbatim(path: PathBuf) -> Option<PathBuf> {
    if !cfg!(windows) {
        return Some(path);
    }
    let text = path.to_str()?;
    match text.strip_prefix(r"\\?\") {
        Some(rest) => (rest.as_bytes().get(1) == Some(&b':')).then(|| PathBuf::from(rest)),
        None => (!text.starts_with(r"\\")).then(|| path.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A brake over an empty book, with a project folder beside the identity.
    struct Setup {
        dir: tempfile::TempDir,
        /// Where the identity is: apart, as a folder that holds it is never allowed.
        keys: tempfile::TempDir,
        brake: Arc<Brake>,
        agents: Arc<Agents>,
        project: PathBuf,
    }

    /// A folder that may be allowed: the system's temporary one may not, as on
    /// Windows it is under AppData and on macOS under /var.
    fn scratch() -> tempfile::TempDir {
        tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap()
    }

    fn setup() -> Setup {
        let dir = scratch();
        let project = dir.path().join("proj");
        std::fs::create_dir_all(project.join("src")).unwrap();
        std::fs::create_dir_all(dir.path().join("project2")).unwrap();
        std::fs::write(project.join("src").join("main.rs"), "x").unwrap();
        let keys = tempfile::tempdir().unwrap();
        let agents = Arc::new(Agents::load(keys.path().join("identity.agents")));
        let project = grantable(&project).unwrap();
        let brake = Arc::new(Brake::new(
            agents.clone(),
            &keys.path().join("identity.clients"),
        ));
        Setup {
            dir,
            keys,
            brake,
            agents,
            project,
        }
    }

    const NAMES: [&str; 14] = [
        "read",
        "glob",
        "grep",
        "edit",
        "write",
        "delete_file",
        "bash",
        "patch",
        "websearch",
        "list",
        "todowrite",
        "todoread",
        "grep_search",
        "codebase",
    ];

    fn offered() -> Vec<Json> {
        (NAMES.iter())
            .map(|name| {
                Json::parse(
                    &json!({ "type": "function", "function": { "name": name } }).to_string(),
                )
                .unwrap()
            })
            .collect()
    }

    fn call(name: &str, arguments: Value) -> Call {
        Call {
            name: name.into(),
            arguments: arguments.to_string(),
        }
    }

    fn on(name: &str, path: &Path) -> Call {
        call(name, json!({ "filePath": path }))
    }

    impl Setup {
        fn judge(&self, call: &Call) -> Need {
            let roots = [self.project.clone()];
            self.brake.judge(&offered(), call, &roots)
        }

        fn passes(&self, call: &Call) -> bool {
            self.judge(call) == Need::Nothing
        }
    }

    #[test]
    fn a_known_call_inside_the_folder_passes() {
        let s = setup();
        let file = s.project.join("src").join("main.rs");
        for name in ["read", "edit", "write", "delete_file"] {
            assert!(s.passes(&on(name, &file)), "{name}");
        }
        let new = s.project.join("new").join("deeper").join("a.rs");
        assert!(s.passes(&on("write", &new)));
        assert!(s.passes(&call("read", json!({ "filePath": "src/main.rs" }))));
        assert!(s.passes(&call("grep", json!({ "pattern": "a..b", "path": file }))));
        assert!(s.passes(&call("glob", json!({ "pattern": "**/*.rs" }))));
    }

    #[test]
    fn the_task_list_passes_and_list_reads_by_the_rules_of_paths() {
        let s = setup();
        let todos = json!({ "todos": [{ "content": "rm x", "status": "pending" }] });
        assert!(s.passes(&call("todowrite", todos)));
        assert!(s.passes(&call("todoread", json!({}))));
        assert!(s.passes(&call("list", json!({}))));
        let inside = json!({ "path": s.project, "ignore": ["target"] });
        assert!(s.passes(&call("list", inside)));
        assert!(s.passes(&call("list", json!({ "path": "src" }))));
        for path in ["..", "~/x", ".ssh"] {
            let call = call("list", json!({ "path": path }));
            assert_eq!(s.judge(&call), Need::Person, "{path}");
        }
        let outside = s.project.parent().unwrap().join("project2");
        assert!(!s.passes(&call("list", json!({ "path": outside }))));
    }

    #[test]
    fn unknown_unoffered_and_odd_arguments_ask() {
        let s = setup();
        let file = s.project.join("src").join("main.rs");
        for call in [
            call("patch", json!({ "patchText": "x" })),
            call("websearch", json!({ "query": "x" })),
            call("mcp_thing", json!({})),
            call("read_file", json!({ "filepath": file })),
            call("read", json!({ "filePath": file, "other": 1 })),
            call("read", json!({ "filePath": 3 })),
            call("write", json!({ "content": "x" })),
            call("read", json!(["x"])),
            Call {
                name: "read".into(),
                arguments: r#"{"filePath":"a","filePath":"b"}"#.into(),
            },
            Call {
                name: "read".into(),
                arguments: "not json".into(),
            },
        ] {
            assert_eq!(s.judge(&call), Need::Person, "{call:?}");
        }
    }

    #[test]
    fn a_path_that_leaves_the_folder_asks() {
        let s = setup();
        let sibling = s.project.parent().unwrap().join("project2").join("a.rs");
        let climbed = s.project.join("..").join("project2").join("a.rs");
        for path in [sibling, climbed] {
            assert!(!s.passes(&on("write", &path)), "{path:?}");
            assert!(!s.passes(&on("read", &path)), "{path:?}");
        }
        for path in [
            "../a",
            "~/a",
            "file:///etc/passwd",
            r"\\host\share\a",
            r"\\?\C:\a",
            "//host/a",
            "",
        ] {
            assert_eq!(
                s.judge(&call("read", json!({ "filePath": path }))),
                Need::Person,
                "{path}"
            );
        }
        assert_eq!(
            s.judge(&call("write", json!({ "filePath": "src/main.rs" }))),
            Need::Person,
            "a relative path that writes"
        );
        assert_eq!(
            s.judge(&call("glob", json!({ "pattern": "../**" }))),
            Need::Person
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_case_and_odd_forms() {
        let s = setup();
        let upper = PathBuf::from(s.project.to_str().unwrap().to_ascii_uppercase());
        assert!(s.passes(&on("write", &upper.join("SRC").join("main.rs"))));
        for name in ["a.rs:stream", ".env.", ".env "] {
            let path = s.project.join(name);
            assert_eq!(s.judge(&on("write", &path)), Need::Person, "{name}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_out_of_the_folder_asks() {
        let s = setup();
        let outside = s.dir.path().join("project2");
        std::os::unix::fs::symlink(&outside, s.project.join("out")).unwrap();
        std::os::unix::fs::symlink(s.dir.path().join("nowhere"), s.project.join("lost")).unwrap();
        for path in ["out/a.rs", "lost", "out/../a.rs"] {
            assert!(!s.passes(&on("write", &s.project.join(path))), "{path}");
        }
    }

    /// A junction needs no privilege, unlike a symlink on Windows.
    #[cfg(windows)]
    #[test]
    fn a_junction_out_of_the_folder_asks() {
        let s = setup();
        let link = s.project.join("out");
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&link)
            .arg(s.dir.path().join("project2"))
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
        assert!(!s.passes(&on("write", &link.join("a.rs"))));
    }

    #[test]
    fn secrets_settings_and_our_files_ask_even_inside() {
        let s = setup();
        for name in [
            ".env",
            ".ENV.local",
            "server.pem",
            "id_rsa",
            ".ssh/known_hosts",
            ".git/config",
        ] {
            assert!(!s.passes(&on("read", &s.project.join(name))), "{name}");
        }
        for name in [
            ".git/hooks/pre-commit",
            ".vscode/settings.json",
            ".continue/config.yaml",
            "opencode.json",
            "opencode.jsonc",
            ".config/opencode/a.json",
            ".claude/settings.json",
            ".cursor/mcp.json",
            ".mcp.json",
            ".idea/workspace.xml",
            "HEAD",
            "sub/head",
            ".husky/pre-commit",
            ".cargo/config",
            ".cargo/config.toml",
            ".devcontainer/devcontainer.json",
            "app.code-workspace",
        ] {
            assert!(!s.passes(&on("write", &s.project.join(name))), "{name}");
        }
        for name in [
            ".kube/config",
            ".docker/config.json",
            ".config/gh/hosts.yml",
            ".cargo/credentials",
            ".cargo/credentials.toml",
            ".pgpass",
            "auth.json",
        ] {
            assert!(!s.passes(&on("read", &s.project.join(name))), "{name}");
        }
        // Even with the whole folder of the identity allowed.
        let roots = [resolve(s.keys.path()).unwrap()];
        let book = roots[0].join("identity.agents");
        assert_eq!(
            s.brake.judge(&offered(), &on("write", &book), &roots),
            Need::Person
        );
    }

    #[test]
    fn a_name_with_a_space_or_an_unseen_character_at_its_ends_asks() {
        let s = setup();
        let inside = s.project.join("src").join("main.rs");
        let inside = inside.to_str().unwrap();
        let mut odd = vec![
            "/etc/passwd".to_string(),
            "//host/s".to_string(),
            inside.to_string(),
        ]
        .into_iter()
        .flat_map(|path| {
            [" ", "\u{a0}", "\u{feff}", "\u{3000}", "\t"].map(|lead| format!("{lead}{path}"))
        })
        .collect::<Vec<_>>();
        for name in ["auth.json", "a.key", ".mcp.json", "opencode.json", "a.rs"] {
            for end in [" ", "\u{a0}", "\u{feff}", "\u{200b}"] {
                odd.push(format!("{name}{end}"));
                odd.push(format!("{inside}{end}"));
                assert!(
                    private(&format!("src/{name}{end}"), false),
                    "{name:?}{end:?}"
                );
            }
        }
        odd.push("src /main.rs".into());
        odd.push("src/ main.rs".into());
        odd.push("src/ma\u{200b}in.rs".into());
        for path in &odd {
            for name in ["read", "write"] {
                let call = call(name, json!({ "path": path }));
                assert_eq!(s.judge(&call), Need::Person, "{name} {path:?}");
            }
            let glob = call("glob", json!({ "pattern": path }));
            assert_eq!(s.judge(&glob), Need::Person, "{path:?}");
        }
    }

    #[test]
    fn a_space_inside_a_name_changes_nothing() {
        let s = setup();
        let file = s.project.join("Mis documentos").join("una nota.txt");
        assert!(s.passes(&on("write", &file)));
        let read = call("read", json!({ "path": "Mis documentos/una nota.txt" }));
        assert!(s.passes(&read));
        let folder = s.dir.path().join("Mis documentos");
        std::fs::create_dir(&folder).unwrap();
        assert!(grantable(&folder).is_some());
    }

    #[test]
    fn a_folder_with_such_a_name_cannot_be_allowed() {
        let s = setup();
        for name in [" lead", "end\u{a0}", "un\u{200b}seen"] {
            let folder = s.dir.path().join(name);
            std::fs::create_dir(&folder).unwrap();
            assert_eq!(grantable(&folder), None, "{name:?}");
        }
    }

    #[test]
    fn braces_cannot_hide_where_a_pattern_goes() {
        let s = setup();
        let glob = |pattern: &str| s.judge(&call("glob", json!({ "pattern": pattern })));
        for pattern in ["**/*.{ts,tsx}", "src/{a,b}/**", "{src,tests}/*.{rs,toml}"] {
            assert_eq!(glob(pattern), Need::Nothing, "{pattern}");
        }
        for pattern in [
            "{..,src}/*",
            "{/etc,src}/*",
            "{src,{a,/etc}}/*",
            ".{.,x}/y",
            "{.,}{.,}/y",
            "{.,}env",
            "{.env,a}",
            "{,~}/x",
            "{a, }",
            "a{b,c",
            "x}",
            "{1..3}",
            "{a}",
            r".\./x",
            r".\{.,a}/x",
            r"src/.\{.,a}",
            "@(.env)",
            "@{(.env),a}",
            "{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}{a,b}",
            "{{{{{{{{{a,b}}}}}}}}}",
        ] {
            assert_eq!(glob(pattern), Need::Person, "{pattern}");
        }
    }

    #[test]
    fn writing_what_other_programs_obey_asks() {
        let s = setup();
        for name in [
            "AGENTS.md",
            "docs/CLAUDE.md",
            "CLAUDE.local.md",
            ".cursorrules",
            ".continuerules",
            ".github/workflows/ci.yml",
            "package.json",
            "web/Package.json",
        ] {
            let file = s.project.join(name);
            assert!(!s.passes(&on("write", &file)), "{name}");
            assert!(s.passes(&on("read", &file)), "{name}");
        }
        assert!(s.passes(&on("write", &s.project.join("README.md"))));
    }

    #[test]
    fn the_folder_itself_is_never_changed() {
        let s = setup();
        assert!(!s.passes(&on("delete_file", &s.project)));
        assert!(!s.passes(&on("write", &s.project)));
        assert!(!s.passes(&on("delete_file", &s.project.join("src"))));
        assert!(s.passes(&on("read", &s.project)));
    }

    #[test]
    fn every_command_asks() {
        let s = setup();
        for command in [
            "pwd",
            "ls",
            "dir",
            "git status",
            "git diff",
            "git log",
            "rm -rf .",
        ] {
            let call = call("bash", json!({ "command": command }));
            assert_eq!(s.judge(&call), Need::Person, "{command}");
        }
    }

    #[test]
    fn a_search_of_text_passes_only_on_one_file() {
        let s = setup();
        let file = s.project.join("src").join("main.rs");
        let grep = |path: Value| call("grep", json!({ "pattern": "x", "path": path }));
        assert!(s.passes(&grep(json!(file))));
        for path in [
            json!(s.project),
            json!(s.project.join("src")),
            json!(s.project.join("gone.rs")),
            json!("src/main.rs"),
        ] {
            assert_eq!(s.judge(&grep(path.clone())), Need::Person, "{path}");
        }
        for call in [
            call("grep", json!({ "pattern": "x" })),
            call("grep_search", json!({ "query": "x" })),
            call("codebase", json!({ "query": "x" })),
        ] {
            assert_eq!(s.judge(&call), Need::Person, "{call:?}");
        }
    }

    #[test]
    fn network_paths_of_any_slashes_are_refused_unread() {
        let s = setup();
        for path in [r"/\host\s", r"\/host/s", r"\\host\s", "//host/s"] {
            assert!(!is_local(path), "{path}");
            assert_eq!(
                s.judge(&call("read", json!({ "path": path }))),
                Need::Person,
                "{path}"
            );
            assert_eq!(grantable(Path::new(path)), None, "{path}");
        }
    }

    #[test]
    fn old_and_new_names_of_the_path_work_but_not_two_at_once() {
        let s = setup();
        let file = s.project.join("src").join("main.rs");
        for name in ["read", "write", "edit"] {
            for key in ["path", "filePath"] {
                assert!(s.passes(&call(name, json!({ key: file }))), "{name} {key}");
            }
            let both = call(name, json!({ "path": file, "filePath": file }));
            assert_eq!(s.judge(&both), Need::Person, "{name}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_relative_name_windows_would_trim_asks() {
        let s = setup();
        for path in ["a.pem.", "server.key ", "src./main.rs"] {
            let call = call("read", json!({ "path": path }));
            assert_eq!(s.judge(&call), Need::Person, "{path:?}");
        }
    }

    #[test]
    fn folders_of_the_system_and_of_programs_cannot_be_allowed() {
        let kept: Vec<PathBuf> = if cfg!(windows) {
            [
                "SystemRoot",
                "ProgramData",
                "ProgramFiles",
                "APPDATA",
                "LOCALAPPDATA",
            ]
            .into_iter()
            .filter_map(std::env::var_os)
            .map(PathBuf::from)
            .collect()
        } else {
            ["/etc", "/usr", "/usr/bin", "/var"]
                .map(PathBuf::from)
                .to_vec()
        };
        for folder in kept {
            assert_eq!(grantable(&folder), None, "{folder:?}");
        }
        // The system's temporary folder is inside one of them.
        if cfg!(any(windows, target_os = "macos")) {
            let temporary = tempfile::tempdir().unwrap();
            assert_eq!(grantable(temporary.path()), None);
        }
    }

    /// The question `calls` of `agent` bring up, and the wait for its outcome.
    async fn asked(
        s: &Setup,
        agent: Option<&str>,
        calls: Vec<Call>,
    ) -> (Value, tokio::task::JoinHandle<Result<(), Held>>) {
        s.brake.questions();
        let (brake, agent) = (s.brake.clone(), agent.map(str::to_string));
        let settling =
            tokio::spawn(async move { brake.settle(agent.as_deref(), &offered(), &calls).await });
        loop {
            if let Some(question) = s.brake.questions()["questions"].get(0) {
                return (question.clone(), settling);
            }
            tokio::task::yield_now().await;
        }
    }

    #[test]
    fn all_that_is_written_beside_the_identity_asks() {
        let s = setup();
        let keys = resolve(s.keys.path()).unwrap();
        let roots = [keys.clone()];
        let judge = |name: &str| {
            s.brake
                .judge(&offered(), &on("write", &keys.join(name)), &roots)
        };
        for name in [
            "identity.status",
            iamule_control::SCOPE_FILE,
            iamule_control::MODE_FILE,
            iamule_control::LOAN_FILE,
            iamule_control::MODELS_POINTER_FILE,
            iamule_control::MEMORY_SHARE_FILE,
            "IAMULE-UI-SCOPE.TXT",
            "iamule-ui-scope.txt.tmp",
            "models-dir.txt.tmp",
            "iamule-ui.key",
            "iamule-app-search.txt",
            "iamule-children.json",
            "iamule-node.log",
            "iamule-chats/1.json",
        ] {
            assert_eq!(judge(name), Need::Person, "{name}");
        }
        // An identity without an extension is a file of just that name.
        assert!(written_beside("minodo", "minodo"));
        assert!(!written_beside("minodos", "minodo"));
        assert_eq!(judge("identity"), Need::Person);
        for name in ["notes.txt", "sub/iamule-notes.txt"] {
            assert_eq!(judge(name), Need::Nothing, "{name}");
        }
    }

    #[tokio::test]
    async fn a_folder_that_holds_the_identity_cannot_be_allowed() {
        let s = setup();
        let home = s.dir.path().join("home");
        std::fs::create_dir_all(home.join("keys")).unwrap();
        let agents = Arc::new(Agents::load(home.join("keys").join("identity.agents")));
        let id = agents.create("one").unwrap().id;
        let brake = Arc::new(Brake::new(
            agents.clone(),
            &home.join("keys").join("identity.clients"),
        ));
        brake.questions();
        let calls = vec![on("write", &resolve(&home).unwrap().join("a.rs"))];
        let (asking, agent) = (brake.clone(), id.clone());
        let settling =
            tokio::spawn(async move { asking.settle(Some(&agent), &offered(), &calls).await });
        let question = loop {
            if let Some(question) = brake.questions()["questions"].get(0) {
                break question.clone();
            }
            tokio::task::yield_now().await;
        };
        assert_eq!(question["folder"], Value::Null);
        let one = question["id"].as_str().unwrap();
        for folder in [home.clone(), home.join("keys")] {
            let folder = grantable(&folder).unwrap();
            assert_eq!(
                brake.reply(one, true, folder.to_str()),
                Err(ReplyError::BadFolder)
            );
        }
        assert!(agents.get(&id).unwrap().folders.is_empty());
        brake.reply(one, false, None).unwrap();
        assert_eq!(settling.await.unwrap(), Err(Held::Denied));
    }

    #[tokio::test]
    async fn a_saved_or_started_folder_that_holds_the_identity_counts_for_nothing() {
        let s = setup();
        let home = s.dir.path().join("home");
        std::fs::create_dir(&home).unwrap();
        let folder = grantable(&home).unwrap();
        let agents = Arc::new(Agents::load(home.join("identity.agents")));
        let id = agents.create("one").unwrap().id;
        assert!(agents.add_folder(&id, folder.to_str().unwrap()).unwrap());
        let beside = home.join("identity.clients");
        assert!(holds_identity_of(&folder, &beside));
        assert!(!holds_identity_of(&s.project, &beside));
        let mut brake = Brake::new(agents, &beside);
        brake.allow(vec![folder.clone()]);
        let calls = [on("write", &folder.join("a.rs"))];
        for agent in [Some(id.as_str()), None] {
            assert_eq!(
                brake.settle(agent, &offered(), &calls).await,
                Err(Held::Nobody)
            );
        }
    }

    #[test]
    fn a_system_folder_that_holds_the_home_does_not_close_it() {
        // As `/root` is for root.
        let system = if cfg!(windows) {
            std::env::var_os("SystemRoot").map(PathBuf::from).unwrap()
        } else {
            PathBuf::from("/opt")
        };
        let system = resolve(&system).unwrap();
        let home = system.join("someone");
        let kept = |path: PathBuf| of_the_system(&path, Some(&home));
        assert!(!kept(home.join("projects")));
        assert!(kept(system.join("other")));
        for name in OWN_FOLDERS {
            assert!(kept(home.join(name).join("x")), "{name}");
        }
    }

    #[test]
    fn the_folders_programs_keep_in_the_home_are_of_the_system() {
        let dir = scratch();
        let home = resolve(dir.path()).unwrap();
        for name in OWN_FOLDERS {
            let folder = home.join(name).join("x");
            assert!(of_the_system(&folder, Some(&home)), "{name}");
        }
        assert!(!of_the_system(&home.join("projects"), Some(&home)));
        if cfg!(unix) {
            for folder in ["/opt", "/root", "/boot", "/usr/local", "/Applications"] {
                let real = resolve(Path::new(folder)).unwrap();
                assert!(of_the_system(&real, None), "{folder}");
            }
        }
    }

    #[tokio::test]
    async fn a_folder_must_cover_every_call_of_the_question() {
        let s = setup();
        let id = s.agents.create("one").unwrap().id;
        let other = grantable(&s.dir.path().join("project2")).unwrap();
        let mixed = vec![
            on("write", &s.project.join("a.rs")),
            call("bash", json!({ "command": "ls" })),
        ];
        let (question, settling) = asked(&s, Some(&id), mixed).await;
        assert_eq!(question["can_remember"], false);
        assert_eq!(question["folder"], Value::Null);
        let one = question["id"].as_str().unwrap();
        assert_eq!(
            s.brake.reply(one, true, s.project.to_str()),
            Err(ReplyError::NotCovered)
        );
        s.brake.reply(one, false, None).unwrap();
        assert_eq!(settling.await.unwrap(), Err(Held::Denied));

        let both = vec![
            on("write", &s.project.join("a.rs")),
            on("write", &other.join("a.rs")),
        ];
        let (question, settling) = asked(&s, Some(&id), both).await;
        let one = question["id"].as_str().unwrap();
        assert_eq!(
            s.brake.reply(one, true, s.project.to_str()),
            Err(ReplyError::NotCovered)
        );
        assert!(s.agents.get(&id).unwrap().folders.is_empty());
        let above = grantable(s.dir.path()).unwrap();
        s.brake.reply(one, true, above.to_str()).unwrap();
        assert_eq!(settling.await.unwrap(), Ok(()));
    }

    #[tokio::test]
    async fn a_command_too_long_to_show_cannot_be_allowed() {
        let s = setup();
        let long = "x".repeat(SHOWN_LIMIT);
        let calls = vec![
            call("bash", json!({ "command": long })),
            call("bash", json!({ "command": "ls" })),
        ];
        let (question, settling) = asked(&s, None, calls).await;
        assert_eq!(question["truncated"], true);
        assert_eq!(question["can_allow"], false);
        assert_eq!(question["calls"].as_array().unwrap().len(), 2);
        let one = question["id"].as_str().unwrap();
        assert_eq!(s.brake.reply(one, true, None), Err(ReplyError::NotShown));
        s.brake.reply(one, false, None).unwrap();
        assert_eq!(settling.await.unwrap(), Err(Held::Denied));
    }

    #[tokio::test]
    async fn a_long_write_shows_its_path_start_and_end() {
        let s = setup();
        let id = s.agents.create("one").unwrap().id;
        let file = s.project.parent().unwrap().join("project2").join("a.rs");
        let content = format!("first{}last", "x".repeat(SHOWN_LIMIT));
        let write = call("write", json!({ "filePath": file, "content": content }));
        let length = write.arguments.chars().count();
        let (question, settling) = asked(&s, Some(&id), vec![write]).await;
        let shown = &question["calls"][0];
        assert_eq!(shown["path"], file.to_str().unwrap());
        assert_eq!(shown["missing"], length - SHOWN_LIMIT);
        assert!(shown["end"].as_str().unwrap().contains("last"));
        assert_eq!(question["can_allow"], true);
        assert_eq!(question["can_remember"], false);
        let one = question["id"].as_str().unwrap();
        let folder = grantable(s.dir.path()).unwrap();
        assert_eq!(
            s.brake.reply(one, true, folder.to_str()),
            Err(ReplyError::NotShown)
        );
        s.brake.reply(one, true, None).unwrap();
        assert_eq!(settling.await.unwrap(), Ok(()));
    }

    #[tokio::test]
    async fn an_agent_that_loses_its_access_has_its_questions_denied() {
        let s = setup();
        let id = s.agents.create("one").unwrap().id;
        let calls = vec![call("bash", json!({ "command": "ls" }))];
        let (_, settling) = asked(&s, Some(&id), calls).await;
        s.brake.forget(&id);
        assert_eq!(settling.await.unwrap(), Err(Held::Denied));
        assert_eq!(s.brake.questions()["questions"], json!([]));
    }

    #[test]
    fn a_disk_or_the_home_cannot_be_allowed() {
        let root = if cfg!(windows) { r"C:\" } else { "/" };
        assert_eq!(grantable(Path::new(root)), None);
        let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
        if let Some(home) = home {
            assert_eq!(grantable(Path::new(&home)), None);
        }
        assert_eq!(grantable(Path::new("relative")), None);
    }

    /// The outcome of `calls` for `agent`, answered by the app with `reply`.
    async fn answered(
        s: &Setup,
        agent: Option<&str>,
        calls: Vec<Call>,
        allow: bool,
        folder: Option<&Path>,
    ) -> (Value, Result<(), Held>) {
        s.brake.questions();
        let (brake, agent) = (s.brake.clone(), agent.map(str::to_string));
        let settling =
            tokio::spawn(async move { brake.settle(agent.as_deref(), &offered(), &calls).await });
        let question = loop {
            let questions = s.brake.questions();
            if let Some(question) = questions["questions"].get(0) {
                break question.clone();
            }
            tokio::task::yield_now().await;
        };
        let id = question["id"].as_str().unwrap();
        s.brake
            .reply(id, allow, folder.and_then(Path::to_str))
            .unwrap();
        assert_eq!(s.brake.reply(id, true, None), Err(ReplyError::Gone));
        (question, settling.await.unwrap())
    }

    #[tokio::test]
    async fn a_folder_is_asked_once_and_kept_per_agent() {
        let s = setup();
        let one = s.agents.create("one").unwrap().id;
        let other = s.agents.create("other").unwrap().id;
        std::fs::create_dir(s.project.join(".git")).unwrap();
        let write = on("write", &s.project.join("src").join("a.rs"));
        let calls = vec![write.clone()];
        let (question, outcome) =
            answered(&s, Some(&one), calls.clone(), true, Some(&s.project)).await;
        assert_eq!(outcome, Ok(()));
        assert_eq!(question["folder"], s.project.to_str().unwrap());
        assert_eq!(question["can_remember"], true);
        assert_eq!(question["calls"][0]["arguments"], write.arguments);
        // Not asked again, also after a restart.
        let again = Brake::new(
            Arc::new(Agents::load(s.keys.path().join("identity.agents"))),
            &s.keys.path().join("identity.clients"),
        );
        assert_eq!(again.settle(Some(&one), &offered(), &calls).await, Ok(()));
        assert_eq!(
            again.settle(Some(&other), &offered(), &calls).await,
            Err(Held::Nobody)
        );
        // Taking the access away takes the folders.
        s.agents.revoke(&one).unwrap();
        assert!(s.agents.get(&one).unwrap().folders.is_empty());
    }

    #[tokio::test]
    async fn without_a_key_nothing_is_remembered() {
        let s = setup();
        let calls = vec![on("write", &s.project.join("a.rs"))];
        s.brake.questions();
        let brake = s.brake.clone();
        let settling = tokio::spawn(async move { brake.settle(None, &offered(), &calls).await });
        let question = loop {
            if let Some(question) = s.brake.questions()["questions"].get(0) {
                break question.clone();
            }
            tokio::task::yield_now().await;
        };
        assert_eq!(question["agent"], Value::Null);
        assert_eq!(question["can_remember"], false);
        let id = question["id"].as_str().unwrap();
        assert_eq!(
            s.brake.reply(id, true, s.project.to_str()),
            Err(ReplyError::NoKey)
        );
        s.brake.reply(id, false, None).unwrap();
        assert_eq!(settling.await.unwrap(), Err(Held::Denied));
    }

    #[tokio::test]
    async fn an_agent_with_the_brake_off_is_not_asked() {
        let s = setup();
        let id = s.agents.create("one").unwrap().id;
        let calls = [call("bash", json!({ "command": "rm x" }))];
        assert_eq!(
            s.brake.settle(Some(&id), &offered(), &calls).await,
            Err(Held::Nobody)
        );
        s.agents.set_brake(&id, false).unwrap();
        assert_eq!(s.brake.settle(Some(&id), &offered(), &calls).await, Ok(()));
    }

    #[tokio::test(start_paused = true)]
    async fn silence_denies_three_minutes_after_being_shown() {
        let s = setup();
        s.brake.questions();
        let started = Instant::now();
        let calls = vec![call("bash", json!({ "command": "rm x" }))];
        let brake = s.brake.clone();
        let settling = tokio::spawn(async move { brake.settle(None, &offered(), &calls).await });
        tokio::time::sleep(Duration::from_secs(100)).await;
        assert_eq!(s.brake.questions()["questions"][0]["expires_in"], 180);
        assert_eq!(settling.await.unwrap(), Err(Held::Unanswered));
        let waited = started.elapsed();
        assert!(waited >= Duration::from_secs(280) && waited < Duration::from_secs(290));
        assert_eq!(s.brake.questions()["questions"], json!([]));
    }

    #[tokio::test(start_paused = true)]
    async fn no_question_lasts_more_than_ten_minutes() {
        let s = setup();
        s.brake.questions();
        let started = Instant::now();
        let calls = vec![call("bash", json!({ "command": "rm x" }))];
        let brake = s.brake.clone();
        let settling = tokio::spawn(async move { brake.settle(None, &offered(), &calls).await });
        tokio::time::sleep(Duration::from_secs(500)).await;
        assert_eq!(s.brake.questions()["questions"][0]["expires_in"], 100);
        assert_eq!(settling.await.unwrap(), Err(Held::Unanswered));
        assert!(started.elapsed() < Duration::from_secs(610));
    }

    #[tokio::test]
    async fn only_the_calls_that_need_permission_are_shown() {
        let s = setup();
        let mut calls = vec![call("read", json!({ "path": "src/main.rs" })); 30];
        calls.push(call("bash", json!({ "command": "rm x" })));
        let (question, settling) = asked(&s, None, calls).await;
        assert_eq!(question["others"], 30);
        assert_eq!(question["calls"].as_array().unwrap().len(), 1);
        assert_eq!(question["calls"][0]["name"], "bash");
        s.brake
            .reply(question["id"].as_str().unwrap(), true, None)
            .unwrap();
        assert_eq!(settling.await.unwrap(), Ok(()));
    }

    #[test]
    fn the_file_open_in_the_editor_asks() {
        let s = setup();
        let call = call("read_currently_open_file", json!({}));
        assert_eq!(s.judge(&call), Need::Person);
    }

    #[tokio::test]
    async fn a_client_gone_takes_its_question() {
        let s = setup();
        s.brake.questions();
        let calls = [call("bash", json!({ "command": "rm x" }))];
        let offered = offered();
        let waiting = s.brake.settle(None, &offered, &calls);
        let gone = tokio::time::timeout(Duration::from_millis(50), waiting).await;
        assert!(gone.is_err());
        assert_eq!(s.brake.questions()["questions"], json!([]));
    }

    #[tokio::test]
    async fn too_many_calls_are_denied_unasked() {
        let s = setup();
        s.brake.questions();
        let calls = vec![call("bash", json!({ "command": "rm x" })); MAX_ASKED + 1];
        assert_eq!(
            s.brake.settle(None, &offered(), &calls).await,
            Err(Held::Denied)
        );
    }

    /// A terminal in `s`, and what is typed in it.
    fn terminal(s: &mut Setup) -> mpsc::UnboundedSender<String> {
        let (want, _) = std::sync::mpsc::channel();
        let (typed, lines) = mpsc::unbounded_channel();
        let brake = Arc::get_mut(&mut s.brake).unwrap();
        brake.ask_in(Some(Terminal::new(want, lines, || true)));
        typed
    }

    #[tokio::test]
    async fn the_terminal_asks_when_there_is_no_app() {
        let mut s = setup();
        let id = s.agents.create("one").unwrap().id;
        let typed = terminal(&mut s);
        let calls = vec![on("write", &s.project.join("a.rs"))];
        let (brake, agent) = (s.brake.clone(), id.clone());
        let settling =
            tokio::spawn(async move { brake.settle(Some(&agent), &offered(), &calls).await });
        tokio::time::sleep(TYPE_AFTER + Duration::from_millis(500)).await;
        typed.send("f".into()).unwrap();
        assert_eq!(settling.await.unwrap(), Ok(()));
        assert_eq!(s.agents.get(&id).unwrap().folders.len(), 1);
    }

    #[tokio::test]
    async fn what_is_typed_too_soon_does_not_answer() {
        let mut s = setup();
        let typed = terminal(&mut s);
        let calls = vec![call("bash", json!({ "command": "ls" }))];
        let brake = s.brake.clone();
        let settling = tokio::spawn(async move { brake.settle(None, &offered(), &calls).await });
        tokio::time::sleep(Duration::from_millis(200)).await;
        typed.send("y".into()).unwrap();
        tokio::time::sleep(TYPE_AFTER + Duration::from_millis(500)).await;
        assert!(!settling.is_finished());
        typed.send("n".into()).unwrap();
        assert_eq!(settling.await.unwrap(), Err(Held::Denied));
    }

    #[tokio::test]
    async fn a_terminal_in_the_background_is_no_one_to_ask() {
        let mut s = setup();
        let (want, _) = std::sync::mpsc::channel();
        let (_typed, lines) = mpsc::unbounded_channel();
        let brake = Arc::get_mut(&mut s.brake).unwrap();
        brake.ask_in(Some(Terminal::new(want, lines, || false)));
        let calls = [call("bash", json!({ "command": "ls" }))];
        assert_eq!(
            s.brake.settle(None, &offered(), &calls).await,
            Err(Held::Nobody)
        );
    }
}
