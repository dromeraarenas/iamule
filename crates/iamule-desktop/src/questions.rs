//! The tool calls the API holds back until the person allows them: what
//! `GET /api/questions` says, the thread that reads it and sends the answers, and
//! the window that asks. The API takes silence for a no, and a poll that stops
//! for 10 s for "there is no app".

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use iamule_control::visible;
use serde::{Deserialize, Serialize};
use slint::{CloseRequestResponse, ComponentHandle, ModelRc, Timer, VecModel};

use crate::client;
use crate::i18n::{self, fill, tr};
use crate::{AskedCall, QuestionWindow};

/// How often the API is asked for questions.
const POLL: Duration = Duration::from_secs(1);
/// How long a question is up before it can be allowed.
const ARM_AFTER: Duration = Duration::from_secs(1);

/// `GET /api/questions`, the oldest first.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Questions {
    pub questions: Vec<Question>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Question {
    pub id: String,
    /// `None` for a program without an agent key.
    pub agent: Option<Who>,
    /// Only those that need the person.
    pub calls: Vec<Call>,
    /// How many more need no permission.
    pub others: u64,
    /// Some of the calls is too long to be shown whole.
    pub truncated: bool,
    /// Whether the API takes a yes.
    pub can_allow: bool,
    /// The folder the API proposes to remember.
    pub folder: Option<String>,
    pub can_remember: bool,
    /// Seconds until the API denies it on its own.
    pub expires_in: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Who {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Call {
    pub name: String,
    /// Said apart when the arguments are not whole.
    pub path: Option<String>,
    /// All of them, or their start.
    pub arguments: String,
    /// Their end, when some are left out.
    pub end: String,
    /// How many characters are left out.
    pub missing: u64,
}

/// The person's answer: the body of `POST /api/questions/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Reply {
    #[serde(skip)]
    pub id: String,
    pub allow: bool,
    /// Also let the agent change files in this folder from now on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
}

/// What became of a [`Reply`].
#[derive(Debug, Clone, PartialEq)]
pub enum Sent {
    Taken,
    /// The question was no longer waiting.
    Gone,
    /// It is still waiting; why.
    Failed(String),
}

/// What the thread of [`link`] tells the window.
#[derive(Debug, PartialEq)]
pub enum Event {
    List(Vec<Question>),
    Sent(String, Sent),
}

/// Polls the API and sends the answers, on the calling thread, until the sender
/// of `replies` is dropped or `deliver` says nobody listens.
pub fn link(
    replies: Receiver<Reply>,
    api: &str,
    token: impl Fn() -> String,
    deliver: impl Fn(Event) -> bool,
) {
    let agent = client::agent();
    let mut next = Instant::now();
    loop {
        let event = match replies.recv_timeout(next.saturating_duration_since(Instant::now())) {
            Ok(reply) => {
                let sent = client::answer(&agent, api, &token(), &reply);
                // The list is read again at once.
                next = Instant::now();
                Some(Event::Sent(reply.id, sent))
            }
            Err(RecvTimeoutError::Timeout) => {
                next = Instant::now() + POLL;
                client::questions(&agent, api, &token()).map(Event::List)
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if event.is_some_and(|event| !deliver(event)) {
            break;
        }
    }
}

/// The calls as the window shows them: all of them.
fn shown(calls: &[Call]) -> Vec<AskedCall> {
    (calls.iter())
        .map(|call| {
            let mut arguments = visible(&call.arguments);
            if let Some(path) = &call.path {
                arguments = format!("{}\n{arguments}", visible(path));
            }
            if call.missing > 0 {
                let gap = fill(&tr("[… {} characters not shown …]"), &[&call.missing]);
                arguments = format!("{arguments}\n{gap}\n{}", visible(&call.end));
            }
            AskedCall {
                name: visible(&call.name).into(),
                arguments: arguments.into(),
            }
        })
        .collect()
}

/// What a call of the tool `name` does, in plain words.
fn action(name: &str) -> String {
    match name {
        "write"
        | "edit"
        | "edit_existing_file"
        | "single_find_and_replace"
        | "multi_edit"
        | "create_new_file" => tr("Create or change files"),
        "patch" | "apply_patch" => tr("Create, change or delete files"),
        "delete_file" => tr("Delete files"),
        "bash" | "shell" | "run_terminal_command" => tr("Run commands in the terminal"),
        "webfetch" | "websearch" | "fetch_url_content" | "search_web" => tr("Use the internet"),
        "read"
        | "read_file"
        | "read_file_range"
        | "glob"
        | "grep"
        | "ls"
        | "list"
        | "grep_search"
        | "codebase"
        | "view_diff"
        | "read_currently_open_file"
        | "file_glob_search" => tr("Read files"),
        _ => tr("Use a tool IAMule does not know"),
    }
}

/// One line for each thing the calls do.
fn summary(calls: &[Call]) -> String {
    let mut lines: Vec<String> = Vec::new();
    for call in calls {
        let line = format!("• {}", action(&call.name));
        if !lines.contains(&line) {
            lines.push(line);
        }
    }
    lines.join("\n")
}

/// The question on screen.
struct Current {
    question: Question,
    /// The folder "always allow" would remember.
    folder: Option<String>,
    since: Instant,
    expires: Instant,
    armed: bool,
    sending: bool,
    window: QuestionWindow,
}

impl Current {
    /// Whether "always allow" is offered.
    fn remembers(&self) -> bool {
        self.question.can_remember && self.folder.is_some()
    }
}

impl Drop for Current {
    fn drop(&mut self) {
        let _ = self.window.hide();
    }
}

/// Opens the dialog that picks a folder, starting at the given one.
type Picker = Box<dyn Fn(&Path) -> Option<PathBuf>>;

/// Shows the waiting questions one at a time, the oldest first.
pub struct Prompt {
    replies: Sender<Reply>,
    pick: Picker,
    theme: RefCell<String>,
    waiting: RefCell<Vec<Question>>,
    current: RefCell<Option<Current>>,
    /// The last time given, for the countdown of a window that opens.
    now: Cell<Instant>,
    me: Weak<Prompt>,
}

impl Prompt {
    pub fn new(replies: Sender<Reply>, pick: Picker) -> Rc<Self> {
        Rc::new_cyclic(|me| Self {
            replies,
            pick,
            theme: RefCell::new("dark".into()),
            waiting: RefCell::default(),
            current: RefCell::default(),
            now: Cell::new(Instant::now()),
            me: me.clone(),
        })
    }

    /// The window of the question on screen, if there is one.
    pub fn window(&self) -> Option<QuestionWindow> {
        (self.current.borrow().as_ref()).map(|current| current.window.clone_strong())
    }

    pub fn set_theme(&self, theme: &str) {
        *self.theme.borrow_mut() = theme.into();
        if let Some(window) = self.window() {
            window.set_theme(theme.into());
        }
    }

    /// What the thread of [`link`] said.
    pub fn on_event(&self, event: Event, now: Instant) {
        self.now.set(now);
        match event {
            Event::List(list) => {
                let listed = (self.current.borrow().as_ref()).map(|current| {
                    (list.iter())
                        .find(|question| question.id == current.question.id)
                        .map(|question| question.expires_in)
                });
                *self.waiting.borrow_mut() = list;
                match listed {
                    Some(Some(left)) => {
                        if let Some(current) = self.current.borrow_mut().as_mut() {
                            current.expires = now + Duration::from_secs(left);
                        }
                    }
                    Some(None) => drop(self.current.take()),
                    None => {}
                }
            }
            Event::Sent(id, Sent::Failed(why)) => self.failed(&id, &why),
            Event::Sent(id, _) => self.forget(&id),
        }
        self.tick(now);
    }

    /// Moves the countdown on, lets the person allow once the question has been
    /// up long enough, and brings the next one.
    pub fn tick(&self, now: Instant) {
        self.now.set(now);
        let expired = (self.current.borrow().as_ref())
            .filter(|current| now >= current.expires)
            .map(|current| current.question.id.clone());
        if let Some(id) = expired {
            self.forget(&id);
        }
        if self.current.borrow().is_none() {
            self.next();
        }
        if let Some(current) = self.current.borrow_mut().as_mut() {
            let left = current.expires.saturating_duration_since(now).as_secs_f32();
            current.window.set_seconds_left(left.ceil() as i32);
            if !current.armed && now.saturating_duration_since(current.since) >= ARM_AFTER {
                current.armed = true;
                current.window.set_armed(true);
            }
        }
    }

    /// Takes the question `id` off: it no longer waits.
    fn forget(&self, id: &str) {
        self.waiting
            .borrow_mut()
            .retain(|question| question.id != id);
        let on_screen = (self.current.borrow().as_ref()).is_some_and(|c| c.question.id == id);
        if on_screen {
            drop(self.current.take());
        }
    }

    /// The answer to `id` was not taken: it says why, also if it was closed.
    fn failed(&self, id: &str, why: &str) {
        let mut current = self.current.borrow_mut();
        let Some(current) = current.as_mut().filter(|c| c.question.id == id) else {
            return;
        };
        current.sending = false;
        if !current.window.window().is_visible() {
            // A new one: a window shown again is no longer on top.
            let Some(window) = self.open(&current.question, current.folder.as_deref()) else {
                return;
            };
            window.set_armed(current.armed);
            current.window = window;
        }
        current.window.set_sending(false);
        current.window.set_error(why.into());
    }

    fn next(&self) {
        // One with no time left is not opened.
        let waiting = self.waiting.borrow();
        let first = waiting.iter().find(|question| question.expires_in > 0);
        let first = first.cloned();
        drop(waiting);
        let Some(question) = first else {
            return;
        };
        let folder = question.folder.clone();
        let Some(window) = self.open(&question, folder.as_deref()) else {
            return;
        };
        let now = self.now.get();
        let expires = now + Duration::from_secs(question.expires_in);
        *self.current.borrow_mut() = Some(Current {
            question,
            folder,
            since: now,
            expires,
            armed: false,
            sending: false,
            window,
        });
    }

    /// Builds and shows the window of `question`.
    fn open(&self, question: &Question, folder: Option<&str>) -> Option<QuestionWindow> {
        let language = i18n::current();
        let window = match QuestionWindow::new() {
            Ok(window) => window,
            Err(e) => {
                eprintln!("the question cannot be shown ({e}): it will be denied");
                return None;
            }
        };
        // Building a window may pick the system's language again.
        i18n::select(language);
        window.set_theme(self.theme.borrow().as_str().into());
        window.set_agent(
            match &question.agent {
                Some(agent) => fill(&tr("The agent “{}” wants to:"), &[&visible(&agent.name)]),
                None => tr("A program without an agent key wants to:"),
            }
            .into(),
        );
        window.set_summary(summary(&question.calls).into());
        window.set_calls(ModelRc::new(VecModel::from(shown(&question.calls))));
        if question.others > 0 {
            let others = tr("Other calls that need no permission: {}");
            window.set_others(fill(&others, &[&question.others]).into());
        }
        if question.truncated {
            let why = if question.can_allow {
                tr(
                    "Too long to show whole: check the start and the end. A folder cannot be remembered.",
                )
            } else {
                tr(
                    "Commands and unknown tools must be seen whole, and these are too long: they can only be denied.",
                )
            };
            window.set_not_shown(why.into());
        }
        window.set_can_allow(question.can_allow);
        window.set_remember(question.can_remember && folder.is_some());
        window.set_folder(folder.map(visible).unwrap_or_default().into());

        let me = self.me.clone();
        let answer = move |allow: bool, remember: bool| {
            if let Some(me) = me.upgrade() {
                me.answer(allow, remember);
            }
        };
        window.on_deny({
            let answer = answer.clone();
            move || answer(false, false)
        });
        window.on_allow({
            let answer = answer.clone();
            move || answer(true, false)
        });
        window.on_allow_always({
            let answer = answer.clone();
            move || answer(true, true)
        });
        window.on_choose_folder({
            let me = self.me.clone();
            move || {
                if let Some(me) = me.upgrade() {
                    me.choose_folder();
                }
            }
        });
        // Closing it is saying no.
        window.window().on_close_requested(move || {
            answer(false, false);
            CloseRequestResponse::HideWindow
        });
        if let Err(e) = window.show() {
            eprintln!("the question cannot be shown ({e}): it will be denied");
            return None;
        }
        Some(window)
    }

    fn answer(&self, allow: bool, remember: bool) {
        let mut current = self.current.borrow_mut();
        let Some(current) = current.as_mut() else {
            return;
        };
        // Also checked here: an accessibility action reaches a disabled button.
        let too_soon_or_unseen = allow && !(current.armed && current.question.can_allow);
        if current.sending || too_soon_or_unseen || (remember && !current.remembers()) {
            return;
        }
        current.sending = true;
        current.window.set_sending(true);
        current.window.set_error("".into());
        let _ = self.replies.send(Reply {
            id: current.question.id.clone(),
            allow,
            folder: current.folder.clone().filter(|_| remember),
        });
    }

    /// Lets the person pick the folder to remember.
    fn choose_folder(&self) {
        let Some((id, start)) = (self.current.borrow().as_ref())
            .map(|c| (c.question.id.clone(), c.folder.clone().unwrap_or_default()))
        else {
            return;
        };
        if let Some(window) = self.window() {
            window.set_picking(true);
        }
        let me = self.me.clone();
        // On a later turn, once the window is no longer on top of the dialog.
        Timer::single_shot(Duration::from_millis(50), move || {
            let Some(me) = me.upgrade() else { return };
            // Nothing is borrowed while the dialog is open.
            let picked = (me.pick)(Path::new(&start));
            let mut current = me.current.borrow_mut();
            // Not for another question that came meanwhile.
            let Some(current) = current.as_mut().filter(|c| c.question.id == id) else {
                return;
            };
            current.window.set_picking(false);
            if let Some(folder) = picked.and_then(|path| path.to_str().map(str::to_string)) {
                current.window.set_folder(visible(&folder).into());
                current.folder = Some(folder);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, arguments: &str) -> Call {
        Call {
            name: name.into(),
            arguments: arguments.into(),
            ..Default::default()
        }
    }

    #[test]
    fn hidden_characters_are_written_as_escapes() {
        assert_eq!(visible("git status"), "git status");
        assert_eq!(visible("añadir café 漢"), "añadir café 漢");
        assert_eq!(visible("a\nb\tc\r"), r"a\nb\tc\r");
        for hidden in [
            '\0',
            '\u{1b}',
            '\u{7f}',
            '\u{a0}',
            '\u{ad}',
            '\u{61c}',
            '\u{2800}',
            '\u{3164}',
            '\u{200b}',
            '\u{202e}',
            '\u{2066}',
            '\u{2028}',
            '\u{3000}',
            '\u{feff}',
            '\u{e0041}',
        ] {
            let shown = visible(&hidden.to_string());
            assert_eq!(shown, hidden.escape_unicode().to_string(), "{hidden:?}");
        }
    }

    #[test]
    fn every_call_is_listed_with_what_is_missing() {
        let long = Call {
            path: Some("/p/a\u{202e}.rs".into()),
            end: "finish".into(),
            missing: 7,
            ..call("write", "start")
        };
        let rows = shown(&[long, call("", "")]);
        assert_eq!(rows.len(), 2);
        let arguments = rows[0].arguments.as_str();
        assert!(arguments.starts_with("/p/a\\u{202e}.rs\nstart\n"));
        assert!(arguments.contains('7') && arguments.ends_with("\nfinish"));
    }

    #[test]
    fn each_thing_the_calls_do_is_said_once() {
        let calls = [call("bash", ""), call("shell", ""), call("mcp_x", "")];
        assert_eq!(summary(&calls).lines().count(), 2);
    }

    #[test]
    fn the_questions_of_the_api_parse_and_the_reply_is_what_it_reads() {
        let reply: Questions = serde_json::from_str(
            r#"{"questions":[
                {"id":"a1","agent":{"id":"oc","name":"OpenCode"},
                 "calls":[{"name":"bash","arguments":"{\"command\":\"ls -a\"}"}],
                 "folder":"/p","can_remember":true,"expires_in":180},
                {"id":"a2","agent":null,"calls":[],"folder":null,
                 "can_remember":false,"expires_in":3}
            ]}"#,
        )
        .unwrap();
        let first = &reply.questions[0];
        assert_eq!(first.agent.as_ref().unwrap().name, "OpenCode");
        assert_eq!(first.calls[0].arguments, r#"{"command":"ls -a"}"#);
        assert_eq!(
            (first.folder.as_deref(), first.expires_in),
            (Some("/p"), 180)
        );
        assert!(first.can_remember);
        assert_eq!(reply.questions[1].agent, None);

        let mut answer = Reply {
            id: "a1".into(),
            allow: false,
            folder: None,
        };
        assert_eq!(
            serde_json::to_string(&answer).unwrap(),
            r#"{"allow":false}"#
        );
        answer.allow = true;
        answer.folder = Some("/p".into());
        assert_eq!(
            serde_json::to_string(&answer).unwrap(),
            r#"{"allow":true,"folder":"/p"}"#
        );
    }
}
