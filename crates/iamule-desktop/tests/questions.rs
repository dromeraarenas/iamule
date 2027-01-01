//! The window that asks about held tool calls, driven with Slint's testing
//! backend. Time is given to the prompt, so nothing here sleeps.

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::questions::{Call, Event, Prompt, Question, Reply, Sent, Who};
use iamule_desktop::{AppWindow, QuestionWindow};
use slint::platform::{Key, WindowEvent};
use slint::{ComponentHandle, Model};

struct Setup {
    /// Never shown: the question comes out on its own.
    main: AppWindow,
    prompt: Rc<Prompt>,
    replies: Receiver<Reply>,
    start: Instant,
}

fn setup() -> Setup {
    i_slint_backend_testing::init_no_event_loop();
    let main = AppWindow::new().expect("the window is built");
    // After the window: building it picks the system's language.
    iamule_desktop::i18n::select("es");
    let (send, replies) = channel();
    let prompt = Prompt::new(send, Box::new(|_| Some(PathBuf::from("/picked"))));
    Setup {
        main,
        prompt,
        replies,
        start: Instant::now(),
    }
}

fn question(id: &str) -> Question {
    Question {
        id: id.into(),
        agent: Some(Who {
            id: "opencode".into(),
            name: "OpenCode".into(),
        }),
        calls: vec![Call {
            name: "bash".into(),
            arguments: r#"{"command":"cargo test"}"#.into(),
            ..Default::default()
        }],
        others: 0,
        truncated: false,
        can_allow: true,
        folder: Some("/project".into()),
        can_remember: true,
        expires_in: 180,
    }
}

impl Setup {
    fn at(&self, millis: u64) -> Instant {
        self.start + Duration::from_millis(millis)
    }

    fn list(&self, questions: &[Question], millis: u64) {
        self.prompt
            .on_event(Event::List(questions.to_vec()), self.at(millis));
    }

    fn window(&self) -> QuestionWindow {
        self.prompt.window().expect("a question is on screen")
    }

    /// The first argument line on screen.
    fn arguments(&self) -> String {
        self.window()
            .get_calls()
            .row_data(0)
            .unwrap()
            .arguments
            .into()
    }

    fn reply(&self) -> Option<Reply> {
        self.replies.try_recv().ok()
    }
}

fn find(window: &QuestionWindow, label: &str) -> Option<ElementHandle> {
    ElementHandle::find_by_accessible_label(window, label).next()
}

fn click(window: &QuestionWindow, label: &str) {
    find(window, label)
        .unwrap_or_else(|| panic!("no element labelled {label:?}"))
        .invoke_accessible_default_action();
}

fn press(window: &QuestionWindow, key: impl Into<slint::SharedString>) {
    let text = key.into();
    let w = window.window();
    w.dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
    w.dispatch_event(WindowEvent::KeyReleased { text });
}

#[test]
fn the_oldest_question_comes_out_with_the_main_window_hidden() {
    let s = setup();
    let mut second = question("2");
    second.calls[0].arguments = "second".into();
    s.list(&[question("1"), second.clone()], 0);
    assert!(!s.main.window().is_visible());
    assert!(s.window().window().is_visible());
    assert_eq!(s.arguments(), r#"{"command":"cargo test"}"#);
    assert_eq!(s.window().get_agent(), "El agente «OpenCode» quiere:");
    assert_eq!(s.window().get_seconds_left(), 180);
    // The first one goes away: the window closes and the next one comes.
    let gone = s.window();
    s.list(&[second], 500);
    assert!(!gone.window().is_visible());
    assert_eq!(s.arguments(), "second");
    let last = s.window();
    s.list(&[], 900);
    assert!(!last.window().is_visible());
    assert!(s.prompt.window().is_none());
    assert_eq!(s.reply(), None);
}

#[test]
fn allowing_waits_one_second() {
    let s = setup();
    s.list(&[question("1")], 0);
    let window = s.window();
    for label in ["Permitir una vez", "Permitir siempre en esta carpeta"] {
        let button = find(&window, label).unwrap();
        assert_eq!(button.accessible_enabled(), Some(false), "{label}");
        click(&window, label);
    }
    s.prompt.tick(s.at(999));
    click(&window, "Permitir una vez");
    assert_eq!(s.reply(), None);
    s.prompt.tick(s.at(1000));
    click(&window, "Permitir una vez");
    assert_eq!(
        s.reply(),
        Some(Reply {
            id: "1".into(),
            allow: true,
            folder: None
        })
    );
    // Once only, while the answer is on its way.
    click(&window, "Permitir una vez");
    assert_eq!(s.reply(), None);
    s.prompt
        .on_event(Event::Sent("1".into(), Sent::Taken), s.at(1100));
    assert!(!window.window().is_visible());
}

#[test]
fn intro_allows_nothing() {
    let s = setup();
    let mut asked = question("1");
    // Without the folder section: the buttons are all that takes the focus.
    asked.can_remember = false;
    s.list(&[asked], 0);
    s.prompt.tick(s.at(2000));
    let window = s.window();
    press(&window, Key::Tab);
    press(&window, Key::Tab);
    press(&window, Key::Return);
    assert_eq!(s.reply(), None);
    // The focus was on the button all along.
    press(&window, " ");
    assert!(s.reply().is_some_and(|reply| reply.allow));
}

#[test]
fn closing_the_window_denies() {
    let s = setup();
    s.list(&[question("1")], 0);
    s.window()
        .window()
        .dispatch_event(WindowEvent::CloseRequested);
    assert_eq!(
        s.reply(),
        Some(Reply {
            id: "1".into(),
            allow: false,
            folder: None
        })
    );
}

#[test]
fn an_answer_not_taken_says_why_and_stays() {
    let s = setup();
    s.list(&[question("1")], 0);
    let window = s.window();
    window.window().dispatch_event(WindowEvent::CloseRequested);
    assert!(s.reply().is_some());
    let failed = Sent::Failed("an agent cannot be given this folder".into());
    s.prompt
        .on_event(Event::Sent("1".into(), failed), s.at(100));
    let window = s.window();
    assert!(window.window().is_visible());
    assert_eq!(window.get_error(), "an agent cannot be given this folder");
    click(&window, "Denegar");
    assert!(s.reply().is_some_and(|reply| !reply.allow));
    s.prompt
        .on_event(Event::Sent("1".into(), Sent::Gone), s.at(200));
    assert!(s.prompt.window().is_none());
}

#[test]
fn a_question_past_its_time_closes() {
    let s = setup();
    let mut asked = question("1");
    asked.expires_in = 3;
    s.list(&[asked], 0);
    let window = s.window();
    s.prompt.tick(s.at(2500));
    assert_eq!(window.get_seconds_left(), 1);
    s.prompt.tick(s.at(3000));
    assert!(!window.window().is_visible());
    assert!(s.prompt.window().is_none());
}

#[test]
fn always_allowing_sends_the_folder_on_screen() {
    let s = setup();
    s.list(&[question("1")], 0);
    let window = s.window();
    assert_eq!(window.get_folder(), "/project");
    click(&window, "Elegir otra carpeta…");
    i_slint_backend_testing::mock_elapsed_time(Duration::from_millis(100));
    assert_eq!(window.get_folder(), "/picked");
    s.prompt.tick(s.at(1500));
    click(&window, "Permitir siempre en esta carpeta");
    assert_eq!(s.reply().unwrap().folder.as_deref(), Some("/picked"));
}

#[test]
fn a_folder_is_not_offered_without_a_key_or_for_calls_not_shown_whole() {
    let s = setup();
    let mut unkeyed = question("1");
    unkeyed.agent = None;
    unkeyed.can_remember = false;
    s.list(&[unkeyed], 0);
    let window = s.window();
    assert!(find(&window, "Permitir siempre en esta carpeta").is_none());
}

#[test]
fn the_calls_that_need_no_permission_are_only_counted() {
    let s = setup();
    let mut asked = question("1");
    asked.others = 37;
    s.list(&[asked], 0);
    assert!(s.window().get_others().contains("37"));
}

#[test]
fn a_question_with_no_time_left_is_not_opened() {
    let s = setup();
    let mut over = question("1");
    over.expires_in = 0;
    s.list(&[over.clone()], 0);
    assert!(s.prompt.window().is_none());
    let mut next = question("2");
    next.calls[0].arguments = "second".into();
    s.list(&[over, next], 100);
    assert_eq!(s.arguments(), "second");
}

#[test]
fn calls_not_seen_enough_can_only_be_denied() {
    let s = setup();
    let mut long = question("1");
    long.calls[0].end = "the end".into();
    long.calls[0].missing = 104;
    long.truncated = true;
    long.can_allow = false;
    long.can_remember = false;
    s.list(&[long], 0);
    s.prompt.tick(s.at(2000));
    let window = s.window();
    assert!(s.arguments().contains("104") && s.arguments().ends_with("the end"));
    assert!(!window.get_not_shown().is_empty());
    assert!(find(&window, "Permitir siempre en esta carpeta").is_none());
    let allow = find(&window, "Permitir una vez").unwrap();
    assert_eq!(allow.accessible_enabled(), Some(false));
    click(&window, "Permitir una vez");
    assert_eq!(s.reply(), None);
    click(&window, "Denegar");
    assert!(s.reply().is_some_and(|reply| !reply.allow));
}
