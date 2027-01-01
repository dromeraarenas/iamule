//! The decisions of the app that are not drawing: what the node controls allow,
//! what a close does, the saved look, and the command line.

use std::fs;
use std::path::{Path, PathBuf};

use iamule_control::{ControlError, Governance, Mode, NOT_FOUND, Supervisor};

use crate::i18n::{fill, tr};

pub const THEME_FILE: &str = "iamule-app-theme.txt";
pub const LANGUAGE_FILE: &str = "iamule-app-language.txt";
pub const TRAY_FILE: &str = "iamule-app-tray.txt";
pub const HARDWARE_FILE: &str = "iamule-app-hardware.txt";
pub const SEARCH_FILE: &str = "iamule-app-search.txt";
pub const SEARXNG_FILE: &str = "iamule-app-searxng.txt";

fn foreign_node() -> String {
    tr("There is an IAMule node open outside the app: read only.")
}

/// The saved theme: `dark` unless the file says `light` or `system`.
pub fn read_theme(file: &Path) -> &'static str {
    match fs::read_to_string(file)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "light" => "light",
        "system" => "system",
        _ => "dark",
    }
}

/// Whether closing the window leaves the icon in the tray: yes unless the file says `off`.
pub fn read_tray(file: &Path) -> bool {
    iamule_control::read_unless_off(file)
}

/// Whether an opt-in switch is on: no, unless the file says `on`.
pub fn read_on(file: &Path) -> bool {
    fs::read_to_string(file)
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("on")
}

/// What the person chose about searching the web from the chat; `None` if they never did:
/// then Internet searches, and Local mode, which only talks to their network, does not.
pub fn read_search(file: &Path) -> Option<bool> {
    file.exists().then(|| read_on(file))
}

/// The SearXNG instance the person saved; `None` for none (DuckDuckGo).
pub fn read_searxng(file: &Path) -> Option<String> {
    let text = fs::read_to_string(file).ok()?;
    let url = text.trim();
    (!url.is_empty()).then(|| url.to_string())
}

/// What the window shows of the node's controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlView {
    pub running: bool,
    pub can_start: bool,
    pub can_stop: bool,
    /// A node or an API of someone else is there: the app only watches.
    pub read_only: bool,
    pub notice: String,
}

/// The controls for who governs the node, whether the API answers and the last
/// error. An error replaces the notice but not the buttons.
pub fn control_view(
    governance: Governance,
    api_up: bool,
    error: Option<&ControlError>,
) -> ControlView {
    let (running, can_start, can_stop, read_only, notice) = match governance {
        Governance::Stopped if api_up => (
            true,
            false,
            false,
            true,
            tr("There is an IAMule API open outside the app: read only."),
        ),
        Governance::Stopped => (false, true, false, false, String::new()),
        Governance::Running(_) => (true, false, true, false, String::new()),
        Governance::Foreign => (true, false, false, true, foreign_node()),
    };
    ControlView {
        running,
        can_start,
        can_stop,
        read_only,
        notice: error.map_or(notice, explain),
    }
}

/// An error of the supervisor, for a person.
pub fn explain(error: &ControlError) -> String {
    match error {
        ControlError::Spawn { error, .. } if error.starts_with(NOT_FOUND) => {
            tr("iamule was not found next to the app.")
        }
        ControlError::Spawn {
            what: "node",
            error,
        } => fill(&tr("The node does not start: {}"), &[error]),
        ControlError::Spawn { error, .. } => fill(&tr("The API does not start: {}"), &[error]),
        ControlError::Save(error) => fill(&tr("The setting could not be saved: {}"), &[error]),
        ControlError::Foreign => foreign_node(),
        ControlError::AlreadyRunning => tr("The node is already running."),
        ControlError::NeedsConfirmation => tr("Connecting to the internet needs confirmation."),
    }
}

/// What the internet switch does when the person moves it.
#[derive(Debug, PartialEq, Eq)]
pub enum Switch {
    /// Ask first: Internet needs the person's yes in this session.
    Confirm,
    /// The mode changed; `restarted` if the children were running and went down with it.
    Changed { restarted: bool },
    /// Nothing to do: read only, or already in that mode.
    Ignored,
}

/// The person moved the switch to `on`. Turning it on only asks; `confirmed` is the yes
/// of the dialog. Never writes the mode while `read_only`.
pub fn switch_internet(
    supervisor: &mut Supervisor,
    on: bool,
    confirmed: bool,
    read_only: bool,
    model: Option<&str>,
) -> Result<Switch, ControlError> {
    let (mode, saved) = (
        if on { Mode::Internet } else { Mode::Local },
        supervisor.mode(),
    );
    let settled = mode == saved && !(on && supervisor.confirmation_pending());
    if read_only || settled {
        return Ok(Switch::Ignored);
    }
    if on && !confirmed {
        return Ok(Switch::Confirm);
    }
    let running = matches!(supervisor.governance(), Governance::Running(_));
    supervisor.set_mode(mode, confirmed, model)?;
    Ok(Switch::Changed {
        restarted: running && mode != saved,
    })
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Args {
    pub identity: Option<PathBuf>,
    /// Leave the node stopped on opening (it starts by itself otherwise).
    pub no_start: bool,
    /// Ask the running app to quit, and quit.
    pub quit: bool,
    /// Started with the system: stay out of the way.
    pub background: bool,
    /// The screen to open on: `home`, `network`, `models`, `downloads`,
    /// `settings` or `about`.
    pub page: Option<String>,
}

/// Whether opening the app starts the node: only when nothing runs and the person did not
/// ask for `--no-start`. A node of someone else, or one already running, is left alone.
pub fn starts_on_open(no_start: bool, governance: Governance) -> bool {
    !no_start && governance == Governance::Stopped
}

/// Whether opening the app asks how to connect: nothing was ever chosen, and no node
/// is running whose mode the answer would change.
pub fn shows_welcome(mode_saved: bool, governance: Governance) -> bool {
    !mode_saved && governance == Governance::Stopped
}

/// How the app opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opening {
    Window,
    Minimized,
    /// No window: only the icon in the tray.
    Tray,
}

/// A `--background` start shows no window, unless the first question waits for an
/// answer or there is no tray icon to bring the window back.
pub fn opening(background: bool, welcome: bool, tray: bool) -> Opening {
    match background {
        false => Opening::Window,
        true if welcome || !tray => Opening::Minimized,
        true => Opening::Tray,
    }
}

/// Whether the desktop can show a tray icon. On Linux some cannot (GNOME without an
/// extension), and the icon is then created without complaint but never seen.
pub fn system_has_tray() -> bool {
    if !cfg!(target_os = "linux") {
        return true;
    }
    std::process::Command::new("dbus-send")
        .args([
            "--session",
            "--print-reply",
            "--dest=org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus.NameHasOwner",
            "string:org.kde.StatusNotifierWatcher",
        ])
        .output()
        .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).contains("boolean true"))
}

pub fn parse_args(args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut parsed = Args::default();
    let mut args = args;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--identity" => {
                let file = args.next().ok_or("--identity needs a file")?;
                parsed.identity = Some(PathBuf::from(file));
            }
            "--page" => parsed.page = Some(args.next().ok_or("--page needs a name")?),
            // The default since the node starts on opening; older shortcuts and scripts still pass it.
            "--start" => {}
            "--no-start" => parsed.no_start = true,
            "--quit" => parsed.quit = true,
            "--background" => parsed.background = true,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(parsed)
}

/// The screen a `--page` name stands for.
pub fn page_named(name: &str) -> Option<crate::Page> {
    use crate::Page;
    Some(match name {
        "home" => Page::Home,
        "network" => Page::Network,
        // The models screen is gone: what it did with the disk is on Downloads.
        "downloads" | "models" => Page::Downloads,
        // Credits are a figure of the Network screen.
        "credits" => Page::Network,
        "settings" => Page::Settings,
        "about" => Page::About,
        _ => return None,
    })
}

/// `iamule` (or `iamule.exe`) beside the app.
pub fn node_exe(app_exe: &Path) -> PathBuf {
    let name = if cfg!(windows) {
        "iamule.exe"
    } else {
        "iamule"
    };
    app_exe.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iamule_control::Owner;

    fn read_with(text: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f.txt");
        fs::write(&file, text).unwrap();
        (dir, file)
    }

    #[test]
    fn the_welcome_shows_only_before_a_first_choice_with_nothing_running() {
        assert!(shows_welcome(false, Governance::Stopped));
        assert!(!shows_welcome(true, Governance::Stopped));
        assert!(!shows_welcome(false, Governance::Running(Owner::Panel)));
        assert!(!shows_welcome(false, Governance::Foreign));
    }

    #[test]
    fn the_theme_is_dark_unless_the_file_says_otherwise() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_theme(&dir.path().join("missing")), "dark");
        for (text, theme) in [("light\n", "light"), ("system", "system"), ("pink", "dark")] {
            let (_dir, file) = read_with(text);
            assert_eq!(read_theme(&file), theme, "{text:?}");
        }
    }

    #[test]
    fn the_tray_is_on_unless_the_file_says_off() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_tray(&dir.path().join("missing")));
        let (_dir, file) = read_with("off\n");
        assert!(!read_tray(&file));
        let (_dir, file) = read_with("on");
        assert!(read_tray(&file));
    }

    #[test]
    fn an_opt_in_switch_is_off_unless_the_file_says_on() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!read_on(&dir.path().join("missing")));
        let file = dir.path().join("f.txt");
        for (text, on) in [
            ("on", true),
            (" ON\r\n", true),
            ("off", false),
            ("", false),
            ("yes", false),
        ] {
            fs::write(&file, text).unwrap();
            assert_eq!(read_on(&file), on, "{text:?}");
        }
    }

    #[test]
    fn the_search_choice_is_none_until_it_is_made() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_search(&dir.path().join("missing")), None);
        let (_dir, file) = read_with("off");
        assert_eq!(read_search(&file), Some(false));
        let (_dir, file) = read_with("on");
        assert_eq!(read_search(&file), Some(true));
    }

    #[test]
    fn the_searxng_instance_is_none_unless_saved() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(SEARXNG_FILE);
        assert_eq!(read_searxng(&file), None);
        fs::write(&file, " https://searx.example.org \n").unwrap();
        assert_eq!(
            read_searxng(&file).as_deref(),
            Some("https://searx.example.org")
        );
        fs::write(&file, "").unwrap();
        assert_eq!(read_searxng(&file), None);
    }

    fn view(governance: Governance, api_up: bool) -> ControlView {
        control_view(governance, api_up, None)
    }

    #[test]
    fn right_after_a_stop_the_window_can_start_again() {
        // `State::stop` clears the last poll: a stopped node with no API up must not
        // read as "an API of someone else, read only".
        let stopped = view(Governance::Stopped, false);
        assert!(stopped.can_start && !stopped.read_only && stopped.notice.is_empty());
        // What the stale poll would have shown.
        assert!(!view(Governance::Stopped, true).can_start);
    }

    #[test]
    fn the_control_view_follows_the_table() {
        let stopped = view(Governance::Stopped, false);
        assert_eq!(
            (stopped.running, stopped.can_start, stopped.can_stop),
            (false, true, false)
        );
        assert!(!stopped.read_only && stopped.notice.is_empty());

        let api = view(Governance::Stopped, true);
        assert_eq!(
            (api.running, api.can_start, api.can_stop, api.read_only),
            (true, false, false, true)
        );
        assert_eq!(
            api.notice,
            "Hay una API de IAMule abierta fuera de la app: solo lectura."
        );

        for owner in [Owner::App, Owner::Panel] {
            for api_up in [false, true] {
                let ours = view(Governance::Running(owner), api_up);
                assert_eq!(
                    (ours.running, ours.can_start, ours.can_stop, ours.read_only),
                    (true, false, true, false)
                );
                assert!(ours.notice.is_empty());
            }
        }

        for api_up in [false, true] {
            let foreign = view(Governance::Foreign, api_up);
            assert_eq!(
                (
                    foreign.running,
                    foreign.can_start,
                    foreign.can_stop,
                    foreign.read_only
                ),
                (true, false, false, true)
            );
            assert_eq!(
                foreign.notice,
                "Hay un nodo de IAMule abierto fuera de la app: solo lectura."
            );
        }
    }

    #[test]
    fn an_error_becomes_a_readable_notice() {
        let node = ControlError::Spawn {
            what: "node",
            error: "x".into(),
        };
        assert!(
            control_view(Governance::Stopped, false, Some(&node))
                .notice
                .contains("El nodo no arranca")
        );
        let api = ControlError::Spawn {
            what: "API",
            error: "y".into(),
        };
        assert!(
            control_view(Governance::Stopped, false, Some(&api))
                .notice
                .contains("La API no arranca")
        );
        let missing = ControlError::Spawn {
            what: "node",
            error: format!("{NOT_FOUND}: C:/x"),
        };
        let view = control_view(Governance::Stopped, false, Some(&missing));
        assert!(
            view.notice.contains("No se encuentra iamule"),
            "{}",
            view.notice
        );
        assert!(view.can_start, "the error does not take the button away");
    }

    fn parse(args: &[&str]) -> Result<Args, String> {
        parse_args(args.iter().map(|a| a.to_string()))
    }

    #[test]
    fn arguments_are_parsed_and_unknown_ones_refused() {
        assert_eq!(
            parse(&["--identity", "a.key", "--start"]).unwrap(),
            Args {
                identity: Some("a.key".into()),
                ..Args::default()
            }
        );
        assert!(parse(&["--no-start"]).unwrap().no_start);
        assert_eq!(
            parse(&["--page", "models"]).unwrap().page.as_deref(),
            Some("models")
        );
        assert!(parse(&["--page"]).is_err());
        assert!(parse(&["--quit"]).unwrap().quit);
        assert!(parse(&["--background"]).unwrap().background);
        assert!(parse(&["--identity"]).is_err());
        assert!(parse(&["--x"]).is_err());
        assert_eq!(parse(&[]).unwrap(), Args::default());
    }

    #[test]
    fn a_background_start_hides_in_the_tray_only_when_it_can() {
        // Opened by the person: the window, whatever else.
        assert_eq!(opening(false, false, true), Opening::Window);
        assert_eq!(opening(false, true, false), Opening::Window);
        assert_eq!(opening(true, false, true), Opening::Tray);
        // The first question waits, or there is no icon to bring the window back.
        assert_eq!(opening(true, true, true), Opening::Minimized);
        assert_eq!(opening(true, false, false), Opening::Minimized);
    }

    #[test]
    fn the_node_starts_on_open_unless_told_not_to() {
        assert!(starts_on_open(false, Governance::Stopped));
        assert!(!starts_on_open(true, Governance::Stopped));
    }

    #[test]
    fn a_foreign_or_running_node_is_not_started_on_open() {
        assert!(!starts_on_open(false, Governance::Foreign));
        assert!(!starts_on_open(false, Governance::Running(Owner::App)));
    }

    #[test]
    fn pages_are_named_by_their_screen() {
        assert!(matches!(page_named("models"), Some(crate::Page::Downloads)));
        assert!(page_named("nowhere").is_none());
    }

    #[test]
    fn the_node_is_looked_for_beside_the_app() {
        let node = node_exe(Path::new("C:/p/iamule-app.exe"));
        let expected = if cfg!(windows) {
            "iamule.exe"
        } else {
            "iamule"
        };
        assert_eq!(node.file_name().unwrap(), expected);
        assert_eq!(node.parent(), Path::new("C:/p/iamule-app.exe").parent());
    }

    fn offline_supervisor(dir: &Path) -> Supervisor {
        // An executable that does not exist: nothing ever starts.
        Supervisor::new(
            dir.join("identity.key"),
            dir.join("no-such-iamule.exe"),
            "http://127.0.0.1:4666".into(),
            iamule_control::API_HTTP.into(),
            iamule_control::Owner::App,
            true,
        )
    }

    #[test]
    fn turning_it_on_asks_first_and_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = offline_supervisor(dir.path());
        let switch = switch_internet(&mut sup, true, false, false, None);
        assert_eq!(switch, Ok(Switch::Confirm));
        assert_eq!(sup.mode(), Mode::Local);
        assert!(!dir.path().join(iamule_control::MODE_FILE).exists());
    }

    #[test]
    fn the_yes_of_the_dialog_saves_internet_for_this_session() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = offline_supervisor(dir.path());
        let switch = switch_internet(&mut sup, true, true, false, None);
        assert_eq!(switch, Ok(Switch::Changed { restarted: false }));
        assert_eq!(sup.mode(), Mode::Internet);
        assert!(!sup.confirmation_pending());
    }

    #[test]
    fn cancelling_the_switch_leaves_local() {
        // The dialog's "Cancelar" calls nothing more: the answer to the switch was Confirm.
        let dir = tempfile::tempdir().unwrap();
        let mut sup = offline_supervisor(dir.path());
        assert_eq!(
            switch_internet(&mut sup, true, false, false, None),
            Ok(Switch::Confirm)
        );
        assert_eq!(sup.mode(), Mode::Local);
        assert!(!dir.path().join(iamule_control::MODE_FILE).exists());
    }

    #[test]
    fn turning_it_off_goes_local_without_asking() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = offline_supervisor(dir.path());
        switch_internet(&mut sup, true, true, false, None).unwrap();
        let switch = switch_internet(&mut sup, false, false, false, None);
        assert_eq!(switch, Ok(Switch::Changed { restarted: false }));
        assert_eq!(sup.mode(), Mode::Local);
        assert!(!sup.confirmation_pending());
    }

    #[test]
    fn the_switch_is_refused_read_only() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = offline_supervisor(dir.path());
        let switch = switch_internet(&mut sup, true, true, true, None);
        assert_eq!(switch, Ok(Switch::Ignored));
        assert_eq!(sup.mode(), Mode::Local);
    }

    #[test]
    fn moving_it_to_where_it_is_does_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = offline_supervisor(dir.path());
        assert_eq!(
            switch_internet(&mut sup, false, false, false, None),
            Ok(Switch::Ignored)
        );
    }

    #[test]
    fn internet_saved_but_not_confirmed_asks_again() {
        let dir = tempfile::tempdir().unwrap();
        // An earlier session saved Internet.
        iamule_control::write_atomic(&dir.path().join(iamule_control::MODE_FILE), "internet")
            .unwrap();
        let mut sup = offline_supervisor(dir.path());
        assert_eq!(
            switch_internet(&mut sup, true, false, false, None),
            Ok(Switch::Confirm)
        );
        assert_eq!(
            switch_internet(&mut sup, true, true, false, None),
            Ok(Switch::Changed { restarted: false })
        );
        assert!(!sup.confirmation_pending());
    }
}
