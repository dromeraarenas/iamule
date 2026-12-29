//! Starts, finds and stops the two children of a machine: the node and the API.
//! The web panel and the desktop app both use it, so they govern the same children.
//!
//! Children are always stopped by PID, never by name: the user may have their own
//! node open. A PID is only trusted if [`registry::alive`] says it is still the
//! process we started.

use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use crate::CONTROL_ENV;
use crate::files::{beside, read_status_json, status_json_file, write_atomic};
use crate::mode::{
    DOWNLOAD_FILE, MODE_FILE, Mode, SHARE_FILE, allows_local_download, read_mode,
    read_saved_download, read_share, write_download, write_switch,
};
use crate::registry::{self, CHILDREN_FILE, Owner, Pair, Registry};
use crate::startup::{Startup, write_startup};

/// What the supervisor says about the children of this identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Governance {
    Stopped,
    /// Our two children are alive, started by this owner.
    Running(Owner),
    /// A node with this identity is alive and it is not one of ours.
    Foreign,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ControlError {
    NeedsConfirmation,
    Foreign,
    AlreadyRunning,
    /// `what` is `"node"` or `"API"`.
    Spawn {
        what: &'static str,
        error: String,
    },
    Save(String),
}

/// Start of the `error` of a [`ControlError::Spawn`] when the executable is not there.
pub const NOT_FOUND: &str = "the executable was not found";

impl fmt::Display for ControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeedsConfirmation => f.write_str("starting on Internet requires confirmation"),
            Self::Foreign => f.write_str(
                "a node with this identity is already running outside this panel; \
                 stop it first (if you just did, retry in a minute)",
            ),
            Self::AlreadyRunning => f.write_str("the node and the API are already running"),
            Self::Spawn { what, error } => write!(f, "the {what} does not start: {error}"),
            Self::Save(error) => write!(f, "the setting could not be saved: {error}"),
        }
    }
}

impl std::error::Error for ControlError {}

/// What decides the arguments of the children.
pub struct Spec<'a> {
    pub mode: Mode,
    /// `serve` (offer this PC's resources) or `join` (only use the network).
    pub share: bool,
    /// The node may download the pieces it chooses to serve (`-y`), within its disk budget.
    pub download: bool,
    pub identity: &'a Path,
    /// The library id passed to the API as `--model-id`.
    pub model: Option<&'a str>,
    /// The origin the API lets through its CORS check.
    pub origin: &'a str,
    /// Loopback address passed to the API as `--http`.
    pub api: &'a str,
    /// The node asks before moving up to a more capable model (only the app can ask).
    pub ask_upgrade: bool,
}

/// Arguments of the node and of the API, without the executable. A separate
/// function so the mode can be checked without starting anything.
pub fn child_args(spec: &Spec) -> (Vec<String>, Vec<String>) {
    let identity = spec.identity.display().to_string();
    let mut node = vec![
        if spec.share { "serve" } else { "join" }.to_string(),
        "--identity".into(),
        identity.clone(),
    ];
    // `--no-internet` does not block downloads from Hugging Face or the CDN: whether
    // this mode may is already decided in `download` (`Supervisor::download`).
    if spec.download {
        node.push("-y".into());
    }
    if spec.ask_upgrade {
        node.push("--ask-upgrade".into());
    }
    let mut api = vec![
        "api".into(),
        "--http".into(),
        spec.api.into(),
        "--panel-origin".into(),
        spec.origin.into(),
        "--identity".into(),
        identity,
    ];
    if let Some(model) = spec.model {
        api.push("--model-id".into());
        api.push(model.into());
    }
    if spec.mode == Mode::Local {
        node.push("--no-internet".into());
        api.push("--no-internet".into());
    }
    (node, api)
}

/// Whether a `/api/status` payload carries this registry's control token.
fn token_matches(token: &str, status: &serde_json::Value) -> bool {
    !token.is_empty() && status.get("control").and_then(|c| c.as_str()) == Some(token)
}

/// Kills the children and reaps them, so none is left running or as a zombie.
fn kill_all(children: &mut [&mut Child]) {
    for child in children.iter_mut() {
        let _ = child.kill();
    }
    for child in children.iter_mut() {
        let _ = child.wait();
    }
}

const STOP_WAIT: Duration = Duration::from_secs(5);

/// A child's log past this size starts over at the next start.
const MAX_LOG_BYTES: u64 = 4 << 20;

/// Opens a child's log to append: a restart must not wipe the warning of the run before
/// (the API only writes on a failure, and a restart is what people try after one).
fn open_log(path: &Path) -> std::io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true);
    if path.metadata().is_ok_and(|m| m.len() > MAX_LOG_BYTES) {
        options.write(true).truncate(true);
    } else {
        options.append(true);
    }
    options.open(path)
}

pub struct Supervisor {
    identity: PathBuf,
    exe: PathBuf,
    origin: String,
    api: String,
    owner: Owner,
    /// Without a console of its own (the desktop app): children get no window and
    /// their output goes to `iamule-node.log` and `iamule-api.log`.
    hidden: bool,
    /// Internet was already confirmed in this session: the first start asks for it.
    confirmed_this_session: bool,
    /// The children this process started, to reap them.
    own: Option<(Child, Child)>,
}

impl Supervisor {
    pub fn new(
        identity: PathBuf,
        exe: PathBuf,
        origin: String,
        api: String,
        owner: Owner,
        hidden: bool,
    ) -> Self {
        Self {
            identity,
            exe,
            origin,
            api,
            owner,
            hidden,
            confirmed_this_session: false,
            own: None,
        }
    }

    pub fn identity(&self) -> &Path {
        &self.identity
    }

    /// The saved mode, read from disk each time: the web panel may have changed it.
    pub fn mode(&self) -> Mode {
        read_mode(&beside(&self.identity, MODE_FILE))
    }

    /// Internet is the saved mode and this session did not confirm it yet.
    pub fn confirmation_pending(&self) -> bool {
        self.mode() == Mode::Internet && !self.confirmed_this_session
    }

    fn registry_file(&self) -> PathBuf {
        beside(&self.identity, CHILDREN_FILE)
    }

    /// Who governs the children of this identity now.
    pub fn governance(&mut self) -> Governance {
        self.reap();
        let file = self.registry_file();
        let mut registry = Registry::read(&file);
        if let Some(pair) = registry.children {
            let (node, api) = (registry::alive(&pair.node), registry::alive(&pair.api));
            if node && api {
                return Governance::Running(pair.owner);
            }
            // Never half a start: whatever of the pair is left goes too.
            if node {
                registry::kill(&pair.node);
            }
            if api {
                registry::kill(&pair.api);
            }
            registry.children = None;
            let _ = registry.write(&file);
        }
        match read_status_json(&status_json_file(&self.identity)) {
            Ok(status) if !token_matches(&registry.token, &status) => Governance::Foreign,
            _ => Governance::Stopped,
        }
    }

    /// Whether this status file was written by the node this supervisor started last
    /// (a stopped node leaves its file behind, fresh for a while).
    pub fn owns_status(&self, status: &serde_json::Value) -> bool {
        token_matches(&Registry::read(&self.registry_file()).token, status)
    }

    /// Whether the children are running and started by this owner.
    pub fn runs_for_owner(&mut self) -> bool {
        self.governance() == Governance::Running(self.owner)
    }

    /// If one of the two children this process started ended, it takes the other with it.
    fn reap(&mut self) {
        let Some((node, api)) = &mut self.own else {
            return;
        };
        let ended = |child: &mut Child| matches!(child.try_wait(), Ok(Some(_)) | Err(_));
        if ended(node) || ended(api) {
            self.kill_own();
        }
    }

    fn kill_own(&mut self) {
        if let Some((mut node, mut api)) = self.own.take() {
            kill_all(&mut [&mut node, &mut api]);
        }
    }

    /// Starts the node and the API. `confirm` confirms Internet for this session.
    pub fn start(&mut self, model: Option<&str>, confirm: bool) -> Result<(), ControlError> {
        let mode = self.mode();
        // A switch to Local (from the web panel, say) drops an earlier confirmation.
        let confirmed = self.confirmed_this_session || confirm;
        self.confirmed_this_session = confirmed && mode == Mode::Internet;
        if self.confirmation_pending() {
            return Err(ControlError::NeedsConfirmation);
        }
        match self.governance() {
            Governance::Running(_) => return Err(ControlError::AlreadyRunning),
            Governance::Foreign => return Err(ControlError::Foreign),
            Governance::Stopped => {}
        }
        if !self.exe.is_file() {
            return Err(ControlError::Spawn {
                what: "node",
                error: format!("{NOT_FOUND}: {}", self.exe.display()),
            });
        }
        let share = read_share(&beside(&self.identity, SHARE_FILE));
        let (node_args, api_args) = child_args(&Spec {
            mode,
            share,
            download: self.download(),
            identity: &self.identity,
            model,
            origin: &self.origin,
            api: &self.api,
            ask_upgrade: self.owner == Owner::App,
        });
        // The token is saved before the node can write its status with it, so a
        // node we just stopped is never mistaken for someone else's.
        let token = registry::new_token();
        let file = self.registry_file();
        let previous = Registry::read(&file);
        Registry {
            token: token.clone(),
            children: None,
        }
        .write(&file)
        .map_err(|e| ControlError::Spawn {
            what: "node",
            error: format!("{e:#}"),
        })?;
        // Said from here: the node takes a while before it can write it, and the
        // phase of an earlier run must not read as this one's.
        write_startup(&self.identity, &Startup::Starting);
        let started = self.launch(&node_args, &api_args, token, &file);
        if started.is_err() {
            // Nothing new runs: the node we stopped keeps its token, so its status
            // does not read as someone else's.
            let _ = previous.write(&file);
        }
        started
    }

    /// Spawns the node and the API and records them under `token`.
    fn launch(
        &mut self,
        node_args: &[String],
        api_args: &[String],
        token: String,
        file: &Path,
    ) -> Result<(), ControlError> {
        let spawn_err = |what, error: String| ControlError::Spawn { what, error };
        let mut node = self
            .spawn(node_args, &token, "iamule-node.log")
            .map_err(|e| spawn_err("node", e.to_string()))?;
        let mut api = match self.spawn(api_args, &token, "iamule-api.log") {
            Ok(api) => api,
            Err(e) => {
                // The node is already running: we do not leave it orphaned.
                kill_all(&mut [&mut node]);
                return Err(spawn_err("API", e.to_string()));
            }
        };
        let (Some(node_ref), Some(api_ref)) =
            (registry::proc_ref(node.id()), registry::proc_ref(api.id()))
        else {
            kill_all(&mut [&mut node, &mut api]);
            return Err(spawn_err(
                "node",
                "a child ended as soon as it started".into(),
            ));
        };
        let registry = Registry {
            token,
            children: Some(Pair {
                node: node_ref,
                api: api_ref,
                owner: self.owner,
            }),
        };
        if let Err(e) = registry.write(file) {
            kill_all(&mut [&mut node, &mut api]);
            return Err(spawn_err("node", format!("{e:#}")));
        }
        self.own = Some((node, api));
        Ok(())
    }

    fn spawn(&self, args: &[String], token: &str, log: &str) -> std::io::Result<Child> {
        let mut command = Command::new(&self.exe);
        command.args(args).env(CONTROL_ENV, token);
        if self.hidden {
            crate::without_window(&mut command);
            let log = open_log(&beside(&self.identity, log))?;
            command
                .stdin(Stdio::null())
                .stdout(log.try_clone()?)
                .stderr(log);
        }
        command.spawn()
    }

    /// Stops the two children, wherever they came from, by verified PID.
    pub fn stop(&mut self) {
        self.kill_own();
        let file = self.registry_file();
        let mut registry = Registry::read(&file);
        if let Some(pair) = registry.children.take() {
            registry::kill(&pair.node);
            registry::kill(&pair.api);
            // A restart starts right after: the old ones must have let go of the ports
            // and the log files.
            registry::wait_gone(&pair.node, STOP_WAIT);
            registry::wait_gone(&pair.api, STOP_WAIT);
        }
        // The token stays: the node's status outlives it for a while.
        let _ = registry.write(&file);
    }

    /// Whether the node shares its resources (`serve`) or only uses the network (`join`).
    pub fn share(&self) -> bool {
        read_share(&beside(&self.identity, SHARE_FILE))
    }

    /// Whether the node may download the pieces it chooses to serve: what the person
    /// saved, and with nothing saved only on Internet (Local downloads only when asked).
    pub fn download(&self) -> bool {
        let file = beside(&self.identity, DOWNLOAD_FILE);
        match self.mode() {
            Mode::Internet => read_saved_download(&file).unwrap_or(true),
            Mode::Local => allows_local_download(&file),
        }
    }

    /// Whether switching from Local to Internet now lets the node download on its
    /// own for the first time, the person never having said.
    pub fn internet_starts_downloads(&self) -> bool {
        self.mode() == Mode::Local
            && read_saved_download(&beside(&self.identity, DOWNLOAD_FILE)).is_none()
    }

    /// Whether a mode was ever chosen.
    pub fn mode_saved(&self) -> bool {
        beside(&self.identity, MODE_FILE).exists()
    }

    /// Saves the answers of the first run. Choosing Internet there is its confirmation.
    /// The mode goes last: if saving fails, the person is asked again. With `download`
    /// `None` they did not say: nothing is saved about it, and the mode's default holds.
    pub fn first_choice(&mut self, mode: Mode, download: Option<bool>) -> Result<(), ControlError> {
        let save = |e: anyhow::Error| ControlError::Save(format!("{e:#}"));
        if let Some(download) = download {
            write_download(&beside(&self.identity, DOWNLOAD_FILE), download, mode).map_err(save)?;
        }
        write_atomic(&beside(&self.identity, MODE_FILE), mode.as_str()).map_err(save)?;
        self.confirmed_this_session = mode == Mode::Internet;
        Ok(())
    }

    /// Saves whether the node downloads and restarts running children. `Ok(true)` if
    /// it restarted.
    pub fn set_download(
        &mut self,
        download: bool,
        model: Option<&str>,
    ) -> Result<bool, ControlError> {
        if download == self.download() {
            return Ok(false);
        }
        write_download(
            &beside(&self.identity, DOWNLOAD_FILE),
            download,
            self.mode(),
        )
        .map_err(|e| ControlError::Save(format!("{e:#}")))?;
        self.restart(model)
    }

    /// Restarts the children if they are running, with what is saved now. `Ok(true)`
    /// if it restarted. If the restart would need the Internet confirmation, nothing
    /// is stopped: the children keep running as they were.
    pub fn restart(&mut self, model: Option<&str>) -> Result<bool, ControlError> {
        if !matches!(self.governance(), Governance::Running(_)) {
            return Ok(false);
        }
        if self.confirmation_pending() {
            return Err(ControlError::NeedsConfirmation);
        }
        self.stop();
        self.start(model, false)?;
        Ok(true)
    }

    /// Saves whether the node shares and restarts running children. `Ok(true)` if
    /// it restarted.
    pub fn set_share(&mut self, share: bool, model: Option<&str>) -> Result<bool, ControlError> {
        if share == self.share() {
            return Ok(false);
        }
        write_switch(&beside(&self.identity, SHARE_FILE), share)
            .map_err(|e| ControlError::Save(format!("{e:#}")))?;
        self.restart(model)
    }

    /// Changes and saves the mode. Internet needs `confirm`. If the children
    /// are running they restart with the new mode.
    pub fn set_mode(
        &mut self,
        mode: Mode,
        confirm: bool,
        model: Option<&str>,
    ) -> Result<(), ControlError> {
        if mode == Mode::Internet && !confirm {
            return Err(ControlError::NeedsConfirmation);
        }
        if mode != self.mode() {
            write_atomic(&beside(&self.identity, MODE_FILE), mode.as_str())
                .map_err(|e| ControlError::Save(format!("{e:#}")))?;
            self.confirmed_this_session = mode == Mode::Internet;
            self.restart(model)?;
        } else if mode == Mode::Internet {
            self.confirmed_this_session = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::API_HTTP;
    use crate::registry::ProcRef;
    use serde_json::json;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    const ORIGIN: &str = "http://127.0.0.1:4666";

    fn now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    fn supervisor(dir: &Path) -> Supervisor {
        Supervisor::new(
            dir.join("identity.key"),
            dir.join("nope.exe"),
            ORIGIN.into(),
            API_HTTP.into(),
            Owner::App,
            true,
        )
    }

    fn write_status(dir: &Path, status: serde_json::Value) {
        fs::write(
            status_json_file(&dir.join("identity.key")),
            status.to_string(),
        )
        .unwrap();
    }

    fn registry_of(dir: &Path) -> Registry {
        Registry::read(&dir.join(CHILDREN_FILE))
    }

    #[test]
    fn child_args_follow_mode_share_and_model() {
        let identity = Path::new("cfg").join("identity.key");
        let id = identity.display().to_string();
        let spec = |mode, share, model| Spec {
            mode,
            share,
            download: true,
            identity: &identity,
            model,
            origin: ORIGIN,
            api: API_HTTP,
            ask_upgrade: false,
        };
        let (node, api) = child_args(&Spec {
            download: false,
            ..spec(Mode::Local, true, Some("qwen3-4b"))
        });
        assert_eq!(node[0], "serve");
        assert_eq!(api[0], "api");
        assert!(node.contains(&"--no-internet".to_string()));
        assert!(api.contains(&"--no-internet".to_string()));
        let has =
            |args: &[String], a: &str, b: &str| args.windows(2).any(|w| w[0] == a && w[1] == b);
        assert!(!node.contains(&"-y".to_string()), "no permission, no -y");
        let (consented, _) = child_args(&spec(Mode::Local, true, None));
        assert!(
            consented.contains(&"-y".to_string()),
            "Local, if the person said so"
        );
        let (node, _) = child_args(&spec(Mode::Internet, true, None));
        assert!(node.contains(&"-y".to_string()), "Internet may download");
        assert!(!api.contains(&"-y".to_string()));
        assert!(has(&api, "--http", API_HTTP));
        assert!(has(&api, "--panel-origin", ORIGIN));
        assert!(has(&api, "--model-id", "qwen3-4b"));
        assert!(has(&node, "--identity", &id) && has(&api, "--identity", &id));
        let (_, api) = child_args(&Spec {
            api: "127.0.0.1:5123",
            ..spec(Mode::Local, true, None)
        });
        assert!(has(&api, "--http", "127.0.0.1:5123"));

        let (node, _) = child_args(&Spec {
            download: false,
            ..spec(Mode::Internet, true, None)
        });
        assert!(!node.contains(&"-y".to_string()), "no download, no -y");

        let (node, api) = child_args(&spec(Mode::Internet, false, None));
        assert_eq!(node[0], "join");
        assert!(!node.contains(&"--no-internet".to_string()));
        assert!(!api.contains(&"--no-internet".to_string()));
        assert!(!api.contains(&"--model-id".to_string()));
        assert!(!api.iter().any(|a| a == "0.0.0.0"));
    }

    #[test]
    fn only_a_node_that_can_ask_is_told_to_ask_before_moving_up() {
        let identity = Path::new("identity.key");
        for ask_upgrade in [true, false] {
            let (node, api) = child_args(&Spec {
                mode: Mode::Local,
                share: true,
                download: true,
                identity,
                model: None,
                origin: ORIGIN,
                api: API_HTTP,
                ask_upgrade,
            });
            assert_eq!(node.iter().any(|a| a == "--ask-upgrade"), ask_upgrade);
            assert!(!api.iter().any(|a| a == "--ask-upgrade"));
        }
    }

    #[test]
    fn a_node_that_may_download_is_still_asked_before_moving_up() {
        let identity = Path::new("identity.key");
        for download in [true, false] {
            let (node, _) = child_args(&Spec {
                mode: Mode::Internet,
                share: true,
                download,
                identity,
                model: None,
                origin: ORIGIN,
                api: API_HTTP,
                ask_upgrade: true,
            });
            assert!(node.iter().any(|a| a == "--ask-upgrade"), "{download}");
        }
    }

    #[test]
    fn starting_internet_without_confirmation_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        crate::write_atomic(&dir.path().join(MODE_FILE), "internet").unwrap();
        let mut sup = supervisor(dir.path());
        assert_eq!(sup.start(None, false), Err(ControlError::NeedsConfirmation));
        assert!(
            !dir.path().join(CHILDREN_FILE).exists(),
            "registry untouched"
        );
    }

    #[test]
    fn a_fresh_status_with_another_token_is_a_foreign_node() {
        for status in [
            json!({ "updated": now() }),
            json!({ "updated": now(), "control": "zz" }),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_status(dir.path(), status);
            let mut sup = supervisor(dir.path());
            assert_eq!(sup.governance(), Governance::Foreign);
            assert_eq!(sup.start(None, false), Err(ControlError::Foreign));
        }
    }

    #[test]
    fn our_own_stopped_node_is_not_foreign() {
        let dir = tempfile::tempdir().unwrap();
        Registry {
            token: "t".into(),
            children: None,
        }
        .write(&dir.path().join(CHILDREN_FILE))
        .unwrap();
        write_status(dir.path(), json!({ "updated": now(), "control": "t" }));
        assert_eq!(supervisor(dir.path()).governance(), Governance::Stopped);
    }

    #[test]
    fn a_failed_start_keeps_the_token_of_the_node_just_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let previous = Registry {
            token: "old".into(),
            children: None,
        };
        previous.write(&dir.path().join(CHILDREN_FILE)).unwrap();
        write_status(dir.path(), json!({ "updated": now(), "control": "old" }));
        // A file that exists but cannot be run: the spawn fails after the new token
        // was saved.
        fs::write(dir.path().join("nope.exe"), "not a program").unwrap();
        let mut sup = supervisor(dir.path());
        assert!(matches!(
            sup.start(None, false),
            Err(ControlError::Spawn { .. })
        ));
        assert_eq!(registry_of(dir.path()), previous);
        assert_eq!(sup.governance(), Governance::Stopped);
    }

    #[test]
    fn stale_or_broken_status_is_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        assert_eq!(sup.governance(), Governance::Stopped);
        write_status(dir.path(), json!({ "updated": 1000 }));
        assert_eq!(sup.governance(), Governance::Stopped);
        fs::write(status_json_file(&dir.path().join("identity.key")), "{").unwrap();
        assert_eq!(sup.governance(), Governance::Stopped);
    }

    #[test]
    fn dead_registered_children_read_as_stopped_and_are_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let ghost = ProcRef {
            pid: u32::MAX - 1,
            started: 1,
        };
        Registry {
            token: "t".into(),
            children: Some(Pair {
                node: ghost,
                api: ghost,
                owner: Owner::Panel,
            }),
        }
        .write(&dir.path().join(CHILDREN_FILE))
        .unwrap();
        assert_eq!(supervisor(dir.path()).governance(), Governance::Stopped);
        let registry = registry_of(dir.path());
        assert_eq!(registry.token, "t");
        assert_eq!(registry.children, None);
    }

    #[test]
    fn a_missing_executable_is_an_error_not_a_panic() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        let err = sup.start(None, false).unwrap_err();
        assert!(
            matches!(&err, ControlError::Spawn { what: "node", error } if error.starts_with(NOT_FOUND)),
            "{err:?}"
        );
        assert_eq!(registry_of(dir.path()).children, None);
        assert_eq!(sup.governance(), Governance::Stopped);
    }

    #[test]
    fn internet_local_internet_asks_again_and_a_new_session_asks_again() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        sup.set_mode(Mode::Internet, true, None).unwrap();
        assert!(!sup.confirmation_pending());
        sup.set_mode(Mode::Local, false, None).unwrap();
        assert_eq!(
            sup.set_mode(Mode::Internet, false, None),
            Err(ControlError::NeedsConfirmation)
        );
        sup.set_mode(Mode::Internet, true, None).unwrap();
        assert_eq!(sup.mode(), Mode::Internet);
        // Same mode, new session: the saved Internet still has to be confirmed.
        assert!(supervisor(dir.path()).confirmation_pending());
    }

    #[test]
    fn a_mode_changed_on_disk_is_seen_and_drops_the_confirmation() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        sup.set_mode(Mode::Internet, true, None).unwrap();
        assert!(!sup.confirmation_pending());
        // The web panel switches to Local and back.
        crate::write_atomic(&dir.path().join(MODE_FILE), "local").unwrap();
        assert_eq!(sup.mode(), Mode::Local);
        let _ = sup.start(None, false);
        crate::write_atomic(&dir.path().join(MODE_FILE), "internet").unwrap();
        assert!(sup.confirmation_pending());
    }

    /// Not a test: the child `register_running_children` starts, a copy of this test
    /// binary that only sleeps.
    #[test]
    #[ignore = "helper started by register_running_children"]
    fn sleeper() {
        if std::env::var_os("IAMULE_TEST_SLEEPER").is_some() {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    /// Registers a live process named like the node (a copy of this test binary) as
    /// both children, so the supervisor sees them running. The caller kills it.
    fn register_running_children(dir: &Path, owner: Owner) -> Child {
        let exe = dir.join(format!("iamule{}", std::env::consts::EXE_SUFFIX));
        fs::copy(std::env::current_exe().unwrap(), &exe).unwrap();
        let child = Command::new(&exe)
            .args(["--ignored", "--exact", "supervisor::tests::sleeper"])
            .env("IAMULE_TEST_SLEEPER", "1")
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let me = registry::proc_ref(child.id()).unwrap();
        Registry {
            token: "t".into(),
            children: Some(Pair {
                node: me,
                api: me,
                owner,
            }),
        }
        .write(&dir.join(CHILDREN_FILE))
        .unwrap();
        child
    }

    #[test]
    fn sharing_is_saved_and_nothing_starts_while_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        assert_eq!(sup.set_share(false, None), Ok(false));
        assert!(!sup.share());
        assert_eq!(
            fs::read_to_string(dir.path().join(SHARE_FILE)).unwrap(),
            "off"
        );
        assert_eq!(sup.set_share(true, None), Ok(false));
        assert!(sup.share());
    }

    #[test]
    fn sharing_set_to_what_it_is_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        assert_eq!(sup.set_share(true, None), Ok(false));
        assert!(!dir.path().join(SHARE_FILE).exists());
    }

    #[test]
    fn local_downloads_only_with_an_explicit_yes() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        assert!(!sup.download(), "Local and nothing saved");
        assert_eq!(sup.set_download(true, None), Ok(false));
        assert!(sup.download());
        assert_eq!(
            fs::read_to_string(dir.path().join(DOWNLOAD_FILE)).unwrap(),
            "local"
        );
        // An "on" from before (saved on Internet) is not a yes for Local mode.
        fs::write(dir.path().join(DOWNLOAD_FILE), "on").unwrap();
        assert!(!sup.download());
    }

    #[test]
    fn internet_starts_downloads_only_for_who_never_said() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        assert!(sup.internet_starts_downloads());
        sup.set_download(true, None).unwrap();
        assert!(!sup.internet_starts_downloads(), "already downloading");
        sup.set_download(false, None).unwrap();
        assert!(!sup.internet_starts_downloads(), "turned off: it stays off");
        fs::remove_file(dir.path().join(DOWNLOAD_FILE)).unwrap();
        crate::write_atomic(&dir.path().join(MODE_FILE), "internet").unwrap();
        assert!(!sup.internet_starts_downloads(), "there already");
    }

    #[test]
    fn a_first_choice_that_says_nothing_of_downloads_leaves_the_modes_default() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        sup.first_choice(Mode::Local, None).unwrap();
        assert!(!dir.path().join(DOWNLOAD_FILE).exists());
        assert!(!sup.download(), "Local downloads only when asked");
        crate::write_atomic(&dir.path().join(MODE_FILE), "internet").unwrap();
        assert!(sup.download(), "Internet downloads unless turned off");
    }

    #[test]
    fn the_first_choice_saves_mode_and_download_and_confirms_internet() {
        let dir = tempfile::tempdir().unwrap();
        for (mode, download, word) in [
            (Mode::Local, true, "local"),
            (Mode::Internet, false, "off"),
            (Mode::Internet, true, "on"),
        ] {
            let mut sup = supervisor(dir.path());
            sup.first_choice(mode, Some(download)).unwrap();
            let read = |name| fs::read_to_string(dir.path().join(name)).unwrap();
            assert_eq!(read(MODE_FILE), mode.as_str());
            assert_eq!(read(DOWNLOAD_FILE), word);
            assert_eq!(sup.download(), download);
            assert!(sup.mode_saved() && !sup.confirmation_pending());
        }
    }

    #[test]
    fn downloading_is_on_by_default_on_internet_and_the_choice_is_saved() {
        let dir = tempfile::tempdir().unwrap();
        crate::write_atomic(&dir.path().join(MODE_FILE), "internet").unwrap();
        let mut sup = supervisor(dir.path());
        assert!(sup.download());
        assert_eq!(sup.set_download(true, None), Ok(false));
        assert!(!dir.path().join(DOWNLOAD_FILE).exists());
        assert_eq!(sup.set_download(false, None), Ok(false));
        assert!(!sup.download());
        assert_eq!(
            fs::read_to_string(dir.path().join(DOWNLOAD_FILE)).unwrap(),
            "off"
        );
    }

    #[test]
    fn a_restart_while_stopped_does_nothing() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(supervisor(dir.path()).restart(None), Ok(false));
    }

    #[test]
    fn a_restart_that_needs_confirmation_stops_nothing() {
        let dir = tempfile::tempdir().unwrap();
        crate::write_atomic(&dir.path().join(MODE_FILE), "internet").unwrap();
        let mut child = register_running_children(dir.path(), Owner::Panel);
        let mut sup = supervisor(dir.path());
        let result = sup.set_share(false, None);
        let governance = sup.governance();
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(result, Err(ControlError::NeedsConfirmation));
        assert!(!sup.share(), "the choice is saved");
        assert_eq!(governance, Governance::Running(Owner::Panel));
    }

    #[test]
    fn mode_changes_are_saved() {
        let dir = tempfile::tempdir().unwrap();
        let mut sup = supervisor(dir.path());
        let file = dir.path().join(MODE_FILE);
        sup.set_mode(Mode::Internet, true, None).unwrap();
        assert_eq!(read_mode(&file), Mode::Internet);
        sup.set_mode(Mode::Local, false, None).unwrap();
        assert_eq!(read_mode(&file), Mode::Local);
    }

    #[test]
    fn starting_replaces_the_phase_of_an_earlier_run() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("nope.exe"), "not a program").unwrap();
        let mut sup = supervisor(dir.path());
        crate::write_startup(&sup.identity, &crate::Startup::Ready);
        // The launch fails, after the old phase is already replaced: the app never
        // reads the old one, nor a missing one while the node gets ready to write.
        assert!(sup.start(None, false).is_err());
        assert_eq!(
            crate::read_startup(&sup.identity),
            Some(crate::Startup::Starting)
        );
    }

    #[test]
    fn a_restart_keeps_what_the_log_already_says() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("iamule-api.log");
        writeln!(open_log(&path).unwrap(), "could not adopt").unwrap();
        writeln!(open_log(&path).unwrap(), "second run").unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "could not adopt\nsecond run\n"
        );
    }

    #[test]
    fn an_oversized_log_starts_over() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("iamule-api.log");
        fs::write(&path, vec![b'x'; MAX_LOG_BYTES as usize + 1]).unwrap();
        open_log(&path).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), 0);
    }
}
