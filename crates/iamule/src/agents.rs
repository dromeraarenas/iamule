//! The agents that use this machine's API, each with its own key.
//!
//! A small book shared by the API (which identifies who asks) and the app (which
//! lists the agents, shows their keys and changes them over the local HTTP API).
//! It lives only on this machine, beside the identity. Keys are kept in clear
//! because the app has to show and copy them; on Unix the file is private to the user.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::SystemTime;

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Longest agent id (the slug of its name).
const MAX_ID: usize = 24;

/// Longest agent name, in characters.
pub const MAX_NAME: usize = 64;

/// Prefix of every key the API hands out.
const KEY_PREFIX: &str = "iam-";

/// The file with the agents, derived from the identity of this machine.
pub fn file(identity: &Path) -> PathBuf {
    identity.with_extension("agents")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Agent {
    /// Slug, unique in the book.
    pub id: String,
    /// As typed, trimmed.
    pub name: String,
    /// `iam-<id>-<32 hex>`.
    pub key: String,
    /// Library id of the fixed model; `None` is Auto.
    #[serde(default)]
    pub model: Option<String>,
    /// Unix seconds.
    #[serde(default)]
    pub created: u64,
    #[serde(default)]
    pub revoked: bool,
    /// Whether its dangerous tool calls are held for the person ([`crate::brake`]).
    #[serde(default = "on")]
    pub brake: bool,
    /// Folders it may create, change and delete files in without being asked.
    #[serde(default)]
    pub folders: Vec<String>,
}

fn on() -> bool {
    true
}

/// Who a request is from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Caller {
    Agent { id: String, model: Option<String> },
    Unknown,
}

/// Why a request is refused with a 401.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Denied {
    UnknownKey,
    Revoked,
    KeyRequired,
}

impl Denied {
    pub fn message(self) -> &'static str {
        match self {
            Self::UnknownKey => "invalid API key: no agent has this key",
            Self::Revoked => "invalid API key: this agent's access was removed",
            Self::KeyRequired => "an agent key is required: create one in the IAMule app",
        }
    }
}

/// The file's text. The app may be renaming a new book into place right then
/// (Windows refuses to share the file for that instant): a failed read is
/// tried again before it counts as damage.
fn read_settled(file: &Path) -> std::io::Result<String> {
    let mut tries = 0;
    loop {
        match fs::read_to_string(file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound && tries < 5 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            read => return read,
        }
    }
}

/// Compares two keys in time that does not depend on where they differ, so the
/// answer's timing does not reveal a key byte by byte.
pub(crate) fn same_key(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |diff, (x, y)| diff | (x ^ y))
            == 0
}

#[derive(Debug, PartialEq, Eq)]
pub enum CreateError {
    BadName,
    Duplicate,
    Io(String),
}

/// What the file holds. Both fields are optional so an older or newer file still loads.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Book {
    #[serde(default)]
    require_key: bool,
    #[serde(default)]
    agents: Vec<Agent>,
    /// Ids of deleted agents: never given again, so a new agent with the same
    /// name does not inherit the activity recorded under the old one.
    #[serde(default)]
    retired: Vec<String>,
}

impl Book {
    /// Whether an agent with access other than `except` has a name with this slug.
    fn taken(&self, base: &str, except: Option<&str>) -> bool {
        self.agents.iter().any(|agent| {
            !agent.revoked
                && Some(agent.id.as_str()) != except
                && slug(&agent.name).as_deref() == Some(base)
        })
    }
}

/// The file's modification time and length: another process changed it if they differ.
type Stamp = (SystemTime, u64);

fn stamp(file: &Path) -> Option<Stamp> {
    let found = fs::metadata(file).ok()?;
    Some((found.modified().ok()?, found.len()))
}

/// The book as last read or written.
#[derive(Default)]
struct Open {
    book: Book,
    /// Of the file `book` comes from; `None` if there was none to read.
    stamp: Option<Stamp>,
    /// The file exists but could not be read: keys are required and it is never
    /// overwritten, so a damaged book neither opens the API nor loses its keys.
    damaged: bool,
}

/// The book in `file`; `None` if there is no file.
fn read(file: &Path) -> Option<Open> {
    // Before reading, so that a change made meanwhile is read the next time.
    let mut stamp = stamp(file);
    let read = match read_settled(file) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            stamp = None;
            Err(e.to_string())
        }
        Ok(text) => serde_json::from_str(&text).map_err(|e| e.to_string()),
    };
    let (book, damaged) = match read {
        Ok(book) => (book, false),
        Err(why) => {
            tracing::warn!(
                "the agents file {} could not be read ({why}): every request needs a key until it is fixed or removed",
                file.display()
            );
            let closed = Book {
                require_key: true,
                ..Book::default()
            };
            (closed, true)
        }
    };
    Some(Open {
        book,
        stamp,
        damaged,
    })
}

pub struct Agents {
    file: PathBuf,
    open: Mutex<Open>,
}

impl Agents {
    /// Loads the book. A missing file is an empty book, not written until the
    /// first change. A file that exists but cannot be read fails closed: every
    /// request needs a key, and no change is saved over it.
    pub fn load(file: PathBuf) -> Self {
        let open = Mutex::new(read(&file).unwrap_or_default());
        Self { file, open }
    }

    /// The book, read again if another process changed the file: two APIs may serve
    /// one identity, and a key revoked in one must not work in the other. A file
    /// removed while running keeps the copy in memory.
    fn open(&self) -> MutexGuard<'_, Open> {
        let mut open = self
            .open
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = stamp(&self.file);
        if now.is_some()
            && now != open.stamp
            && let Some(read) = read(&self.file)
        {
            *open = read;
        }
        open
    }

    /// Writes the book with [`iamule_control::write_atomic`]: on Unix only the user
    /// may read the keys.
    fn save(&self, open: &mut Open) -> Result<()> {
        anyhow::ensure!(
            !open.damaged,
            "the agents file {} could not be read: fix or remove it first",
            self.file.display()
        );
        let text = serde_json::to_string(&open.book)?;
        iamule_control::write_atomic(&self.file, &text)?;
        // Read again next time: a stamp taken now could be of another process's write.
        open.stamp = None;
        Ok(())
    }

    /// Who asks, given the `Authorization` header (if any).
    /// Only a `Bearer iam-…` counts as a key: any other value is "no key", so a
    /// client that sends a made-up key (`sk-local`) keeps working.
    pub fn identify(&self, authorization: Option<&str>) -> Result<Caller, Denied> {
        let open = self.open();
        let book = &open.book;
        let Some(key) = authorization.and_then(looks_like_key) else {
            return if book.require_key {
                Err(Denied::KeyRequired)
            } else {
                Ok(Caller::Unknown)
            };
        };
        match book.agents.iter().find(|agent| same_key(&agent.key, key)) {
            Some(agent) if agent.revoked => Err(Denied::Revoked),
            Some(agent) => Ok(Caller::Agent {
                id: agent.id.clone(),
                model: agent.model.clone(),
            }),
            None => Err(Denied::UnknownKey),
        }
    }

    pub fn create(&self, name: &str) -> Result<Agent, CreateError> {
        let name = name.trim();
        if name.chars().count() > MAX_NAME {
            return Err(CreateError::BadName);
        }
        let base = slug(name).ok_or(CreateError::BadName)?;
        let mut open = self.open();
        let book = &mut open.book;
        if book.taken(&base, None) {
            return Err(CreateError::Duplicate);
        }
        let id = (1..)
            .map(|n| {
                if n == 1 {
                    base.clone()
                } else {
                    format!("{base}-{n}")
                }
            })
            .find(|id| {
                book.agents.iter().all(|agent| agent.id != *id) && !book.retired.contains(id)
            })
            .expect("an unused id exists");
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|e| CreateError::Io(e.to_string()))?;
        let hex: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
        let agent = Agent {
            key: format!("{KEY_PREFIX}{id}-{hex}"),
            id,
            name: name.to_string(),
            model: None,
            created: crate::unix_now(),
            revoked: false,
            brake: true,
            folders: Vec::new(),
        };
        book.agents.push(agent.clone());
        if let Err(e) = self.save(&mut open) {
            open.book.agents.pop();
            return Err(CreateError::Io(e.to_string()));
        }
        Ok(agent)
    }

    /// Takes the access away, and the folders with it. `false`: there is no such agent.
    pub fn revoke(&self, id: &str) -> Result<bool> {
        self.change(id, |agent| {
            agent.revoked = true;
            agent.folders.clear();
        })
    }

    pub fn get(&self, id: &str) -> Option<Agent> {
        (self.open().book.agents.iter())
            .find(|agent| agent.id == id)
            .cloned()
    }

    /// Turns the brake of an agent on or off. `false`: there is no such agent.
    pub fn set_brake(&self, id: &str, on: bool) -> Result<bool> {
        self.change(id, |agent| agent.brake = on)
    }

    /// Lets an agent with access change files in `folder`, a resolved path.
    /// `false`: there is no such agent.
    pub fn add_folder(&self, id: &str, folder: &str) -> Result<bool> {
        let mut open = self.open();
        if !(open.book.agents.iter()).any(|agent| agent.id == id && !agent.revoked) {
            return Ok(false);
        }
        self.change_in(&mut open, id, |agent| {
            if !agent.folders.iter().any(|kept| kept == folder) {
                agent.folders.push(folder.to_string());
            }
        })
    }

    /// Takes a folder back. `false`: there is no such agent.
    pub fn remove_folder(&self, id: &str, folder: &str) -> Result<bool> {
        self.change(id, |agent| agent.folders.retain(|kept| kept != folder))
    }

    /// Removes the agent and its key from the book, so its name can be used again
    /// (its id is not: see [`Book::retired`]). `false`: there is no such agent.
    pub fn delete(&self, id: &str) -> Result<bool> {
        let mut open = self.open();
        let Some(at) = open.book.agents.iter().position(|agent| agent.id == id) else {
            return Ok(false);
        };
        let removed = open.book.agents.remove(at);
        open.book.retired.push(removed.id.clone());
        if let Err(e) = self.save(&mut open) {
            // Not saved: it must not hold until the next restart.
            open.book.retired.pop();
            open.book.agents.insert(at, removed);
            return Err(e);
        }
        Ok(true)
    }

    /// Renames an agent; its id and key stay. `Ok(false)`: there is no such agent.
    /// The name is checked like a new one, and must differ from that of every other
    /// agent that still has access.
    pub fn rename(&self, id: &str, name: &str) -> Result<bool, CreateError> {
        let name = name.trim();
        if name.chars().count() > MAX_NAME {
            return Err(CreateError::BadName);
        }
        let base = slug(name).ok_or(CreateError::BadName)?;
        let mut open = self.open();
        if open.book.taken(&base, Some(id)) {
            return Err(CreateError::Duplicate);
        }
        self.change_in(&mut open, id, |agent| agent.name = name.to_string())
            .map_err(|e| CreateError::Io(format!("{e:#}")))
    }

    /// Fixes the model of an agent (`None` = Auto). `false`: there is no such agent.
    pub fn set_model(&self, id: &str, model: Option<String>) -> Result<bool> {
        self.change(id, |agent| agent.model = model)
    }

    fn change(&self, id: &str, edit: impl FnOnce(&mut Agent)) -> Result<bool> {
        self.change_in(&mut self.open(), id, edit)
    }

    /// [`Self::change`] on a book already locked, for a change that reads it first.
    fn change_in(&self, open: &mut Open, id: &str, edit: impl FnOnce(&mut Agent)) -> Result<bool> {
        let Some(agent) = open.book.agents.iter_mut().find(|agent| agent.id == id) else {
            return Ok(false);
        };
        let before = agent.clone();
        edit(agent);
        if let Err(e) = self.save(open) {
            // Not saved: it must not hold until the next restart.
            if let Some(agent) = open.book.agents.iter_mut().find(|agent| agent.id == id) {
                *agent = before;
            }
            return Err(e);
        }
        Ok(true)
    }

    pub fn require_key(&self) -> bool {
        self.open().book.require_key
    }

    pub fn set_require_key(&self, on: bool) -> Result<()> {
        let mut open = self.open();
        let before = std::mem::replace(&mut open.book.require_key, on);
        let saved = self.save(&mut open);
        if saved.is_err() {
            open.book.require_key = before;
        }
        saved
    }

    /// The agents in creation order.
    pub fn list(&self) -> Vec<Agent> {
        self.open().book.agents.clone()
    }
}

/// The slug of a name: lowercase ASCII letters and digits, any other run as one
/// `-`, none at the ends, at most [`MAX_ID`] characters. `None` if nothing is left.
pub(crate) fn slug(name: &str) -> Option<String> {
    let mut slug = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
    }
    slug.truncate(MAX_ID);
    let slug = slug.trim_matches('-');
    (!slug.is_empty()).then(|| slug.to_string())
}

/// The token of an `Authorization: Bearer iam-…` header (the scheme is case-insensitive).
pub(crate) fn looks_like_key(authorization: &str) -> Option<&str> {
    let (scheme, token) = authorization.trim().split_once(char::is_whitespace)?;
    let token = token.trim();
    (scheme.eq_ignore_ascii_case("bearer") && token.starts_with(KEY_PREFIX)).then_some(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book(dir: &tempfile::TempDir) -> Agents {
        Agents::load(dir.path().join("identity.agents"))
    }

    fn bearer(agent: &Agent) -> String {
        format!("Bearer {}", agent.key)
    }

    #[test]
    fn keys_compare_whole() {
        assert!(same_key("iam-a-123", "iam-a-123"));
        assert!(!same_key("iam-a-123", "iam-a-124"));
        assert!(!same_key("iam-a-123", "iam-a-12"));
        assert!(!same_key("", "x"));
    }

    #[test]
    fn a_damaged_book_requires_a_key_and_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.agents");
        fs::write(&file, "{ not json").unwrap();
        let agents = Agents::load(file.clone());
        assert_eq!(agents.identify(None), Err(Denied::KeyRequired));
        assert!(agents.create("Open Code").is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "{ not json");
    }

    #[test]
    fn names_become_slugs() {
        assert_eq!(slug("OpenCode"), Some("opencode".into()));
        assert_eq!(slug("  Mi Agente/2 "), Some("mi-agente-2".into()));
        assert_eq!(slug("ñandú 🚀"), Some("and".into()));
        assert_eq!(slug("   "), None);
        assert_eq!(slug("🚀"), None);
        assert_eq!(slug(&"a".repeat(200)).unwrap().len(), 24);
        assert_eq!(slug(&format!("{}-b", "a".repeat(23))), Some("a".repeat(23)));
    }

    #[test]
    fn an_old_agents_file_keeps_the_brake_on() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.agents");
        std::fs::write(
            &file,
            r#"{"agents":[{"id":"a","name":"A","key":"iam-a-00"}]}"#,
        )
        .unwrap();
        let book = Agents::load(file);
        let agent = book.get("a").unwrap();
        assert!(agent.brake && agent.folders.is_empty());
        assert!(book.add_folder("a", "/p").unwrap());
        assert!(book.add_folder("a", "/p").unwrap());
        assert_eq!(book.get("a").unwrap().folders, ["/p"]);
        assert!(book.remove_folder("a", "/p").unwrap());
        assert!(book.get("a").unwrap().folders.is_empty());
        assert!(book.revoke("a").unwrap());
        assert!(!book.add_folder("a", "/p").unwrap(), "without access");
    }

    #[test]
    fn a_new_agent_gets_a_key_with_its_name() {
        let dir = tempfile::tempdir().unwrap();
        let agent = book(&dir).create("Open Code").unwrap();
        assert_eq!(agent.id, "open-code");
        assert_eq!(agent.name, "Open Code");
        let random = agent.key.strip_prefix("iam-open-code-").unwrap();
        assert_eq!(random.len(), 32);
        assert!(
            random
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        );
        assert_eq!(agent.model, None);
        assert!(!agent.revoked);
    }

    #[test]
    fn two_keys_are_never_the_same() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        let (a, b) = (book.create("a").unwrap(), book.create("b").unwrap());
        assert_ne!(a.key.rsplit('-').next(), b.key.rsplit('-').next());
    }

    #[test]
    fn a_valid_key_is_its_agent_with_its_model() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        let agent = book.create("opencode").unwrap();
        assert!(book.set_model("opencode", Some("qwen3-4b".into())).unwrap());
        assert_eq!(
            book.identify(Some(&bearer(&agent))),
            Ok(Caller::Agent {
                id: "opencode".into(),
                model: Some("qwen3-4b".into())
            })
        );
        assert_eq!(
            book.identify(Some(&format!("bearer   {} ", agent.key)))
                .map(|_| ()),
            Ok(()),
            "the scheme is case-insensitive and spaces are trimmed"
        );
    }

    #[test]
    fn a_revoked_key_and_an_unknown_key_are_denied() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        let agent = book.create("opencode").unwrap();
        assert!(book.revoke("opencode").unwrap());
        assert_eq!(book.identify(Some(&bearer(&agent))), Err(Denied::Revoked));
        assert_eq!(
            book.identify(Some("Bearer iam-opencode-0000")),
            Err(Denied::UnknownKey)
        );
        assert!(!book.revoke("nobody").unwrap());
        assert!(!book.set_model("nobody", None).unwrap());
    }

    #[test]
    fn without_a_key_it_is_unknown_unless_keys_are_required() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        for header in [
            None,
            Some("Bearer sk-anything"),
            Some("Basic abc"),
            Some(""),
        ] {
            assert_eq!(book.identify(header), Ok(Caller::Unknown), "{header:?}");
        }
        book.set_require_key(true).unwrap();
        for header in [None, Some("Bearer sk-anything")] {
            assert_eq!(
                book.identify(header),
                Err(Denied::KeyRequired),
                "{header:?}"
            );
        }
        let agent = book.create("vscode").unwrap();
        assert!(book.identify(Some(&bearer(&agent))).is_ok());
    }

    #[test]
    fn bad_and_duplicate_names_are_refused_and_a_revoked_name_can_be_reused() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        assert_eq!(book.create("  "), Err(CreateError::BadName));
        let first = book.create("OpenCode").unwrap();
        assert_eq!(book.create("opencode"), Err(CreateError::Duplicate));
        book.revoke(&first.id).unwrap();
        let second = book.create("OpenCode").unwrap();
        assert_eq!(second.id, "opencode-2");
        assert!(second.key.starts_with("iam-opencode-2-"));
        assert_eq!(book.identify(Some(&bearer(&first))), Err(Denied::Revoked));
    }

    /// Two API processes share one book: what one revokes the other refuses, and
    /// neither writes its old copy over the other's changes.
    #[test]
    fn a_change_in_one_process_reaches_the_other() {
        let dir = tempfile::tempdir().unwrap();
        let app = book(&dir);
        let victim = app.create("victim").unwrap();
        let cli = book(&dir);
        app.revoke(&victim.id).unwrap();
        assert_eq!(cli.identify(Some(&bearer(&victim))), Err(Denied::Revoked));
        let new = app.create("new").unwrap();
        assert!(cli.identify(Some(&bearer(&new))).is_ok());
        cli.create("other").unwrap();
        let again = book(&dir);
        assert_eq!(again.identify(Some(&bearer(&victim))), Err(Denied::Revoked));
        assert!(again.identify(Some(&bearer(&new))).is_ok());
        app.set_require_key(true).unwrap();
        assert_eq!(cli.identify(None), Err(Denied::KeyRequired));
    }

    /// A book damaged or removed while running never opens the API.
    #[test]
    fn a_book_damaged_or_removed_while_running_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.agents");
        let running = book(&dir);
        running.set_require_key(true).unwrap();
        fs::remove_file(&file).unwrap();
        assert_eq!(running.identify(None), Err(Denied::KeyRequired));
        fs::write(&file, "{ not json").unwrap();
        assert_eq!(running.identify(None), Err(Denied::KeyRequired));
        assert!(running.create("x").is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "{ not json");
    }

    #[test]
    fn a_deleted_agent_is_gone_and_its_name_can_be_reused_but_not_its_id() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        let first = book.create("OpenCode").unwrap();
        assert!(book.delete(&first.id).unwrap());
        assert!(book.list().is_empty());
        assert_eq!(
            book.identify(Some(&bearer(&first))),
            Err(Denied::UnknownKey)
        );
        assert!(!book.delete(&first.id).unwrap(), "already gone");
        // A new id: the activity recorded under the old one is not the new agent's.
        let second = book.create("OpenCode").unwrap();
        assert_eq!(second.id, "opencode-2");
        assert_ne!(second.key, first.key);
        // It stays deleted, and its id retired, after a restart.
        assert!(book.delete(&second.id).unwrap());
        let again = Agents::load(dir.path().join("identity.agents"));
        assert!(again.list().is_empty());
        assert_eq!(again.create("OpenCode").unwrap().id, "opencode-3");
    }

    #[test]
    fn two_agents_with_access_never_share_a_name() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        // A renamed agent keeps its id: its new name is taken, its old one is free.
        let first = book.create("OpenCode").unwrap();
        assert_eq!(book.rename(&first.id, "Work PC"), Ok(true));
        assert_eq!(book.create("work pc").err(), Some(CreateError::Duplicate));
        let second = book.create("OpenCode").unwrap();
        assert_eq!(second.id, "opencode-2");
        // The one that took the name of a revoked agent holds it too.
        assert!(book.revoke(&second.id).unwrap());
        let third = book.create("OpenCode").unwrap();
        assert_eq!(third.id, "opencode-3");
        assert_eq!(book.create("OpenCode").err(), Some(CreateError::Duplicate));
        // The name of an agent without access can be taken by renaming, not that
        // of one with access, whatever the id it was created with.
        assert_eq!(book.rename(&third.id, "Third"), Ok(true));
        assert_eq!(book.rename(&first.id, "opencode"), Ok(true));
        assert_eq!(
            book.rename(&third.id, "Open-Code"),
            Ok(true),
            "another slug"
        );
        assert_eq!(
            book.rename(&third.id, "OPENCODE"),
            Err(CreateError::Duplicate)
        );
    }

    #[test]
    fn renaming_keeps_the_id_and_key_and_refuses_bad_or_taken_names() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        let first = book.create("OpenCode").unwrap();
        book.create("Other").unwrap();
        assert_eq!(book.rename(&first.id, "  Work PC "), Ok(true));
        let renamed = &book.list()[0];
        assert_eq!(
            (renamed.id.as_str(), renamed.name.as_str()),
            ("opencode", "Work PC")
        );
        assert_eq!(renamed.key, first.key);
        assert_eq!(book.rename(&first.id, "  "), Err(CreateError::BadName));
        assert_eq!(book.rename(&first.id, "other"), Err(CreateError::Duplicate));
        assert_eq!(book.rename(&first.id, "WORK pc"), Ok(true), "its own name");
        assert_eq!(book.rename("nobody", "x"), Ok(false));
    }

    #[test]
    fn the_book_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let agent = {
            let book = book(&dir);
            book.set_require_key(true).unwrap();
            book.create("opencode").unwrap()
        };
        let again = book(&dir);
        assert!(again.require_key());
        assert_eq!(again.list(), vec![agent]);
    }

    #[test]
    fn a_file_with_unknown_fields_still_loads() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.agents");
        std::fs::write(&file, r#"{"require_key":true,"future":1,"agents":[{"id":"a","name":"A","key":"iam-a-00","model":null,"created":1,"later":2}]}"#).unwrap();
        let book = Agents::load(file);
        assert!(book.require_key());
        assert_eq!(book.list()[0].id, "a");
    }

    #[test]
    fn a_change_that_cannot_be_saved_is_undone() {
        let dir = tempfile::tempdir().unwrap();
        let mut book = book(&dir);
        let agent = book.create("opencode").unwrap();
        // The folder of the file is a regular file: nothing can be saved there.
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, "x").unwrap();
        book.file = blocker.join("identity.agents");
        assert!(book.revoke("opencode").is_err());
        assert!(book.identify(Some(&bearer(&agent))).is_ok(), "still valid");
        assert!(book.set_model("opencode", Some("qwen3-4b".into())).is_err());
        assert_eq!(book.list(), vec![agent]);
        assert!(book.set_require_key(true).is_err());
        assert!(!book.require_key());
    }

    #[test]
    fn a_file_missing_model_or_created_still_loads_its_keys() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.agents");
        std::fs::write(
            &file,
            r#"{"agents":[{"id":"a","name":"A","key":"iam-a-00"}]}"#,
        )
        .unwrap();
        let agent = Agents::load(file).list().remove(0);
        assert_eq!((agent.model, agent.created), (None, 0));
    }

    #[test]
    fn a_name_longer_than_the_limit_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let book = book(&dir);
        assert_eq!(
            book.create(&"a".repeat(MAX_NAME + 1)),
            Err(CreateError::BadName)
        );
        assert!(book.create(&"a".repeat(MAX_NAME)).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn the_file_with_keys_is_private_to_the_user() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        book(&dir).create("a").unwrap();
        let mode = std::fs::metadata(dir.path().join("identity.agents"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
