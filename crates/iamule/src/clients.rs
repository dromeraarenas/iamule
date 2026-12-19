//! OpenAI clients that have asked this machine's API.
//!
//! A small file shared with the panel: the API notes which client asked
//! (kind, User-Agent, IP and last time) and the panel reads it when it polls.
//! Anything that has not asked for more than five minutes is dropped.

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// How long a client is remembered without a new request.
const PRUNE_AFTER: u64 = 5 * 60;

/// Several requests can arrive at once: reading, changing and renaming the
/// file must happen one at a time so no note is lost.
static NOTE_LOCK: Mutex<()> = Mutex::new(());

/// The file where the API notes the clients that ask, derived from the
/// identity of this machine. The panel reads it at the same path.
pub fn file(identity: &Path) -> PathBuf {
    identity.with_extension("clients")
}

/// Kind of client, deduced from the User-Agent.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClientKind {
    Iamule,
    OpenCode,
    VSCode,
    Other,
}

impl ClientKind {
    pub(crate) fn of(ua: &str) -> Self {
        let ua = ua.to_lowercase();
        if ua.contains("iamule") {
            Self::Iamule
        } else if ua.contains("opencode") {
            Self::OpenCode
        } else if ua.contains("vscode")
            || ua.contains("visual studio code")
            || ua.contains("code - insiders")
        {
            Self::VSCode
        } else {
            Self::Other
        }
    }
}

/// A client, with the last time it asked in Unix seconds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Client {
    pub kind: ClientKind,
    pub ua: String,
    pub ip: String,
    pub last: u64,
}

/// Notes the request from `addr` with `ua`: the same IP is updated, not repeated.
/// If the file cannot be written, the request goes on: this is only
/// information for the panel.
pub fn note(file: &Path, addr: SocketAddr, ua: &str) -> Result<()> {
    let _guard = NOTE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let now = crate::unix_now();
    let ip = addr.ip().to_string();
    let kind = ClientKind::of(ua);
    let mut clients = read(file);
    if let Some(client) = clients.iter_mut().find(|client| client.ip == ip) {
        client.kind = kind;
        client.ua = ua.to_string();
        client.last = now;
    } else {
        clients.push(Client {
            kind,
            ua: ua.to_string(),
            ip,
            last: now,
        });
    }
    tidy(&mut clients, now);
    write(file, &clients)
}

/// The clients in `file`, without those that have not asked for over five minutes.
/// A missing or broken file is simply an empty list: the panel does not
/// depend on it to show the network.
pub fn read(file: &Path) -> Vec<Client> {
    let Ok(text) = fs::read_to_string(file) else {
        return Vec::new();
    };
    let Ok(mut clients) = serde_json::from_str::<Vec<Client>>(&text) else {
        return Vec::new();
    };
    tidy(&mut clients, crate::unix_now());
    clients
}

/// Drops the old clients and leaves the rest sorted by IP.
fn tidy(clients: &mut Vec<Client>, now: u64) {
    clients.retain(|client| {
        now.checked_sub(client.last)
            .is_some_and(|age| age <= PRUNE_AFTER)
    });
    clients.sort_by(|a, b| a.ip.cmp(&b.ip));
}

/// Serializes and writes with an atomic rename: a reader never sees a half-written file.
fn write(file: &Path, clients: &[Client]) -> Result<()> {
    let text = serde_json::to_string(clients)?;
    crate::write_atomic(file, &text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn user_agents_are_classified() {
        assert_eq!(ClientKind::of("IAMule/0.11"), ClientKind::Iamule);
        assert_eq!(ClientKind::of("OpenCode/1.2"), ClientKind::OpenCode);
        assert_eq!(ClientKind::of("VSCode/1.99"), ClientKind::VSCode);
        assert_eq!(
            ClientKind::of("Visual Studio Code/1.99"),
            ClientKind::VSCode
        );
        assert_eq!(ClientKind::of("curl/8.0"), ClientKind::Other);
        assert_eq!(ClientKind::of(""), ClientKind::Other);
    }

    #[test]
    fn old_clients_are_pruned_on_read() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("ui.clients");
        let now = crate::unix_now();
        fs::write(
            &file,
            json!([
                { "kind": "opencode", "ua": "OpenCode/1", "ip": "1.2.3.4", "last": now },
                { "kind": "other", "ua": "curl/8", "ip": "5.6.7.8", "last": now - 301 },
            ])
            .to_string(),
        )
        .unwrap();

        let clients = read(&file);
        assert_eq!(clients.len(), 1);
        assert_eq!(clients[0].kind, ClientKind::OpenCode);
        assert_eq!(clients[0].ip, "1.2.3.4");
    }

    #[test]
    fn a_file_from_an_older_build_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("ui.clients");
        let now = crate::unix_now();
        fs::write(
            &file,
            json!([{ "kind": "otro", "ua": "curl/8", "ip": "5.6.7.8", "last": now }]).to_string(),
        )
        .unwrap();
        assert!(read(&file).is_empty());
    }

    #[test]
    fn concurrent_notes_do_not_lose_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("ui.clients");
        let (a, b) = (file.clone(), file.clone());
        let first = std::thread::spawn(move || {
            note(&a, "127.0.0.1:1111".parse().unwrap(), "IAMule/1").unwrap();
        });
        let second = std::thread::spawn(move || {
            note(&b, "192.168.1.2:2222".parse().unwrap(), "OpenCode/1").unwrap();
        });
        first.join().unwrap();
        second.join().unwrap();
        assert_eq!(read(&file).len(), 2);
    }

    #[test]
    fn noting_updates_one_ip_and_writes_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sub/ui.clients");
        note(&file, "127.0.0.1:1111".parse().unwrap(), "iamule/0.1").unwrap();
        note(&file, "127.0.0.1:2222".parse().unwrap(), "OpenCode/1").unwrap();
        note(&file, "192.168.1.2:3333".parse().unwrap(), "VSCode/1").unwrap();

        let clients = read(&file);
        assert_eq!(clients.len(), 2, "the same IP is updated, not repeated");
        assert_eq!(clients[0].ip, "127.0.0.1");
        assert_eq!(clients[0].kind, ClientKind::OpenCode);
        assert_eq!(clients[0].ua, "OpenCode/1");
        assert_eq!(clients[1].kind, ClientKind::VSCode);
        assert!(
            !iamule_control::tmp_path(&file).exists(),
            "the temporary file was renamed"
        );
    }
}
