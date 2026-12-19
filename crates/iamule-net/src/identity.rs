//! A node's identity: the Ed25519 key its peer id is derived from.
//!
//! Kept in a file so the peer id (and therefore the node's address) survives
//! restarts. The file holds the private key: whoever reads it can impersonate
//! the node.

use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use libp2p::identity::Keypair;

/// Loads the key stored at `path`, creating a new one there if the file does
/// not exist. A file that exists but can't be decoded is an error: it is never
/// overwritten.
pub fn load_or_create(path: &Path) -> Result<Keypair> {
    match fs::read(path) {
        Ok(bytes) => Keypair::from_protobuf_encoding(&bytes)
            .with_context(|| format!("{} is not a valid identity file", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let keypair = Keypair::generate_ed25519();
            if let Some(dir) = path.parent() {
                fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            }
            write_private(path, &keypair.to_protobuf_encoding()?)
                .with_context(|| format!("writing {}", path.display()))?;
            Ok(keypair)
        }
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// Creates the file readable by its owner only (on Unix), failing if it exists.
fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options.open(path)?.write_all(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("iamule-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir.join("nested").join("identity.key")
    }

    #[test]
    fn creates_once_then_reloads_the_same_identity() {
        let path = temp_path("reload");
        let first = load_or_create(&path).unwrap();
        let second = load_or_create(&path).unwrap();
        assert_eq!(first.public().to_peer_id(), second.public().to_peer_id());
    }

    #[test]
    fn different_files_give_different_identities() {
        let a = load_or_create(&temp_path("a")).unwrap();
        let b = load_or_create(&temp_path("b")).unwrap();
        assert_ne!(a.public().to_peer_id(), b.public().to_peer_id());
    }

    #[test]
    fn corrupt_file_is_an_error_and_is_left_alone() {
        let path = temp_path("corrupt");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"not a key").unwrap();
        let err = load_or_create(&path).unwrap_err();
        assert!(
            err.to_string().contains("not a valid identity file"),
            "{err}"
        );
        assert_eq!(fs::read(&path).unwrap(), b"not a key");
    }
}
