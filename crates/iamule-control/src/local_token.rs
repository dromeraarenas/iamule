//! The installation's local token: what the desktop app and the panel send to the
//! API to speak as "the panel" (no agent key, model orders, notices).
//!
//! It lives in the config folder, readable only by the user (`0o600` on Unix; on
//! Windows `%APPDATA%` is already private to the user). It keeps browsers and other
//! machines from passing as the panel; a program running as the same user can read
//! the file, so it is no barrier against that.

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::files::config_dir;

/// The header that carries the token, beside the panel's `Origin`.
pub const LOCAL_TOKEN_HEADER: &str = "x-iamule-local";
/// The token's file in the config folder.
pub const LOCAL_TOKEN_FILE: &str = "local.token";

/// Random bytes in a token: 64 hex characters.
const TOKEN_BYTES: usize = 32;

/// The token of `<config dir>/local.token`, created on first use.
pub fn local_token() -> Result<String> {
    local_token_in(&config_dir()?)
}

/// The token in `dir`, created if there is none. The file never holds part of a
/// token: it is written aside and then linked (or, to replace a damaged one,
/// renamed) into place. So a file with anything else than a token is damaged or
/// edited by hand, and is replaced. Two processes that start together end with
/// the same token: the link fails for the one that loses, which reads the other's.
pub fn local_token_in(dir: &Path) -> Result<String> {
    let file = dir.join(LOCAL_TOKEN_FILE);
    loop {
        match fs::read_to_string(&file) {
            Ok(text) if is_token(text.trim()) => return Ok(text.trim().to_string()),
            Ok(_) => {
                // Damaged: put a new token in its place, then read what is there.
                let aside = written_aside(dir)?;
                let moved = fs::rename(&aside, &file);
                let _ = fs::remove_file(&aside);
                moved.with_context(|| format!("replacing {}", file.display()))?;
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                let aside = written_aside(dir)?;
                let linked = fs::hard_link(&aside, &file);
                let _ = fs::remove_file(&aside);
                match linked {
                    // Read back on the next turn, as the losers of a race do.
                    Ok(()) => {}
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                    Err(e) => {
                        return Err(e).with_context(|| format!("creating {}", file.display()));
                    }
                }
            }
            Err(e) => return Err(e).with_context(|| format!("reading {}", file.display())),
        }
    }
}

/// A new token written whole to a file of its own in `dir`, private to the user.
fn written_aside(dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let token = new_token()?;
    let aside = dir.join(format!("{LOCAL_TOKEN_FILE}.{}.new", &token[..16]));
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut out = options
        .open(&aside)
        .with_context(|| format!("creating {}", aside.display()))?;
    out.write_all(token.as_bytes())
        .and_then(|()| out.sync_all())
        .with_context(|| format!("writing {}", aside.display()))?;
    Ok(aside)
}

fn new_token() -> Result<String> {
    let mut random = [0u8; TOKEN_BYTES];
    getrandom::fill(&mut random).map_err(|e| anyhow::anyhow!("no random source: {e}"))?;
    Ok(random.iter().map(|b| format!("{b:02x}")).collect())
}

fn is_token(text: &str) -> bool {
    text.len() == TOKEN_BYTES * 2
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_token_is_created_once_and_then_reused() {
        let dir = tempfile::tempdir().unwrap();
        let inside = dir.path().join("iamule");
        let token = local_token_in(&inside).unwrap();
        assert!(is_token(&token), "{token}");
        assert_eq!(
            fs::read_to_string(inside.join(LOCAL_TOKEN_FILE)).unwrap(),
            token
        );
        assert_eq!(local_token_in(&inside).unwrap(), token);
        assert_ne!(
            new_token().unwrap(),
            token,
            "every installation has its own"
        );
    }

    #[test]
    fn a_token_with_a_trailing_newline_is_still_read() {
        let dir = tempfile::tempdir().unwrap();
        let token = "ab".repeat(TOKEN_BYTES);
        fs::write(dir.path().join(LOCAL_TOKEN_FILE), format!("{token}\n")).unwrap();
        assert_eq!(local_token_in(dir.path()).unwrap(), token);
    }

    #[test]
    fn a_damaged_file_is_replaced_with_a_new_token() {
        for bad in ["", "not a token", &"AB".repeat(TOKEN_BYTES)] {
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join(LOCAL_TOKEN_FILE);
            fs::write(&file, bad).unwrap();
            let token = local_token_in(dir.path()).unwrap();
            assert!(is_token(&token), "{bad:?}");
            assert_eq!(fs::read_to_string(&file).unwrap(), token);
        }
    }

    #[test]
    fn processes_that_start_together_share_one_token() {
        let dir = tempfile::tempdir().unwrap();
        let tokens: Vec<String> = std::thread::scope(|scope| {
            let racers: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| local_token_in(dir.path()).unwrap()))
                .collect();
            racers.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert!(tokens.iter().all(|t| *t == tokens[0]), "{tokens:?}");
        let names: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, [LOCAL_TOKEN_FILE], "nothing is left aside");
    }

    #[cfg(unix)]
    #[test]
    fn only_the_user_can_read_the_token() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        local_token_in(dir.path()).unwrap();
        let mode = fs::metadata(dir.path().join(LOCAL_TOKEN_FILE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
