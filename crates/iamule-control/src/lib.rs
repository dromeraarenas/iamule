//! What the node's panel (`iamule ui`) and the desktop app share: the state
//! files that live beside the identity, the mode, and the supervisor of the two
//! children (node and API). No async runtime, no network stack.

use std::net::SocketAddr;

pub mod files;
pub mod local_token;
pub mod memory_share;
pub mod mode;
pub mod registry;
pub mod startup;
pub mod supervisor;

pub use files::*;
pub use local_token::{LOCAL_TOKEN_FILE, LOCAL_TOKEN_HEADER, local_token, local_token_in};
pub use memory_share::{
    GPU_LIMITS, GPU_SHARE_VAR, MemoryShares, RAM_LIMITS, RAM_SHARE_VAR, ShareFile, ShareLimits,
};
pub use mode::*;
pub use registry::{CHILDREN_FILE, Owner, Pair, ProcRef, Registry};
pub use startup::{Idle, Startup, read_startup, startup_file, write_startup};
pub use supervisor::{ControlError, Governance, NOT_FOUND, Spec, Supervisor, child_args};

/// Address of the API the node opens. Loopback only: the API has no authentication.
pub const API_HTTP: &str = "127.0.0.1:4667";
/// Environment variable for [`api_addr`].
pub const API_ENV: &str = "IAMULE_API_ADDR";
/// Origin of the web panel, which the API lets through its CORS check.
pub const PANEL_ORIGIN: &str = "http://127.0.0.1:4666";
/// The `code` of the API's error for a question this machine cannot ask: it lacks a part
/// of the model and may not download it.
pub const NOT_DOWNLOADED_CODE: &str = "model_not_downloaded";
/// Set on the children a supervisor starts: the token that tells their status file is theirs.
pub const CONTROL_ENV: &str = "IAMULE_CONTROL";

/// Parses a loopback `ip:port` for reading env vars. `value` is the
/// override; `default` is used when it is missing.
pub fn loopback_addr(var: &str, value: Option<&str>, default: &str) -> Result<SocketAddr, String> {
    let raw = value.unwrap_or(default);
    raw.parse::<SocketAddr>()
        .ok()
        .filter(|a| a.ip().is_loopback())
        .ok_or_else(|| format!("{var} must be a loopback ip:port, got {raw}"))
}

/// Where the API listens, from [`API_ENV`] or [`API_HTTP`].
pub fn api_addr() -> Result<SocketAddr, String> {
    loopback_addr(API_ENV, std::env::var(API_ENV).ok().as_deref(), API_HTTP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_addr_defaults_when_unset() {
        let addr = loopback_addr(API_ENV, None, API_HTTP).unwrap();
        assert_eq!(addr, "127.0.0.1:4667".parse().unwrap());
    }

    #[test]
    fn loopback_addr_reads_override() {
        let addr = loopback_addr(API_ENV, Some("127.0.0.1:5123"), API_HTTP).unwrap();
        assert_eq!(addr, "127.0.0.1:5123".parse().unwrap());
    }

    #[test]
    fn loopback_addr_rejects_non_loopback() {
        let err = loopback_addr(API_ENV, Some("0.0.0.0:5123"), API_HTTP).unwrap_err();
        assert!(err.contains(API_ENV), "{err}");
    }

    #[test]
    fn loopback_addr_rejects_garbage() {
        let err = loopback_addr(API_ENV, Some("abc"), API_HTTP).unwrap_err();
        assert!(err.contains(API_ENV), "{err}");
    }
}
