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
pub mod visible;

pub use files::*;
pub use local_token::{LOCAL_TOKEN_FILE, LOCAL_TOKEN_HEADER, local_token, local_token_in};
pub use memory_share::{
    GPU_LIMITS, GPU_SHARE_VAR, MemoryShares, RAM_LIMITS, RAM_SHARE_VAR, ShareFile, ShareLimits,
};
pub use mode::*;
pub use registry::{CHILDREN_FILE, Owner, Pair, ProcRef, Registry};
pub use startup::{Idle, LoadProgress, Startup, read_startup, startup_file, write_startup};
pub use supervisor::{ControlError, Governance, NOT_FOUND, Spec, Supervisor, child_args};
pub use visible::visible;

/// Ends an answer stopped because the model was repeating itself. It travels as
/// part of the text, so any node and client carry it; the app recognises it.
pub const LOOPING_NOTE: &str = "\n\n[IAMule stopped here: the model was repeating itself.]";

/// Address of the API the node opens. Loopback only: the API has no authentication.
pub const API_HTTP: &str = "127.0.0.1:4667";
/// Environment variable for [`api_addr`].
pub const API_ENV: &str = "IAMULE_API_ADDR";
/// Origin of the web panel, which the API lets through its CORS check.
pub const PANEL_ORIGIN: &str = "http://127.0.0.1:4666";
/// The `code` of the API's error for a question this machine cannot ask: it lacks a part
/// of the model and may not download it.
pub const NOT_DOWNLOADED_CODE: &str = "model_not_downloaded";
/// Codes of the API's errors for refusals the app waits out or explains.
pub const IMAGES_PREPARING_CODE: &str = "images_preparing";
pub const NOBODY_SEES_CODE: &str = "nobody_sees";
/// Codes of the refusals of an answer to a held tool call.
pub const FOLDER_REFUSED_CODE: &str = "folder_refused";
pub const FOLDER_NOT_COVERING_CODE: &str = "folder_not_covering";
pub const CALLS_NOT_SHOWN_CODE: &str = "calls_not_shown";
/// The `code` of a question no PC of its closed level can answer.
pub const NO_ALLOWED_PCS_CODE: &str = "no_allowed_pcs";
/// Why none can: the `cause` of that error, and of a level in `/api/status`.
pub const LOCAL_API_CAUSE: &str = "local_api";
pub const NO_NODE_CAUSE: &str = "no_node";
pub const EMPTY_LIST_CAUSE: &str = "empty_list";
pub const NOT_LISTED_CAUSE: &str = "not_listed";
pub const NOT_COVERED_CAUSE: &str = "not_covered";
pub const UNREACHABLE_CAUSE: &str = "unreachable";
/// Codes of the refusals to save the level or change the list of own PCs.
pub const UNKNOWN_SCOPE_CODE: &str = "unknown_scope";
pub const NO_NODE_CODE: &str = "no_node";
pub const BAD_ID_CODE: &str = "bad_id";
pub const OWN_ID_CODE: &str = "own_id";
pub const DUPLICATE_CODE: &str = "duplicate";
pub const FULL_CODE: &str = "full";
pub const BAD_NAME_CODE: &str = "bad_name";
pub const NO_GROUP_CODE: &str = "no_group";
pub const MANY_GROUPS_CODE: &str = "many_groups";
pub const LIST_FILE_CODE: &str = "file";
pub const INVITE_OVER_CODE: &str = "invite_over";
pub const PC_UNREACHABLE_CODE: &str = "pc_unreachable";
pub const MODEL_LOADING_CODE: &str = "model_loading";
pub const MODEL_CANNOT_SEE_CODE: &str = "model_cannot_see";
/// Starts of texts of a node or the API that the app recognises: all it has from a node
/// of an earlier version, which gives no code.
pub const NO_LONGER_ALLOWED: &str = "a PC it could reach is no longer allowed";
pub const PREPARING_IMAGES: &str = "still preparing to read images";
pub const NOBODY_SEES: &str = "no connected node can read images";
pub const STILL_LOADING: &str = "the model is still loading";
pub const READING_IMAGES: &str = "reading the images";
/// This machine writes the answer itself, with the nodes it has.
pub const WRITING_HERE: &str = "writing on this machine";
/// How the note begins that says how much of a long conversation has been read
/// before the answer starts: `reading the conversation (45%)`.
pub const READING_CONVERSATION: &str = "reading the conversation";
/// The extensions of the media files that are read, in lower case.
pub const IMAGE_EXTENSIONS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
pub const AUDIO_EXTENSIONS: [&str; 6] = ["wav", "mp3", "m4a", "ogg", "oga", "opus"];
pub const VIDEO_EXTENSIONS: [&str; 2] = ["mp4", "mov"];
/// The longest side of the thumbnail of a picture or a video.
pub const THUMB_SIDE: u32 = 96;
/// The largest PDF file that is read.
pub const MAX_PDF_BYTES: u64 = 32 << 20;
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

/// Keeps `command` from opening a console window on Windows; nothing elsewhere.
pub fn without_window(command: &mut std::process::Command) {
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::os::windows::process::CommandExt::creation_flags(command, CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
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
