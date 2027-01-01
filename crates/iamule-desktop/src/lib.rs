//! The IAMule desktop app: a native window and a tray icon over the node's API.
//! The window code lives here so the tests can drive it; `main.rs` wires it up.

pub mod agent_config;
pub mod agents;
pub mod attach;
pub mod autostart;
pub mod bridge;
pub mod chat;
pub mod chats;
pub mod client;
pub mod connection;
pub mod control;
pub mod cuda;
pub mod downloads;
pub mod drops;
pub mod export;
pub mod hardware;
pub mod i18n;
pub mod instance;
pub mod library;
pub mod markdown;
pub mod media;
pub mod pdf;
pub mod pdftext;
pub mod preview;
pub mod questions;
pub mod scope;
pub mod search;
pub mod season;
pub mod session;
pub mod settings;
pub mod startup;
pub mod status;
#[cfg(test)]
mod testserver;
pub mod update;
pub mod view;

slint::include_modules!();
