//! A double click on `iamule.exe` opens the desktop app instead of a console with a node.
//!
//! Explorer gives a program started with a double click a console of its own, so it is the
//! only process attached to it. From a terminal the shell shares the console; a child of the
//! app, of the relay or of a service has no console at all. Only the first case, with no
//! arguments and the app next to the executable, opens the app.

/// File name of the desktop app, next to the executable.
#[cfg(windows)]
const APP: &str = "iamule-app.exe";

/// Whether a start with `args` arguments (the program name counts) and `console_processes`
/// processes attached to its console is a bare double click on a release with the app.
#[cfg_attr(not(windows), allow(dead_code))]
fn opens_app(args: usize, console_processes: u32, app_exists: bool) -> bool {
    args == 1 && console_processes == 1 && app_exists
}

/// Windows: opens the app and returns true when this start is a double click. Anywhere else,
/// and if the app cannot be started, returns false and the node starts as usual.
pub fn open_app_instead() -> bool {
    #[cfg(windows)]
    {
        let Some(app) = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.join(APP)))
        else {
            return false;
        };
        if !opens_app(
            std::env::args_os().len(),
            console_processes(),
            app.is_file(),
        ) {
            return false;
        }
        std::process::Command::new(app).spawn().is_ok()
    }
    #[cfg(not(windows))]
    false
}

/// How many processes share this one's console; 0 when it has none.
#[cfg(windows)]
fn console_processes() -> u32 {
    use windows::Win32::System::Console::GetConsoleProcessList;

    // Room for two is enough to tell "alone" from "shared".
    let mut list = [0u32; 2];
    // SAFETY: `list` is a valid buffer of the length given.
    unsafe { GetConsoleProcessList(&mut list) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_bare_double_click_opens_the_app() {
        // Explorer: no arguments, a console of its own, the app beside it.
        assert!(opens_app(1, 1, true));
        // From a terminal the shell shares the console.
        assert!(!opens_app(1, 2, true));
        // A child of the app or of a service has no console at all.
        assert!(!opens_app(1, 0, true));
        // Any argument is the CLI.
        assert!(!opens_app(2, 1, true));
        // A zip without the app keeps the node in its console.
        assert!(!opens_app(1, 1, false));
    }
}
