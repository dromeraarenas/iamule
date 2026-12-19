//! One app per machine: a second `iamule-app` does not open a second window, it
//! asks the first one to show itself (or, with `--quit`, to quit) through a tiny
//! loopback port, and ends. The port is one per machine, so `show` goes to whoever
//! listens and only `quit` carries the identity.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Where the running app listens. Loopback only.
pub const INSTANCE_ADDR: &str = "127.0.0.1:4668";
/// Environment variable for [`instance_addr`].
pub const INSTANCE_ENV: &str = "IAMULE_INSTANCE_ADDR";

/// Loopback address of the running app, from [`INSTANCE_ENV`] or [`INSTANCE_ADDR`].
pub fn instance_addr() -> Result<SocketAddr, String> {
    iamule_control::loopback_addr(
        INSTANCE_ENV,
        std::env::var(INSTANCE_ENV).ok().as_deref(),
        INSTANCE_ADDR,
    )
}

const TIMEOUT: Duration = Duration::from_secs(1);
const ACK: &str = "ok\n";
const MAX_LINE: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    Show,
    Quit,
}

impl Command {
    /// The line sent. `quit` carries the identity: the port is one per machine, and
    /// an app only quits for its own.
    fn line(self, identity: &Path) -> String {
        match self {
            Self::Show => "show".into(),
            Self::Quit => format!("quit {}", identity.display()),
        }
    }

    fn parse(line: &str, identity: &Path) -> Option<Self> {
        let line = line.trim();
        match line.strip_prefix("quit ") {
            Some(who) => (Path::new(who) == identity).then_some(Self::Quit),
            None => (line == "show").then_some(Self::Show),
        }
    }
}

/// Sends `command` to the app listening on `addr`. `true` if a running app took it;
/// a `quit` for another identity is not taken.
pub fn send(addr: &str, command: Command, identity: &Path) -> bool {
    let Some(addr) = addr.to_socket_addrs().ok().and_then(|mut a| a.next()) else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, TIMEOUT) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(TIMEOUT));
    let _ = stream.set_write_timeout(Some(TIMEOUT));
    if writeln!(stream, "{}", command.line(identity)).is_err() {
        return false;
    }
    // Only an app answers: whatever else holds the port does not count.
    let mut answer = String::new();
    BufReader::new(stream).read_line(&mut answer).is_ok() && answer == ACK
}

/// Listens on `addr` for the app of `identity` and runs `on` (on its own thread) for
/// each command received. Returns the address it listens on (the real port if
/// `addr` asked for port 0).
pub fn listen(
    addr: &str,
    identity: PathBuf,
    on: impl Fn(Command) + Send + 'static,
) -> std::io::Result<SocketAddr> {
    let listener = TcpListener::bind(addr)?;
    let bound = listener.local_addr()?;
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            serve(stream, &identity, &on);
        }
    });
    Ok(bound)
}

/// One connection: one line. Anything that is not a command is ignored.
fn serve(mut stream: TcpStream, identity: &Path, on: &impl Fn(Command)) {
    let _ = stream.set_read_timeout(Some(TIMEOUT));
    let _ = stream.set_write_timeout(Some(TIMEOUT));
    let mut line = String::new();
    // A bounded line: a runaway sender cannot make the listener grow, and a long
    // identity path still fits.
    let mut reader = BufReader::new((&stream).take(MAX_LINE));
    if reader.read_line(&mut line).is_err() {
        return;
    }
    if let Some(command) = Command::parse(&line, identity) {
        on(command);
        let _ = stream.write_all(ACK.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn me() -> PathBuf {
        PathBuf::from("cfg").join("identity.key")
    }

    fn listener() -> (String, mpsc::Receiver<Command>) {
        let (tx, rx) = mpsc::channel();
        let tx = std::sync::Mutex::new(tx);
        let addr = listen("127.0.0.1:0", me(), move |command| {
            let _ = tx.lock().unwrap().send(command);
        })
        .unwrap();
        (addr.to_string(), rx)
    }

    #[test]
    fn a_second_instance_asks_the_first_to_show() {
        let (addr, rx) = listener();
        assert!(send(&addr, Command::Show, &me()));
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Command::Show));
    }

    #[test]
    fn quit_reaches_the_running_instance() {
        let (addr, rx) = listener();
        assert!(send(&addr, Command::Quit, &me()));
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Command::Quit));
    }

    #[test]
    fn quit_for_another_identity_is_not_taken() {
        let (addr, rx) = listener();
        let other = PathBuf::from("other").join("identity.key");
        assert!(!send(&addr, Command::Quit, &other));
        assert!(rx.recv_timeout(Duration::from_millis(300)).is_err());
        // Show is for whoever listens, and the right identity still quits it.
        assert!(send(&addr, Command::Show, &other));
        assert!(send(&addr, Command::Quit, &me()));
    }

    #[test]
    fn quit_with_a_long_identity_path_is_not_truncated() {
        let long = PathBuf::from("c".repeat(300)).join("identity.key");
        let (tx, rx) = mpsc::channel();
        let tx = std::sync::Mutex::new(tx);
        let addr = listen("127.0.0.1:0", long.clone(), move |command| {
            let _ = tx.lock().unwrap().send(command);
        })
        .unwrap()
        .to_string();
        assert!(send(&addr, Command::Quit, &long));
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Command::Quit));
    }

    #[test]
    fn with_no_instance_nothing_is_sent() {
        let addr = {
            let free = TcpListener::bind("127.0.0.1:0").unwrap();
            free.local_addr().unwrap().to_string()
        };
        assert!(!send(&addr, Command::Show, &me()));
    }

    #[test]
    fn garbage_on_the_port_is_ignored() {
        let (addr, rx) = listener();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream.write_all(b"hello\n").unwrap();
        drop(stream);
        assert!(rx.recv_timeout(Duration::from_millis(300)).is_err());
        // The listener still serves the next one.
        assert!(send(&addr, Command::Show, &me()));
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)), Ok(Command::Show));
    }

    #[test]
    fn something_else_on_the_port_is_not_an_instance() {
        let other = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = other.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = other.accept() {
                let _ = stream.write_all(b"HTTP/1.1 400\r\n\r\n");
            }
        });
        assert!(!send(&addr, Command::Show, &me()));
    }

    #[test]
    fn instance_addr_defaults_to_4668() {
        let addr = iamule_control::loopback_addr(INSTANCE_ENV, None, INSTANCE_ADDR).unwrap();
        assert_eq!(addr, "127.0.0.1:4668".parse().unwrap());
    }

    #[test]
    fn instance_addr_reads_override() {
        let addr =
            iamule_control::loopback_addr(INSTANCE_ENV, Some("127.0.0.1:5199"), INSTANCE_ADDR)
                .unwrap();
        assert_eq!(addr, "127.0.0.1:5199".parse().unwrap());
    }
}
