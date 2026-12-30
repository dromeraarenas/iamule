//! The text of a PDF, read by a child process: the app itself with [`CHILD_ARG`]. A strange
//! file can make the library panic, overflow its stack, never end or inflate without limit,
//! and only a process of its own can be stopped from outside and dies alone.

use std::io::{Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use pdf_extract::{Document, PlainTextOutput};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

use crate::attach::{self, Refused};

/// The hidden argument that makes the app read one PDF and write its text.
pub const CHILD_ARG: &str = "--pdf-text";
/// What the child writes between the text of one page and that of the next.
pub const PAGE_BREAK: char = '\u{c}';
/// How long the PDF files picked together are waited for.
const PATIENCE: Duration = Duration::from_secs(20);
/// The most memory the child may hold.
const MEMORY: u64 = 1 << 30;
/// How often the child is looked at.
const POLL: Duration = Duration::from_millis(100);

// The exit codes of the child; any other one is a file that broke it.
const SCANNED: i32 = 3;
const LOCKED: i32 = 4;
const BROKEN: i32 = 5;
const UNREADABLE: i32 = 6;

/// How the app reads PDF files.
#[derive(Debug, Clone)]
pub struct PdfReader {
    /// The executable of the app.
    pub program: PathBuf,
    /// The time for all the files picked together.
    pub patience: Duration,
    /// Bytes of memory the child is allowed.
    pub memory: u64,
    /// Bytes of text accepted from a file.
    pub max_text: u64,
}

impl PdfReader {
    pub fn new(program: PathBuf) -> Self {
        Self {
            program,
            patience: PATIENCE,
            memory: MEMORY,
            max_text: attach::MAX_ATTACHMENT_BYTES,
        }
    }

    /// The text of the PDF at `path`, from a child that is killed past `deadline` or over
    /// the memory limit.
    pub(crate) fn extract(&self, path: &Path, deadline: Instant) -> Result<String, Refused> {
        if Instant::now() >= deadline {
            return Err(Refused::SlowPdf);
        }
        let mut command = Command::new(&self.program);
        command
            .arg(CHILD_ARG)
            .arg(path)
            // Never written: it closes when this process ends, which ends the child.
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        iamule_control::without_window(&mut command);
        let mut child = command.spawn().map_err(|_| Refused::Unreadable)?;
        let output = child.stdout.take().ok_or(Refused::Unreadable)?;
        let limit = self.max_text;
        // One byte over the limit tells a text that is too long; closing the pipe then
        // ends a child that is still writing.
        let reader = thread::spawn(move || {
            let mut text = Vec::new();
            let _ = output.take(limit + 1).read_to_end(&mut text);
            text
        });
        let mut watch = Watch::new(child.id(), self.memory);
        let ended: Result<ExitStatus, Refused> = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => {}
                Err(_) => break Err(Refused::Unreadable),
            }
            if Instant::now() >= deadline {
                break Err(Refused::SlowPdf);
            }
            match watch.check() {
                Watched::Fine => {}
                Watched::Heavy => break Err(Refused::HeavyPdf),
                Watched::Blind => break Err(Refused::Unreadable),
            }
            thread::sleep(POLL.min(deadline.saturating_duration_since(Instant::now())));
        };
        if ended.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let text = reader.join().map_err(|_| Refused::Unreadable)?;
        let status = ended?;
        if text.len() as u64 > self.max_text {
            return Err(Refused::TooBig);
        }
        match status.code() {
            Some(0) => String::from_utf8(text).map_err(|_| Refused::BrokenPdf),
            Some(SCANNED) => Err(Refused::ScannedPdf),
            Some(LOCKED) => Err(Refused::LockedPdf),
            Some(UNREADABLE) => Err(Refused::Unreadable),
            _ => Err(Refused::BrokenPdf),
        }
    }
}

/// Watches the memory a child process takes.
pub(crate) struct Watch {
    system: Option<System>,
    pid: Pid,
    limit: u64,
}

pub(crate) enum Watched {
    Fine,
    Heavy,
    /// Its memory cannot be watched: the child is not left to itself.
    Blind,
}

impl Watch {
    pub(crate) fn new(pid: u32, limit: u64) -> Self {
        Self {
            system: System::new().ok(),
            pid: Pid::from_u32(pid),
            limit,
        }
    }

    pub(crate) fn check(&mut self) -> Watched {
        let Some(system) = self.system.as_mut() else {
            return Watched::Blind;
        };
        system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[self.pid]),
            false,
            ProcessRefreshKind::nothing().with_memory(),
        );
        match system.process(self.pid) {
            Some(process) if process.memory() > self.limit => Watched::Heavy,
            _ => Watched::Fine,
        }
    }
}

/// What the child does: writes the text of the PDF at `path` and gives its exit code.
pub fn child(path: &Path) -> i32 {
    // Its limits are kept by the app: without the app there is nobody to stop it.
    thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        std::process::exit(UNREADABLE);
    });
    let text = match text_of(path) {
        Ok(text) => text,
        Err(code) => return code,
    };
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => 0,
        Err(_) => UNREADABLE,
    }
}

fn text_of(path: &Path) -> Result<String, i32> {
    let bytes = attach::bytes_of(path, attach::MAX_PDF_BYTES).map_err(|_| UNREADABLE)?;
    let mut document = Document::load_mem(&bytes).map_err(|_| BROKEN)?;
    // One that only restricts printing or copying opens with no password.
    if document.is_encrypted() {
        document.decrypt("").map_err(|_| LOCKED)?;
    }
    let mut pages = Vec::new();
    for number in document.get_pages().into_keys() {
        // The library panics on fonts it does not know: that page is left without text,
        // to be read as a scanned one, and the others keep theirs.
        let text = catch_unwind(AssertUnwindSafe(|| {
            let mut text = String::new();
            let mut output = PlainTextOutput::new(&mut text);
            pdf_extract::output_doc_page(&document, &mut output, number).map(|()| text)
        }));
        let text = text.ok().and_then(Result::ok).unwrap_or_default();
        pages.push(text.replace(['\0', PAGE_BREAK], ""));
    }
    if pages.iter().all(|page| page.trim().is_empty()) {
        return Err(SCANNED);
    }
    Ok(pages.join(&PAGE_BREAK.to_string()))
}
