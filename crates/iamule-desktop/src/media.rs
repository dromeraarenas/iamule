//! Pictures, audio, video and scanned PDFs, read by a child process: `iamule read-media`.
//! The app decodes none of them. The child writes one JSON event per line and ends if its stdin
//! closes.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use serde::Deserialize;
use serde_json::Value;

use crate::attach;
use crate::pdftext::{Watch, Watched};

/// Memory the child is allowed: audio and video take models and frames.
const MEMORY: u64 = 4 << 30;

/// The hidden command of the node's executable.
pub const CHILD_COMMAND: &str = "read-media";
pub use iamule_control::{AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, THUMB_SIDE, VIDEO_EXTENSIONS};
/// How often a cancel is looked for while the child says nothing.
const POLL: Duration = Duration::from_millis(100);
/// The most that is read from the child.
const MAX_OUTPUT: u64 = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Image,
    Audio,
    Video,
    /// A PDF without text: `kind_of` does not give it, only the PDF reader tells.
    Pdf,
}

/// What the file is by its name; `None` for one that is not read here.
pub fn kind_of(path: &Path) -> Option<Kind> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    let is = |known: &[&str]| known.contains(&extension.as_str());
    if is(&IMAGE_EXTENSIONS) {
        Some(Kind::Image)
    } else if is(&AUDIO_EXTENSIONS) {
        Some(Kind::Audio)
    } else if is(&VIDEO_EXTENSIONS) {
        Some(Kind::Video)
    } else {
        None
    }
}

/// What the child is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Download,
    Read,
    Ocr,
    Listen,
}

/// What the child read.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct Done {
    pub text: String,
    /// JPEG files in base64.
    pub images: Vec<Arc<str>>,
    /// A PNG file in base64, its sides at most [`THUMB_SIDE`].
    pub thumb: Option<Arc<str>>,
    /// Codes of what was left out.
    pub notices: Vec<String>,
    /// The stretches of speech left without text, as `1:01-1:04,2:00-2:10`.
    pub skipped: String,
    /// The pages of a PDF that did not fit, as `9-13`.
    pub left_out: String,
    /// The pages of a PDF that could not be drawn.
    pub failed: String,
    /// The text of a PDF was read from pictures of its pages.
    pub ocr: bool,
}

/// Why nothing was read.
#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    Cancelled,
    /// The child's code.
    Code(String),
}

impl Failure {
    fn failed() -> Self {
        Self::Code("failed".into())
    }
}

enum Line {
    Progress(Step, f64),
    End(Result<Done, String>),
}

fn parse(line: &str) -> Option<Line> {
    let mut json: Value = serde_json::from_str(line).ok()?;
    if json["progress"].is_object() {
        let progress = &json["progress"];
        let step = match progress["step"].as_str()? {
            "download" => Step::Download,
            "read" => Step::Read,
            "ocr" => Step::Ocr,
            "listen" => Step::Listen,
            _ => return None,
        };
        return Some(Line::Progress(
            step,
            progress["done"].as_f64().unwrap_or(0.0),
        ));
    }
    if let Some(code) = json["error"].as_str() {
        return Some(Line::End(Err(code.to_string())));
    }
    if json["done"].is_object() {
        let done = serde_json::from_value(json["done"].take()).ok()?;
        return Some(Line::End(Ok(done)));
    }
    None
}

/// How the app reads pictures, audio and video.
#[derive(Debug, Clone)]
pub struct MediaReader {
    /// The node's executable.
    pub program: PathBuf,
    /// Arguments before [`CHILD_COMMAND`]: none, except for a stand-in in the tests.
    pub before: Vec<OsString>,
    /// Bytes of memory the child is allowed. It has no time limit: it can be cancelled.
    pub memory: u64,
    /// The most pages of a PDF, and bytes of their pictures, that still fit in the
    /// question.
    pub room: (usize, usize),
    /// The only pages of a PDF to read, those without text of their own; empty for all.
    pub only: Vec<usize>,
}

impl MediaReader {
    pub fn new(program: PathBuf) -> Self {
        Self {
            program,
            before: Vec::new(),
            memory: MEMORY,
            room: (attach::MAX_IMAGES, attach::MAX_IMAGES_BYTES),
            only: Vec::new(),
        }
    }

    /// Reads the file at `path`; `see` asks for the frames of a video too. `cancel`
    /// kills the child.
    pub fn read(
        &self,
        path: &Path,
        see: bool,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Step, f64),
    ) -> Result<Done, Failure> {
        if cancel.load(Ordering::Relaxed) {
            return Err(Failure::Cancelled);
        }
        let mut command = Command::new(&self.program);
        command.args(&self.before).arg(CHILD_COMMAND).arg(path);
        if see {
            command.arg("--see");
        }
        if (path.extension()).is_some_and(|ext| ext.eq_ignore_ascii_case("pdf")) {
            let (pages, bytes) = self.room;
            command.arg("--pages").arg(pages.to_string());
            command.arg("--bytes").arg(bytes.to_string());
            if !self.only.is_empty() {
                let only: Vec<String> = self.only.iter().map(usize::to_string).collect();
                command.arg("--only").arg(only.join(","));
            }
        }
        // One thread per physical core on usual processors: the models it runs on the
        // CPU are no faster with more, and the node keeps room to breathe.
        if std::env::var_os("RAYON_NUM_THREADS").is_none() {
            let threads = thread::available_parallelism().map_or(4, |n| n.get().min(8));
            command.env("RAYON_NUM_THREADS", threads.to_string());
        }
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        iamule_control::without_window(&mut command);
        let mut child = command.spawn().map_err(|_| Failure::failed())?;
        // Never written: it closes when this process ends, which ends the child.
        let stdin = child.stdin.take();
        let Some(output) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Failure::failed());
        };
        let (send, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(output.take(MAX_OUTPUT)).lines() {
                let Ok(line) = line else { break };
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        let mut end = None;
        let mut watch = Watch::new(child.id(), self.memory);
        let stopped = loop {
            if cancel.load(Ordering::Relaxed) {
                break Some(Failure::Cancelled);
            }
            match watch.check() {
                Watched::Fine => {}
                Watched::Heavy => break Some(Failure::Code("heavy".into())),
                Watched::Blind => break Some(Failure::failed()),
            }
            match lines.recv_timeout(POLL) {
                Ok(line) => match parse(&line) {
                    Some(Line::Progress(step, done)) => progress(step, done),
                    Some(Line::End(said)) => end = Some(said),
                    None => {}
                },
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break None,
            }
        };
        if stopped.is_some() {
            let _ = child.kill();
        }
        let status = child.wait();
        drop(stdin);
        if let Some(why) = stopped {
            return Err(why);
        }
        match (end, status) {
            (Some(Ok(done)), Ok(status)) if status.success() => Ok(done),
            (Some(Err(code)), _) => Err(Failure::Code(code)),
            _ => Err(Failure::failed()),
        }
    }
}

/// The size of what `text`, in base64, holds.
pub fn decoded_len(text: &str) -> usize {
    text.trim_end_matches('=').len() * 3 / 4
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_size_of_base64_is_known_without_decoding_it() {
        for (text, size) in [
            ("", 0),
            ("Zg==", 1),
            ("Zg", 1),
            ("Zm8=", 2),
            ("Zm9vYmFy", 6),
        ] {
            assert_eq!(decoded_len(text), size, "{text}");
        }
    }

    #[test]
    fn the_extension_says_what_a_file_is() {
        assert_eq!(kind_of(Path::new("a.JPG")), Some(Kind::Image));
        assert_eq!(kind_of(Path::new("a.opus")), Some(Kind::Audio));
        assert_eq!(kind_of(Path::new("a.mov")), Some(Kind::Video));
        assert_eq!(kind_of(Path::new("a.txt")), None);
        assert_eq!(kind_of(Path::new("png")), None);
    }

    /// The test binary itself, standing in for `iamule read-media`: what it says depends
    /// on the name of the file.
    pub(crate) fn stand_in() -> MediaReader {
        MediaReader {
            program: std::env::current_exe().unwrap(),
            before: [
                "--exact",
                "media::tests::the_child",
                "--ignored",
                "--nocapture",
                "--",
            ]
            .map(OsString::from)
            .to_vec(),
            memory: MEMORY,
            room: (attach::MAX_IMAGES, attach::MAX_IMAGES_BYTES),
            only: Vec::new(),
        }
    }

    #[test]
    #[ignore = "the stand-in child of the tests below"]
    fn the_child() {
        let args: Vec<String> = std::env::args().collect();
        let asked = |name: &str| args.iter().any(|arg| arg.ends_with(name));
        // The test harness leaves its own line open.
        println!();
        println!(r#"{{"progress":{{"step":"listen","done":0.5}}}}"#);
        if asked("slow.wav") {
            thread::sleep(Duration::from_millis(600));
        }
        if asked("hang.wav") {
            thread::sleep(Duration::from_secs(60));
        } else if asked("bad.wav") {
            println!(r#"{{"error":"no_sound"}}"#);
            std::process::exit(1);
        } else if asked("broken.wav") {
            std::process::exit(2);
        }
        let see = args.iter().any(|arg| arg == "--see");
        println!(
            r#"{{"done":{{"kind":"audio","text":"see {see}","images":[],"thumb":null,"notices":["cut"]}}}}"#
        );
        std::process::exit(0);
    }

    fn read(name: &str, see: bool) -> (Result<Done, Failure>, Vec<(Step, f64)>) {
        let mut steps = Vec::new();
        let cancel = AtomicBool::new(false);
        let read = stand_in().read(Path::new(name), see, &cancel, &mut |step, done| {
            steps.push((step, done))
        });
        (read, steps)
    }

    #[test]
    fn the_child_says_its_progress_and_what_it_read() {
        let (done, steps) = read("ok.wav", true);
        let done = done.unwrap();
        assert_eq!(done.text, "see true");
        assert_eq!(done.notices, ["cut"]);
        assert_eq!(steps, [(Step::Listen, 0.5)]);
        assert_eq!(read("ok.wav", false).0.unwrap().text, "see false");
    }

    #[test]
    fn a_child_that_fails_gives_its_code() {
        let failure = read("bad.wav", false).0.unwrap_err();
        assert_eq!(failure, Failure::Code("no_sound".into()));
        let failure = read("broken.wav", false).0.unwrap_err();
        assert_eq!(failure, Failure::failed());
        let missing = MediaReader::new(PathBuf::from("no-such-program"));
        let cancel = AtomicBool::new(false);
        let read = missing.read(Path::new("a.wav"), false, &cancel, &mut |_, _| {});
        assert_eq!(read.unwrap_err(), Failure::failed());
    }

    #[test]
    fn a_child_that_takes_too_much_memory_is_killed() {
        let reader = MediaReader {
            memory: 1,
            ..stand_in()
        };
        let cancel = AtomicBool::new(false);
        let read = reader.read(Path::new("hang.wav"), false, &cancel, &mut |_, _| {});
        assert_eq!(read.unwrap_err(), Failure::Code("heavy".into()));
    }

    #[test]
    fn cancelling_kills_the_child() {
        let cancel = AtomicBool::new(false);
        let asked = std::time::Instant::now();
        let read = stand_in().read(Path::new("hang.wav"), false, &cancel, &mut |_, _| {
            cancel.store(true, Ordering::Relaxed)
        });
        assert_eq!(read.unwrap_err(), Failure::Cancelled);
        assert!(asked.elapsed().as_secs() < 30, "{:?}", asked.elapsed());
    }
}
