//! `iamule read-media <file> [--see]`: turns a picture, a recording, a video or a scanned
//! PDF into what a model reads, in a child of the desktop app so that a file that breaks a
//! decoder does not take the app with it.
//!
//! Stdout carries one JSON line per event and nothing else: `{"progress":…}` while it works,
//! then `{"done":…}`, or `{"error":"<code>"}` and exit code 1. No path and no error text ever
//! goes there.

use std::cell::{Cell, RefCell};
use std::fs;
use std::io::{self, Cursor, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::anyhow;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use clap::Args;
use iamule_control::{
    AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, MAX_PDF_BYTES, THUMB_SIDE, VIDEO_EXTENSIONS,
};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{ImageFormat, ImageReader, RgbImage};
use serde::Serialize;

use crate::local_gguf::open_lock;
use crate::models::{self, ModelFile, PPOCR, WHISPER_SMALL};
use crate::ocr::{self, Ocr};
use crate::pdf_images::{PageKind, PdfImages};
use crate::transcribe::{self, Transcriber, Transcript};
use crate::transfers::StopReason;
use crate::{audio, images, library, local_gguf, memory, models_dir, video};

/// The largest picture file that is read.
const MAX_IMAGE_FILE: u64 = 64 << 20;
/// The longest side of a picture that is sent.
const MAX_SIDE: u32 = 1568;
const JPEG_QUALITY: u8 = 88;
/// The most pixels of a PDF page that is sent: one row of the model per 32×32 of them, so
/// a larger page would only be shrunk again by the model.
const PAGE_PIXELS: u64 = images::MAX_IMAGE_ROWS as u64 * 32 * 32;
/// The most bytes of text read from the pages of a PDF, as for an attachment in the app.
const MAX_TEXT: usize = 4 << 20;
/// The part of the progress of a PDF that opening it takes.
const OPENING: f32 = 0.2;
/// Frames taken from a video: with one more picture they fit in a request.
const FRAMES: usize = 6;
/// Free memory Whisper needs: its weights, about 1 GB, and some to run.
const WHISPER_RAM: u64 = 3 << 29;
/// The shortest time between two progress lines of one step.
const EVERY: Duration = Duration::from_millis(200);

#[derive(Args)]
pub struct ReadMediaArgs {
    /// The picture, recording, video or scanned PDF to read.
    path: PathBuf,
    /// The model that will answer reads images: give the frames of a video too.
    #[arg(long)]
    see: bool,
    #[command(flatten)]
    room: Room,
}

// What is asked of the pages of a PDF: what still fits in the question as pictures, and
// which ones to read, all if `only` is empty. Not a doc comment: clap would take it for
// the help of the command it is flattened into.
#[derive(Debug, Clone, Args)]
struct Room {
    /// The most pages of a PDF to give: what still fits in the question.
    #[arg(long, default_value_t = images::MAX_IMAGES)]
    pages: usize,
    /// The most bytes of page pictures to give.
    #[arg(long, default_value_t = images::MAX_IMAGES_BYTES)]
    bytes: usize,
    /// The only pages of a PDF to read, from 1: those without text of their own.
    #[arg(long, value_delimiter = ',')]
    only: Vec<usize>,
}

/// Reads the text of a page.
type PageReader = Box<dyn FnMut(&RgbImage) -> anyhow::Result<ocr::Page>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Image,
    Audio,
    Video,
    Pdf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Step {
    Download,
    Read,
    Ocr,
    Listen,
}

/// Why a file was not read, as the app is told.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Code {
    Unsupported,
    TooBig,
    Unreadable,
    NoSound,
    NoDownload,
    NoSpace,
    NoMemory,
    NoOcr,
    Failed,
}

/// What was read of a file.
#[derive(Debug, Serialize)]
struct Reading {
    kind: Kind,
    text: String,
    /// JPEG in base64.
    images: Vec<String>,
    /// PNG in base64.
    thumb: Option<String>,
    /// Codes of what was left out.
    notices: Vec<&'static str>,
    /// The stretches of speech left without text, as `1:01-1:04,2:00-2:10`.
    #[serde(skip_serializing_if = "String::is_empty")]
    skipped: String,
    /// The pages of a PDF that did not fit, as `9-13`.
    #[serde(skip_serializing_if = "String::is_empty")]
    left_out: String,
    /// The pages of a PDF that could not be drawn.
    #[serde(skip_serializing_if = "String::is_empty")]
    failed: String,
    /// The text was read from pictures of pages.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    ocr: bool,
}

/// One line of stdout.
#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum Line<'a> {
    Progress { step: Step, done: f32 },
    Done(&'a Reading),
    Error(Code),
}

/// Writes the lines, no more than a few progress ones a second.
struct Reporter<'a> {
    out: RefCell<&'a mut dyn Write>,
    last: Cell<Option<(Step, Instant)>>,
}

impl<'a> Reporter<'a> {
    fn new(out: &'a mut dyn Write) -> Self {
        Self {
            out: RefCell::new(out),
            last: Cell::new(None),
        }
    }

    fn line(&self, line: &Line) {
        // A pipe that no longer takes lines is the app gone: stdin ends this process.
        if let Ok(json) = serde_json::to_string(line) {
            let mut out = self.out.borrow_mut();
            let _ = writeln!(out, "{json}");
            let _ = out.flush();
        }
    }

    fn progress(&self, step: Step, done: f32) {
        let now = Instant::now();
        let soon = |(last, at): (Step, Instant)| last == step && now.duration_since(at) < EVERY;
        if self.last.get().is_some_and(soon) {
            return;
        }
        self.last.set(Some((step, now)));
        let done = done.clamp(0.0, 1.0);
        self.line(&Line::Progress { step, done });
    }
}

pub fn run(args: ReadMediaArgs) -> anyhow::Result<()> {
    // The app never writes here: the pipe closes when the app ends or gives up.
    thread::spawn(|| {
        let _ = io::copy(&mut io::stdin(), &mut io::sink());
        std::process::exit(1);
    });
    let mut out = io::stdout();
    let report = Reporter::new(&mut out);
    let result = catch_unwind(AssertUnwindSafe(|| {
        read(&args.path, args.see, args.room, &report, hear, look)
    }))
    .unwrap_or(Err(Code::Failed));
    match result {
        Ok(reading) => {
            report.line(&Line::Done(&reading));
            Ok(())
        }
        Err(code) => {
            report.line(&Line::Error(code));
            std::process::exit(1)
        }
    }
}

fn kind_of(path: &Path) -> Option<Kind> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    let is = |known: &[&str]| known.contains(&extension.as_str());
    if is(&IMAGE_EXTENSIONS) {
        Some(Kind::Image)
    } else if is(&AUDIO_EXTENSIONS) {
        Some(Kind::Audio)
    } else if is(&VIDEO_EXTENSIONS) {
        Some(Kind::Video)
    } else {
        is(&["pdf"]).then_some(Kind::Pdf)
    }
}

/// Reads the file at `path`; `listen` turns its sound into text and is only called when
/// there is something to hear, and `look` gets the reader of pages, only for a PDF.
fn read(
    path: &Path,
    see: bool,
    room: Room,
    report: &Reporter,
    listen: impl FnOnce(&[f32], &Reporter) -> Result<Transcript, Code>,
    look: impl FnOnce(&Reporter) -> Result<PageReader, Code>,
) -> Result<Reading, Code> {
    let kind = kind_of(path).ok_or(Code::Unsupported)?;
    let meta = fs::metadata(path).map_err(|_| Code::Unreadable)?;
    if !meta.is_file() {
        return Err(Code::Unreadable);
    }
    let limit = match kind {
        Kind::Image => MAX_IMAGE_FILE,
        Kind::Audio => audio::MAX_BYTES as u64,
        Kind::Video => video::MAX_BYTES,
        Kind::Pdf => MAX_PDF_BYTES,
    };
    if meta.len() > limit {
        return Err(Code::TooBig);
    }
    report.progress(Step::Read, 0.0);
    match kind {
        Kind::Image => picture(path),
        Kind::Audio | Kind::Video => media(path, kind, see, report, listen),
        Kind::Pdf => pdf(path, see, room, report, look),
    }
}

/// The pages of a PDF without readable text: the text read from each and, with `see`, the
/// picture of those that the text does not say enough of, the first ones that fit. Without
/// a reader of pages all of them are pictures. Every page that does not go is told, to the
/// person and to the model.
fn pdf(
    path: &Path,
    see: bool,
    room: Room,
    report: &Reporter,
    look: impl FnOnce(&Reporter) -> Result<PageReader, Code>,
) -> Result<Reading, Code> {
    let mut doc = PdfImages::open(path, &|done| {
        report.progress(Step::Read, done * OPENING);
        true
    })
    .map_err(|_| Code::Unreadable)?;
    let count = doc.pages().len();
    // Asked for all, the app got no text from any: a page that seems to have some is in a
    // font it could not take, and is read as well.
    let mut wanted = if room.only.is_empty() {
        (1..=count).collect()
    } else {
        room.only.clone()
    };
    wanted.retain(|&n| n >= 1 && n <= count && doc.pages()[n - 1].kind != PageKind::Blank);
    let mut notices = Vec::new();
    let mut reader = match (!wanted.is_empty()).then(|| look(report)) {
        Some(Ok(reader)) => Some(reader),
        Some(Err(_)) if !see => return Err(Code::NoOcr),
        Some(Err(_)) => {
            add(&mut notices, "no_ocr");
            None
        }
        None => None,
    };
    let mut left_out = Vec::new();
    let step = if reader.is_some() {
        doc.sharpen();
        Step::Ocr
    } else {
        // As pictures only, no more than fit are drawn.
        left_out = wanted.split_off(wanted.len().min(room.pages));
        Step::Read
    };
    let mut blocks = String::new();
    let mut encoded = Vec::new();
    let mut sent = Vec::new();
    // Pages whose text goes without the picture they should have had.
    let mut unpictured = Vec::new();
    let mut thumb = None;
    let mut bytes = 0;
    let drawing = |done: f32| {
        report.progress(step, OPENING + done * (1.0 - OPENING));
        true
    };
    let failed = doc
        .render(&wanted, &drawing, &mut |page| {
            let unmade = || anyhow!("the page could not be encoded");
            let number = page.page;
            let image = RgbImage::from_raw(page.width, page.height, page.rgb).ok_or_else(unmade)?;
            let mut read = false;
            let mut picture = true;
            // A page the reader fails on goes as a picture.
            if let Some(found) = reader.as_mut().and_then(|reader| reader(&image).ok()) {
                picture = found.picture;
                if !found.text.is_empty() {
                    if blocks.len() + found.text.len() > MAX_TEXT {
                        left_out.push(number);
                        return Ok(());
                    }
                    blocks.push_str(&format!("\n\n[Page {number}]\n{}", found.text));
                    read = true;
                }
            }
            if !picture {
                return Ok(());
            }
            if !see {
                add(&mut notices, "no_sight");
                unpictured.push(number);
                return Ok(());
            }
            let mut fit = None;
            if sent.len() < room.pages && bytes < room.bytes {
                let image = fitted(image, PAGE_PIXELS);
                let data = jpeg(&image).map_err(|_| unmade())?;
                // The size of what the base64 holds.
                let size = data.trim_end_matches('=').len() * 3 / 4;
                // Once one does not fit, none after it goes: the pages stay in a row.
                if bytes + size > room.bytes {
                    bytes = room.bytes;
                } else {
                    bytes += size;
                    fit = Some((image, data));
                }
            }
            let Some((image, data)) = fit else {
                if read {
                    unpictured.push(number);
                } else {
                    left_out.push(number);
                }
                return Ok(());
            };
            encoded.push(data);
            sent.push(number);
            if thumb.is_none() {
                thumb = Some(thumbnail(image).map_err(|_| unmade())?);
            }
            Ok(())
        })
        .map_err(|_| Code::Failed)?;
    left_out.sort_unstable();
    let ocr = !blocks.is_empty();
    // Asked for some pages only, the app has the text of the others.
    if !ocr && sent.is_empty() && room.only.is_empty() {
        return Err(if left_out.is_empty() {
            Code::Unreadable
        } else {
            Code::TooBig
        });
    }
    let mut text = String::new();
    if ocr {
        text = format!(
            "The text below was read by OCR from scanned pages of a PDF of {count} pages, so \
             it can have mistakes."
        );
        if !sent.is_empty() {
            text.push_str(&format!(
                " The images are its pages {}, one each, in this order.",
                ranges(&sent)
            ));
        }
    } else if !sent.is_empty() {
        text = format!(
            "The images are pages of a PDF without readable text, one each, in this order: \
             pages {} of its {count}.",
            ranges(&sent)
        );
    }
    let mut missing = [left_out.as_slice(), &failed].concat();
    if !missing.is_empty() {
        missing.sort_unstable();
        text.push_str(&format!(" Not included: pages {}.", ranges(&missing)));
    }
    if !unpictured.is_empty() {
        text.push_str(&format!(
            " You do not see the pictures of pages {}.",
            ranges(&unpictured)
        ));
    }
    text.push_str(&blocks);
    Ok(Reading {
        kind: Kind::Pdf,
        text,
        images: encoded,
        thumb,
        notices,
        skipped: String::new(),
        left_out: ranges(&left_out),
        failed: ranges(&failed),
        ocr,
    })
}

/// Increasing page numbers as `1-3, 5`.
fn ranges(pages: &[usize]) -> String {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for &page in pages {
        match spans.last_mut() {
            Some((_, last)) if *last + 1 == page => *last = page,
            _ => spans.push((page, page)),
        }
    }
    let span = |(first, last): (usize, usize)| {
        if first == last {
            first.to_string()
        } else {
            format!("{first}-{last}")
        }
    };
    spans.into_iter().map(span).collect::<Vec<_>>().join(", ")
}

/// `image` with at most `pixels` of them, its shape kept. It is mostly text, so the
/// sharper filter.
fn fitted(image: RgbImage, pixels: u64) -> RgbImage {
    let now = u64::from(image.width()) * u64::from(image.height());
    if now <= pixels {
        return image;
    }
    let scale = (pixels as f64 / now as f64).sqrt();
    let scaled = |side: u32| ((f64::from(side) * scale) as u32).max(1);
    let (width, height) = (scaled(image.width()), scaled(image.height()));
    image::imageops::resize(&image, width, height, FilterType::CatmullRom)
}

fn picture(path: &Path) -> Result<Reading, Code> {
    let bytes = fs::read(path).map_err(|_| Code::Unreadable)?;
    // Upright and over white; encoding it anew leaves every metadata behind.
    let pixels = images::decode(&bytes).map_err(|_| {
        if too_many_pixels(&bytes) {
            Code::TooBig
        } else {
            Code::Unreadable
        }
    })?;
    let image = RgbImage::from_raw(pixels.width, pixels.height, pixels.rgb).ok_or(Code::Failed)?;
    let image = shrunk(image, MAX_SIDE);
    Ok(Reading {
        kind: Kind::Image,
        text: String::new(),
        images: vec![jpeg(&image)?],
        thumb: Some(thumbnail(image)?),
        notices: Vec::new(),
        skipped: String::new(),
        left_out: String::new(),
        failed: String::new(),
        ocr: false,
    })
}

/// Whether the header of a picture claims more than the limits of `images`.
fn too_many_pixels(bytes: &[u8]) -> bool {
    ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .ok()
        .and_then(|reader| reader.into_dimensions().ok())
        .is_some_and(|(width, height)| {
            width.max(height) > images::MAX_SIDE
                || u64::from(width) * u64::from(height) > images::MAX_PIXELS
        })
}

/// `image` with its longer side at most `side`.
fn shrunk(image: RgbImage, side: u32) -> RgbImage {
    let longer = image.width().max(image.height());
    if longer <= side {
        return image;
    }
    let scaled = |n: u32| {
        let longer = u64::from(longer);
        ((u64::from(n) * u64::from(side) + longer / 2) / longer).max(1) as u32
    };
    let (width, height) = (scaled(image.width()), scaled(image.height()));
    image::imageops::resize(&image, width, height, FilterType::Triangle)
}

fn jpeg(image: &RgbImage) -> Result<String, Code> {
    let mut out = Vec::new();
    image
        .write_with_encoder(JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY))
        .map_err(|_| Code::Failed)?;
    Ok(STANDARD.encode(out))
}

fn thumbnail(image: RgbImage) -> Result<String, Code> {
    let mut out = Cursor::new(Vec::new());
    shrunk(image, THUMB_SIDE)
        .write_to(&mut out, ImageFormat::Png)
        .map_err(|_| Code::Failed)?;
    Ok(STANDARD.encode(out.into_inner()))
}

/// A recording or a video: its sound as text and, with `see`, frames of the video.
fn media(
    path: &Path,
    kind: Kind,
    see: bool,
    report: &Reporter,
    listen: impl FnOnce(&[f32], &Reporter) -> Result<Transcript, Code>,
) -> Result<Reading, Code> {
    let seen = (kind == Kind::Video && see).then(|| {
        video::read_video(path, FRAMES, &|done| {
            report.progress(Step::Read, done);
            true
        })
    });
    let mut notices = Vec::new();
    let (frames, pcm) = match seen {
        Some(Ok(video)) => {
            for left_out in &video.notices {
                add(&mut notices, notice(left_out));
            }
            (video.frames, video.sound)
        }
        // Only the sound was asked for, or the frames cannot be read.
        other => {
            let no_frames = other.is_some();
            if no_frames {
                add(&mut notices, "no_frames");
            }
            let sound = match soundtrack(path) {
                Ok(Some(sound)) => sound,
                // Neither the picture nor the sound: a video of a kind not read here.
                _ if no_frames => return Err(Code::Unsupported),
                Ok(None) => return Err(Code::NoSound),
                Err(_) => return Err(Code::Unreadable),
            };
            if sound.cut {
                add(&mut notices, "cut");
            }
            (Vec::new(), Some(sound.pcm))
        }
    };

    let mut text = String::new();
    let mut skipped = String::new();
    if let Some(pcm) = pcm.filter(|pcm| transcribe::voiced(pcm)) {
        match listen(&pcm, report) {
            Ok(transcript) => {
                skipped = skipped_speech(&pcm, &transcript.skipped);
                if !skipped.is_empty() {
                    add(&mut notices, "skipped_speech");
                }
                text = video::transcript_text(&transcript).unwrap_or_default();
            }
            // The frames still go.
            Err(Code::NoMemory) if !frames.is_empty() => add(&mut notices, "sound_no_memory"),
            Err(code) => return Err(code),
        }
    }
    // Why the model gets no words, if it gets none: it must not guess them.
    let mut unheard = None;
    if text.is_empty() {
        if frames.is_empty() {
            return Err(if notices.contains(&"no_frames") {
                Code::Unsupported
            } else {
                Code::NoSound
            });
        }
        let unread = ["sound_unreadable", "sound_no_memory"];
        let unread = notices.iter().any(|code| unread.contains(code));
        unheard = Some(if unread {
            "The sound of the video could not be read"
        } else if notices.contains(&"no_sound") {
            "The video has no sound"
        } else {
            "No speech could be made out in the sound of the video"
        });
        if !unread {
            add(&mut notices, "no_sound");
        }
    }

    let mut encoded = Vec::new();
    let mut times = Vec::new();
    let mut thumb = None;
    for frame in frames {
        times.push(format!("{:.1}", frame.seconds));
        let image = RgbImage::from_raw(frame.width, frame.height, frame.rgb).ok_or(Code::Failed)?;
        encoded.push(jpeg(&image)?);
        if thumb.is_none() {
            thumb = Some(thumbnail(image)?);
        }
    }
    if !times.is_empty() {
        let mut header = format!(
            "The images are frames of a video, in order, at these seconds: {}.",
            times.join(", ")
        );
        if let Some(why) = unheard {
            header.push_str(&format!(
                "\n{why}, so you do not know what is said in it, nor any name that is not \
                 written in the frames. Say so if asked."
            ));
        }
        if !text.is_empty() {
            header.push('\n');
            header.push_str(&text);
        }
        text = header;
    }
    Ok(Reading {
        kind,
        text,
        images: encoded,
        thumb,
        notices,
        skipped,
        left_out: String::new(),
        failed: String::new(),
        ocr: false,
    })
}

/// The sound of the file at `path`; `None` when it has no audio track.
fn soundtrack(path: &Path) -> anyhow::Result<Option<audio::Sound>> {
    // The decoders read untrusted files: a panic in one is a bad file, not a crash.
    catch_unwind(AssertUnwindSafe(
        || -> anyhow::Result<Option<audio::Sound>> {
            let stream = video::open_stream(path)?;
            audio::read_soundtrack(stream, video::extension(path), &|| true)
        },
    ))
    .map_err(|_| anyhow!("the file could not be decoded"))?
}

fn add(notices: &mut Vec<&'static str>, code: &'static str) {
    if !notices.contains(&code) {
        notices.push(code);
    }
}

fn notice(left_out: &video::Notice) -> &'static str {
    match left_out {
        video::Notice::Cut { .. } | video::Notice::SoundCut => "cut",
        video::Notice::Spaced { .. } => "spaced",
        video::Notice::NoSound => "no_sound",
        video::Notice::SoundUnreadable(_) => "sound_unreadable",
        video::Notice::FramesLost(_) => "frames_lost",
    }
}

/// The stretches of a second or more that sound and were left without text, as
/// `1:01-1:04,2:00-2:10`, those that touch joined; empty for none.
fn skipped_speech(pcm: &[f32], skipped: &[(f32, f32)]) -> String {
    let sample = |seconds: f32| ((seconds * audio::SAMPLE_RATE as f32) as usize).min(pcm.len());
    let mut missing: Vec<(f32, f32)> = Vec::new();
    for &(from, to) in skipped {
        let heard = to - from >= 1.0
            && pcm
                .get(sample(from)..sample(to))
                .is_some_and(transcribe::voiced);
        if !heard {
            continue;
        }
        match missing.last_mut() {
            Some(last) if from - last.1 < 1.0 => last.1 = last.1.max(to),
            _ => missing.push((from, to)),
        }
    }
    let end = pcm.len() as f32 / audio::SAMPLE_RATE as f32;
    let clock = |seconds: f32| {
        let seconds = seconds as u32;
        format!("{}:{:02}", seconds / 60, seconds % 60)
    };
    (missing.iter())
        .map(|&(from, to)| format!("{}-{}", clock(from), clock(to.min(end).ceil())))
        .collect::<Vec<_>>()
        .join(",")
}

/// Whisper on the sound, downloading it the first time.
fn hear(pcm: &[f32], report: &Reporter) -> Result<Transcript, Code> {
    let dir = model_dir(
        models_dir::folders(),
        &models::default_dir(),
        &WHISPER_SMALL,
        report,
    )?;
    report.progress(Step::Listen, 0.0);
    if memory::free_ram().is_ok_and(|free| free < WHISPER_RAM) {
        return Err(Code::NoMemory);
    }
    let mut whisper = Transcriber::open(&dir).map_err(|_| Code::Failed)?;
    let total = pcm.len() as f32 / audio::SAMPLE_RATE as f32;
    whisper
        .run(pcm, &|done| {
            report.progress(Step::Listen, done / total);
            true
        })
        .map_err(|_| Code::Failed)
}

/// PP-OCR as a reader of pages, downloading it the first time.
fn look(report: &Reporter) -> Result<PageReader, Code> {
    let dir = model_dir(
        models_dir::folders(),
        &models::default_dir(),
        &PPOCR,
        report,
    )?;
    let ocr = Ocr::open(&dir).map_err(|_| Code::Failed)?;
    // A panic of the model on one page leaves that page as a picture.
    Ok(Box::new(
        move |image: &RgbImage| -> anyhow::Result<ocr::Page> {
            catch_unwind(AssertUnwindSafe(|| ocr.read(image)))
                .map_err(|_| anyhow!("the page could not be read"))?
        },
    ))
}

/// The folder of `folders` that holds every one of `files`; else `target`, after
/// downloading into it, verified, what it lacks.
fn model_dir(
    folders: &[PathBuf],
    target: &Path,
    files: &[ModelFile],
    report: &Reporter,
) -> Result<PathBuf, Code> {
    let here = |dir: &Path, file: &ModelFile| local_gguf::is_exact(&dir.join(file.name), file);
    if let Some(dir) = folders
        .iter()
        .find(|dir| files.iter().all(|file| here(dir, file)))
    {
        return Ok(dir.clone());
    }
    fs::create_dir_all(target).map_err(|e| download_code(&e.into()))?;
    // One reader at a time downloads: two would write the same partial file. Held until
    // the return; a file system without locks goes on without it.
    let lock = open_lock(&target.join("media.lock")).ok();
    if let Some(lock) = &lock {
        let _ = lock.lock();
    }
    let missing: Vec<&ModelFile> = files.iter().filter(|file| !here(target, file)).collect();
    let total: u64 = missing.iter().map(|file| file.size).sum();
    // What an earlier attempt left on disk is not needed again.
    let begun = |file: &&ModelFile| {
        fs::metadata(target.join(format!("{}.part", file.name)))
            .map_or(0, |part| part.len().min(file.size))
    };
    let needed = total - missing.iter().map(begun).sum::<u64>();
    if library::free_space(target).is_some_and(|free| free < needed) {
        return Err(Code::NoSpace);
    }
    let mut finished = 0u64;
    for file in missing {
        models::download_steps(file, target, &mut |step| {
            if let models::Step::Bytes(done) = step {
                report.progress(Step::Download, (finished + done) as f32 / total as f32);
            }
        })
        .map_err(|e| download_code(&e))?;
        finished += file.size;
    }
    Ok(target.to_path_buf())
}

/// What the app is told of a download that failed: a full disk is not the network's fault.
fn download_code(error: &anyhow::Error) -> Code {
    match StopReason::of(error, false).0 {
        StopReason::NoSpace => Code::NoSpace,
        _ => Code::NoDownload,
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::testserver::Server;
    use crate::transcribe::Segment;

    const FULL: Room = Room {
        pages: images::MAX_IMAGES,
        bytes: images::MAX_IMAGES_BYTES,
        only: Vec::new(),
    };

    /// No reader of pages, as without its model and network.
    fn blind(_: &Reporter) -> Result<PageReader, Code> {
        Err(Code::NoDownload)
    }

    /// `read` of a PDF with a reader that finds in the pages, in turn, what `found` says:
    /// their text and whether they need their picture.
    fn scanned(
        pages: &[u8],
        see: bool,
        room: Room,
        found: &'static [(&'static str, bool)],
    ) -> Result<Reading, Code> {
        let dir = tempfile::tempdir().unwrap();
        let path = save(dir.path(), "a.pdf", pages);
        let mut out = Vec::new();
        let report = Reporter::new(&mut out);
        let look = |_: &Reporter| -> Result<PageReader, Code> {
            let mut found = found.iter();
            Ok(Box::new(move |_: &RgbImage| -> anyhow::Result<ocr::Page> {
                let &(text, picture) = found.next().unwrap();
                Ok(ocr::Page {
                    text: text.into(),
                    picture,
                })
            }))
        };
        read(&path, see, room, &report, |_, _| panic!("no sound"), look)
    }

    #[test]
    fn the_pages_of_a_scan_go_as_text_and_the_ones_it_does_not_say_as_pictures_too() {
        let found = &[("first", false), ("second", true), ("", false), ("", true)];
        let reading = scanned(&drawings(4), true, FULL, found).unwrap();
        assert!(reading.ocr);
        assert_eq!(reading.images.len(), 2);
        assert!(reading.left_out.is_empty() && reading.notices.is_empty());
        assert!(reading.text.contains("by OCR"), "{}", reading.text);
        assert!(reading.text.contains("its pages 2, 4,"), "{}", reading.text);
        let end = "\n\n[Page 1]\nfirst\n\n[Page 2]\nsecond";
        assert!(reading.text.ends_with(end), "{}", reading.text);
    }

    #[test]
    fn text_is_not_limited_by_the_room_for_pictures() {
        let none = Room { pages: 0, ..FULL };
        let found = &[("first", true), ("", true)];
        let reading = scanned(&drawings(2), true, none, found).unwrap();
        assert!(reading.images.is_empty());
        assert_eq!(reading.left_out, "2");
        assert!(
            reading.text.contains("pictures of pages 1."),
            "{}",
            reading.text
        );
    }

    #[test]
    fn a_model_that_cannot_see_gets_the_text_alone() {
        let found = &[("first", true), ("second", false)];
        let reading = scanned(&drawings(2), false, FULL, found).unwrap();
        assert!(reading.ocr && reading.images.is_empty());
        assert_eq!(reading.notices, ["no_sight"]);
        let dir = tempfile::tempdir().unwrap();
        let path = save(dir.path(), "a.pdf", &drawings(1));
        assert_eq!(deaf(&path, false).unwrap_err(), Code::NoOcr);
    }

    #[test]
    fn a_page_of_text_the_app_could_not_take_is_read() {
        let page = include_bytes!("../tests/data/chinese-without-its-font.pdf");
        let reading = scanned(page, false, FULL, &[("read", false)]).unwrap();
        assert!(reading.ocr);
        assert!(reading.text.ends_with("[Page 1]\nread"), "{}", reading.text);
    }

    #[test]
    fn only_the_pages_asked_for_are_read() {
        let only = Room {
            only: vec![2, 9],
            ..FULL
        };
        let reading = scanned(&drawings(3), true, only, &[("two", false)]).unwrap();
        assert!(reading.text.ends_with("[Page 2]\ntwo"), "{}", reading.text);
        assert!(reading.images.is_empty());
    }

    /// `read` of a file that must not need Whisper.
    fn deaf(path: &Path, see: bool) -> Result<Reading, Code> {
        let mut out = Vec::new();
        let report = Reporter::new(&mut out);
        let listen = |_: &[f32], _: &Reporter| -> Result<Transcript, Code> {
            panic!("nothing here needs Whisper")
        };
        read(path, see, FULL, &report, listen, blind)
    }

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/video")
            .join(name)
    }

    fn save(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    fn encoded(image: &RgbImage, format: ImageFormat) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    fn bytes_of(base64: &str) -> Vec<u8> {
        STANDARD.decode(base64).unwrap()
    }

    #[test]
    fn a_large_picture_is_reduced_and_gets_a_thumbnail() {
        let dir = tempfile::tempdir().unwrap();
        let png = encoded(&RgbImage::new(3000, 1000), ImageFormat::Png);
        let reading = deaf(&save(dir.path(), "a.PNG", &png), false).unwrap();
        assert_eq!((reading.kind, reading.text.as_str()), (Kind::Image, ""));
        assert_eq!(reading.images.len(), 1);
        let sent = bytes_of(&reading.images[0]);
        assert!(sent.starts_with(&[0xFF, 0xD8]));
        assert_eq!(images::probe(&sent), Ok((1568, 523)));
        let thumb = bytes_of(reading.thumb.as_deref().unwrap());
        assert_eq!(images::probe(&thumb), Ok((96, 32)));
    }

    #[test]
    fn transparency_is_sent_over_white() {
        let dir = tempfile::tempdir().unwrap();
        let image = RgbaImage::from_pixel(8, 8, Rgba([10, 20, 30, 0]));
        let mut png = Cursor::new(Vec::new());
        image.write_to(&mut png, ImageFormat::Png).unwrap();
        let reading = deaf(&save(dir.path(), "a.png", &png.into_inner()), false).unwrap();
        let pixels = images::decode(&bytes_of(&reading.images[0])).unwrap();
        assert!(pixels.rgb.iter().all(|&c| c >= 250));
    }

    #[test]
    fn a_photo_comes_upright_and_without_metadata() {
        let jpeg = encoded(&RgbImage::new(16, 8), ImageFormat::Jpeg);
        // An APP1 segment with one TIFF entry: orientation (0x0112) 6.
        let mut exif = b"Exif\0\0II*\0".to_vec();
        exif.extend(8u32.to_le_bytes());
        exif.extend(1u16.to_le_bytes());
        exif.extend(0x0112u16.to_le_bytes());
        exif.extend(3u16.to_le_bytes());
        exif.extend(1u32.to_le_bytes());
        exif.extend(6u32.to_le_bytes());
        exif.extend(0u32.to_le_bytes());
        let mut photo = jpeg[..2].to_vec();
        photo.extend([0xFF, 0xE1]);
        photo.extend((exif.len() as u16 + 2).to_be_bytes());
        photo.extend(&exif);
        photo.extend(&jpeg[2..]);
        let dir = tempfile::tempdir().unwrap();
        let reading = deaf(&save(dir.path(), "a.jpg", &photo), false).unwrap();
        let sent = bytes_of(&reading.images[0]);
        assert_eq!(images::probe(&sent), Ok((8, 16)));
        assert!(!sent.windows(4).any(|w| w == b"Exif"));
    }

    /// A PDF of `count` pages, each a grey box: no text.
    fn drawings(count: usize) -> Vec<u8> {
        let kids: Vec<String> = (0..count).map(|i| format!("{} 0 R", 4 + i)).collect();
        let box_ = "q 0.5 g 72 72 400 600 re f Q";
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            format!(
                "<< /Type /Pages /Kids [{}] /Count {count} >>",
                kids.join(" ")
            ),
            format!("<< /Length {} >>\nstream\n{box_}\nendstream", box_.len()),
        ];
        let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 3 0 R >>";
        objects.extend(std::iter::repeat_n(page.to_string(), count));
        let mut data = "%PDF-1.4\n".to_string();
        let mut offsets = Vec::new();
        for (n, body) in objects.iter().enumerate() {
            offsets.push(data.len());
            data.push_str(&format!("{} 0 obj\n{body}\nendobj\n", n + 1));
        }
        let (xref, size) = (data.len(), objects.len() + 1);
        data.push_str(&format!("xref\n0 {size}\n0000000000 65535 f \n"));
        for offset in offsets {
            data.push_str(&format!("{offset:010} 00000 n \n"));
        }
        data.push_str(&format!(
            "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        ));
        data.into_bytes()
    }

    #[test]
    fn a_scanned_pdf_gives_its_pages() {
        let scanned = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../iamule-desktop/tests/fixtures/scanned.pdf");
        let reading = deaf(&scanned, true).unwrap();
        assert_eq!((reading.kind, reading.images.len()), (Kind::Pdf, 1));
        assert!(reading.thumb.is_some() && reading.left_out.is_empty());
        // Without the reader of pages they go as pictures, and it is said.
        assert_eq!(
            (reading.ocr, reading.notices.as_slice()),
            (false, &["no_ocr"][..])
        );
        assert!(
            reading.text.contains("pages 1 of its 1"),
            "{}",
            reading.text
        );
        let (width, height) = images::probe(&bytes_of(&reading.images[0])).unwrap();
        let pixels = u64::from(width) * u64::from(height);
        assert!(pixels <= PAGE_PIXELS && pixels > PAGE_PIXELS * 9 / 10);
    }

    #[test]
    fn the_pages_of_a_pdf_that_do_not_fit_are_said() {
        let dir = tempfile::tempdir().unwrap();
        let path = save(dir.path(), "a.pdf", &drawings(13));
        let reading = deaf(&path, true).unwrap();
        assert_eq!(reading.images.len(), 8);
        assert_eq!(reading.left_out, "9-13");
        assert!(
            reading.text.contains("pages 1-8 of its 13"),
            "{}",
            reading.text
        );
        assert!(reading.text.contains("pages 9-13"), "{}", reading.text);
        assert_eq!(ranges(&[1, 2, 3, 5, 7, 8]), "1-3, 5, 7-8");
    }

    #[test]
    fn what_cannot_be_read_gives_its_code() {
        let dir = tempfile::tempdir().unwrap();
        let code =
            |name: &str, bytes: &[u8]| deaf(&save(dir.path(), name, bytes), false).unwrap_err();
        assert_eq!(code("a.gif", b"GIF89a"), Code::Unsupported);
        assert_eq!(code("a", b"x"), Code::Unsupported);
        assert_eq!(code("a.png", b"not a picture"), Code::Unreadable);
        assert_eq!(code("a.wav", b"not a recording"), Code::Unreadable);
        let wide = encoded(&RgbImage::new(9000, 1), ImageFormat::Png);
        assert_eq!(code("wide.png", &wide), Code::TooBig);
        let missing = deaf(&dir.path().join("none.png"), false).unwrap_err();
        assert_eq!(missing, Code::Unreadable);
    }

    #[test]
    fn a_silent_video_gives_frames_without_whisper() {
        let reading = deaf(&fixture("silent.mp4"), true).unwrap();
        assert_eq!(reading.kind, Kind::Video);
        assert_eq!(reading.images.len(), 4);
        assert!(reading.thumb.is_some());
        assert!(
            reading.notices.contains(&"no_sound"),
            "{:?}",
            reading.notices
        );
        assert!(
            reading.text.contains("frames of a video"),
            "{}",
            reading.text
        );
        assert!(
            reading.text.contains("The video has no sound, so"),
            "{}",
            reading.text
        );
        let unseen = deaf(&fixture("silent.mp4"), false).unwrap_err();
        assert_eq!(unseen, Code::NoSound);
    }

    #[test]
    fn a_video_whose_sound_cannot_be_read_says_so() {
        let dir = tempfile::tempdir().unwrap();
        // AAC Main, which the decoder does not read.
        let file = crate::audio::tests::clip_with_aac_config([0x09, 0x88, 0, 0, 0]);
        let reading = deaf(&save(dir.path(), "a.mp4", &file), true).unwrap();
        assert!(reading.notices.contains(&"sound_unreadable"));
        assert!(!reading.notices.contains(&"no_sound"));
        assert!(
            reading
                .text
                .contains("could not be read, so you do not know"),
            "{}",
            reading.text
        );
    }

    #[test]
    fn a_video_says_when_its_frames_are_and_what_is_heard() {
        let said = |see| {
            let mut out = Vec::new();
            read(
                &fixture("clip.mp4"),
                see,
                FULL,
                &Reporter::new(&mut out),
                |_, _| {
                    Ok(Transcript {
                        language: "es".into(),
                        segments: vec![Segment {
                            start: 0.0,
                            end: 2.0,
                            text: "hola".into(),
                        }],
                        skipped: Vec::new(),
                    })
                },
                blind,
            )
            .unwrap()
        };
        let text = "Audio transcript (es):\n[00:00 - 00:02] hola";
        let seen = said(true);
        assert_eq!(seen.images.len(), 4);
        let (header, rest) = seen.text.split_once('\n').unwrap();
        assert!(header.contains("0.5") && header.contains("3.5"), "{header}");
        assert_eq!(rest, text);
        let heard = said(false);
        assert_eq!((heard.text.as_str(), heard.images.len()), (text, 0));
        assert_eq!(heard.thumb, None);
    }

    #[test]
    fn a_video_without_memory_for_its_sound_still_gives_its_frames() {
        let read = |see| {
            let mut out = Vec::new();
            let report = Reporter::new(&mut out);
            let listen = |_: &[f32], _: &Reporter| Err(Code::NoMemory);
            read(&fixture("clip.mp4"), see, FULL, &report, listen, blind)
        };
        let seen = read(true).unwrap();
        assert_eq!(seen.images.len(), 4);
        assert_eq!(seen.notices, ["sound_no_memory"]);
        assert!(seen.text.contains("could not be read"), "{}", seen.text);
        assert_eq!(read(false).unwrap_err(), Code::NoMemory);
    }

    #[test]
    fn the_lines_have_the_format_the_app_reads() {
        let reading = Reading {
            kind: Kind::Audio,
            text: "t".into(),
            images: Vec::new(),
            thumb: None,
            notices: vec!["cut"],
            skipped: String::new(),
            left_out: String::new(),
            failed: String::new(),
            ocr: false,
        };
        let mut out = Vec::new();
        {
            let report = Reporter::new(&mut out);
            report.progress(Step::Download, 0.5);
            // Too soon after the last one of the same step.
            report.progress(Step::Download, 0.6);
            report.progress(Step::Listen, 2.0);
            report.line(&Line::Done(&reading));
            report.line(&Line::Error(Code::NoDownload));
        }
        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            lines,
            [
                json!({"progress": {"step": "download", "done": 0.5}}),
                json!({"progress": {"step": "listen", "done": 1.0}}),
                json!({"done": {"kind": "audio", "text": "t", "images": [], "thumb": null,
                    "notices": ["cut"]}}),
                json!({"error": "no_download"}),
            ]
        );
    }

    #[test]
    fn whisper_is_downloaded_once_and_then_found() {
        let body: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        let server = Server::start(body.clone());
        let sha = models::hex_of(Sha256::new_with_prefix(&body));
        let files = [ModelFile {
            name: "fake-whisper.bin",
            url: &server.url,
            size: body.len() as u64,
            sha256: &sha,
        }];
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("models");
        let mut out = Vec::new();
        let got = model_dir(&[], &target, &files, &Reporter::new(&mut out)).unwrap();
        assert_eq!(got, target);
        assert_eq!(fs::read(target.join("fake-whisper.bin")).unwrap(), body);
        assert!(String::from_utf8(out).unwrap().contains("\"download\""));

        let mut quiet = Vec::new();
        let other = dir.path().join("other");
        let folders = [target.clone()];
        let found = model_dir(&folders, &other, &files, &Reporter::new(&mut quiet)).unwrap();
        assert_eq!(found, target);
        assert!(quiet.is_empty() && !other.exists());
    }

    #[test]
    fn a_video_whose_frames_cannot_be_read_says_so() {
        let dir = tempfile::tempdir().unwrap();
        // The clips with their sample entry renamed to a codec there is no decoder for.
        let hevc = |name: &str| {
            let mut file = fs::read(fixture(name)).unwrap();
            let at = file.windows(4).position(|w| w == b"stsd").unwrap() + 16;
            assert_eq!(&file[at..at + 4], b"avc1");
            file[at..at + 4].copy_from_slice(b"hvc1");
            save(dir.path(), name, &file)
        };
        let silent = deaf(&hevc("silent.mp4"), true).unwrap_err();
        assert_eq!(silent, Code::Unsupported);
        let heard = |segments: Vec<Segment>| {
            let mut out = Vec::new();
            let report = Reporter::new(&mut out);
            let listen = |_: &[f32], _: &Reporter| {
                Ok(Transcript {
                    language: "es".into(),
                    segments,
                    skipped: Vec::new(),
                })
            };
            read(&hevc("clip.mp4"), true, FULL, &report, listen, blind)
        };
        assert_eq!(heard(Vec::new()).unwrap_err(), Code::Unsupported);
        let reading = heard(vec![Segment {
            start: 0.0,
            end: 2.0,
            text: "hola".into(),
        }])
        .unwrap();
        assert!(reading.images.is_empty());
        assert_eq!(reading.notices, ["no_frames"]);
    }

    #[test]
    fn a_full_disk_is_told_apart_from_a_failed_download() {
        let dir = tempfile::tempdir().unwrap();
        // Larger than any disk: refused before asking for a byte of it.
        let files = [ModelFile {
            name: "huge.bin",
            url: "http://127.0.0.1:9/huge.bin",
            size: u64::MAX / 2,
            sha256: "",
        }];
        let mut out = Vec::new();
        let got = model_dir(&[], dir.path(), &files, &Reporter::new(&mut out));
        assert_eq!(got.unwrap_err(), Code::NoSpace);
        let full = io::Error::from(io::ErrorKind::StorageFull);
        assert_eq!(download_code(&full.into()), Code::NoSpace);
        let broken = io::Error::from(io::ErrorKind::ConnectionReset);
        assert_eq!(download_code(&broken.into()), Code::NoDownload);
    }

    #[test]
    #[ignore = "needs Whisper small (~1 GB) and a Wikimedia recording"]
    fn a_recording_is_transcribed() {
        use crate::transcribe::tests::{VIVIR, fetch, whisper_small};

        let mut out = Vec::new();
        let report = Reporter::new(&mut out);
        let listen = |pcm: &[f32], _: &Reporter| {
            whisper_small()
                .run(pcm, &|_| true)
                .map_err(|_| Code::Failed)
        };
        let reading = read(&fetch(&VIVIR), false, FULL, &report, listen, blind).unwrap();
        assert_eq!(reading.kind, Kind::Audio);
        assert!(
            reading.text.to_lowercase().contains("vivimos"),
            "{}",
            reading.text
        );
    }
}
