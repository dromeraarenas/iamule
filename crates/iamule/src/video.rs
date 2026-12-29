//! Video files to frames spread over their length, plus their sound.

use std::fs::File;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use iamule_model::source::read_exact_at;
use openh264::OpenH264API;
use openh264::decoder::{DecodedYUV, Decoder, DecoderConfig, Flush};
use openh264::formats::YUVSource;
use symphonia::core::codecs::video::well_known::extra_data::VIDEO_EXTRA_DATA_ID_AVC_DECODER_CONFIG;
use symphonia::core::formats::{FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::units::{TimeBase, Timestamp};

use crate::audio::{self, next_packet};
use crate::transcribe::Transcript;
use crate::vision::RgbImage;

/// The largest file that is read.
pub const MAX_BYTES: u64 = 1 << 30;
/// The longest video that is read.
const MAX_SECONDS: f64 = audio::MAX_SECONDS as f64;
/// The most frames taken from a video.
const MAX_FRAMES: usize = 64;
/// The longest side of a video that is decoded.
const MAX_CODED_SIDE: usize = 4096;
/// The longest side of a returned frame.
const MAX_SIDE: u32 = 768;

/// One frame of a video, upright, as packed RGB.
pub struct Frame {
    /// When it is shown.
    pub seconds: f32,
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl Frame {
    /// The frame as the vision encoder takes it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn image(&self) -> RgbImage<'_> {
        RgbImage {
            width: self.width,
            height: self.height,
            pixels: &self.rgb,
        }
    }
}

/// Something of the video that was left out.
#[derive(Debug, Clone, PartialEq)]
pub enum Notice {
    /// Only the first `used` seconds of `total` were read.
    Cut {
        used: f32,
        total: f32,
    },
    /// Fewer frames than one per second: one every `every` seconds.
    Spaced {
        every: f32,
    },
    NoSound,
    /// The sound track could not be decoded; the frames are still returned.
    SoundUnreadable(String),
    /// The sound was longer than the limit; only its start was read.
    SoundCut,
    /// These many frames could not be decoded and are missing.
    FramesLost(usize),
}

pub struct Video {
    /// The length used, after the cut.
    #[cfg_attr(not(test), allow(dead_code))]
    pub seconds: f32,
    /// By time, never empty.
    pub frames: Vec<Frame>,
    /// Mono 16 kHz samples, for `Transcriber::run`.
    pub sound: Option<Vec<f32>>,
    pub notices: Vec<Notice>,
}

/// What is heard, each segment after its times; `None` when nothing is.
pub fn transcript_text(transcript: &Transcript) -> Option<String> {
    if transcript.segments.is_empty() {
        return None;
    }
    let mut text = format!("Audio transcript ({}):", transcript.language);
    for s in &transcript.segments {
        let (start, end) = (clock(s.start), clock(s.end));
        text.push_str(&format!("\n[{start} - {end}] {}", s.text.trim()));
    }
    Some(text)
}

/// `mm:ss`, or `h:mm:ss` from one hour on.
fn clock(seconds: f32) -> String {
    let s = seconds as u32;
    match s / 3600 {
        0 => format!("{:02}:{:02}", s / 60, s % 60),
        h => format!("{h}:{:02}:{:02}", s / 60 % 60, s % 60),
    }
}

/// Reads an MP4 or MOV file with H.264 video: up to `max_frames` frames spread over it and
/// its sound. `keep_going` gets the fraction done and stops the work by returning false.
pub fn read_video(
    path: &Path,
    max_frames: usize,
    keep_going: &dyn Fn(f32) -> bool,
) -> Result<Video> {
    // The demuxer and the decoder read untrusted files: a panic is a bad file, not a crash.
    catch_unwind(AssertUnwindSafe(|| read(path, max_frames, keep_going)))
        .map_err(|_| anyhow!("the video file could not be decoded"))?
}

/// The share of the progress taken by the frames; the rest is the sound.
const FRAMES_SHARE: f32 = 0.9;

fn read(path: &Path, max_frames: usize, keep_going: &dyn Fn(f32) -> bool) -> Result<Video> {
    let go_on = |done: f32| -> Result<()> {
        ensure!(keep_going(done), "stopped");
        Ok(())
    };
    let file = File::open(path).context("could not open the video file")?;
    let len = file.metadata()?.len();
    check_size(len)?;
    go_on(0.0)?;
    let info = track_info(&file, len).unwrap_or_default();

    // Before the demuxer: it gives up on some files of other codecs without naming them.
    check_codec(info.fourcc)?;
    let mut track = VideoTrack::open(path)?;
    let (sets, length_size) = parameter_sets(&track.avcc)?;

    // First pass: when each sample is shown and which ones a decoder can start at.
    let mut samples = Vec::new();
    let mut total = 0.0f64;
    let mut scratch = Vec::new();
    while let Some(packet) = next_packet(track.format.as_mut(), track.id) {
        go_on(0.0)?;
        let pts = track.seconds(packet.pts.get())?;
        let end = track.seconds(packet.pts.get().saturating_add(packet.dur.get() as i64))?;
        total = total.max(end);
        if pts >= MAX_SECONDS {
            total = total.max(track.length);
            break;
        }
        let idr = annex_b(&packet.data, length_size, &mut scratch).unwrap_or(false);
        samples.push((pts, idr));
    }
    ensure!(!samples.is_empty(), "the video has no frames");
    let (seconds, cut) = used_length(total);
    let mut notices = Vec::from_iter(cut);

    let times = instants(seconds, max_frames);
    if times.len() < seconds.ceil() as usize {
        notices.push(Notice::Spaced {
            every: seconds / times.len() as f32,
        });
    }
    // Symphonia ignores the composition offsets of MP4, so these times are those of decoding
    // and grow with the sample order. The decoder gives the frames in showing order, so the
    // n-th frame out is shown at the n-th time.
    let mut targets: Vec<usize> = times
        .iter()
        .map(|&t| {
            samples
                .partition_point(|s| s.0 < f64::from(t))
                .min(samples.len() - 1)
        })
        .collect();
    targets.dedup();

    let frames = decode_frames(
        path,
        &samples,
        &targets,
        &sets,
        length_size,
        info.quarter_turns,
        &go_on,
    )?;
    ensure!(!frames.is_empty(), "no frame of the video could be decoded");
    if frames.len() < targets.len() {
        notices.push(Notice::FramesLost(targets.len() - frames.len()));
    }

    go_on(FRAMES_SHARE)?;
    let read_sound = open_stream(path).and_then(|stream| {
        audio::read_soundtrack(stream, extension(path), &|| keep_going(FRAMES_SHARE))
    });
    let sound = match read_sound {
        Ok(Some(sound)) => {
            if sound.cut {
                notices.push(Notice::SoundCut);
            }
            Some(sound.pcm)
        }
        Ok(None) => {
            notices.push(Notice::NoSound);
            None
        }
        Err(err) => {
            // A stop is not an unreadable sound track.
            go_on(FRAMES_SHARE)?;
            notices.push(Notice::SoundUnreadable(err.to_string()));
            None
        }
    };
    go_on(1.0)?;
    Ok(Video {
        seconds,
        frames,
        sound,
        notices,
    })
}

/// Decodes the samples at `targets`, indices into `samples` of presentation time and whether
/// a decoder can start there.
fn decode_frames(
    path: &Path,
    samples: &[(f64, bool)],
    targets: &[usize],
    sets: &[u8],
    length_size: usize,
    turns: u8,
    go_on: &dyn Fn(f32) -> Result<()>,
) -> Result<Vec<Frame>> {
    // Second pass: decode only from the key frame before each target.
    let mut scratch = Vec::new();
    let mut track = VideoTrack::open(path)?;
    let mut frames = Vec::new();
    let mut index = 0;
    let mut left = targets;
    while let Some(&first) = left.first() {
        let start = samples[..=first].iter().rposition(|s| s.1).unwrap_or(0);
        let end = samples[start + 1..]
            .iter()
            .position(|s| s.1)
            .map_or(samples.len(), |n| start + 1 + n);
        let (picks, rest) = left.split_at(left.partition_point(|&t| t < end));
        left = rest;
        let last = picks[picks.len() - 1];

        while index < start && next_packet(track.format.as_mut(), track.id).is_some() {
            index += 1;
        }
        let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
        let mut decoder = Decoder::with_api_config(OpenH264API::from_source(), config)
            .context("could not start the H.264 decoder")?;
        // A bad header shows as frames that do not come out.
        let _ = decoder.decode(sets);
        let mut shown = start;
        let mut take = |yuv: &DecodedYUV, shown: usize| -> Result<()> {
            if picks.contains(&shown) {
                frames.push(frame(yuv, samples[shown].0 as f32, turns)?);
            }
            Ok(())
        };
        while index < end && shown <= last {
            let Some(packet) = next_packet(track.format.as_mut(), track.id) else {
                break;
            };
            go_on(FRAMES_SHARE * index as f32 / samples.len() as f32)?;
            index += 1;
            let readable = annex_b(&packet.data, length_size, &mut scratch).is_ok();
            match readable.then(|| decoder.decode(&scratch).ok()).flatten() {
                Some(Some(yuv)) => take(&yuv, shown)?,
                Some(None) => continue,
                // A sample that cannot be decoded still takes its place.
                None => {}
            }
            shown += 1;
        }
        if shown <= last {
            for yuv in decoder.flush_remaining().unwrap_or_default() {
                take(&yuv, shown)?;
                shown += 1;
            }
        }
    }
    Ok(frames)
}

pub(crate) fn open_stream(path: &Path) -> Result<MediaSourceStream<'static>> {
    let file = File::open(path).context("could not open the video file")?;
    Ok(MediaSourceStream::new(Box::new(file), Default::default()))
}

pub(crate) fn extension(path: &Path) -> Option<&str> {
    path.extension().and_then(|e| e.to_str())
}

/// The seconds read of a video that lasts `total`, and the notice if it is cut.
fn used_length(total: f64) -> (f32, Option<Notice>) {
    let used = total.min(MAX_SECONDS) as f32;
    let cut = (total > MAX_SECONDS).then_some(Notice::Cut {
        used,
        total: total as f32,
    });
    (used, cut)
}

/// The video track of a file, open for reading its samples.
struct VideoTrack {
    format: Box<dyn FormatReader>,
    id: u32,
    time_base: TimeBase,
    avcc: Vec<u8>,
    /// The length the container gives, in seconds; 0 if it gives none.
    length: f64,
}

impl VideoTrack {
    fn open(path: &Path) -> Result<Self> {
        let format =
            audio::probe(open_stream(path)?, extension(path)).context("unknown video format")?;
        let track = format
            .default_track(TrackType::Video)
            .context("the file has no video track")?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|params| params.video())
            .context("the video track has no codec parameters")?;
        let side = |s: Option<u16>| usize::from(s.unwrap_or(0));
        check_sides(side(params.width), side(params.height))?;
        let avcc = params
            .extra_data
            .iter()
            .find(|e| e.id == VIDEO_EXTRA_DATA_ID_AVC_DECODER_CONFIG)
            .map(|e| e.data.to_vec())
            .unwrap_or_default();
        let id = track.id;
        let time_base = track
            .time_base
            .context("the video track has no time base")?;
        let length = track
            .duration
            .and_then(|d| time_base.calc_time(Timestamp::new(d.get() as i64)))
            .map_or(0.0, |t| t.as_secs_f64());
        Ok(Self {
            format,
            id,
            time_base,
            avcc,
            length,
        })
    }

    fn seconds(&self, ticks: i64) -> Result<f64> {
        self.time_base
            .calc_time(Timestamp::new(ticks))
            .map(|t| t.as_secs_f64())
            .context("a video sample has no time")
    }
}

fn check_size(len: u64) -> Result<()> {
    ensure!(
        len <= MAX_BYTES,
        "the video file is larger than {} MiB",
        MAX_BYTES >> 20
    );
    Ok(())
}

fn check_sides(width: usize, height: usize) -> Result<()> {
    ensure!(
        width.max(height) <= MAX_CODED_SIDE,
        "the video is larger than {MAX_CODED_SIDE} pixels on a side"
    );
    Ok(())
}

/// Only H.264 has a decoder. `fourcc` is zeros when the boxes could not be read, which is
/// left for the demuxer to report.
fn check_codec(fourcc: [u8; 4]) -> Result<()> {
    let name = match &fourcc {
        b"avc1" | b"avc3" | [0, 0, 0, 0] => return Ok(()),
        b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" => "HEVC",
        b"av01" => "AV1",
        b"vp09" => "VP9",
        b"vp08" => "VP8",
        b"mp4v" => "MPEG-4",
        other => &format!("codec {}", other.escape_ascii()),
    };
    bail!("the video uses {name}; only H.264 is read")
}

/// SPS and PPS of an `avcC` record as Annex B, and the size of the NAL lengths.
fn parameter_sets(avcc: &[u8]) -> Result<(Vec<u8>, usize)> {
    const BAD: &str = "the video has a broken H.264 configuration";
    ensure!(avcc.len() >= 7, BAD);
    let length_size = usize::from(avcc[4] & 3) + 1;
    let mut out = Vec::new();
    let mut at = 5;
    // First the SPS, counted in five bits, then the PPS.
    for mask in [0x1F, 0xFF] {
        let count = avcc.get(at).context(BAD)? & mask;
        at += 1;
        for _ in 0..count {
            let len = avcc.get(at..at + 2).context(BAD)?;
            let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
            at += 2;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(avcc.get(at..at + len).context(BAD)?);
            at += len;
        }
    }
    Ok((out, length_size))
}

/// Rewrites a sample of length-prefixed NAL units as Annex B into `out`; true if it holds an
/// IDR slice.
fn annex_b(sample: &[u8], length_size: usize, out: &mut Vec<u8>) -> Result<bool> {
    const BAD: &str = "a video sample is broken";
    out.clear();
    let mut idr = false;
    let mut rest = sample;
    while !rest.is_empty() {
        let (len, after) = rest.split_at_checked(length_size).context(BAD)?;
        let len = len.iter().fold(0, |n, &b| n << 8 | usize::from(b));
        let (nal, after) = after.split_at_checked(len).context(BAD)?;
        idr |= nal.first().is_some_and(|b| b & 0x1F == 5);
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
        rest = after;
    }
    Ok(idr)
}

/// The instants to take frames at: one per second at most, in the middle of equal stretches.
fn instants(seconds: f32, max_frames: usize) -> Vec<f32> {
    let n = max_frames
        .min(MAX_FRAMES)
        .min(seconds.ceil() as usize)
        .max(1);
    (0..n)
        .map(|i| (i as f32 + 0.5) * seconds / n as f32)
        .collect()
}

/// A decoded picture as an upright frame of bounded size.
fn frame(yuv: &DecodedYUV, seconds: f32, turns: u8) -> Result<Frame> {
    let (width, height) = yuv.dimensions();
    check_sides(width, height)?;
    let mut rgb = vec![0; width * height * 3];
    yuv.write_rgb8(&mut rgb);
    let (rgb, width, height) = shrink(rgb, width as u32, height as u32);
    let (rgb, width, height) = turn(rgb, width, height, turns);
    Ok(Frame {
        seconds,
        width,
        height,
        rgb,
    })
}

/// Shrinks packed RGB by area averaging until its longer side is at most `MAX_SIDE`.
fn shrink(rgb: Vec<u8>, width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let longer = width.max(height);
    if longer <= MAX_SIDE {
        return (rgb, width, height);
    }
    let scaled = |side: u32| ((side * MAX_SIDE + longer / 2) / longer).max(1);
    let (w, h) = (scaled(width), scaled(height));
    // The source pixels under destination pixel `i` of `to`, on a side of `from`.
    let span =
        |i: u32, from: u32, to: u32| (i * from / to) as usize..((i + 1) * from / to) as usize;
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (xs, ys) = (span(x, width, w), span(y, height, h));
            let count = (xs.len() * ys.len()) as u32;
            let mut sum = [0u32; 3];
            for row in ys {
                let row = &rgb[row * width as usize * 3..];
                for pixel in row[xs.start * 3..xs.end * 3].as_chunks::<3>().0 {
                    for (s, &c) in sum.iter_mut().zip(pixel) {
                        *s += u32::from(c);
                    }
                }
            }
            out.extend(sum.map(|s| ((s + count / 2) / count) as u8));
        }
    }
    (out, w, h)
}

/// Turns packed RGB by `quarter_turns` × 90° clockwise.
fn turn(rgb: Vec<u8>, width: u32, height: u32, quarter_turns: u8) -> (Vec<u8>, u32, u32) {
    let turns = quarter_turns % 4;
    if turns == 0 {
        return (rgb, width, height);
    }
    let (w, h) = (width as usize, height as usize);
    let (out_w, out_h) = if turns == 2 { (w, h) } else { (h, w) };
    let mut out = Vec::with_capacity(rgb.len());
    for y in 0..out_h {
        for x in 0..out_w {
            let (from_x, from_y) = match turns {
                1 => (y, h - 1 - x),
                2 => (w - 1 - x, h - 1 - y),
                _ => (w - 1 - y, x),
            };
            out.extend_from_slice(&rgb[(from_y * w + from_x) * 3..][..3]);
        }
    }
    (out, out_w as u32, out_h as u32)
}

/// Quarter turns clockwise needed to show the track upright, from the `tkhd` matrix.
fn quarter_turns(matrix: &[i32; 9]) -> u8 {
    const ONE: i32 = 1 << 16;
    const MINUS: i32 = -ONE;
    match (matrix[0], matrix[1], matrix[3], matrix[4]) {
        (0, ONE, MINUS, 0) => 1,
        (MINUS, 0, 0, MINUS) => 2,
        (0, MINUS, ONE, 0) => 3,
        _ => 0,
    }
}

/// What the demuxer does not give about the video track.
#[derive(Default)]
struct TrackInfo {
    quarter_turns: u8,
    /// The name of its sample entry, such as `avc1`.
    fourcc: [u8; 4],
}

/// Walks the MP4 boxes to the first video track; `None` if they make no sense.
fn track_info(file: &File, len: u64) -> Option<TrackInfo> {
    let moov = child(file, 0..len, b"moov")?;
    children(file, moov)
        .into_iter()
        .filter(|(name, _)| name == b"trak")
        .find_map(|(_, trak)| video_trak(file, trak))
}

fn video_trak(file: &File, trak: Range<u64>) -> Option<TrackInfo> {
    let mdia = child(file, trak.clone(), b"mdia")?;
    let hdlr = child(file, mdia.clone(), b"hdlr")?;
    if &read_at::<4>(file, hdlr.start + 8)? != b"vide" {
        return None;
    }
    let tkhd = child(file, trak, b"tkhd")?;
    let version = read_at::<1>(file, tkhd.start)?[0];
    let bytes = read_at::<36>(file, tkhd.start + if version == 1 { 52 } else { 40 })?;
    let mut matrix = [0; 9];
    for (value, four) in matrix.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *value = i32::from_be_bytes(*four);
    }
    let mut at = mdia;
    for name in [b"minf", b"stbl", b"stsd"] {
        at = child(file, at, name)?;
    }
    // Version, flags, entry count and the size of the first entry come before its name.
    Some(TrackInfo {
        quarter_turns: quarter_turns(&matrix),
        fourcc: read_at(file, at.start + 12)?,
    })
}

fn read_at<const N: usize>(file: &File, at: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    read_exact_at(file, &mut bytes, at).ok()?;
    Some(bytes)
}

/// The boxes inside `parent`, as their names and contents.
fn children(file: &File, parent: Range<u64>) -> Vec<([u8; 4], Range<u64>)> {
    let mut out = Vec::new();
    let mut at = parent.start;
    // No file has this many boxes side by side; a broken one could claim to.
    while out.len() < 1000 && at.saturating_add(8) <= parent.end {
        let Some(header) = read_at::<8>(file, at) else {
            break;
        };
        let size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let (header_len, size) = match size {
            0 => (8, parent.end - at),
            1 => match read_at(file, at + 8) {
                Some(long) => (16, u64::from_be_bytes(long)),
                None => break,
            },
            size => (8, u64::from(size)),
        };
        if size < header_len || size > parent.end - at {
            break;
        }
        let name = [header[4], header[5], header[6], header[7]];
        out.push((name, at + header_len..at + size));
        at += size;
    }
    out
}

fn child(file: &File, parent: Range<u64>, name: &[u8; 4]) -> Option<Range<u64>> {
    children(file, parent)
        .into_iter()
        .find(|c| &c.0 == name)
        .map(|c| c.1)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::transcribe::Segment;
    use crate::transcribe::tests::{VIVIR, fetch, whisper_small};
    use crate::vision::Vision;

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/video")
            .join(name)
    }

    fn open(name: &str, max_frames: usize) -> Video {
        read_video(&fixture(name), max_frames, &|_| true).unwrap()
    }

    fn pixel(frame: &Frame, x: u32, y: u32) -> [u8; 3] {
        let at = ((y * frame.width + x) * 3) as usize;
        [frame.rgb[at], frame.rgb[at + 1], frame.rgb[at + 2]]
    }

    fn assert_colour(frame: &Frame, want: [u8; 3]) {
        let got = pixel(frame, frame.width / 2, frame.height / 2);
        assert!(
            got.iter().zip(want).all(|(&g, w)| g.abs_diff(w) <= 40),
            "at {} s: {got:?}, not {want:?}",
            frame.seconds
        );
    }

    #[test]
    fn parameter_sets_come_out_as_annex_b() {
        let avcc = [
            1, 100, 0, 30, 0xFF, 0xE1, 0, 2, 0x67, 0xAA, 1, 0, 2, 0x68, 0xBB,
        ];
        let (sets, length_size) = parameter_sets(&avcc).unwrap();
        assert_eq!(sets, [0, 0, 0, 1, 0x67, 0xAA, 0, 0, 0, 1, 0x68, 0xBB]);
        assert_eq!(length_size, 4);
        assert!(parameter_sets(&avcc[..6]).is_err());
        assert!(parameter_sets(&avcc[..9]).is_err());
    }

    #[test]
    fn samples_become_annex_b_and_idr_is_seen() {
        let mut out = Vec::new();
        assert!(annex_b(&[0, 0, 0, 2, 0x65, 1, 0, 0, 0, 1, 6], 4, &mut out).unwrap());
        assert_eq!(out, [0, 0, 0, 1, 0x65, 1, 0, 0, 0, 1, 6]);
        assert!(!annex_b(&[0, 2, 0x41, 1], 2, &mut out).unwrap());
        assert_eq!(out, [0, 0, 0, 1, 0x41, 1]);
        assert!(annex_b(&[0, 0, 0, 9, 0x41], 4, &mut out).is_err());
        assert!(annex_b(&[0, 0], 4, &mut out).is_err());
    }

    #[test]
    fn instants_are_spread_and_bounded() {
        assert_eq!(instants(4.0, 16), [0.5, 1.5, 2.5, 3.5]);
        assert_eq!(instants(600.0, 4), [75.0, 225.0, 375.0, 525.0]);
        assert_eq!(instants(0.2, 16), [0.1]);
        assert_eq!(instants(10.0, 1000).len(), 10);
        assert_eq!(instants(100.0, 1000).len(), MAX_FRAMES);
        assert_eq!(instants(5.0, 0).len(), 1);
    }

    #[test]
    fn big_frames_shrink_keeping_their_shape() {
        let (rgb, w, h) = shrink(vec![100; 1536 * 864 * 3], 1536, 864);
        assert_eq!((w, h, rgb.len()), (768, 432, 768 * 432 * 3));
        assert!(rgb.iter().all(|&c| c == 100));
        let (_, w, h) = shrink(vec![0; 160 * 120 * 3], 160, 120);
        assert_eq!((w, h), (160, 120));
        let (_, w, h) = shrink(vec![0; 2 * 4000 * 3], 2, 4000);
        assert_eq!((w, h), (1, 768));
    }

    #[test]
    fn turning_moves_the_top_edge() {
        let (a, b) = ([1, 1, 1], [2, 2, 2]);
        let image = [a, b].concat();
        assert_eq!(turn(image.clone(), 2, 1, 1), ([a, b].concat(), 1, 2));
        assert_eq!(turn(image.clone(), 2, 1, 2), ([b, a].concat(), 2, 1));
        assert_eq!(turn(image.clone(), 2, 1, 3), ([b, a].concat(), 1, 2));
        assert_eq!(turn(image.clone(), 2, 1, 4), (image, 2, 1));
    }

    #[test]
    fn the_matrix_gives_the_rotation() {
        let matrix = |a: i32, b: i32, c: i32, d: i32| {
            let one = 1 << 16;
            [a * one, b * one, 0, c * one, d * one, 0, 0, 0, 1 << 30]
        };
        assert_eq!(quarter_turns(&matrix(1, 0, 0, 1)), 0);
        assert_eq!(quarter_turns(&matrix(0, 1, -1, 0)), 1);
        assert_eq!(quarter_turns(&matrix(-1, 0, 0, -1)), 2);
        assert_eq!(quarter_turns(&matrix(0, -1, 1, 0)), 3);
        assert_eq!(quarter_turns(&matrix(1, 1, 0, 1)), 0);
    }

    #[test]
    fn frames_follow_the_colours_of_the_clip() {
        let video = open("clip.mp4", 16);
        assert!((3.9..=4.1).contains(&video.seconds), "{}", video.seconds);
        assert_eq!(video.frames.len(), 4);
        let colours = [[255, 0, 0], [0, 128, 0], [0, 0, 255], [255, 255, 255]];
        for (i, (frame, colour)) in video.frames.iter().zip(colours).enumerate() {
            assert_eq!((frame.width, frame.height), (160, 120));
            let at = i as f32 + 0.5;
            assert!(
                (at..=at + 0.1).contains(&frame.seconds),
                "{}",
                frame.seconds
            );
            assert_colour(frame, colour);
            assert!(pixel(frame, 80, 5).iter().all(|&c| c < 40));
        }
        assert!(video.notices.is_empty(), "{:?}", video.notices);
    }

    #[test]
    fn fewer_frames_than_seconds_are_reported() {
        let video = open("clip.mp4", 2);
        assert_eq!(video.frames.len(), 2);
        assert_colour(&video.frames[0], [0, 128, 0]);
        assert_colour(&video.frames[1], [255, 255, 255]);
        assert!(
            video
                .notices
                .iter()
                .any(|n| matches!(n, Notice::Spaced { every } if (every - 2.0).abs() < 0.1)),
            "{:?}",
            video.notices
        );
    }

    #[test]
    fn a_rotated_video_comes_out_upright() {
        // ffmpeg -display_rotation 90: a quarter turn counterclockwise, the top goes left.
        let video = open("rotated.mp4", 16);
        assert_eq!(video.frames.len(), 4);
        for frame in &video.frames {
            assert_eq!((frame.width, frame.height), (120, 160));
            assert!(pixel(frame, 5, 80).iter().all(|&c| c < 40));
            assert!(pixel(frame, 114, 80).iter().any(|&c| c > 80));
        }
    }

    #[test]
    fn junk_and_truncated_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.mp4");
        let read = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            read_video(&path, 4, &|_| true)
        };
        assert!(read(&[]).is_err());
        assert!(read(&[7; 4096]).is_err());
        let clip = std::fs::read(fixture("clip.mp4")).unwrap();
        for len in [10, 100, clip.len() / 2, clip.len() - 1] {
            if let Ok(video) = read(&clip[..len]) {
                assert!(!video.frames.is_empty(), "{len}");
            }
        }
    }

    #[test]
    fn a_file_without_video_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sound.wav");
        std::fs::write(&path, audio::tests::wav(16_000, 1, &[0.0; 16_000])).unwrap();
        let err = read_video(&path, 4, &|_| true).err().unwrap();
        assert!(err.to_string().contains("no video track"), "{err}");
    }

    #[test]
    fn other_codecs_are_named_in_the_error() {
        for (fourcc, name) in [(b"hvc1", "HEVC"), (b"av01", "AV1"), (b"vp09", "VP9")] {
            let err = check_codec(*fourcc).unwrap_err().to_string();
            assert!(err.contains(name) && err.contains("only H.264"), "{err}");
        }
        assert!(check_codec(*b"avc1").is_ok());
        // The clip with its sample entry renamed: a configuration the demuxer never sees.
        let mut file = std::fs::read(fixture("clip.mp4")).unwrap();
        let at = file.windows(4).position(|w| w == b"stsd").unwrap() + 16;
        assert_eq!(&file[at..at + 4], b"avc1");
        file[at..at + 4].copy_from_slice(b"hvc1");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hevc.mp4");
        std::fs::write(&path, file).unwrap();
        let err = read_video(&path, 4, &|_| true).err().unwrap();
        assert!(err.to_string().contains("HEVC"), "{err}");
    }

    #[test]
    fn stopping_gives_an_error() {
        let err = read_video(&fixture("clip.mp4"), 4, &|_| false)
            .err()
            .unwrap();
        assert!(err.to_string().contains("stopped"), "{err}");
    }

    #[test]
    fn limits_are_checked() {
        assert!(check_size(MAX_BYTES).is_ok());
        assert!(check_size(MAX_BYTES + 1).is_err());
        assert!(check_sides(MAX_CODED_SIDE, 1).is_ok());
        assert!(check_sides(MAX_CODED_SIDE + 1, 1).is_err());
        assert!(check_sides(1, MAX_CODED_SIDE + 1).is_err());
    }

    #[test]
    fn a_video_longer_than_the_limit_is_cut() {
        assert_eq!(used_length(MAX_SECONDS), (3600.0, None));
        let cut = Notice::Cut {
            used: 3600.0,
            total: 3700.0,
        };
        assert_eq!(used_length(3700.0), (3600.0, Some(cut)));
    }

    #[test]
    fn the_sound_of_the_clip_is_a_tone() {
        let video = open("clip.mp4", 4);
        let sound = video.sound.unwrap();
        let seconds = sound.len() as f32 / audio::SAMPLE_RATE as f32;
        assert!((seconds - 4.0).abs() < 0.1, "{seconds}");
        // ffmpeg's `sine` has an amplitude of 1/8.
        let rms = (sound.iter().map(|s| s * s).sum::<f32>() / sound.len() as f32).sqrt();
        assert!((rms - 0.088).abs() < 0.03, "{rms}");
        assert!(!video.notices.contains(&Notice::NoSound));
    }

    #[test]
    fn a_silent_video_still_gives_frames() {
        let video = open("silent.mp4", 16);
        assert_eq!(video.frames.len(), 4);
        assert!(video.sound.is_none());
        assert!(video.notices.contains(&Notice::NoSound));
    }

    #[test]
    fn the_transcript_says_each_segment_after_its_times() {
        let segment = |start, end, text: &str| Segment {
            start,
            end,
            text: text.into(),
        };
        let mut transcript = Transcript {
            language: "es".into(),
            segments: vec![
                segment(0.0, 8.44, " vivir, vivo "),
                segment(61.0, 3725.0, "fin"),
            ],
            skipped: Vec::new(),
        };
        let said = "Audio transcript (es):\n[00:00 - 00:08] vivir, vivo\n[01:01 - 1:02:05] fin";
        assert_eq!(transcript_text(&transcript).as_deref(), Some(said));
        transcript.segments.clear();
        assert!(transcript_text(&transcript).is_none());
    }

    fn ffmpeg(args: &[&str], out: &Path) -> bool {
        std::process::Command::new("ffmpeg")
            .args(["-loglevel", "error", "-y"])
            .args(args)
            .arg(out)
            .status()
            .expect("ffmpeg is needed")
            .success()
    }

    fn timed_read(path: &Path, max_frames: usize) -> Result<Video> {
        let started = std::time::Instant::now();
        let video = read_video(path, max_frames, &|_| true);
        println!(
            "{}: read in {:.2} s",
            path.file_name().unwrap().to_string_lossy(),
            started.elapsed().as_secs_f32()
        );
        video
    }

    #[test]
    #[ignore = "needs ffmpeg, Whisper small (~1 GB) and a Wikimedia recording"]
    fn transcribes_the_sound_of_a_video() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spoken.mp4");
        let recording = fetch(&VIVIR);
        let args = [
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=640x360:r=25:d=9.6",
            "-i",
            recording.to_str().unwrap(),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ];
        assert!(ffmpeg(&args, &path));
        let video = timed_read(&path, 32).unwrap();
        assert_eq!(video.frames.len(), 10, "{:?}", video.notices);
        assert!(
            video
                .frames
                .iter()
                .all(|f| (f.width, f.height) == (640, 360))
        );
        assert!(video.frames.windows(2).all(|f| f[0].seconds < f[1].seconds));
        let mut transcriber = whisper_small();
        let started = std::time::Instant::now();
        let transcript = transcriber
            .run(video.sound.as_ref().unwrap(), &|_| true)
            .unwrap();
        println!("transcribed in {:.1} s", started.elapsed().as_secs_f32());
        println!("{:?}", transcript_text(&transcript));
        assert_eq!(transcript.language, "es");
        let text: String = transcript
            .segments
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert!(text.to_lowercase().contains("vivimos"), "{text}");
    }

    #[test]
    #[ignore = "needs a vision model, its mmproj and the ggml libraries"]
    fn frames_encode_with_a_real_mmproj() {
        let var = |name: &str| PathBuf::from(std::env::var(name).expect(name));
        let libs = var("IAMULE_GGML_DIR");
        crate::backends::fetch_vision(&libs).unwrap();
        let vision = Vision::open(
            &libs,
            &var("IAMULE_TEST_MODEL"),
            &var("IAMULE_TEST_MMPROJ"),
            256,
        )
        .unwrap();
        let rows: Vec<Vec<f32>> = open("clip.mp4", 4)
            .frames
            .iter()
            .map(|frame| {
                let started = std::time::Instant::now();
                let image = vision.encode(&frame.image()).unwrap();
                println!(
                    "frame at {:.1} s: {} rows of {} in {:.2} s",
                    frame.seconds,
                    image.positions.len(),
                    image.width,
                    started.elapsed().as_secs_f32()
                );
                image.rows
            })
            .collect();
        assert_eq!(rows.len(), 4);
        assert!(rows.iter().all(|r| !r.is_empty()));
        assert!(rows.iter().flatten().all(|x| x.is_finite()));
        // Red and blue.
        assert_ne!(rows[0], rows[2]);
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn reads_phone_like_videos() {
        let dir = tempfile::tempdir().unwrap();
        let source = |size: &str, seconds: u32| format!("testsrc=s={size}:r=30:d={seconds}");
        let h264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p"];
        let make = |name: &str, input: &str, extra: &[&str]| {
            let path = dir.path().join(name);
            let tone = "sine=duration=20";
            let args = [
                &["-f", "lavfi", "-i", input, "-f", "lavfi", "-i", tone],
                extra,
            ]
            .concat();
            ffmpeg(&[&args[..], &["-shortest"]].concat(), &path).then_some(path)
        };

        let full_hd = make(
            "full_hd.mp4",
            &source("1920x1080", 20),
            &[&h264[..], &["-g", "250", "-c:a", "aac"]].concat(),
        )
        .unwrap();
        let video = timed_read(&full_hd, 32).unwrap();
        assert_eq!(video.frames.len(), 20, "{:?}", video.notices);
        assert!(
            video
                .frames
                .iter()
                .all(|f| (f.width, f.height) == (768, 432))
        );
        assert!(video.sound.is_some(), "{:?}", video.notices);

        for (name, profile) in [("phone.mov", "high"), ("baseline.mp4", "baseline")] {
            let path = make(
                name,
                &source("640x480", 6),
                &[&h264[..], &["-profile:v", profile, "-c:a", "aac"]].concat(),
            )
            .unwrap();
            let video = timed_read(&path, 32).unwrap();
            assert_eq!(video.frames.len(), 6, "{name}: {:?}", video.notices);
            assert!(video.sound.is_some(), "{name}: {:?}", video.notices);
        }

        let hevc = ["-c:v", "libx265", "-tag:v", "hvc1", "-c:a", "aac"];
        match make("hevc.mp4", &source("320x240", 2), &hevc) {
            Some(path) => {
                let err = timed_read(&path, 4).err().unwrap();
                assert!(err.to_string().contains("only H.264"), "{err}");
            }
            None => println!("this ffmpeg cannot write HEVC: case skipped"),
        }
    }
}
