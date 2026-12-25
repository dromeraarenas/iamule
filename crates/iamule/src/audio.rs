//! Audio files to the mono 16 kHz samples Whisper reads.

use std::f64::consts::PI;
use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

use anyhow::{Context, Result, anyhow, bail, ensure};
use opus_decoder::OpusDecoder;
use symphonia::core::codecs::audio::{AudioDecoderOptions, well_known::CODEC_ID_OPUS};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;

/// The sample rate of the decoded audio.
pub const SAMPLE_RATE: u32 = 16_000;
/// The largest file that is read.
const MAX_BYTES: usize = 100 << 20;
/// The longest audio that is read.
const MAX_SECONDS: u64 = 3600;
/// Zero crossings of the resampling filter on each side of its centre.
const CROSSINGS: f64 = 16.0;

/// Decodes a WAV, MP3, M4A or OGG (Vorbis or Opus) file to mono 16 kHz samples.
/// `extension` is only a hint for the container.
pub fn read_audio(bytes: Vec<u8>, extension: Option<&str>) -> Result<Vec<f32>> {
    ensure!(
        bytes.len() <= MAX_BYTES,
        "the audio file is larger than {} MiB",
        MAX_BYTES >> 20
    );
    // The decoders read untrusted files: a panic in one is a bad file, not a crash.
    catch_unwind(AssertUnwindSafe(|| decode(bytes, extension)))
        .map_err(|_| anyhow!("the audio file could not be decoded"))?
}

fn decode(bytes: Vec<u8>, extension: Option<&str>) -> Result<Vec<f32>> {
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = extension {
        hint.with_extension(extension);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, stream, Default::default(), Default::default())
        .context("unknown audio format")?;
    let track = format
        .default_track(TrackType::Audio)
        .context("the file has no audio track")?;
    let id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .context("the audio track has no codec parameters")?
        .clone();

    let mut mixer = Mixer::default();
    if params.codec == CODEC_ID_OPUS {
        let channels = params.channels.as_ref().map_or(0, |c| c.count());
        ensure!(
            (1..=2).contains(&channels),
            "Opus audio must be mono or stereo"
        );
        let mut decoder = OpusDecoder::new(SAMPLE_RATE, channels)?;
        // The longest Opus packet lasts 120 ms.
        let mut pcm = vec![0.0; 1920 * channels];
        while let Some(packet) = next_packet(format.as_mut(), id) {
            if let Ok(frames) = decoder.decode_float(&packet.data, &mut pcm, false) {
                mixer.push(&pcm[..frames * channels], SAMPLE_RATE, channels)?;
            }
        }
    } else {
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .context("unsupported audio codec")?;
        let mut pcm = Vec::new();
        while let Some(packet) = next_packet(format.as_mut(), id) {
            let buffer = match decoder.decode(&packet) {
                Ok(buffer) => buffer,
                Err(Error::DecodeError(_) | Error::IoError(_)) => continue,
                Err(Error::ResetRequired) => break,
                Err(err) => return Err(err.into()),
            };
            let (rate, channels) = (buffer.spec().rate(), buffer.num_planes());
            buffer.copy_to_vec_interleaved::<f32>(&mut pcm);
            mixer.push(&pcm, rate, channels)?;
        }
    }
    mixer.finish()
}

/// The next packet of the audio track; `None` at the end, or where the file stops
/// making sense.
fn next_packet(
    format: &mut dyn FormatReader,
    track: u32,
) -> Option<symphonia::core::packet::Packet> {
    loop {
        let packet = format.next_packet().ok()??;
        if packet.track_id == track {
            return Some(packet);
        }
    }
}

/// Mixes decoded blocks to mono and resamples them, checking the limits as they arrive.
#[derive(Default)]
struct Mixer {
    /// Set by the first block, for its sample rate.
    resampler: Option<Resampler>,
    frames: u64,
    mono: Vec<f32>,
    out: Vec<f32>,
}

impl Mixer {
    fn push(&mut self, interleaved: &[f32], rate: u32, channels: usize) -> Result<()> {
        if interleaved.is_empty() {
            return Ok(());
        }
        ensure!(
            (8_000..=192_000).contains(&rate),
            "unsupported sample rate: {rate} Hz"
        );
        ensure!(
            (1..=8).contains(&channels),
            "unsupported channel count: {channels}"
        );
        let resampler = self.resampler.get_or_insert_with(|| Resampler::new(rate));
        if resampler.rate != u64::from(rate) {
            bail!("the sample rate changes in the middle of the file");
        }
        self.frames += (interleaved.len() / channels) as u64;
        ensure!(
            self.frames <= MAX_SECONDS * u64::from(rate),
            "the audio is longer than {MAX_SECONDS} seconds"
        );
        self.mono.clear();
        // A float file may hold infinities or NaN, which would spoil a whole window.
        let finite = |s: &f32| if s.is_finite() { *s } else { 0.0 };
        self.mono.extend(
            interleaved
                .chunks_exact(channels)
                .map(|frame| frame.iter().map(finite).sum::<f32>() / channels as f32),
        );
        resampler.push(&self.mono, &mut self.out);
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<f32>> {
        if let Some(resampler) = &mut self.resampler {
            resampler.finish(&mut self.out);
        }
        ensure!(!self.out.is_empty(), "the file has no audio samples");
        Ok(self.out)
    }
}

/// Streaming resampler to 16 kHz: a sinc filter under a Hann window, cut at the lower of
/// the two Nyquist frequencies.
struct Resampler {
    rate: u64,
    /// Input samples the filter reaches on each side.
    reach: usize,
    /// Filter taps for every fractional position an output sample can fall on, one after
    /// another; positions are `step / 16000` apart.
    taps: Vec<f32>,
    step: u64,
    /// Input still needed; `buffer[0]` is input sample `start`.
    buffer: Vec<f32>,
    start: u64,
    /// Output samples written.
    written: u64,
}

impl Resampler {
    fn new(rate: u32) -> Self {
        let (mut step, mut rest) = (u64::from(SAMPLE_RATE), u64::from(rate));
        while rest != 0 {
            (step, rest) = (rest, step % rest);
        }
        // Cutoff, in cycles per input sample.
        let cutoff = 0.5 * (f64::from(SAMPLE_RATE) / f64::from(rate)).min(1.0);
        let half = CROSSINGS / (2.0 * cutoff);
        let reach = half.ceil() as usize;
        let taps = (0..u64::from(SAMPLE_RATE) / step)
            .flat_map(|phase| {
                let fraction = (phase * step) as f64 / f64::from(SAMPLE_RATE);
                (0..=2 * reach + 1).map(move |k| {
                    let x = k as f64 - reach as f64 - fraction;
                    if x.abs() >= half {
                        return 0.0;
                    }
                    let angle = 2.0 * PI * cutoff * x;
                    let sinc = if x == 0.0 { 1.0 } else { angle.sin() / angle };
                    let window = 0.5 + 0.5 * (PI * x / half).cos();
                    (2.0 * cutoff * sinc * window) as f32
                })
            })
            .collect();
        Self {
            rate: u64::from(rate),
            reach,
            taps,
            step,
            buffer: Vec::new(),
            start: 0,
            written: 0,
        }
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.buffer.extend_from_slice(input);
        let end = self.start + self.buffer.len() as u64;
        while self.position() + self.reach as u64 + 1 < end {
            self.emit(out);
        }
        let keep = self.position().saturating_sub(self.reach as u64);
        let unused = (keep.saturating_sub(self.start) as usize).min(self.buffer.len());
        self.buffer.drain(..unused);
        self.start += unused as u64;
    }

    /// Writes the samples left at the end of the input, which count as followed by silence.
    fn finish(&mut self, out: &mut Vec<f32>) {
        let end = self.start + self.buffer.len() as u64;
        while self.written < end * u64::from(SAMPLE_RATE) / self.rate {
            self.emit(out);
        }
    }

    /// The input sample at or just before the next output sample.
    fn position(&self) -> u64 {
        self.written * self.rate / u64::from(SAMPLE_RATE)
    }

    fn emit(&mut self, out: &mut Vec<f32>) {
        let width = 2 * self.reach + 2;
        let phase = (self.written * self.rate % u64::from(SAMPLE_RATE) / self.step) as usize;
        let taps = &self.taps[phase * width..][..width];
        // Index in `buffer` of the sample under the first tap; negative before the input.
        let first = self.position() as i64 - self.reach as i64 - self.start as i64;
        let skip = (-first).max(0) as usize;
        let from = (first.max(0) as usize).min(self.buffer.len());
        out.push(
            taps.iter()
                .skip(skip)
                .zip(&self.buffer[from..])
                .map(|(tap, sample)| tap * sample)
                .sum(),
        );
        self.written += 1;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::f32::consts::TAU;

    use super::*;

    /// A 16-bit PCM WAV file holding `samples` (interleaved).
    pub(crate) fn wav(rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
        let data = samples.len() as u32 * 2;
        let block = channels * 2;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
        out.extend_from_slice(&block.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes());
        }
        out
    }

    fn tone(hz: f32, rate: u32, seconds: f32) -> Vec<f32> {
        (0..(rate as f32 * seconds) as usize)
            .map(|i| 0.5 * (TAU * hz * i as f32 / rate as f32).sin())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|s| s * s).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn a_stereo_tone_keeps_its_length_and_level() {
        let stereo: Vec<f32> = tone(1_000.0, 48_000, 1.0)
            .iter()
            .flat_map(|&s| [s, s])
            .collect();
        let out = read_audio(wav(48_000, 2, &stereo), Some("wav")).unwrap();
        assert_eq!(out.len(), 16_000);
        let want = 0.5 / 2f32.sqrt();
        assert!((rms(&out[100..15_900]) - want).abs() < 0.01);
    }

    #[test]
    fn a_tone_above_the_new_nyquist_is_attenuated() {
        let samples = tone(10_000.0, 48_000, 1.0);
        let out = read_audio(wav(48_000, 1, &samples), None).unwrap();
        assert!(rms(&out[100..15_900]) < 0.02, "{}", rms(&out));
    }

    #[test]
    fn resampling_in_blocks_matches_resampling_at_once() {
        let input = tone(700.0, 44_100, 0.5);
        let mut whole = Vec::new();
        let mut resampler = Resampler::new(44_100);
        resampler.push(&input, &mut whole);
        resampler.finish(&mut whole);
        let mut blocks = Vec::new();
        let mut resampler = Resampler::new(44_100);
        for block in input.chunks(333) {
            resampler.push(block, &mut blocks);
        }
        resampler.finish(&mut blocks);
        assert_eq!(whole.len(), 8_000);
        assert_eq!(whole, blocks);
    }

    #[test]
    fn empty_and_junk_files_are_errors() {
        assert!(read_audio(Vec::new(), None).is_err());
        assert!(read_audio(vec![7; 4096], Some("mp3")).is_err());
        assert!(read_audio(wav(16_000, 1, &[]), Some("wav")).is_err());
    }

    #[test]
    fn files_outside_the_limits_are_errors() {
        let second = [0.0; 1_000];
        assert!(read_audio(wav(4_000, 1, &second), None).is_err());
        assert!(read_audio(wav(384_000, 1, &second), None).is_err());
        assert!(read_audio(wav(16_000, 9, &[0.0; 900]), None).is_err());
        assert!(read_audio(vec![0; MAX_BYTES + 1], None).is_err());
    }

    #[test]
    fn length_is_counted_while_decoding() {
        // Just over an hour at the lowest rate, with a header that claims one second.
        let mut file = wav(8_000, 1, &vec![0.0; 8_000 * (MAX_SECONDS as usize + 1)]);
        let err = read_audio(file.clone(), None).unwrap_err();
        assert!(err.to_string().contains("longer"), "{err}");
        file[40..44].copy_from_slice(&16_000u32.to_le_bytes());
        assert_eq!(read_audio(file, None).unwrap().len(), 16_000);
    }

    #[test]
    fn samples_that_are_not_numbers_become_silence() {
        // A float WAV: the header of `wav` with format 3 and 32 bits per sample.
        let mut file = wav(16_000, 1, &[]);
        file[20..22].copy_from_slice(&3u16.to_le_bytes());
        file[28..32].copy_from_slice(&64_000u32.to_le_bytes());
        file[32..34].copy_from_slice(&4u16.to_le_bytes());
        file[34..36].copy_from_slice(&32u16.to_le_bytes());
        let samples = [0.25f32, f32::INFINITY, f32::NAN, 0.25];
        file[40..44].copy_from_slice(&16u32.to_le_bytes());
        file.extend(samples.iter().flat_map(|s| s.to_le_bytes()));
        file[4..8].copy_from_slice(&52u32.to_le_bytes());
        let out = read_audio(file, Some("wav")).unwrap();
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|s| s.is_finite()), "{out:?}");
    }

    #[test]
    fn a_truncated_file_does_not_panic() {
        let full = wav(16_000, 1, &tone(440.0, 16_000, 0.5));
        for len in [10, 30, 44, 45, full.len() / 2] {
            let _ = read_audio(full[..len].to_vec(), Some("wav"));
        }
    }

    #[test]
    #[ignore = "needs ffmpeg"]
    fn reads_every_container() {
        let dir = tempfile::tempdir().unwrap();
        for (file, codec) in [
            ("tone.mp3", "libmp3lame"),
            ("tone.m4a", "aac"),
            ("vorbis.ogg", "libvorbis"),
            ("opus.ogg", "libopus"),
        ] {
            let path = dir.path().join(file);
            let status = std::process::Command::new("ffmpeg")
                .args(["-loglevel", "error", "-f", "lavfi", "-i"])
                // Both channels written out: ffmpeg's upmix from mono changes the level.
                .args(["aevalsrc=0.5*sin(2000*PI*t)|0.5*sin(2000*PI*t):s=48000:d=2"])
                .args(["-c:a", codec])
                .arg(&path)
                .status()
                .expect("ffmpeg is needed");
            assert!(status.success(), "{file}");
            let extension = path.extension().unwrap().to_str();
            let out = read_audio(std::fs::read(&path).unwrap(), extension).unwrap();
            let seconds = out.len() as f32 / SAMPLE_RATE as f32;
            println!("{file}: {seconds:.3} s, rms {:.3}", rms(&out));
            // Lossy codecs pad the ends by a few frames.
            assert!((seconds - 2.0).abs() < 0.1, "{file}: {seconds}");
            let want = 0.5 / 2f32.sqrt();
            assert!((rms(&out) - want).abs() < 0.02, "{file}: {}", rms(&out));
        }
    }
}
