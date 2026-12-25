//! Speech to text with Whisper small on the CPU: audio in, timed segments out.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self, Config, audio, model::Whisper};
use tokenizers::Tokenizer;

use crate::audio::SAMPLE_RATE;
use crate::local_gguf::is_exact;
use crate::models::WHISPER_SMALL;

/// Token ids of the multilingual models.
const EOT: u32 = 50257;
const SOT: u32 = 50258;
const FIRST_LANGUAGE: u32 = 50259;
const LAST_LANGUAGE: u32 = 50357;
const TRANSCRIBE: u32 = 50359;
const NO_SPEECH: u32 = 50362;
/// The first timestamp token, 0.00 s; each one after it is 0.02 s later.
const TIME_ZERO: u32 = 50364;
const TIMES_PER_SECOND: f32 = 50.0;
/// The first token of a window is a timestamp no later than 1.00 s.
const LAST_FIRST_TIME: u32 = TIME_ZERO + 50;
/// The most tokens decoded from one window.
const MAX_TOKENS: usize = 224;
/// The seconds of audio the model reads at once.
const WINDOW: f32 = whisper::CHUNK_LENGTH as f32;
/// Samples and frames of the window.
const WINDOW_SAMPLES: usize = whisper::N_SAMPLES;
const WINDOW_FRAMES: usize = whisper::N_FRAMES;
/// Audio in which no stretch of 20 ms reaches this RMS holds no speech.
const VOICE_RMS: f32 = 0.003;
const VOICE_STRETCH: usize = SAMPLE_RATE as usize / 50;

/// A stretch of speech, in seconds from the start of the audio.
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// `skipped`: stretches left without text, in seconds.
pub struct Transcript {
    pub language: String,
    pub segments: Vec<Segment>,
    pub skipped: Vec<(f32, f32)>,
}

/// Whisper small, loaded on the CPU.
pub struct Transcriber {
    model: Whisper,
    tokenizer: Tokenizer,
    mel_filters: Vec<f32>,
}

/// What the model wrote for one window.
struct Window {
    tokens: Vec<u32>,
    average_logprob: f32,
    /// The probability that the window holds no speech.
    no_speech: f32,
}

#[derive(serde::Deserialize)]
struct Preprocessor {
    mel_filters: Vec<Vec<f32>>,
}

impl Transcriber {
    /// Loads the model from the verified files in `dir`; it never downloads.
    pub fn open(dir: &Path) -> Result<Self> {
        let [config, tokenizer, preprocessor, weights] = WHISPER_SMALL.map(|file| {
            let path = dir.join(file.name);
            ensure!(
                is_exact(&path, &file),
                "missing or damaged model file: {}",
                path.display()
            );
            Ok(path)
        });
        let config: Config = serde_json::from_slice(&std::fs::read(config?)?)?;
        let preprocessor: Preprocessor = serde_json::from_slice(&std::fs::read(preprocessor?)?)?;
        let mel_filters = preprocessor.mel_filters.concat();
        ensure!(
            mel_filters.len() == config.num_mel_bins * (whisper::N_FFT / 2 + 1),
            "unexpected size of the mel filters"
        );
        let tokenizer = Tokenizer::from_file(tokenizer?)
            .map_err(|err| anyhow::anyhow!("could not read the tokenizer: {err}"))?;
        let weights = std::fs::read(weights?)?;
        let vb = VarBuilder::from_buffered_safetensors(weights, whisper::DTYPE, &Device::Cpu)?;
        Ok(Self {
            model: Whisper::load(&vb, config)?,
            tokenizer,
            mel_filters,
        })
    }

    /// Transcribes 16 kHz mono audio. `keep_going` gets the seconds done before each
    /// window; returning false stops with an error.
    pub fn run(&mut self, pcm: &[f32], keep_going: &dyn Fn(f32) -> bool) -> Result<Transcript> {
        let rate = SAMPLE_RATE as f32;
        let mut language = None;
        let mut segments = Vec::new();
        let mut skipped = Vec::new();
        let mut offset = 0;
        while offset < pcm.len() {
            let start = offset as f32 / rate;
            if !keep_going(start) {
                bail!("transcription cancelled");
            }
            let chunk = &pcm[offset..pcm.len().min(offset + WINDOW_SAMPLES)];
            let length = chunk.len() as f32 / rate;
            let window = if voiced(chunk) {
                let features = self.encode(chunk)?;
                let spoken = match language {
                    Some(language) => language,
                    None => self.detect_language(&features)?,
                };
                let window = Some(self.decode(&features, spoken)?)
                    .filter(|w| !unreliable(w.no_speech, w.average_logprob, &w.tokens));
                // A window thrown away says nothing about the language.
                if window.is_some() {
                    language = Some(spoken);
                }
                window
            } else {
                None
            };
            let Some(window) = window else {
                skipped.push((start, start + length));
                offset += WINDOW_SAMPLES;
                continue;
            };
            let (spans, advance) = split(&window.tokens, length);
            for span in spans {
                let (from, to) = (start + span.start, start + span.end);
                let sample = |seconds: f32| ((seconds * rate) as usize).min(chunk.len());
                let audio = sample(span.start)..sample(span.end);
                if !chunk.get(audio).is_some_and(voiced) {
                    if from < to {
                        skipped.push((from, to));
                    }
                    continue;
                }
                let text = self
                    .tokenizer
                    .decode(&span.tokens, true)
                    .map_err(|err| anyhow::anyhow!("could not decode the text: {err}"))?;
                if !text.trim().is_empty() {
                    segments.push(Segment {
                        start: from,
                        end: to,
                        text: text.trim().to_string(),
                    });
                }
            }
            offset += (advance * rate).round() as usize;
        }
        // The attention cache of the last window is not needed between runs.
        self.model.reset_kv_cache();
        // Empty when no window gave reliable text.
        let language = language
            .and_then(|token| self.tokenizer.id_to_token(token))
            .map(|token| token.trim_matches(['<', '|', '>']).to_string())
            .unwrap_or_default();
        Ok(Transcript {
            language,
            segments,
            skipped,
        })
    }

    fn encode(&mut self, chunk: &[f32]) -> Result<Tensor> {
        let mut samples = chunk.to_vec();
        samples.resize(WINDOW_SAMPLES, 0.0);
        let config = &self.model.config;
        let mel = audio::pcm_to_mel(config, &samples, &self.mel_filters);
        let frames = mel.len() / config.num_mel_bins;
        let mel = Tensor::from_vec(mel, (1, config.num_mel_bins, frames), &Device::Cpu)?.narrow(
            2,
            0,
            WINDOW_FRAMES,
        )?;
        Ok(self.model.encoder.forward(&mel, true)?)
    }

    /// The decoder's output for `tokens`; `new_audio` on the first call for `features`.
    fn hidden(&mut self, tokens: &[u32], features: &Tensor, new_audio: bool) -> Result<Tensor> {
        let tokens = Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?;
        Ok(self.model.decoder.forward(&tokens, features, new_audio)?)
    }

    /// The logits after the token at `position`.
    fn logits(&self, hidden: &Tensor, position: usize) -> Result<Vec<f32>> {
        let last = hidden.i((.., position..position + 1, ..))?;
        Ok(self
            .model
            .decoder
            .final_linear(&last)?
            .flatten_all()?
            .to_vec1()?)
    }

    fn detect_language(&mut self, features: &Tensor) -> Result<u32> {
        let hidden = self.hidden(&[SOT], features, true)?;
        let logits = self.logits(&hidden, 0)?;
        (FIRST_LANGUAGE..=LAST_LANGUAGE)
            .max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]))
            .context("no language tokens")
    }

    /// Greedy decoding of one window.
    fn decode(&mut self, features: &Tensor, language: u32) -> Result<Window> {
        let mut tokens = vec![SOT, language, TRANSCRIBE];
        let prompt = tokens.len();
        let mut no_speech = 0.0;
        let mut logprobs = 0.0;
        for step in 0..MAX_TOKENS {
            let hidden = self.hidden(&tokens, features, step == 0)?;
            if step == 0 {
                let logits = self.logits(&hidden, 0)?;
                no_speech = (logits[NO_SPEECH as usize] - log_sum_exp(&logits)).exp();
            }
            let mut logits = self.logits(&hidden, tokens.len() - 1)?;
            for &token in &self.model.config.suppress_tokens {
                logits[token as usize] = f32::NEG_INFINITY;
            }
            // Task and language tokens, and <|notimestamps|>, are never text.
            logits[SOT as usize..TIME_ZERO as usize].fill(f32::NEG_INFINITY);
            let (token, logprob) = next_token(&logits, &tokens[prompt..]);
            logprobs += logprob;
            tokens.push(token);
            // A looping window is thrown away: no point in finishing it.
            if token == EOT || looping(&tokens) {
                break;
            }
        }
        tokens.drain(..prompt);
        Ok(Window {
            average_logprob: logprobs / tokens.len() as f32,
            tokens,
            no_speech,
        })
    }
}

/// Whether any 20 ms of `pcm` are loud enough to be speech.
fn voiced(pcm: &[f32]) -> bool {
    pcm.chunks(VOICE_STRETCH).any(|stretch| {
        let energy: f32 = stretch.iter().map(|s| s * s).sum();
        energy >= VOICE_RMS * VOICE_RMS * stretch.len() as f32
    })
}

/// The next token of a window after `sampled`, and its log-probability. `logits` are
/// the model's, with the tokens it must never write already at minus infinity.
fn next_token(logits: &[f32], sampled: &[u32]) -> (u32, f32) {
    let mut logits = logits.to_vec();
    let end = logits.len() as u32;
    let mut ban = |from: u32, to: u32| {
        if from < to {
            logits[from as usize..to as usize].fill(f32::NEG_INFINITY);
        }
    };
    let is_time = |token: &u32| *token >= TIME_ZERO;
    match sampled {
        [] => {
            ban(0, TIME_ZERO);
            ban(LAST_FIRST_TIME + 1, end);
        }
        [.., last] => {
            // Timestamps come as `<start> text <end>`, and pairs follow one another.
            let closing =
                is_time(last) && sampled.len() > 1 && !is_time(&sampled[sampled.len() - 2]);
            if closing {
                ban(0, EOT);
            } else if is_time(last) {
                ban(TIME_ZERO, end);
            }
            if let Some(&time) = sampled.iter().rev().find(|t| is_time(t)) {
                // Only the next opening timestamp may repeat the one before it.
                ban(TIME_ZERO, if closing { time } else { time + 1 });
            }
        }
    }
    let best = |from: u32, to: u32| {
        (from..to)
            .map(|token| (token, logits[token as usize]))
            .fold(
                (from, f32::NEG_INFINITY),
                |a, b| if b.1 > a.1 { b } else { a },
            )
    };
    let word = best(0, EOT + 1);
    // Speech timestamps share their probability among many close values: together they
    // can outweigh the best word while none of them alone does.
    let (token, logit) = if log_sum_exp(&logits[TIME_ZERO as usize..]) > word.1 {
        best(TIME_ZERO, end)
    } else {
        word
    };
    (token, logit - log_sum_exp(&logits))
}

/// The logarithm of the sum of the exponentials; minus infinity for no probability.
fn log_sum_exp(logits: &[f32]) -> f32 {
    let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if highest == f32::NEG_INFINITY {
        return highest;
    }
    let sum: f32 = logits.iter().map(|l| (l - highest).exp()).sum();
    highest + sum.ln()
}

/// A segment as the model wrote it, in seconds from the start of its window.
#[derive(Debug, PartialEq)]
struct Span {
    start: f32,
    end: f32,
    tokens: Vec<u32>,
}

/// The segments in the tokens of a window holding `length` seconds of audio, and how
/// far the next window starts after this one.
fn split(tokens: &[u32], length: f32) -> (Vec<Span>, f32) {
    let seconds = |token: u32| (token - TIME_ZERO) as f32 / TIMES_PER_SECOND;
    let mut spans = Vec::new();
    let mut open: Option<Span> = None;
    let mut closed = None;
    for &token in tokens.iter().take_while(|&&token| token != EOT) {
        if token < EOT {
            if let Some(span) = &mut open {
                span.tokens.push(token);
            }
            continue;
        }
        match open.take() {
            Some(mut span) if !span.tokens.is_empty() => {
                closed = Some(seconds(token));
                span.end = seconds(token).min(length);
                spans.push(span);
            }
            _ => {
                open = Some(Span {
                    start: seconds(token).min(length),
                    end: length,
                    tokens: Vec::new(),
                });
            }
        }
    }
    // With a closed segment the next window reads the unclosed rest again.
    match closed {
        Some(end) => (spans, end.max(1.0)),
        None => {
            spans.extend(open.filter(|span| !span.tokens.is_empty()));
            (spans, WINDOW)
        }
    }
}

/// Whether the text of a window looks made up.
fn unreliable(no_speech: f32, average_logprob: f32, tokens: &[u32]) -> bool {
    f64::from(no_speech) > whisper::NO_SPEECH_THRESHOLD
        || f64::from(average_logprob) < whisper::LOGPROB_THRESHOLD
        || looping(tokens)
}

/// Whether some 4 words in a row come more than 4 times.
fn looping(tokens: &[u32]) -> bool {
    let words: Vec<u32> = tokens.iter().copied().filter(|&t| t < EOT).collect();
    let mut seen = HashMap::new();
    words.windows(4).any(|four| {
        let times = seen.entry(four).or_insert(0);
        *times += 1;
        *times > 4
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::read_audio;
    use crate::models::{ModelFile, download, test_models_dir};

    /// The token of a timestamp.
    fn at(seconds: f32) -> u32 {
        TIME_ZERO + (seconds * TIMES_PER_SECOND).round() as u32
    }

    /// Logits that favour `best`, over everything else at minus infinity but `others`.
    fn logits(best: &[(u32, f32)]) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; 51865];
        for &(token, logit) in best {
            out[token as usize] = logit;
        }
        out
    }

    #[test]
    fn only_loud_enough_audio_is_voiced() {
        assert!(!voiced(&[0.0; 16_000]));
        assert!(!voiced(&[0.002; 16_000]));
        let mut pcm = vec![0.0; 16_000];
        pcm[8_000..8_320].fill(0.01);
        assert!(voiced(&pcm));
        assert!(!voiced(&[]));
    }

    #[test]
    fn a_window_opens_with_an_early_timestamp() {
        let l = logits(&[(7, 9.0), (at(0.5), 1.0), (at(2.0), 8.0)]);
        assert_eq!(next_token(&l, &[]).0, at(0.5));
    }

    #[test]
    fn timestamps_come_in_pairs_and_never_go_back() {
        let l = logits(&[(7, 9.0), (at(1.0), 8.0), (at(3.0), 1.0), (EOT, 0.0)]);
        // After the opening one, text.
        assert_eq!(next_token(&l, &[at(2.0)]).0, 7);
        // After the closing one, the next opening one (or the end), not earlier.
        assert_eq!(next_token(&l, &[at(2.0), 7, at(3.0)]).0, at(3.0));
        // Between pairs, text again.
        assert_eq!(next_token(&l, &[at(0.0), 7, at(1.0), at(1.0)]).0, 7);
    }

    #[test]
    fn a_closing_timestamp_is_later_than_the_opening_one() {
        let l = logits(&[(at(2.0), 9.0), (at(2.02), 8.0)]);
        assert_eq!(next_token(&l, &[at(2.0), 7]).0, at(2.02));
    }

    #[test]
    fn many_likely_timestamps_outweigh_one_likely_word() {
        let word = (7, 2.0);
        let l = logits(&[word, (at(1.0), 1.5), (at(1.02), 1.5), (at(1.04), 1.4)]);
        assert_eq!(next_token(&l, &[at(0.0), 8]).0, at(1.0));
        let l = logits(&[word, (at(1.0), 0.0)]);
        let (token, logprob) = next_token(&l, &[at(0.0), 8]);
        assert_eq!(token, 7);
        assert!((logprob - -0.1269).abs() < 1e-3, "{logprob}");
    }

    fn span(start: f32, end: f32, tokens: &[u32]) -> Span {
        Span {
            start,
            end,
            tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn the_next_window_starts_at_the_last_closed_segment() {
        let tokens = [at(0.0), 1, at(2.0), at(2.0), 2, at(12.0), at(12.0), 3, EOT];
        let (spans, advance) = split(&tokens, 30.0);
        assert_eq!(spans, [span(0.0, 2.0, &[1]), span(2.0, 12.0, &[2])]);
        assert_eq!(advance, 12.0);
    }

    #[test]
    fn a_window_advances_at_least_a_second_and_keeps_unclosed_text() {
        assert_eq!(split(&[at(0.0), 1, at(0.4)], 30.0).1, 1.0);
        let (spans, advance) = split(&[at(0.5), 1, 2], 20.0);
        assert_eq!(spans, [span(0.5, 20.0, &[1, 2])]);
        assert_eq!(advance, 30.0);
        assert_eq!(split(&[at(0.0), EOT], 30.0), (Vec::new(), 30.0));
    }

    #[test]
    fn times_past_the_audio_are_clamped() {
        let (spans, _) = split(&[at(1.0), 1, at(9.0)], 5.0);
        assert_eq!(spans, [span(1.0, 5.0, &[1])]);
    }

    #[test]
    fn invented_text_is_recognised() {
        let text = [1, 2, 3, 4, 5];
        assert!(!unreliable(0.1, -0.3, &text));
        assert!(unreliable(0.7, -0.3, &text));
        assert!(unreliable(0.1, -1.1, &text));
        let looped: Vec<u32> = [1, 2, 3, 4].repeat(5);
        assert!(unreliable(0.1, -0.3, &looped));
        assert!(!unreliable(0.1, -0.3, &[1, 2, 3, 4].repeat(4)));
    }

    /// Downloads `file` into the test models directory unless it is already there.
    fn fetch(file: &ModelFile) -> std::path::PathBuf {
        let dir = test_models_dir();
        let path = dir.join(file.name);
        if !is_exact(&path, file) {
            download(file, &dir, |_| {}).unwrap();
        }
        path
    }

    /// Downloads what is missing into the test models directory and loads the model.
    fn whisper_small() -> Transcriber {
        for file in &WHISPER_SMALL {
            fetch(file);
        }
        Transcriber::open(&test_models_dir()).unwrap()
    }

    #[test]
    #[ignore = "needs Whisper small (~1 GB) and a Wikimedia recording"]
    fn transcribes_spanish() {
        // "Vivir, conjugación en presente de indicativo", CC BY 3.0, Wikimedia Commons.
        let recording = ModelFile {
            name: "whisper-test-vivir.ogg",
            url: "https://upload.wikimedia.org/wikipedia/commons/9/92/Vivir_Conjugaci%C3%B3n_en_presente_de_indicativo.ogg",
            size: 105_058,
            sha256: "5803eafdd58066b83fd0ce901890599635dc0b1d811adcea4c5eccd87eedb161",
        };
        let mut transcriber = whisper_small();
        let bytes = std::fs::read(fetch(&recording)).unwrap();
        let pcm = read_audio(bytes, Some("ogg")).unwrap();
        let started = std::time::Instant::now();
        let transcript = transcriber.run(&pcm, &|_| true).unwrap();
        println!(
            "{:.1} s of audio in {:.1} s, language {}",
            pcm.len() as f32 / SAMPLE_RATE as f32,
            started.elapsed().as_secs_f32(),
            transcript.language
        );
        for s in &transcript.segments {
            println!("[{:.2} - {:.2}] {}", s.start, s.end, s.text);
        }
        println!("skipped: {:?}", transcript.skipped);
        assert_eq!(transcript.language, "es");
        let text: String = transcript
            .segments
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert!(text.to_lowercase().contains("vivimos"), "{text}");
    }

    #[test]
    #[ignore = "needs Whisper small (~1 GB)"]
    fn silence_and_noise_give_no_text() {
        let mut transcriber = whisper_small();
        let samples = 35 * SAMPLE_RATE as usize;
        // Uniform noise from a fixed xorshift sequence.
        let mut state = 0x2545_f491u32;
        let noise: Vec<f32> = (0..samples)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32 - 0.5) * 0.02
            })
            .collect();
        for (name, pcm) in [("silence", vec![0.0; samples]), ("noise", noise)] {
            let transcript = transcriber.run(&pcm, &|_| true).unwrap();
            let text: Vec<&str> = transcript
                .segments
                .iter()
                .map(|s| s.text.as_str())
                .collect();
            println!("{name}: {text:?}, skipped {:?}", transcript.skipped);
            assert!(text.is_empty(), "{name}: {text:?}");
            assert!(!transcript.skipped.is_empty(), "{name}");
        }
    }
}
