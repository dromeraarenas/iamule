//! Test helpers: a loopback HTTP file server that speaks `Range`, and a tiny GGUF.

use std::io::{BufRead, BufReader, Cursor, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};

/// How the server misbehaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Honours `Range` (206 + `Content-Range`); no `Range` gets 200 and the whole body.
    Normal,
    /// Ignores `Range`: 200 and the whole body, sent slowly.
    IgnoreRange,
    /// Flips the last byte of every body.
    Corrupt,
    /// Announces the full body, sends half and drops the connection.
    CutHalf,
    /// The first connection sends half its body and then goes silent without closing,
    /// for longer than the short idle timeout of the tests; the next ones are `Normal`.
    StallFirst,
    /// The first request gets a 503; the next ones are `Normal`.
    BusyFirst,
    /// Every request gets a 404.
    Gone,
}

pub struct Server {
    pub url: String,
    /// The start of the range of every request (0 without a `Range`).
    pub starts: Receiver<u64>,
    /// Bytes written to clients (heads and bodies).
    pub sent: Arc<AtomicU64>,
    mode: Arc<Mutex<Mode>>,
    held: Arc<Held>,
}

/// Whether requests wait before they are answered (`Server::hold`).
#[derive(Default)]
struct Held {
    on: Mutex<bool>,
    released: Condvar,
}

impl Held {
    fn wait(&self) {
        let on = self.on.lock().unwrap();
        drop(self.released.wait_while(on, |on| *on).unwrap());
    }
}

impl Server {
    pub fn start(body: Vec<u8>) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        let (tx, starts) = mpsc::channel();
        let sent = Arc::new(AtomicU64::new(0));
        let mode = Arc::new(Mutex::new(Mode::Normal));
        let held = Arc::new(Held::default());
        let body = Arc::new(body);
        {
            let (sent, mode, held) = (sent.clone(), mode.clone(), held.clone());
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(stream) = stream else { continue };
                    let (body, tx, sent) = (body.clone(), tx.clone(), sent.clone());
                    let mode = {
                        let mut m = mode.lock().unwrap();
                        let now = *m;
                        if matches!(now, Mode::StallFirst | Mode::BusyFirst) {
                            *m = Mode::Normal;
                        }
                        now
                    };
                    let held = held.clone();
                    std::thread::spawn(move || {
                        let _ = handle(stream, &body, mode, &tx, &sent, &held);
                    });
                }
            });
        }
        Server {
            url,
            starts,
            sent,
            mode,
            held,
        }
    }

    /// Requests from now on are counted (`starts`) but not answered until `release`.
    pub fn hold(&self) {
        *self.held.on.lock().unwrap() = true;
    }

    /// Answers the requests held, and those to come.
    pub fn release(&self) {
        *self.held.on.lock().unwrap() = false;
        self.held.released.notify_all();
    }

    /// `release`, for a thread of its own (the server itself cannot be shared).
    pub fn releaser(&self) -> impl Fn() + Send + 'static {
        let held = self.held.clone();
        move || {
            *held.on.lock().unwrap() = false;
            held.released.notify_all();
        }
    }

    pub fn set_mode(&self, mode: Mode) {
        *self.mode.lock().unwrap() = mode;
    }

    pub fn sent(&self) -> u64 {
        self.sent.load(Ordering::SeqCst)
    }
}

fn handle(
    mut stream: TcpStream,
    body: &[u8],
    mode: Mode,
    starts: &mpsc::Sender<u64>,
    sent: &AtomicU64,
    held: &Held,
) -> std::io::Result<()> {
    let mut range: Option<(u64, Option<u64>)> = None;
    let mut lines = BufReader::new(stream.try_clone()?).lines();
    while let Some(Ok(line)) = lines.next() {
        if line.is_empty() {
            break;
        }
        if let Some(spec) = line.to_lowercase().strip_prefix("range: bytes=") {
            let (a, b) = spec.split_once('-').unwrap();
            range = Some((a.parse().unwrap(), b.parse().ok()));
        }
    }
    let _ = starts.send(range.map_or(0, |r| r.0));
    held.wait();
    if mode == Mode::BusyFirst {
        let head =
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        sent.fetch_add(head.len() as u64, Ordering::SeqCst);
        return stream.write_all(head.as_bytes());
    }
    if mode == Mode::Gone {
        let head = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        sent.fetch_add(head.len() as u64, Ordering::SeqCst);
        return stream.write_all(head.as_bytes());
    }
    let total = body.len() as u64;
    let (status, slice, content_range) = match range {
        Some((a, b)) if mode != Mode::IgnoreRange => {
            let end = b.map_or(total - 1, |b| b.min(total - 1));
            (
                "206 Partial Content",
                &body[a as usize..=end as usize],
                format!("Content-Range: bytes {a}-{end}/{total}\r\n"),
            )
        }
        _ => ("200 OK", body, String::new()),
    };
    let head = format!(
        "HTTP/1.1 {status}\r\n{content_range}Content-Length: {}\r\nConnection: close\r\n\r\n",
        slice.len()
    );
    stream.write_all(head.as_bytes())?;
    sent.fetch_add(head.len() as u64, Ordering::SeqCst);
    match mode {
        Mode::IgnoreRange => {
            // Send a little, then wait up to a second for the client to hang up. A client
            // that gives up closes the connection and nothing more is sent; one that
            // keeps waiting for the body gets all of it, unthrottled, after the second.
            let (first, rest) = slice.split_at(slice.len().min(16 * 1024));
            stream.write_all(first)?;
            sent.fetch_add(first.len() as u64, Ordering::SeqCst);
            stream.set_read_timeout(Some(Duration::from_secs(1)))?;
            let mut probe = [0u8; 1];
            match std::io::Read::read(&mut stream, &mut probe) {
                Ok(0) => return Ok(()),
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(_) => return Ok(()),
                Ok(_) => {}
            }
            for chunk in rest.chunks(64 * 1024) {
                stream.write_all(chunk)?;
                sent.fetch_add(chunk.len() as u64, Ordering::SeqCst);
            }
        }
        Mode::Corrupt => {
            let mut bad = slice.to_vec();
            if let Some(last) = bad.last_mut() {
                *last ^= 1;
            }
            stream.write_all(&bad)?;
            sent.fetch_add(bad.len() as u64, Ordering::SeqCst);
        }
        Mode::CutHalf => {
            let half = &slice[..slice.len() / 2];
            stream.write_all(half)?;
            stream.flush()?;
            sent.fetch_add(half.len() as u64, Ordering::SeqCst);
        }
        Mode::BusyFirst | Mode::Gone => unreachable!(),
        Mode::StallFirst => {
            let half = &slice[..slice.len() / 2];
            stream.write_all(half)?;
            stream.flush()?;
            sent.fetch_add(half.len() as u64, Ordering::SeqCst);
            std::thread::sleep(Duration::from_secs(6));
        }
        Mode::Normal => {
            stream.write_all(slice)?;
            sent.fetch_add(slice.len() as u64, Ordering::SeqCst);
        }
    }
    stream.flush()
}

fn q8(shape: &[usize], seed: usize) -> QTensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 7.0)
        .collect();
    let t = Tensor::from_vec(data, shape.to_vec(), &Device::Cpu).unwrap();
    QTensor::quantize(&t, GgmlDType::Q8_0).unwrap()
}

/// A tiny MoE GGUF: ends, 2 layers of (trunk + 4 experts).
pub fn synthetic_gguf() -> Vec<u8> {
    let mut v: Vec<(String, QTensor)> = vec![("token_embd.weight".into(), q8(&[16, 64], 1))];
    for l in 0..2usize {
        v.push((format!("blk.{l}.attn_q.weight"), q8(&[8, 64], 10 + l)));
        for (i, n) in ["gate", "up", "down"].iter().enumerate() {
            v.push((
                format!("blk.{l}.ffn_{n}_exps.weight"),
                q8(&[4, 8, 64], 100 + l * 3 + i),
            ));
        }
    }
    let refs: Vec<(&str, &QTensor)> = v.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut buf = Cursor::new(Vec::new());
    candle_core::quantized::gguf_file::write(&mut buf, &[], &refs).unwrap();
    buf.into_inner()
}
