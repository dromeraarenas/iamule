//! What a node holds, and how it tells its peers.
//!
//! Holdings travel over `/iamule/holdings/0.13.1`, a request/response protocol:
//! the request is a `u64` little-endian sequence number followed by the UTF-8
//! text of [`Holdings::encode`] (empty when the node holds nothing), the
//! response is an empty acknowledgement. The sequence number grows with every
//! change a node announces: requests can travel over different connections
//! and arrive out of order, and a receiver ignores any message that is not
//! newer than the one it holds. Identify only
//! tells a peer that this is an IAMule node.
//!
//! ```text
//! Qwen3-30B-A3B-Q4_K_M:t0..12x0..128;h12..24x64..128;T12..14x0..128
//!                      ^trunk, layers 0..12, experts 0..128
//!                                    ^helper (no trunk), layers 12..24, experts 64..128
//!                                                      ^being taken: not served yet
//! ```
//!
//! A last `s1234` says the node runs one layer on one position in 1234 microseconds.
//!
//! A `d25..47` says the node runs whole layers 25..47 reading them from disk on
//! every call, and a `z1800000` that one such layer on one position takes it
//! 1800000 microseconds. A `D25..47` is a disk tramo it is taking. A node runs at
//! most three disk tramos, one token each, in order (`M:t23..26x0..64;d22..23;d26..47`):
//! one right before its trunk, one right after, and one detached from it.
//!
//! A last `o85` says the node offers the network to hold 85 units of [`OFFER_UNIT`]
//! of pieces, and an `a7` which rungs of the model ladder it accepts (bit i,
//! rung i). A node that holds nothing still announces its offer (`M:o85;a7`).
//! One still listening to the network before it chooses a model announces its
//! offer under no model (`:o85;a7`): it offers memory but votes for no model.
//!
//! An `r37` says the node can give 37 units of [`OFFER_UNIT`] of real RAM,
//! whether or not it offers memory to the ladder. Like the offer, it may travel
//! under no model (`:r37`).
//!
//! A `w31` says which rungs it would serve if its owner said yes, when they are more
//! than the `a` ones.
//!
//! A `v1` says the node reads images, for the model it serves.
//!
//! A node that fetches the next model of the ladder while it serves its own says so
//! with `p2` (the rung it prepares) and, after it, the tramos it will hold of it,
//! each written as above after an `N` while they are fetched (`Nt0..18x0..0;Nd18..20`)
//! and after an `n` once they are all on its disk. None of them is served.
//!
//! A part starting with a letter the reader does not know is skipped, so that marks
//! can be added without breaking the network; a known one badly written makes the
//! whole announcement garbage.
//!
//! A capital letter marks a tramo the node is still downloading or loading. It
//! serves none of it yet; saying so lets nodes that choose at the same time
//! pick different pieces.

use std::io;
use std::ops::Range;

use futures::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use libp2p::StreamProtocol;
use libp2p::request_response;

pub const HOLDINGS_PROTOCOL: StreamProtocol = StreamProtocol::new("/iamule/holdings/0.13.1");

/// Holdings are a short line of text; anything bigger is garbage.
const MAX_HOLDINGS_BYTES: usize = 64 * 1024;
const SEQ_BYTES: usize = 8;
/// Disk tramos a node runs at most: one right before its trunk, one right after, and
/// one detached from it.
pub const MAX_DISK_TRAMOS: usize = 3;
/// Served, taken and next tramos a node announces at most: a reader expands each one
/// into its layers and experts.
const MAX_TRAMOS: usize = 256;
/// Bytes a model name heard from a node has at most.
const MAX_NAME_BYTES: usize = 200;
/// The unit of [`Holdings::offer`]: 100 MB of piece bytes (what the pieces take on
/// disk, whatever factor they take once loaded in RAM or on a GPU).
pub const OFFER_UNIT: u64 = 100 << 20;
/// `disk_micros` of a node that cannot run disk layers at all. `z4294967295` is
/// valid text for a 0.11.0 node, which reads it as a speed but never uses it while
/// `disk` is empty. That keeps announcements compatible across versions.
pub const NO_DISK_MICROS: u32 = u32::MAX;

/// A run of layers a node holds. `trunk` says the node also has the attention
/// and shared weights of those layers; `experts` are the experts it holds for
/// them (empty in a dense model).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tramo {
    pub layers: Range<u32>,
    pub trunk: bool,
    pub experts: Range<u32>,
}

/// What a node is to hold of the model it serves next, fetched while it serves the
/// one of its [`Holdings`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Next {
    /// The rung of the model ladder.
    pub rung: u8,
    pub tramos: Vec<Tramo>,
    pub disk: Vec<Range<u32>>,
    /// Whether everything of them is on its disk.
    pub ready: bool,
}

/// Everything a node holds of one model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Holdings {
    /// Name of the model; nodes holding the same model can work together.
    pub model: String,
    /// What the node serves.
    pub tramos: Vec<Tramo>,
    /// What it is taking and does not serve yet (everything it will hold once
    /// done, or nothing when it is not taking anything).
    pub taking: Vec<Tramo>,
    /// How long the node takes to run one layer of its trunk on one position, in
    /// microseconds, as it measured itself; 0 if it has not. A GPU and a slow CPU
    /// are far apart, and clients send the layers through the faster nodes.
    pub layer_micros: u32,
    /// Whole layers the node runs reading them from disk on every call: at most
    /// [`MAX_DISK_TRAMOS`] runs (one right before its trunk, one right after, one
    /// detached from it), sorted, apart (two that touch are one).
    pub disk: Vec<Range<u32>>,
    /// The disk tramos it is taking and does not serve yet, likewise.
    pub disk_taking: Vec<Range<u32>>,
    /// Its time per disk layer and position, in microseconds, measured on real
    /// calls; 0 if not yet.
    pub disk_micros: u32,
    /// The piece bytes the node offers to hold, in units of [`OFFER_UNIT`]; 0 = none.
    /// A node that chooses its model from the ladder offers under no model (`model`
    /// empty) until it has chosen, so that it does not vote for the model it started
    /// with.
    pub offer: u32,
    /// The RAM the node can give, in units of [`OFFER_UNIT`] of real bytes (not of
    /// pieces on disk); 0 = it does not say. Like `offer`, it may come without a model.
    pub ram: u32,
    /// Rungs of the model ladder the node accepts (bit i = rung i); 0 = only `model`.
    pub accepts: u8,
    /// Rungs it would serve once its owner said yes, if more than `accepts`; 0 = no
    /// more, or it does not say (a 0.12.x node).
    pub would: u8,
    /// Whether it reads images, for the model it serves (`v1`).
    pub vision: bool,
    /// What it prepares to serve next, if it is changing models.
    pub next: Option<Next>,
}

impl Holdings {
    /// Whether it serves some tramo, in RAM or on disk.
    pub fn serves(&self) -> bool {
        !self.tramos.is_empty() || !self.disk.is_empty()
    }

    /// What the node holds or is about to: `tramos` and `taking` together, as
    /// holdings that serve all of it. For nodes deciding what to take.
    pub fn with_taking(&self) -> Holdings {
        let mut tramos = self.tramos.clone();
        tramos.extend(self.taking.iter().cloned());
        Holdings {
            model: self.model.clone(),
            tramos,
            taking: Vec::new(),
            layer_micros: self.layer_micros,
            disk: join_disk(&self.disk, &self.disk_taking),
            disk_taking: Vec::new(),
            disk_micros: self.disk_micros,
            offer: self.offer,
            ram: self.ram,
            accepts: self.accepts,
            would: self.would,
            vision: self.vision,
            next: self.next.clone(),
        }
    }

    /// The rungs it accepts, those it would take a yes for included.
    pub fn after_yes(&self) -> u8 {
        self.accepts | self.would
    }

    /// Whether this node says it cannot run any layer from disk. The mark only means
    /// that when no disk tramo is served or being taken, so a measured speed can never
    /// be mistaken for it.
    pub fn cannot_run_disk(&self) -> bool {
        self.disk.is_empty() && self.disk_taking.is_empty() && self.disk_micros == NO_DISK_MICROS
    }

    /// Says this node cannot run any layer from disk (see [`Self::cannot_run_disk`]).
    pub fn mark_no_disk(&mut self) {
        self.disk.clear();
        self.disk_taking.clear();
        self.disk_micros = NO_DISK_MICROS;
    }

    /// The text of [`HOLDINGS_PROTOCOL`] and of the gateway.
    pub fn encode(&self) -> String {
        let served = self.tramos.iter().map(|t| (t, false));
        let taking = self.taking.iter().map(|t| (t, true));
        let next = self.next.iter().flat_map(|n| &n.tramos);
        // Each with what goes before it: nothing for what is held or taken.
        let mark = match &self.next {
            Some(next) if next.ready => "n",
            _ => "N",
        };
        let mut fit: Vec<(&Tramo, bool, &str)> = (served.chain(taking))
            .map(|(t, taking)| (t, taking, ""))
            .chain(next.map(|t| (t, false, mark)))
            .collect();
        // Over the limit the last helper tramos are left out, never a trunk:
        // a node that says less is still heard.
        let mut over = fit.len().saturating_sub(MAX_TRAMOS);
        for i in (0..fit.len()).rev() {
            if over > 0 && !fit[i].0.trunk {
                fit.remove(i);
                over -= 1;
            }
        }
        let next_tramos = fit.split_off(fit.iter().take_while(|f| f.2.is_empty()).count());
        let written = |(t, taking, mark): (&Tramo, bool, &str)| {
            let kind = if t.trunk { 't' } else { 'h' };
            format!(
                "{mark}{}{}..{}x{}..{}",
                if taking {
                    kind.to_ascii_uppercase()
                } else {
                    kind
                },
                t.layers.start,
                t.layers.end,
                t.experts.start,
                t.experts.end
            )
        };
        let mut tramos: Vec<String> = fit.into_iter().map(written).collect();
        if self.layer_micros > 0 {
            tramos.push(format!("s{}", self.layer_micros));
        }
        let disk = self.disk.iter().map(|r| ('d', r));
        let disk_taking = self.disk_taking.iter().map(|r| ('D', r));
        tramos.extend(
            disk.chain(disk_taking)
                .map(|(kind, r)| format!("{kind}{}..{}", r.start, r.end)),
        );
        if self.disk_micros > 0 {
            tramos.push(format!("z{}", self.disk_micros));
        }
        if self.offer > 0 {
            tramos.push(format!("o{}", self.offer));
        }
        if self.ram > 0 {
            tramos.push(format!("r{}", self.ram));
        }
        if self.accepts > 0 {
            tramos.push(format!("a{}", self.accepts));
        }
        if self.would > 0 {
            tramos.push(format!("w{}", self.would));
        }
        if self.vision {
            tramos.push("v1".into());
        }
        if let Some(next) = &self.next {
            tramos.push(format!("p{}", next.rung));
            tramos.extend(next_tramos.into_iter().map(written));
            let disk = next.disk.iter();
            tramos.extend(disk.map(|r| format!("{mark}d{}..{}", r.start, r.end)));
        }
        format!("{}:{}", self.model, tramos.join(";"))
    }

    /// `None` for anything that is not the text of the holdings protocol.
    pub fn decode(s: &str) -> Option<Self> {
        // The model name may hold ':'; the tramos never do.
        let (model, tramos) = s.rsplit_once(':')?;
        // The name is shown as the peer wrote it; no real one is this long or has these.
        let reorders = |c| matches!(c, '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
        if model.len() > MAX_NAME_BYTES || model.contains(|c: char| c.is_control() || reorders(c)) {
            return None;
        }
        let mut holdings = Self {
            model: model.to_string(),
            tramos: Vec::new(),
            taking: Vec::new(),
            layer_micros: 0,
            disk: Vec::new(),
            disk_taking: Vec::new(),
            disk_micros: 0,
            offer: 0,
            ram: 0,
            accepts: 0,
            would: 0,
            vision: false,
            next: None,
        };
        // What it prepares, gathered apart: its `p` may come after its tramos.
        let mut rung = None;
        let mut next = Next::default();
        let mut marked = None;
        if !tramos.is_empty() {
            for part in tramos.split(';') {
                if let Some(micros) = part.strip_prefix('s') {
                    holdings.layer_micros = micros.parse().ok().filter(|m| *m > 0)?;
                    continue;
                }
                if let Some(micros) = part.strip_prefix('z') {
                    holdings.disk_micros = micros.parse().ok().filter(|m| *m > 0)?;
                    continue;
                }
                if let Some(units) = part.strip_prefix('o') {
                    holdings.offer = units.parse().ok().filter(|u| *u > 0)?;
                    continue;
                }
                if let Some(units) = part.strip_prefix('r') {
                    holdings.ram = units.parse().ok().filter(|u| *u > 0)?;
                    continue;
                }
                if let Some(mask) = part.strip_prefix('a') {
                    holdings.accepts = mask.parse().ok().filter(|m| *m > 0)?;
                    continue;
                }
                if let Some(mask) = part.strip_prefix('w') {
                    holdings.would = mask.parse().ok().filter(|m| *m > 0)?;
                    continue;
                }
                if let Some(version) = part.strip_prefix('v') {
                    if version != "1" {
                        return None;
                    }
                    holdings.vision = true;
                    continue;
                }
                if let Some(layers) = part.strip_prefix('d') {
                    holdings.disk.push(decode_disk(layers)?);
                    continue;
                }
                if let Some(layers) = part.strip_prefix('D') {
                    holdings.disk_taking.push(decode_disk(layers)?);
                    continue;
                }
                if let Some(i) = part.strip_prefix('p') {
                    rung = Some(i.parse().ok().filter(|i| *i < 8)?);
                    continue;
                }
                if let Some(rest) = part.strip_prefix(['n', 'N']) {
                    let ready = part.starts_with('n');
                    // All fetched or all being fetched.
                    if marked.replace(ready).is_some_and(|other| other != ready) {
                        return None;
                    }
                    if let Some(layers) = rest.strip_prefix('d') {
                        next.disk.push(decode_disk(layers)?);
                    } else {
                        let (tramo, taking) = decode_tramo(rest)?;
                        if taking {
                            return None;
                        }
                        next.tramos.push(tramo);
                    }
                    continue;
                }
                let first = part.chars().next()?;
                if first.is_ascii_alphabetic() && !matches!(first, 't' | 'h' | 'T' | 'H') {
                    continue;
                }
                let (tramo, taking) = decode_tramo(part)?;
                if taking {
                    holdings.taking.push(tramo);
                } else {
                    holdings.tramos.push(tramo);
                }
            }
        }
        if marked.is_some() && rung.is_none() {
            return None;
        }
        holdings.next = rung.map(|rung| Next {
            rung,
            ready: marked == Some(true),
            ..next
        });
        // Only an offer goes under no model: nothing held, nor taken.
        let unnamed_fits = !holdings.model.is_empty()
            || ((holdings.offer > 0 || holdings.ram > 0)
                && holdings.tramos.is_empty()
                && holdings.taking.is_empty()
                && holdings.disk.is_empty()
                && holdings.disk_taking.is_empty()
                && holdings.next.is_none());
        let next = holdings.next.as_ref();
        let tramos_fit = holdings.tramos.len()
            + holdings.taking.len()
            + next.map_or(0, |next| next.tramos.len())
            <= MAX_TRAMOS;
        (unnamed_fits
            && tramos_fit
            && disk_tramos_fit(&holdings.disk)
            && disk_tramos_fit(&holdings.disk_taking)
            && next.is_none_or(|next| disk_tramos_fit(&next.disk)))
        .then_some(holdings)
    }
}

/// One range of whole layers, never empty.
fn decode_disk(s: &str) -> Option<Range<u32>> {
    decode_range(s).filter(|r| r.start < r.end)
}

/// Whether `tramos` are at most [`MAX_DISK_TRAMOS`], sorted and apart: two that touch or overlap would be one run.
fn disk_tramos_fit(tramos: &[Range<u32>]) -> bool {
    tramos.len() <= MAX_DISK_TRAMOS && tramos.windows(2).all(|w| w[0].end < w[1].start)
}

/// What the node runs from disk once it took `taking`: each tramo taken, joined with
/// the served ones it touches or overlaps (a served one it does not is what the node
/// leaves); just `disk` when it takes none.
fn join_disk(disk: &[Range<u32>], taking: &[Range<u32>]) -> Vec<Range<u32>> {
    if taking.is_empty() {
        return disk.to_vec();
    }
    let touch = |a: &Range<u32>, b: &Range<u32>| a.start <= b.end && b.start <= a.end;
    let mut joined: Vec<Range<u32>> = Vec::new();
    for t in taking {
        let run = (disk.iter().filter(|d| touch(d, t))).fold(t.clone(), |run, d| {
            run.start.min(d.start)..run.end.max(d.end)
        });
        // Two taken tramos that joined the same served one become one.
        match joined.last_mut() {
            Some(last) if touch(last, &run) => last.end = last.end.max(run.end),
            _ => joined.push(run),
        }
    }
    joined
}

/// A tramo, and whether it is being taken rather than served.
fn decode_tramo(s: &str) -> Option<(Tramo, bool)> {
    let kind = s.chars().next()?;
    let trunk = match kind.to_ascii_lowercase() {
        't' => true,
        'h' => false,
        _ => return None,
    };
    let (layers, experts) = s[1..].split_once('x')?;
    let layers = decode_range(layers)?;
    let experts = decode_range(experts)?;
    (layers.start < layers.end).then_some((
        Tramo {
            layers,
            trunk,
            experts,
        },
        kind.is_ascii_uppercase(),
    ))
}

fn decode_range(s: &str) -> Option<Range<u32>> {
    let (start, end) = s.split_once("..")?;
    let range = start.parse().ok()?..end.parse().ok()?;
    (range.start <= range.end).then_some(range)
}

/// An announcement. `holdings` is `None` when the node holds nothing; `seq` is
/// the sender's counter, higher for a later announcement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HoldingsMessage {
    pub seq: u64,
    pub holdings: Option<Holdings>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct HoldingsCodec;

impl request_response::Codec for HoldingsCodec {
    type Protocol = StreamProtocol;
    type Request = HoldingsMessage;
    type Response = ();

    async fn read_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
    ) -> io::Result<HoldingsMessage>
    where
        T: AsyncRead + Unpin + Send,
    {
        let mut buf = Vec::new();
        io.take((SEQ_BYTES + MAX_HOLDINGS_BYTES) as u64 + 1)
            .read_to_end(&mut buf)
            .await?;
        if buf.len() > SEQ_BYTES + MAX_HOLDINGS_BYTES {
            return Err(invalid("holdings message exceeds the limit"));
        }
        let (seq, text) = buf
            .split_first_chunk::<SEQ_BYTES>()
            .ok_or_else(|| invalid("holdings message has no sequence number"))?;
        let seq = u64::from_le_bytes(*seq);
        let text = std::str::from_utf8(text).map_err(|_| invalid("holdings are not UTF-8"))?;
        let holdings = if text.is_empty() {
            None
        } else {
            Some(Holdings::decode(text).ok_or_else(|| invalid("malformed holdings"))?)
        };
        Ok(HoldingsMessage { seq, holdings })
    }

    async fn read_response<T>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<()>
    where
        T: AsyncRead + Unpin + Send,
    {
        let mut buf = Vec::new();
        io.take(16).read_to_end(&mut buf).await?;
        Ok(())
    }

    async fn write_request<T>(
        &mut self,
        _: &StreamProtocol,
        io: &mut T,
        req: HoldingsMessage,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let text = req.holdings.map(|h| h.encode()).unwrap_or_default();
        if text.len() > MAX_HOLDINGS_BYTES {
            return Err(invalid("holdings exceed the message limit"));
        }
        io.write_all(&req.seq.to_le_bytes()).await?;
        io.write_all(text.as_bytes()).await?;
        io.close().await
    }

    async fn write_response<T>(&mut self, _: &StreamProtocol, io: &mut T, _: ()) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        io.close().await
    }
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[cfg(test)]
// Disk tramos are lists of layer ranges, often of one.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;
    use libp2p::request_response::Codec;

    fn tramo(layers: Range<u32>, trunk: bool, experts: Range<u32>) -> Tramo {
        Tramo {
            layers,
            trunk,
            experts,
        }
    }

    #[test]
    fn a_node_says_it_reads_images() {
        let mut h = Holdings {
            model: "m".into(),
            tramos: vec![tramo(0..36, true, 0..0)],
            accepts: 3,
            ..Default::default()
        };
        let plain = "m:t0..36x0..0;a3";
        assert_eq!(h.encode(), plain);
        h.vision = true;
        assert_eq!(h.encode(), format!("{plain};v1"));
        assert_eq!(Holdings::decode(&h.encode()), Some(h));
        for bad in ["v0", "v2", "v", "v11"] {
            assert_eq!(Holdings::decode(&format!("{plain};{bad}")), None, "{bad}");
        }
    }

    #[test]
    fn holdings_roundtrip() {
        let cases = [
            // Dense model: one trunk tramo, no experts.
            Holdings {
                model: "Qwen3-4B-Q4_K_M".into(),
                tramos: vec![tramo(0..36, true, 0..0)],
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            },
            // A helper with experts only.
            Holdings {
                model: "Qwen3-30B-A3B-Q4_K_M".into(),
                tramos: vec![tramo(12..24, false, 64..128)],
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            },
            // Several tramos, and a model name with ':' in it.
            Holdings {
                model: "Qwen3 Q4:K_M".into(),
                tramos: vec![tramo(0..12, true, 0..128), tramo(12..24, false, 64..128)],
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            },
            Holdings {
                model: "m".into(),
                tramos: vec![],
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            },
        ];
        for h in cases {
            assert_eq!(Holdings::decode(&h.encode()), Some(h));
        }
        // What a node is taking travels next to what it serves, and alone.
        let taking = Holdings {
            model: "m.gguf".into(),
            tramos: vec![tramo(0..12, true, 0..128)],
            taking: vec![tramo(0..14, true, 0..128), tramo(20..24, false, 0..64)],
            layer_micros: 0,
            ..Default::default()
        };
        assert_eq!(
            taking.encode(),
            "m.gguf:t0..12x0..128;T0..14x0..128;H20..24x0..64"
        );
        let only = Holdings {
            tramos: Vec::new(),
            ..taking.clone()
        };
        let timed = Holdings {
            layer_micros: 420,
            ..taking.clone()
        };
        assert_eq!(
            timed.encode(),
            "m.gguf:t0..12x0..128;T0..14x0..128;H20..24x0..64;s420"
        );
        assert_eq!(Holdings::decode("m.gguf:s0"), None);
        for h in [taking.clone(), only, timed] {
            assert_eq!(Holdings::decode(&h.encode()), Some(h));
        }
        assert_eq!(
            Holdings {
                model: "Qwen3-30B-A3B-Q4_K_M".into(),
                tramos: vec![tramo(0..12, true, 0..128), tramo(12..24, false, 64..128)],
                taking: Vec::new(),
                layer_micros: 0,
                ..Default::default()
            }
            .encode(),
            "Qwen3-30B-A3B-Q4_K_M:t0..12x0..128;h12..24x64..128"
        );
    }

    /// A node still listening offers its memory under no model, and nothing else.
    #[test]
    fn an_offer_goes_under_no_model_alone() {
        let listening = Holdings {
            offer: 85,
            accepts: 7,
            ..Default::default()
        };
        assert_eq!(listening.encode(), ":o85;a7");
        assert_eq!(Holdings::decode(":o85;a7"), Some(listening));
        for text in [":", ":a7", ":t0..12x0..0;o85", ":d0..2;o85", ":D0..2;o85"] {
            assert_eq!(Holdings::decode(text), None, "{text}");
        }
    }

    #[test]
    fn ram_round_trips() {
        let with_ram = Holdings {
            model: "M".into(),
            tramos: vec![tramo(0..4, true, 0..8)],
            ram: 37,
            accepts: 3,
            ..Default::default()
        };
        assert_eq!(with_ram.encode(), "M:t0..4x0..8;r37;a3");
        assert_eq!(Holdings::decode(&with_ram.encode()), Some(with_ram.clone()));
        assert_eq!(with_ram.with_taking().ram, 37);
        let unnamed = Holdings {
            ram: 37,
            offer: 85,
            ..Default::default()
        };
        assert_eq!(Holdings::decode(&unnamed.encode()), Some(unnamed));
        let only_ram = Holdings {
            ram: 37,
            ..Default::default()
        };
        assert_eq!(only_ram.encode(), ":r37");
        assert_eq!(Holdings::decode(":r37"), Some(only_ram));
        assert_eq!(Holdings::decode(":"), None, "nothing at all is no holdings");
        assert_eq!(Holdings::decode(":d0..2;r37"), None);
        assert_eq!(Holdings::decode("M:r0"), None);
        assert_eq!(Holdings::decode("M:rx"), None);
    }

    #[test]
    fn a_disk_tramo_goes_round_the_text() {
        let text = "M:t14..25x0..64;d25..47;z1800000";
        let h = Holdings {
            model: "M".into(),
            tramos: vec![tramo(14..25, true, 0..64)],
            disk: vec![25..47],
            disk_micros: 1_800_000,
            ..Default::default()
        };
        assert_eq!(h.encode(), text);
        assert_eq!(Holdings::decode(text), Some(h));
    }

    /// A node that cannot run disk layers says so in text an older node still reads.
    #[test]
    fn no_disk_goes_round_the_text() {
        let h = Holdings {
            model: "M".into(),
            tramos: vec![tramo(0..4, true, 0..0)],
            disk_micros: NO_DISK_MICROS,
            ..Default::default()
        };
        assert_eq!(h.encode(), "M:t0..4x0..0;z4294967295");
        assert_eq!(Holdings::decode(&h.encode()), Some(h.clone()));
        assert!(h.cannot_run_disk());
        assert!(h.with_taking().cannot_run_disk());
    }

    /// A measured speed, or a disk tramo, never means incapacity.
    #[test]
    fn only_a_mark_without_disk_means_no_disk() {
        let measured = Holdings {
            model: "M".into(),
            disk_micros: 1_800_000,
            ..Default::default()
        };
        assert!(!measured.cannot_run_disk());
        let running = Holdings {
            disk: vec![25..47],
            ..measured.clone()
        };
        assert!(!running.cannot_run_disk());
        let taking = Holdings {
            disk_taking: vec![25..47],
            ..measured
        };
        assert!(!taking.cannot_run_disk());
    }

    /// A node with gaps on both sides of its trunk runs a disk tramo on each side.
    #[test]
    fn two_disk_tramos_go_round_the_text() {
        let text = "M:t23..26x0..64;d22..23;d26..47;D0..5;D47..48;z1800000";
        let h = Holdings {
            model: "M".into(),
            tramos: vec![tramo(23..26, true, 0..64)],
            disk: vec![22..23, 26..47],
            disk_taking: vec![0..5, 47..48],
            disk_micros: 1_800_000,
            ..Default::default()
        };
        assert_eq!(h.encode(), text);
        assert_eq!(Holdings::decode(text), Some(h));
    }

    /// Before the trunk, after it, and one detached from it further on.
    #[test]
    fn three_disk_tramos_go_round_the_text() {
        let text = "M:t23..26x0..64;d22..23;d26..30;d40..47;z1800000";
        let h = Holdings {
            model: "M".into(),
            tramos: vec![tramo(23..26, true, 0..64)],
            disk: vec![22..23, 26..30, 40..47],
            disk_micros: 1_800_000,
            ..Default::default()
        };
        assert_eq!(h.encode(), text);
        assert_eq!(Holdings::decode(text), Some(h));
    }

    #[test]
    fn more_than_three_or_overlapping_disk_tramos_are_rejected() {
        for s in [
            "M:d0..1;d2..3;d4..5;d6..7",
            "M:D0..1;D2..3;D4..5;D6..7",
            "M:d0..5;d4..9",
            "M:d10..20;d0..5",
            "M:D10..20;D0..5",
            // Touching: one run, said as two.
            "M:d0..5;d5..9",
        ] {
            assert_eq!(Holdings::decode(s), None, "{s:?}");
        }
    }

    #[test]
    fn a_disk_tramo_being_taken_is_capital() {
        let h = Holdings::decode("M:D25..47").unwrap();
        assert_eq!(h.disk_taking, vec![25..47]);
        assert!(h.disk.is_empty());
        assert_eq!(h.encode(), "M:D25..47");
    }

    #[test]
    fn text_without_disk_decodes_as_before() {
        let h = Holdings::decode("m:t0..12x0..128;H20..24x0..64;s420").unwrap();
        assert_eq!((h.disk, h.disk_taking, h.disk_micros), (vec![], vec![], 0));
    }

    #[test]
    fn a_name_too_long_or_that_reorders_text_is_rejected() {
        let marks = ('\u{200e}'..='\u{200f}')
            .chain('\u{202a}'..='\u{202e}')
            .chain('\u{2066}'..='\u{2069}');
        for mark in marks {
            assert_eq!(
                Holdings::decode(&format!("a{mark}b:t0..1x0..0")),
                None,
                "{mark:?}"
            );
        }
        let long = "x".repeat(201);
        assert_eq!(Holdings::decode(&format!("{long}:t0..1x0..0")), None);
        for name in [
            "Qwen3-30B-A3B-Q4_K_M.gguf",
            "Mi modelo (v2) ñ 模型 Q4:K_M",
            &"x".repeat(200),
        ] {
            assert!(
                Holdings::decode(&format!("{name}:t0..1x0..0")).is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn a_bad_disk_tramo_is_rejected() {
        for s in ["M:d5..5", "M:d7..3", "M:dx", "M:z0"] {
            assert_eq!(Holdings::decode(s), None, "{s:?}");
        }
    }

    #[test]
    fn taking_a_disk_tramo_joins_it_with_the_served_one() {
        let with = |disk, disk_taking| {
            Holdings {
                model: "m".into(),
                disk,
                disk_taking,
                ..Default::default()
            }
            .with_taking()
            .disk
        };
        assert_eq!(with(vec![25..47], vec![47..60]), vec![25..60]);
        assert_eq!(with(vec![25..47], vec![10..25]), vec![10..47]);
        assert_eq!(with(vec![25..47], vec![50..60]), vec![50..60]);
        assert_eq!(with(vec![], vec![5..9]), vec![5..9]);
        assert_eq!(with(vec![25..47], vec![]), vec![25..47]);
        // Each tramo taken joins the served one it touches.
        assert_eq!(
            with(vec![22..23, 26..30], vec![20..22, 30..47]),
            vec![20..23, 26..47]
        );
        assert_eq!(
            with(vec![26..30], vec![22..23, 26..47]),
            vec![22..23, 26..47]
        );
        // Two taken tramos that join the same served one become one.
        assert_eq!(with(vec![5..10], vec![0..5, 10..15]), vec![0..15]);
    }

    #[test]
    fn the_offer_goes_round_the_text() {
        let text = "M:t0..12x0..128;s420;o85;a5";
        let h = Holdings {
            model: "M".into(),
            tramos: vec![tramo(0..12, true, 0..128)],
            layer_micros: 420,
            offer: 85,
            accepts: 5,
            ..Default::default()
        };
        assert_eq!(h.encode(), text);
        assert_eq!(Holdings::decode(text), Some(h.clone()));
        assert_eq!((h.with_taking().offer, h.with_taking().accepts), (85, 5));
        // Zero is unknown, never written; written, it is garbage.
        for s in ["M:o0", "M:a0", "M:o", "M:a256", "M:o-1", "M:ox"] {
            assert_eq!(Holdings::decode(s), None, "{s:?}");
        }
    }

    #[tokio::test]
    async fn the_rungs_after_a_yes_travel() {
        let held_back = Holdings {
            model: "M".into(),
            offer: 40,
            accepts: 0b100,
            would: 0b111,
            ..Default::default()
        };
        assert_eq!(held_back.encode(), "M:o40;a4;w7");
        let read = Holdings::decode("M:o40;a4;w7").unwrap();
        assert_eq!(read, held_back);
        assert_eq!(read.after_yes(), 0b111);
        assert_eq!(read.with_taking().would, 0b111);
        for s in ["M:w0", "M:w256", "M:wx"] {
            assert_eq!(Holdings::decode(s), None, "{s:?}");
        }
    }

    #[test]
    fn what_a_node_prepares_survives_the_wire() {
        let fetching = Holdings {
            model: "M".into(),
            tramos: vec![tramo(0..12, true, 0..0)],
            next: Some(Next {
                rung: 2,
                tramos: vec![tramo(0..18, true, 0..0), tramo(20..24, false, 0..64)],
                disk: vec![18..20],
                ready: false,
            }),
            ..Default::default()
        };
        let text = "M:t0..12x0..0;p2;Nt0..18x0..0;Nh20..24x0..64;Nd18..20";
        assert_eq!(fetching.encode(), text);
        assert_eq!(Holdings::decode(text), Some(fetching.clone()));
        assert_eq!(fetching.with_taking().next, fetching.next);
        let mut ready = fetching;
        ready.next.as_mut().unwrap().ready = true;
        assert_eq!(Holdings::decode(&ready.encode()), Some(ready.clone()));
        assert!(ready.encode().contains(";p2;nt0..18x0..0;"));
        // Chosen, with nothing to say of it yet.
        let chosen = Holdings::decode("M:p0").unwrap().next.unwrap();
        assert_eq!((chosen.rung, chosen.ready), (0, false));
    }

    #[test]
    fn an_unknown_mark_is_ignored() {
        let h = Holdings::decode("M:t0..4x0..0;x;q17;Zfoo;o40").unwrap();
        assert_eq!((h.tramos.len(), h.offer), (1, 40));
    }

    #[test]
    fn a_known_mark_badly_written_is_still_refused() {
        for s in [
            "M:p8",
            "M:px",
            "M:nt0..4x0..0",
            "M:p1;nt0..4x0..0;Nt4..8x0..0",
            "M:p1;nT0..4x0..0",
            "M:p1;Nx",
            "M:p1;Nd4..4",
            "M:p1;Nd0..4;Nd4..8",
            ":p1;o85",
        ] {
            assert_eq!(Holdings::decode(s), None, "{s:?}");
        }
    }

    #[test]
    fn a_node_that_holds_nothing_still_announces_its_offer() {
        let h = Holdings {
            model: "M".into(),
            offer: 40,
            accepts: 7,
            ..Default::default()
        };
        assert_eq!(h.encode(), "M:o40;a7");
        assert_eq!(Holdings::decode("M:o40;a7"), Some(h.clone()));
        let taken = h.with_taking();
        assert!(taken.tramos.is_empty() && taken.disk.is_empty());
        assert_eq!((taken.offer, taken.accepts), (40, 7));
    }

    #[test]
    fn garbage_is_not_holdings() {
        for s in [
            "",
            "nonsense",
            ":t0..1x0..0",
            "m:t5..5x0..0",
            "m:t9..3x0..0",
            "m:t0..4x9..3",
            "m:t0..4",
            "m:z0..4x0..0",
            "m:7",
            "m:t0..4x0..0;",
            "m:t-1..4x0..0",
            "m:t0..99999999999x0..0",
        ] {
            assert_eq!(Holdings::decode(s), None, "{s:?}");
        }
    }

    #[tokio::test]
    async fn codec_roundtrips_and_rejects_oversize_and_garbage() {
        let h = Holdings {
            model: "m".into(),
            tramos: vec![tramo(0..4, true, 0..0)],
            taking: Vec::new(),
            layer_micros: 0,
            ..Default::default()
        };
        for (seq, holdings) in [(0, Some(h)), (u64::MAX, None)] {
            let msg = HoldingsMessage { seq, holdings };
            let mut wire = futures::io::Cursor::new(Vec::new());
            HoldingsCodec
                .write_request(&HOLDINGS_PROTOCOL, &mut wire, msg.clone())
                .await
                .unwrap();
            wire.set_position(0);
            let back = HoldingsCodec
                .read_request(&HOLDINGS_PROTOCOL, &mut wire)
                .await
                .unwrap();
            assert_eq!(back, msg);
        }
        for bytes in [
            vec![b'x'; SEQ_BYTES + MAX_HOLDINGS_BYTES + 1],
            [vec![0; 8], vec![0xff, 0xfe]].concat(),
            [vec![0; 8], b"junk".to_vec()].concat(),
            vec![1, 2, 3],
        ] {
            let mut wire = futures::io::Cursor::new(bytes);
            let err = HoldingsCodec
                .read_request(&HOLDINGS_PROTOCOL, &mut wire)
                .await
                .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn an_announcement_of_more_tramos_than_a_node_has_is_refused() {
        let of = |n: usize| format!("M:{}", vec!["t0..40x0..256"; n].join(";"));
        assert!(Holdings::decode(&of(MAX_TRAMOS)).is_some());
        assert!(Holdings::decode(&of(MAX_TRAMOS + 1)).is_none());
        let taking = format!("{};T0..1x0..0", of(MAX_TRAMOS));
        assert!(Holdings::decode(&taking).is_none());
    }

    #[test]
    fn a_node_of_very_fragmented_experts_is_still_heard_with_its_trunk() {
        let helper = |n: u32| Tramo {
            layers: n..n + 1,
            trunk: false,
            experts: 0..1,
        };
        let trunk = Tramo {
            layers: 0..4,
            trunk: true,
            experts: 0..8,
        };
        let mut holdings = Holdings::decode("M:o1").unwrap();
        holdings.tramos = (0..300).map(helper).chain([trunk.clone()]).collect();
        holdings.taking = (300..400).map(helper).collect();
        let heard = Holdings::decode(&holdings.encode()).expect("heard");
        assert_eq!(heard.tramos.len() + heard.taking.len(), MAX_TRAMOS);
        assert!(heard.tramos.contains(&trunk));
    }

    #[test]
    fn a_model_name_with_control_characters_is_refused() {
        assert!(Holdings::decode("a\n\u{1b}[2Jb:t0..1x0..0").is_none());
        let named = Holdings::decode("Modelo ñ: v2:t0..1x0..0").unwrap();
        assert_eq!(named.model, "Modelo ñ: v2");
    }
}
