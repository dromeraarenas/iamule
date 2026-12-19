//! The IAMule nodes this PC has seen, kept in a file so the next start can
//! dial them without the public DHT.
//!
//! One line per address: `<unix seconds> <multiaddr ending in /p2p/<id>>`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use iamule_net::{Multiaddr, PeerId, Protocol};

/// An address nobody has seen for this long is forgotten.
pub const FORGET_AFTER: Duration = Duration::from_secs(7 * 24 * 3600);
/// An address seen again is only rewritten once its mark is this old.
const REFRESH_AFTER: Duration = Duration::from_secs(3600);

pub struct Remembered {
    file: PathBuf,
    /// Address (as text, ending in the peer's id) and when it was last seen.
    seen: BTreeMap<String, SystemTime>,
}

fn secs(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Loopback means nothing on another PC, and a link-local IPv6 address
/// (`fe80::/10`) nothing without the interface it is on, which a multiaddr
/// does not carry.
fn useless(addr: &Multiaddr) -> bool {
    match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => ip.is_loopback(),
        Some(Protocol::Ip6(ip)) => ip.is_loopback() || ip.is_unicast_link_local(),
        _ => false,
    }
}

impl Remembered {
    /// What `file` holds, minus what is older than `FORGET_AFTER` at `now`.
    /// A missing file or a broken line is not an error.
    pub fn load(file: &Path, now: SystemTime) -> Self {
        let mut seen = BTreeMap::new();
        for line in fs::read_to_string(file).unwrap_or_default().lines() {
            let Some((at, addr)) = line.trim().split_once(' ') else {
                continue;
            };
            let (Ok(at), Ok(addr)) = (at.parse::<u64>(), addr.trim().parse::<Multiaddr>()) else {
                continue;
            };
            let at = UNIX_EPOCH + Duration::from_secs(at);
            let ends_in_id = matches!(addr.iter().last(), Some(Protocol::P2p(_)));
            let stale = now.duration_since(at).is_ok_and(|age| age > FORGET_AFTER);
            if ends_in_id && !stale && !useless(&addr) {
                seen.insert(addr.to_string(), at);
            }
        }
        Self {
            file: file.to_path_buf(),
            seen,
        }
    }

    /// The addresses to dial, each ending in the peer's id.
    // Handed to `NodeConfig::remembered` when the node starts.
    pub fn addrs(&self) -> Vec<Multiaddr> {
        self.seen.keys().filter_map(|a| a.parse().ok()).collect()
    }

    /// Notes that `peer` was seen listening on `addrs` at `now`. Loopback and
    /// link-local addresses are left out ([`useless`]). Whether something
    /// new was learned or an old mark needs rewriting.
    pub fn saw(&mut self, peer: PeerId, addrs: &[Multiaddr], now: SystemTime) -> bool {
        let mut changed = false;
        for addr in addrs.iter().filter(|a| !useless(a)) {
            let key = match addr.iter().last() {
                Some(Protocol::P2p(_)) => addr.to_string(),
                _ => format!("{addr}/p2p/{peer}"),
            };
            match self.seen.get(&key) {
                Some(at) if now.duration_since(*at).is_ok_and(|age| age < REFRESH_AFTER) => {}
                _ => {
                    self.seen.insert(key, now);
                    changed = true;
                }
            }
        }
        changed
    }

    pub fn save(&self) -> Result<()> {
        let mut text = String::new();
        for (addr, at) in &self.seen {
            text.push_str(&format!("{} {addr}\n", secs(*at)));
        }
        fs::write(&self.file, text).with_context(|| format!("writing {}", self.file.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const DAY: Duration = Duration::from_secs(86_400);

    #[test]
    fn remembers_for_a_week_and_skips_loopback_and_link_local() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("identity.nodes");
        let t0 = SystemTime::UNIX_EPOCH + 1000 * DAY;
        let p = PeerId::random();
        let mut seen = Remembered::load(&file, t0);
        let changed = seen.saw(
            p,
            &[
                "/ip4/127.0.0.1/udp/4664/quic-v1".parse().unwrap(),
                "/ip6/fe80::1/udp/4664/quic-v1".parse().unwrap(),
                "/ip4/81.2.3.4/udp/4664/quic-v1".parse().unwrap(),
            ],
            t0,
        );
        assert!(changed);
        assert!(!seen.saw(p, &["/ip4/81.2.3.4/udp/4664/quic-v1".parse().unwrap()], t0));
        seen.save().unwrap();

        let want: Multiaddr = format!("/ip4/81.2.3.4/udp/4664/quic-v1/p2p/{p}")
            .parse()
            .unwrap();
        assert_eq!(Remembered::load(&file, t0 + 6 * DAY).addrs(), vec![want]);
        assert!(Remembered::load(&file, t0 + 8 * DAY).addrs().is_empty());

        // A broken line is skipped without failing, and circuit addresses stay.
        let circuit = format!("/ip4/5.6.7.8/udp/1/quic-v1/p2p/{p}/p2p-circuit/p2p/{p}");
        let secs = t0.duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs();
        std::fs::write(
            &file,
            format!("garbage\n{secs} not-an-address\n{secs} {circuit}\n"),
        )
        .unwrap();
        assert_eq!(
            Remembered::load(&file, t0).addrs(),
            vec![circuit.parse::<Multiaddr>().unwrap()]
        );
    }
}
