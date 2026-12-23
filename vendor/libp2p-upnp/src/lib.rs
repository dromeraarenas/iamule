// Copyright 2023 Protocol Labs.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

//! Implementation of UPnP port mapping for libp2p.
//!
//! This crate provides a `tokio::Behaviour` which
//! implements the [`libp2p_swarm::NetworkBehaviour`] trait.
//! This struct will automatically try to map the ports externally to internal
//! addresses on the gateway.

#![cfg_attr(docsrs, feature(doc_cfg, doc_auto_cfg))]

#[cfg(feature = "tokio")]
mod behaviour;
#[cfg(feature = "tokio")]
pub mod tokio;

#[cfg(feature = "tokio")]
pub use behaviour::Event;

use std::net::IpAddr;

/// IAMule patch: the client a router is asked to forward a listen address to,
/// which is the address this PC reaches the router from. A PC with virtual
/// adapters (Hyper-V, WSL) also listens on their private addresses, and a router
/// may accept one of those and then refuse the real one as a conflict.
pub fn internal_client(
    router: std::net::SocketAddr,
    listen: std::net::SocketAddr,
) -> std::net::SocketAddr {
    let reached_from = source_towards(router);
    std::net::SocketAddr::new(reached_from.unwrap_or(listen.ip()), listen.port())
}

/// The address this PC would send to `destination` from.
fn source_towards(destination: std::net::SocketAddr) -> Option<IpAddr> {
    // Connecting a UDP socket only picks the route: nothing is sent.
    std::net::UdpSocket::bind("0.0.0.0:0")
        .and_then(|socket| {
            socket.connect(destination)?;
            socket.local_addr()
        })
        .map(|local| local.ip())
        .ok()
}

/// IAMule patch: the addresses to search for the router from, in order. From an
/// unbound socket the search leaves by whichever interface the OS picks for
/// multicast, which on a PC with virtual adapters may not be the one the router
/// is on, so the address of the default route goes first.
#[cfg(any(feature = "tokio", test))]
fn search_binds(default_route: Option<IpAddr>) -> Vec<std::net::SocketAddr> {
    let lan = default_route.filter(|ip| matches!(ip, IpAddr::V4(ip) if ip.is_private()));
    lan.into_iter()
        .chain([std::net::Ipv4Addr::UNSPECIFIED.into()])
        .map(|ip| std::net::SocketAddr::new(ip, 0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binds(default_route: Option<&str>) -> Vec<String> {
        search_binds(default_route.map(|ip| ip.parse().unwrap()))
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    #[test]
    fn the_router_is_searched_from_the_lan_before_wherever_the_os_picks() {
        assert_eq!(binds(Some("192.168.1.53")), ["192.168.1.53:0", "0.0.0.0:0"]);
    }

    #[test]
    fn a_default_route_that_is_not_a_lan_is_not_searched_from() {
        // A VPN that takes the default route, a public address, or no route at all.
        for route in [Some("100.79.147.35"), Some("8.8.4.4"), None] {
            assert_eq!(binds(route), ["0.0.0.0:0"]);
        }
    }
}
