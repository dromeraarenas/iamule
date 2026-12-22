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

/// IAMule patch: the client a router is asked to forward a listen address to,
/// which is the address this PC reaches the router from. A PC with virtual
/// adapters (Hyper-V, WSL) also listens on their private addresses, and a router
/// may accept one of those and then refuse the real one as a conflict.
pub fn internal_client(
    router: std::net::SocketAddr,
    listen: std::net::SocketAddr,
) -> std::net::SocketAddr {
    // Connecting a UDP socket only picks the route: nothing is sent.
    let reached_from = std::net::UdpSocket::bind("0.0.0.0:0")
        .and_then(|socket| {
            socket.connect(router)?;
            socket.local_addr()
        })
        .map(|local| local.ip());
    std::net::SocketAddr::new(reached_from.unwrap_or(listen.ip()), listen.port())
}
