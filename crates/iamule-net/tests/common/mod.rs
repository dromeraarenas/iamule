//! Helpers shared by the integration tests. Each test file uses a part of them.
#![allow(dead_code)]

use std::time::Duration;

use iamule_net::{
    Activations, Holdings, NetEvent, NodeConfig, PeerId, Scope, StagePositions, StageRequest, Tramo,
};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

/// A node on loopback that finds peers only through `bootstrap`.
pub fn local_config(listen: &str, bootstrap: Vec<iamule_net::Multiaddr>) -> NodeConfig {
    NodeConfig {
        listen: vec![listen.parse().unwrap()],
        bootstrap,
        mdns: false,
        dht_server: true,
        ..NodeConfig::default()
    }
}

/// Shortens AutoNAT's delays for the nodes started after this call.
pub fn fast_autonat() {
    // SAFETY: the only reader is `spawn`, through Rust's environment functions,
    // which share a lock with this write; nothing in these tests reads it
    // through C. Every caller writes the same value.
    unsafe { std::env::set_var("IAMULE_FAST_AUTONAT", "1") };
}

pub async fn wait_for(
    events: &mut UnboundedReceiver<NetEvent>,
    pred: impl Fn(&NetEvent) -> bool,
) -> NetEvent {
    timeout(Duration::from_secs(20), async {
        loop {
            let event = events.recv().await.expect("node stopped");
            if pred(&event) {
                return event;
            }
        }
    })
    .await
    .expect("timed out waiting for event")
}

/// True if no event satisfying `pred` arrives within `dur`.
pub async fn no_event_for(
    events: &mut UnboundedReceiver<NetEvent>,
    dur: Duration,
    pred: impl Fn(&NetEvent) -> bool,
) -> bool {
    timeout(dur, async {
        loop {
            match events.recv().await {
                Some(event) if pred(&event) => return,
                Some(_) => {}
                // A stopped node sends nothing more: wait out the rest.
                None => std::future::pending::<()>().await,
            }
        }
    })
    .await
    .is_err()
}

pub async fn listening(events: &mut UnboundedReceiver<NetEvent>) -> iamule_net::Multiaddr {
    match wait_for(events, |e| matches!(e, NetEvent::Listening(_))).await {
        NetEvent::Listening(addr) => addr,
        _ => unreachable!(),
    }
}

pub fn request(offset: u32) -> StageRequest {
    StageRequest {
        asker: PeerId::random(),
        model: "m.gguf".into(),
        layers: 0..2,
        session: 1,
        visit: 0,
        offset,
        until: 0,
        hidden: Activations {
            rows: 2,
            cols: 2,
            data: vec![1.0, 2.0, 3.0, 4.0],
            compute_micros: 0,
        },
        positions: StagePositions::Run(offset),
        scope: Scope::Everyone,
    }
}

/// Serves a stage that doubles its input and reports the offset in the first cell.
/// The node keeps running while the task holds its events: abort it to let
/// the node stop.
pub fn serve_doubling_stage(
    mut events: UnboundedReceiver<NetEvent>,
    expected_peer: PeerId,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(event) = events.recv().await {
            if let NetEvent::StageRequest {
                peer,
                request,
                reply,
            } = event
            {
                assert_eq!(peer, expected_peer);
                let mut data: Vec<f32> = request.hidden.data.iter().map(|x| x * 2.0).collect();
                data[0] = request.offset as f32;
                let _ = reply.send(Ok(Activations {
                    data,
                    ..request.hidden
                }));
            }
        }
    })
}

pub fn dense(layers: std::ops::Range<u32>) -> Holdings {
    Holdings {
        model: "model.gguf".into(),
        tramos: vec![Tramo {
            layers,
            trunk: true,
            experts: 0..0,
        }],
        taking: Vec::new(),
        layer_micros: 0,
        ..Default::default()
    }
}
