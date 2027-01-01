use std::time::{Duration, Instant};

mod common;

use common::{dense, listening, local_config, request, serve_doubling_stage, wait_for};
use futures::StreamExt;
use iamule_net::{
    Activations, ChatChunk, ChatErrorKind, ChatMessage, ChatReply, ChatRequest, ExpertRequest,
    FinishReason, Holdings, MAX_PIECE_CHUNK, NetEvent, NodeConfig, NodeHandle, PIECE_NOT_STORED,
    PeerId, PieceRequest, Scope, Tramo, spawn,
};
use libp2p::StreamProtocol;
use libp2p::swarm::SwarmEvent;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

/// Starts node A, then node B dialing A. Returns both, with B already connected.
async fn connected_pair(
    listen: &str,
) -> (
    (NodeHandle, UnboundedReceiver<NetEvent>),
    (NodeHandle, UnboundedReceiver<NetEvent>),
) {
    let (a, mut a_events) = spawn(local_config(listen, vec![])).unwrap();
    let a_addr = timeout(Duration::from_secs(5), async {
        loop {
            if let Some(NetEvent::Listening(addr)) = a_events.recv().await {
                return addr;
            }
        }
    })
    .await
    .unwrap();

    let (b, mut b_events) = spawn(local_config(listen, vec![a_addr])).unwrap();
    wait_for(
        &mut b_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == a.peer_id()),
    )
    .await;
    ((a, a_events), (b, b_events))
}

async fn assert_nodes_measure_rtt(listen: &str) {
    let ((a, _a_events), (_b, mut b_events)) = connected_pair(listen).await;
    let a_id = a.peer_id();
    let NetEvent::Rtt { rtt, .. } = wait_for(
        &mut b_events,
        |e| matches!(e, NetEvent::Rtt { peer, .. } if *peer == a_id),
    )
    .await
    else {
        unreachable!()
    };
    assert!(
        rtt < Duration::from_secs(1),
        "loopback RTT too high: {rtt:?}"
    );
}

#[tokio::test]
async fn two_nodes_connect_over_tcp() {
    assert_nodes_measure_rtt("/ip4/127.0.0.1/tcp/0").await;
}

#[tokio::test]
async fn two_nodes_connect_over_quic() {
    assert_nodes_measure_rtt("/ip4/127.0.0.1/udp/0/quic-v1").await;
}

#[tokio::test]
async fn stage_request_roundtrips_between_peers() {
    let ((a, a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/udp/0/quic-v1").await;
    serve_doubling_stage(a_events, b.peer_id());

    let out = b.forward(a.peer_id(), request(9)).await.unwrap();
    assert_eq!(out.data, vec![9.0, 4.0, 6.0, 8.0]);
    assert_eq!((out.rows, out.cols), (2, 2));
}

#[tokio::test]
async fn unanswered_stage_request_is_an_error() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    // A receives the request but drops `reply` without answering.
    tokio::spawn(async move { while a_events.recv().await.is_some() {} });

    let err = b.forward(a.peer_id(), request(0)).await.unwrap_err();
    assert!(err.to_string().contains("does not serve a stage"), "{err}");
}

#[tokio::test]
async fn an_ipv6_listen_failure_is_not_fatal() {
    // `listen_on` fails at once for an address no transport handles (no `quic-v1`),
    // as it does on a PC without IPv6. On an IPv6 address the node must still start.
    let config = |bad: &str| NodeConfig {
        listen: vec![
            "/ip4/127.0.0.1/udp/0/quic-v1".parse().unwrap(),
            bad.parse().unwrap(),
        ],
        mdns: false,
        ..NodeConfig::default()
    };
    let (_node, mut events) = spawn(config("/ip6/::1/udp/0")).expect("the node starts");
    let event = wait_for(&mut events, |e| matches!(e, NetEvent::Listening(_))).await;
    let NetEvent::Listening(addr) = event else {
        unreachable!()
    };
    assert!(addr.to_string().starts_with("/ip4/127.0.0.1/"), "{addr}");
    // The same failure on an IPv4 address is still fatal.
    assert!(spawn(config("/ip4/127.0.0.1/udp/0")).is_err());
}

#[tokio::test]
async fn node_uses_the_identity_it_is_given() {
    let keypair = iamule_net::Keypair::generate_ed25519();
    let expected = keypair.public().to_peer_id();
    let config = NodeConfig {
        keypair: Some(keypair),
        ..local_config("/ip4/127.0.0.1/tcp/0", vec![])
    };
    let (node, _events) = spawn(config).unwrap();
    assert_eq!(node.peer_id(), expected);
}

/// The holdings of the last `PeerInfo` of `peer` that satisfies `pred`.
async fn peer_holdings(
    events: &mut UnboundedReceiver<NetEvent>,
    peer: PeerId,
    pred: impl Fn(&Option<Holdings>) -> bool,
) -> Option<Holdings> {
    match wait_for(
        events,
        |e| matches!(e, NetEvent::PeerInfo { peer: p, holdings, .. } if *p == peer && pred(holdings)),
    )
    .await
    {
        NetEvent::PeerInfo { holdings, .. } => holdings,
        _ => unreachable!(),
    }
}

#[tokio::test]
async fn two_nodes_exchange_holdings_and_updates() {
    let (a, mut a_events) = spawn(NodeConfig {
        holdings: Some(dense(0..36)),
        ..local_config("/ip4/127.0.0.1/tcp/0", vec![])
    })
    .unwrap();
    let a_addr = listening(&mut a_events).await;
    let (b, mut b_events) = spawn(local_config("/ip4/127.0.0.1/tcp/0", vec![a_addr])).unwrap();

    // B sees what A holds when it connects; A sees that B holds nothing.
    let seen = peer_holdings(&mut b_events, a.peer_id(), |h| h.is_some()).await;
    assert_eq!(seen, Some(dense(0..36)));
    assert_eq!(
        peer_holdings(&mut a_events, b.peer_id(), |_| true).await,
        None
    );

    // After an announcement B sees the new holdings; an empty one clears them.
    let helper = Holdings {
        model: "model.gguf".into(),
        tramos: vec![Tramo {
            layers: 12..24,
            trunk: false,
            experts: 64..128,
        }],
        taking: Vec::new(),
        layer_micros: 0,
        ..Default::default()
    };
    a.announce(Some(helper.clone()));
    let seen = peer_holdings(&mut b_events, a.peer_id(), |h| h.as_ref() == Some(&helper)).await;
    assert_eq!(seen, Some(helper));
    a.announce(None);
    assert_eq!(
        peer_holdings(&mut b_events, a.peer_id(), |h| h.is_none()).await,
        None
    );

    // B's own announcement reaches A the same way.
    b.announce(Some(dense(0..4)));
    peer_holdings(&mut a_events, b.peer_id(), |h| {
        h.as_ref() == Some(&dense(0..4))
    })
    .await;
}

#[tokio::test]
async fn an_expert_request_reaches_the_other_node() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/udp/0/quic-v1").await;
    let b_id = b.peer_id();
    // A computes each expert's output as its input times its id.
    tokio::spawn(async move {
        while let Some(event) = a_events.recv().await {
            if let NetEvent::ExpertRequest {
                peer,
                request,
                reply,
            } = event
            {
                assert_eq!(peer, b_id);
                let answer = if request.model == "model.gguf" {
                    Ok(request
                        .work
                        .into_iter()
                        .map(|(id, rows)| {
                            let data = rows.data.iter().map(|x| x * id as f32).collect();
                            (id, Activations { data, ..rows })
                        })
                        .collect())
                } else {
                    Err("unknown model".to_string())
                };
                let _ = reply.send(answer);
            }
        }
    });

    let rows = |v: f32| Activations {
        rows: 1,
        cols: 2,
        data: vec![v, v + 1.0],
        compute_micros: 0,
    };
    let out = b
        .experts(
            a.peer_id(),
            ExpertRequest {
                model: "model.gguf".into(),
                layer: 5,
                work: vec![(3, rows(1.0)), (10, rows(2.0))],
            },
        )
        .await
        .unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!((out[0].0, out[0].1.data.clone()), (3, vec![3.0, 6.0]));
    assert_eq!((out[1].0, out[1].1.data.clone()), (10, vec![20.0, 30.0]));

    let err = b
        .experts(
            a.peer_id(),
            ExpertRequest {
                model: "other".into(),
                layer: 0,
                work: vec![],
            },
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("unknown model"), "{err}");
}

#[tokio::test]
async fn an_unanswered_expert_request_is_an_error() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    tokio::spawn(async move { while a_events.recv().await.is_some() {} });
    let err = b
        .experts(
            a.peer_id(),
            ExpertRequest {
                model: "m".into(),
                layer: 0,
                work: vec![],
            },
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("does not serve experts"), "{err}");
}

/// B and C only know A. C must find B through A, with no mDNS to help.
#[tokio::test]
async fn nodes_find_each_other_through_a_common_peer() {
    let listen = "/ip4/127.0.0.1/tcp/0";
    let (a, mut a_events) = spawn(local_config(listen, vec![])).unwrap();
    let a_addr = match wait_for(&mut a_events, |e| matches!(e, NetEvent::Listening(_))).await {
        NetEvent::Listening(addr) => addr,
        _ => unreachable!(),
    };

    let (b, mut b_events) = spawn(local_config(listen, vec![a_addr.clone()])).unwrap();
    // A has to know where B listens before it can tell anyone.
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerInfo { peer, .. } if *peer == b.peer_id()),
    )
    .await;

    let (c, mut c_events) = spawn(local_config(listen, vec![a_addr])).unwrap();
    wait_for(
        &mut c_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == b.peer_id()),
    )
    .await;
    wait_for(
        &mut b_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == c.peer_id()),
    )
    .await;
    drop(a);
}

fn question(model: &str) -> ChatRequest {
    ChatRequest {
        model: model.into(),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: "Hola".into(),
            reasoning_content: None,
            images: Vec::new(),
        }],
        max_tokens: Some(16),
        stop: vec![],
        conversation: Some(7),
        scope: Scope::Everyone,
        to: None,
    }
}

/// The next chunk of the answer; `None` after the last one.
async fn next_chunk(reply: &mut ChatReply) -> Option<ChatChunk> {
    timeout(Duration::from_secs(10), reply.next())
        .await
        .expect("a chunk in time")
        .map(|chunk| chunk.unwrap())
}

/// Every chunk of the answer, until the last one.
async fn read_answer(mut reply: ChatReply) -> Vec<ChatChunk> {
    let mut chunks = Vec::new();
    while let Some(chunk) = next_chunk(&mut reply).await {
        chunks.push(chunk);
    }
    chunks
}

async fn assert_chat_streams_in_order(listen: &str) {
    let ((a, mut a_events), (b, _b_events)) = connected_pair(listen).await;
    let b_id = b.peer_id();
    let done = ChatChunk::Done {
        prompt_tokens: 9,
        completion_tokens: 3,
        cached_tokens: 0,
        finish: FinishReason::Stop,
    };
    let answer = vec![
        ChatChunk::Text("¡Hola".into()),
        ChatChunk::Text("! ¿Qué".into()),
        ChatChunk::Text(" tal?".into()),
        done,
    ];
    let sent = answer.clone();
    tokio::spawn(async move {
        while let Some(event) = a_events.recv().await {
            if let NetEvent::ChatRequest {
                peer,
                own,
                request,
                reply,
            } = event
            {
                assert_eq!(peer, b_id);
                // It dialed loopback: a client of this PC.
                assert!(own);
                assert_eq!(request, question("model.gguf"));
                for chunk in sent.clone() {
                    reply.send(chunk).await.unwrap();
                }
            }
        }
    });
    let reply = b.chat(a.peer_id(), question("model.gguf")).await.unwrap();
    assert_eq!(read_answer(reply).await, answer);
}

#[tokio::test]
async fn a_chat_answer_streams_in_order_over_tcp() {
    assert_chat_streams_in_order("/ip4/127.0.0.1/tcp/0").await;
}

#[tokio::test]
async fn a_chat_answer_streams_in_order_over_quic() {
    assert_chat_streams_in_order("/ip4/127.0.0.1/udp/0/quic-v1").await;
}

#[tokio::test]
async fn a_chat_refusal_and_a_dropped_question_reach_the_client() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    // A refuses one model, and drops questions for any other unanswered.
    tokio::spawn(async move {
        while let Some(event) = a_events.recv().await {
            if let NetEvent::ChatRequest { request, reply, .. } = event
                && request.model == "big.gguf"
            {
                let _ = reply
                    .send(ChatChunk::Error {
                        kind: ChatErrorKind::NoRoom,
                        message: "busy".into(),
                    })
                    .await;
            }
        }
    });
    let reply = b.chat(a.peer_id(), question("big.gguf")).await.unwrap();
    assert_eq!(
        read_answer(reply).await,
        vec![ChatChunk::Error {
            kind: ChatErrorKind::NoRoom,
            message: "busy".into(),
        }]
    );
    let reply = b.chat(a.peer_id(), question("other.gguf")).await.unwrap();
    assert!(matches!(
        read_answer(reply).await.as_slice(),
        [ChatChunk::Error {
            kind: ChatErrorKind::Internal,
            ..
        }]
    ));
}

async fn assert_a_client_that_leaves_closes_the_reply(listen: &str) {
    let ((a, mut a_events), (b, _b_events)) = connected_pair(listen).await;
    let (open_tx, open) = tokio::sync::oneshot::channel();
    let (closed_tx, closed) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        while let Some(event) = a_events.recv().await {
            if let NetEvent::ChatRequest { reply, .. } = event {
                reply.send(ChatChunk::Text("first".into())).await.unwrap();
                let _ = open_tx.send(!reply.is_closed());
                // The coordinator is still writing when the client leaves.
                reply.closed().await;
                let refused = reply.send(ChatChunk::Text("more".into())).await;
                let _ = closed_tx.send(refused.is_err());
                return;
            }
        }
    });
    let mut reply = b.chat(a.peer_id(), question("model.gguf")).await.unwrap();
    assert_eq!(
        next_chunk(&mut reply).await,
        Some(ChatChunk::Text("first".into()))
    );
    assert!(open.await.unwrap(), "open while the client waits");
    drop(reply);
    let refused = timeout(Duration::from_secs(10), closed)
        .await
        .expect("the coordinator learns the client left")
        .unwrap();
    assert!(refused);
}

#[tokio::test]
async fn a_chat_client_that_leaves_closes_the_reply_over_tcp() {
    assert_a_client_that_leaves_closes_the_reply("/ip4/127.0.0.1/tcp/0").await;
}

#[tokio::test]
async fn a_chat_client_that_leaves_closes_the_reply_over_quic() {
    assert_a_client_that_leaves_closes_the_reply("/ip4/127.0.0.1/udp/0/quic-v1").await;
}

fn piece_request(len: u32) -> PieceRequest {
    PieceRequest {
        model: "model.gguf".into(),
        key: "t3".into(),
        offset: 7,
        len,
    }
}

/// A serves the bytes `offset, offset + 1, …` (mod 251) of piece `t3` and refuses any other.
fn serve_pieces(mut events: UnboundedReceiver<NetEvent>, from: PeerId) {
    tokio::spawn(async move {
        while let Some(event) = events.recv().await {
            if let NetEvent::PieceRequest {
                peer,
                request,
                reply,
            } = event
            {
                assert_eq!(peer, from);
                let answer = if request.key == "t3" {
                    Ok((0..request.len as u64)
                        .map(|i| ((request.offset + i) % 251) as u8)
                        .collect())
                } else {
                    Err(PIECE_NOT_STORED.to_string())
                };
                let _ = reply.send(answer);
            }
        }
    });
}

async fn assert_a_piece_request_reaches(listen: &str, len: u32) {
    let ((a, a_events), (b, _b_events)) = connected_pair(listen).await;
    serve_pieces(a_events, b.peer_id());
    let bytes = b.piece(a.peer_id(), piece_request(len)).await.unwrap();
    assert_eq!(bytes.len(), len as usize);
    assert!(
        bytes
            .iter()
            .enumerate()
            .all(|(i, &b)| b == ((7 + i as u64) % 251) as u8)
    );
}

#[tokio::test]
async fn a_piece_request_reaches_the_other_node() {
    assert_a_piece_request_reaches("/ip4/127.0.0.1/udp/0/quic-v1", 1000).await;
}

#[tokio::test]
async fn a_refused_piece_request_carries_its_reason() {
    let ((a, a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    serve_pieces(a_events, b.peer_id());
    let request = PieceRequest {
        key: "t4".into(),
        ..piece_request(10)
    };
    let err = b.piece(a.peer_id(), request).await.unwrap_err();
    assert!(err.to_string().contains(PIECE_NOT_STORED), "{err}");
}

#[tokio::test]
async fn an_unanswered_piece_request_is_an_error() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    tokio::spawn(async move { while a_events.recv().await.is_some() {} });
    let err = b.piece(a.peer_id(), piece_request(10)).await.unwrap_err();
    assert!(err.to_string().contains("does not serve pieces"), "{err}");
}

#[tokio::test]
async fn a_piece_of_the_largest_chunk_crosses() {
    for listen in ["/ip4/127.0.0.1/tcp/0", "/ip4/127.0.0.1/udp/0/quic-v1"] {
        assert_a_piece_request_reaches(listen, MAX_PIECE_CHUNK as u32).await;
    }
}

/// Waits until `done` holds, for a receipt crosses the network after the call that sent it.
async fn eventually(what: &str, done: impl Fn() -> bool) {
    timeout(Duration::from_secs(5), async {
        while !done() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

#[tokio::test]
async fn both_sides_count_the_work_and_a_receipt_confirms_it() {
    let ((a, a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/udp/0/quic-v1").await;
    serve_doubling_stage(a_events, b.peer_id());
    let (a_id, b_id) = (a.peer_id(), b.peer_id());
    // `request` runs 2 layers over 2 rows: 4 layer-tokens a call.
    b.forward(a_id, request(0)).await.unwrap();
    b.forward(a_id, request(2)).await.unwrap();
    assert_eq!(a.ledger().account(&b_id).served, 8, "the server's measure");
    assert_eq!(b.ledger().account(&a_id).received, 8, "the asker's measure");
    assert_eq!(a.ledger().account(&b_id).confirmed, 0, "no receipt yet");

    b.send_receipt(a_id, "m.gguf", 1).await.unwrap();
    eventually("the receipt", || a.ledger().account(&b_id).confirmed == 8).await;

    // Nothing new since: no second receipt, and nothing changes.
    b.send_receipt(a_id, "m.gguf", 1).await.unwrap();
    assert_eq!(b.ledger().account(&a_id).receipted, 8);
    // A turn-over notice (no rows) is no work.
    let mut over = request(0);
    over.hidden = Activations::default();
    let _ = b.forward(a_id, over).await;
    assert_eq!(b.ledger().account(&a_id).received, 8);
}

#[tokio::test]
async fn a_failed_call_is_not_counted_and_a_receipt_needs_work() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    let (a_id, b_id) = (a.peer_id(), b.peer_id());
    tokio::spawn(async move {
        while let Some(event) = a_events.recv().await {
            if let NetEvent::StageRequest { reply, .. } = event {
                let _ = reply.send(Err("no room".into()));
            }
        }
    });
    assert!(b.forward(a_id, request(0)).await.is_err());
    assert_eq!(a.ledger().account(&b_id).served, 0);
    assert_eq!(b.ledger().account(&a_id).received, 0);
    // Nothing received: nothing to sign, and no stream is opened for it.
    b.send_receipt(a_id, "m.gguf", 1).await.unwrap();
    assert_eq!(a.ledger().account(&b_id).confirmed, 0);
}

#[tokio::test]
async fn a_piece_receipt_confirms_the_bytes_served() {
    let ((a, _a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/udp/0/quic-v1").await;
    let (a_id, b_id) = (a.peer_id(), b.peer_id());
    // As the two ends of a download note them.
    a.piece_ledger().serve(b_id, 500);
    b.piece_ledger().receive(a_id, 500);
    b.send_piece_receipt(a_id, "m.gguf").await.unwrap();
    eventually("the receipt", || {
        a.piece_ledger().account(&b_id).confirmed == 500
    })
    .await;
    assert_eq!(b.piece_ledger().account(&a_id).receipted, 500);
    assert_eq!(a.ledger().account(&b_id), Default::default());
}

#[tokio::test]
async fn an_answer_of_another_shape_earns_no_credit() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    tokio::spawn(async move {
        // Nothing, the wrong number of rows, rows without width.
        let shapes = [(0, 0, 0), (1, 2, 2), (2, 0, 0)];
        let mut shapes = shapes.into_iter();
        while let Some(event) = a_events.recv().await {
            if let NetEvent::StageRequest { reply, .. } = event {
                let (rows, cols, len) = shapes.next().unwrap();
                let _ = reply.send(Ok(Activations {
                    rows,
                    cols,
                    data: vec![0.0; len],
                    compute_micros: 0,
                }));
            }
        }
    });
    for offset in 0..3 {
        b.forward(a.peer_id(), request(offset)).await.unwrap();
    }
    assert_eq!(b.ledger().account(&a.peer_id()).received, 0);
}

#[tokio::test]
async fn an_answer_of_the_wrong_width_or_not_finite_earns_no_credit() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    tokio::spawn(async move {
        while let Some(event) = a_events.recv().await {
            if let NetEvent::StageRequest { request, reply, .. } = event {
                let (cols, value) = match request.offset {
                    0 => (3, 0.0),
                    1 => (2, f32::NAN),
                    2 => (2, f32::INFINITY),
                    _ => (2, 0.0),
                };
                let _ = reply.send(Ok(Activations {
                    rows: 2,
                    cols,
                    data: vec![value; 2 * cols as usize],
                    compute_micros: 0,
                }));
            }
        }
    });
    let a_id = a.peer_id();
    let received = || b.ledger().account(&a_id).received;
    for offset in 0..3 {
        b.forward_expecting(a_id, request(offset), Some(2))
            .await
            .unwrap();
    }
    assert_eq!(received(), 0);
    b.forward_expecting(a_id, request(3), Some(2))
        .await
        .unwrap();
    assert_eq!(received(), 4);
    // The last hop of a chain: the caller does not fix the width.
    b.forward(a_id, request(0)).await.unwrap();
    assert_eq!(received(), 8);
}

#[tokio::test]
async fn a_receipt_to_a_peer_that_is_not_there_fails_without_losing_the_work() {
    let ((a, a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/udp/0/quic-v1").await;
    serve_doubling_stage(a_events, b.peer_id());
    b.forward(a.peer_id(), request(0)).await.unwrap();
    let stranger = PeerId::random();
    b.ledger().receive(stranger, 5);
    assert!(b.send_receipt(stranger, "m.gguf", 1).await.is_err());
    // The work is still counted, and the real server still gets its receipt.
    assert_eq!(b.ledger().account(&stranger).received, 5);
    b.send_receipt(a.peer_id(), "m.gguf", 1).await.unwrap();
    eventually("the receipt", || {
        a.ledger().account(&b.peer_id()).confirmed == 4
    })
    .await;
}

/// What a node holds in memory to answer is bounded, whoever does not read it.
#[tokio::test]
async fn piece_requests_unanswered_beyond_the_limit_are_refused_at_once() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    let mut asking = tokio::task::JoinSet::new();
    for _ in 0..5 {
        let (b, a) = (b.clone(), a.peer_id());
        asking.spawn(async move { b.piece(a, piece_request(10)).await });
    }
    let refused = timeout(Duration::from_secs(5), asking.join_next())
        .await
        .expect("one is refused without waiting")
        .unwrap()
        .unwrap();
    let said = refused.unwrap_err().to_string();
    assert!(said.contains("pieces-busy"), "{said}");

    // Answering those in hand gives their places back.
    let mut in_hand = 0;
    while in_hand < 4 {
        let event = timeout(Duration::from_secs(5), a_events.recv()).await;
        if let Some(NetEvent::PieceRequest { reply, .. }) = event.unwrap() {
            reply.send(Ok(vec![0; 10])).unwrap();
            in_hand += 1;
        }
    }
    while let Some(answer) = asking.join_next().await {
        answer.unwrap().unwrap();
    }
    serve_pieces(a_events, b.peer_id());
    b.piece(a.peer_id(), piece_request(10)).await.unwrap();
}

/// Relays UDP to `to`, each packet 100 ms late each way.
fn slow_line(to: std::net::SocketAddr) -> u16 {
    use std::net::UdpSocket;
    const DELAY: Duration = Duration::from_millis(100);

    let near = UdpSocket::bind("127.0.0.1:0").unwrap();
    let far = UdpSocket::bind("127.0.0.1:0").unwrap();
    near.set_nonblocking(true).unwrap();
    far.set_nonblocking(true).unwrap();
    let port = near.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let mut client = None;
        let mut on_the_way = std::collections::VecDeque::new();
        let mut buf = [0u8; 65536];
        loop {
            while let Ok((n, from)) = near.recv_from(&mut buf) {
                client = Some(from);
                on_the_way.push_back((Instant::now(), true, buf[..n].to_vec()));
            }
            while let Ok((n, _)) = far.recv_from(&mut buf) {
                on_the_way.push_back((Instant::now(), false, buf[..n].to_vec()));
            }
            while on_the_way
                .front()
                .is_some_and(|(at, ..)| at.elapsed() >= DELAY)
            {
                let (_, out, packet) = on_the_way.pop_front().unwrap();
                let _ = match client {
                    _ if out => far.send_to(&packet, to),
                    Some(client) => near.send_to(&packet, client),
                    None => continue,
                };
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    port
}

/// The request goes along with the protocol it proposes, instead of waiting
/// for the peer to accept it first.
#[tokio::test]
async fn a_stage_call_costs_one_round_trip() {
    const LISTEN: &str = "/ip4/127.0.0.1/udp/0/quic-v1";
    let (a, mut a_events) = spawn(local_config(LISTEN, vec![])).unwrap();
    let addr = listening(&mut a_events).await.to_string();
    let port: u16 = addr.split('/').nth(4).unwrap().parse().unwrap();
    let port = slow_line(([127, 0, 0, 1], port).into());
    let slow = format!("/ip4/127.0.0.1/udp/{port}/quic-v1");
    let (b, mut b_events) = spawn(local_config(LISTEN, vec![slow.parse().unwrap()])).unwrap();
    wait_for(
        &mut b_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == a.peer_id()),
    )
    .await;
    serve_doubling_stage(a_events, b.peer_id());

    let mut fastest = Duration::MAX;
    for offset in 0..5 {
        let sent = Instant::now();
        b.forward(a.peer_id(), request(offset)).await.unwrap();
        fastest = fastest.min(sent.elapsed());
    }
    // One round trip is 200 ms, two are 400.
    assert!(fastest >= Duration::from_millis(200), "{fastest:?}");
    assert!(fastest < Duration::from_millis(320), "{fastest:?}");
}

/// A node that only speaks the chat protocol of before is not asked over it.
#[tokio::test]
async fn a_node_of_the_old_chat_protocol_is_not_asked() {
    const LISTEN: &str = "/ip4/127.0.0.1/udp/0/quic-v1";
    let mut old = libp2p::SwarmBuilder::with_new_identity()
        .with_tokio()
        .with_quic()
        .with_behaviour(|_| libp2p_stream::Behaviour::new())
        .unwrap()
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(60)))
        .build();
    let mut questions = (old.behaviour().new_control())
        .accept(StreamProtocol::new("/iamule/chat/0.2.0"))
        .unwrap();
    old.listen_on(LISTEN.parse().unwrap()).unwrap();
    let addr = loop {
        if let SwarmEvent::NewListenAddr { address, .. } = old.select_next_some().await {
            break address;
        }
    };
    let old_id = *old.local_peer_id();
    tokio::spawn(async move {
        loop {
            old.select_next_some().await;
        }
    });
    let (node, _events) = spawn(local_config(LISTEN, vec![])).unwrap();
    node.dial(addr);
    timeout(Duration::from_secs(10), async {
        while node.connections(old_id).await.is_empty() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the node never connected to the old one");

    assert!(node.chat(old_id, question("model.gguf")).await.is_err());
    let asked = timeout(Duration::from_millis(500), questions.next()).await;
    assert!(asked.is_err(), "asked over the old protocol");
}

#[tokio::test]
async fn a_closed_handle_sends_nothing_outside_its_list() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    let a_id = a.peer_id();
    // Work of A's that B has yet to sign for.
    b.ledger().receive(a_id, 8);
    for scope in [Scope::only([b.peer_id()]), Scope::only([])] {
        let closed = b.within(&scope);
        assert!(closed.chat(a_id, question("model.gguf")).await.is_err());
        assert!(closed.forward(a_id, request(0)).await.is_err());
        let experts = ExpertRequest {
            model: "model.gguf".into(),
            layer: 0,
            work: vec![],
        };
        assert!(closed.experts(a_id, experts).await.is_err());
        assert!(closed.send_receipt(a_id, "m.gguf", 1).await.is_err());
        // Nor can it be opened again.
        let reopened = closed.within(&Scope::Everyone);
        assert!(reopened.forward(a_id, request(0)).await.is_err());
    }
    assert_eq!(b.ledger().unreceipted(a_id), Some(8));

    // The first thing A hears of B is what the open handle sends.
    let open = b.clone();
    tokio::spawn(async move { open.forward(a_id, request(5)).await });
    let first = wait_for(&mut a_events, |e| {
        matches!(
            e,
            NetEvent::StageRequest { .. }
                | NetEvent::ExpertRequest { .. }
                | NetEvent::ChatRequest { .. }
        )
    })
    .await;
    assert!(
        matches!(&first, NetEvent::StageRequest { request, .. } if request.offset == 5),
        "A heard of a closed call: {first:?}"
    );
    assert_eq!(a.ledger().account(&b.peer_id()).confirmed, 0);
}

#[tokio::test]
async fn a_closed_handle_writes_its_scope_in_what_it_sends() {
    let ((a, mut a_events), (b, _b_events)) = connected_pair("/ip4/127.0.0.1/tcp/0").await;
    let a_id = a.peer_id();
    let (seen, mut scopes) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(event) = a_events.recv().await {
            match event {
                NetEvent::StageRequest { request, reply, .. } => {
                    let _ = seen.send(request.scope);
                    let _ = reply.send(Ok(request.hidden));
                }
                NetEvent::ChatRequest { request, reply, .. } => {
                    let _ = seen.send(request.scope);
                    let _ = reply
                        .send(ChatChunk::Error {
                            kind: ChatErrorKind::NoRoom,
                            message: "busy".into(),
                        })
                        .await;
                }
                _ => {}
            }
        }
    });
    let scope = Scope::only([a_id, PeerId::random()]);
    let closed = b.within(&scope);
    // What the caller writes does not widen it.
    closed.forward(a_id, request(0)).await.unwrap();
    assert_eq!(scopes.recv().await.unwrap(), scope);
    let reply = closed.chat(a_id, question("model.gguf")).await.unwrap();
    assert_eq!(scopes.recv().await.unwrap(), scope);
    drop(reply);
    b.forward(a_id, request(0)).await.unwrap();
    assert_eq!(scopes.recv().await.unwrap(), Scope::Everyone);
}

/// A, the node of the PC that asks; B, another PC of its owner; and C, a
/// program on A's PC. What C asks of B goes there as A's.
#[tokio::test]
async fn the_other_own_pc_sees_the_node_and_not_the_api() {
    let ((c, _c_events), (a, _a_events), (b, mut b_events)) = program_node_and_other().await;
    let scope = Scope::only([a.peer_id(), b.peer_id()]);
    let mut asked = question("model.gguf");
    asked.to = Some(b.peer_id());
    let mut reply = (c.within(&scope).chat(a.peer_id(), asked).await).unwrap();
    let NetEvent::ChatRequest {
        peer,
        request,
        reply: answer,
        ..
    } = wait_for(&mut b_events, |e| matches!(e, NetEvent::ChatRequest { .. })).await
    else {
        unreachable!()
    };
    assert_eq!(peer, a.peer_id());
    assert_eq!((request.to, request.scope), (None, scope));
    let text = ChatChunk::Text("hello".into());
    answer.send(text.clone()).await.unwrap();
    assert_eq!(reply.next().await.unwrap().unwrap(), text);
}

#[tokio::test]
async fn a_forwarded_chat_that_is_cancelled_closes_both_ends() {
    let ((c, _c_events), (a, _a_events), (b, mut b_events)) = program_node_and_other().await;
    let mut asked = question("model.gguf");
    asked.to = Some(b.peer_id());
    let reply = c.chat(a.peer_id(), asked.clone()).await.unwrap();
    let heard = |e: &NetEvent| matches!(e, NetEvent::ChatRequest { .. });
    let NetEvent::ChatRequest { reply: answer, .. } = wait_for(&mut b_events, heard).await else {
        unreachable!()
    };
    drop(reply);
    timeout(Duration::from_secs(10), answer.closed())
        .await
        .expect("B never heard that C gave up");

    // And the other way round: B gives up, C hears of it.
    let mut reply = c.chat(a.peer_id(), asked).await.unwrap();
    let NetEvent::ChatRequest { reply: answer, .. } = wait_for(&mut b_events, heard).await else {
        unreachable!()
    };
    drop(answer);
    let last = timeout(Duration::from_secs(10), reply.next())
        .await
        .expect("C never heard that B gave up");
    assert!(
        matches!(last, Some(Ok(ChatChunk::Error { .. }))),
        "{last:?}"
    );
}

type Pc = (NodeHandle, UnboundedReceiver<NetEvent>);

/// C, a program on the PC of the node A; A; and B, another PC connected to A.
async fn program_node_and_other() -> (Pc, Pc, Pc) {
    const LISTEN: &str = "/ip4/127.0.0.1/tcp/0";
    let (a, mut a_events) = spawn(local_config(LISTEN, vec![])).unwrap();
    let addr = listening(&mut a_events).await;
    let a_id = a.peer_id();
    let connected = |e: &NetEvent| matches!(e, NetEvent::PeerConnected(p) if *p == a_id);
    let (c, mut c_events) = spawn(local_config(LISTEN, vec![addr.clone()])).unwrap();
    wait_for(&mut c_events, connected).await;
    let (b, mut b_events) = spawn(local_config(LISTEN, vec![addr])).unwrap();
    wait_for(&mut b_events, connected).await;
    let b_id = b.peer_id();
    wait_for(
        &mut a_events,
        |e| matches!(e, NetEvent::PeerConnected(p) if *p == b_id),
    )
    .await;
    ((c, c_events), (a, a_events), (b, b_events))
}
