//! The chat of the app, with the same code the window uses, asking a running API with a
//! real model. It is ignored: `packaging/windows/test-home.ps1` runs it with a node up.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use iamule_control::PANEL_ORIGIN;
use iamule_desktop::chat::{self, Event};
use iamule_desktop::chats::{ChatStore, TITLE_CHARS};
use iamule_desktop::session::ChatSession;

/// Sends `text` and feeds the session with what the API streams. Returns how many
/// text events came, and the seconds to the first one and to the end.
fn ask(session: &mut ChatSession, text: &str, api: &str) -> (usize, f64, f64) {
    let (generation, request) = session.send(text, 1_765_000_000).expect("a request");
    let (started, mut first, mut texts) = (Instant::now(), None, 0);
    let cancel = AtomicBool::new(false);
    let token = iamule_control::local_token().expect("the local token of the running API");
    chat::stream(api, PANEL_ORIGIN, &token, &request, &cancel, &mut |event| {
        if matches!(event, Event::Text(_)) {
            texts += 1;
            first.get_or_insert(started.elapsed().as_secs_f64());
        }
        if let Event::Failed(why) = &event {
            panic!("the answer failed: {why:?}");
        }
        session.on_event(generation, event, 1_765_000_001);
    });
    (texts, first.unwrap_or(0.0), started.elapsed().as_secs_f64())
}

fn last_answer(session: &ChatSession) -> String {
    let messages = session.messages();
    let last = messages.last().expect("an answer");
    assert_eq!(last.role, "assistant");
    last.content.clone()
}

#[test]
#[ignore = "needs IAMULE_TEST_API (a running API with a ready model)"]
fn the_app_chat_streams_a_real_answer_and_keeps_its_history() {
    let api = std::env::var("IAMULE_TEST_API").expect("IAMULE_TEST_API is not set");
    let dir = tempfile::tempdir().unwrap();
    let identity = dir.path().join("identity.key");
    let mut session = ChatSession::new(ChatStore::beside(&identity), 1_765_000_000_000);

    // The question is long on purpose: the network reuses a conversation only when
    // the shared prefix reaches its minimum (32 tokens), so a one-line question
    // would never show a cache hit in turn 2.
    let question = "What is the capital of Spain? Please answer with exactly one single word: \
                    only the name of the city, no full sentences, no punctuation, no \
                    explanation, nothing else at all.";
    let (texts, first, total) = ask(&mut session, question, &api);
    let answer = last_answer(&session);
    let usage = session.open().usage.clone().expect("the usage of turn 1");
    println!(
        "turn 1: {texts} text events, first text after {first:.1} s, {total:.1} s in all, \
         prompt {} tokens ({} cached), {} generated ({:.1} tok/s), model {}, answer {answer:?}",
        usage.prompt_tokens,
        usage.cached_tokens,
        usage.completion_tokens,
        usage.completion_tokens as f64 / (total - first).max(0.001),
        session.answering()
    );
    assert!(texts > 1, "it must stream, not arrive in one piece");
    assert!(answer.contains("Madrid"), "{answer:?}");
    assert!(!session.answering().is_empty());
    assert!(usage.prompt_tokens > 0);
    assert!(!answer.contains("<think>"));

    let (texts, first, total) = ask(&mut session, "And of France? One word.", &api);
    let answer = last_answer(&session);
    let usage = session.open().usage.clone().expect("the usage of turn 2");
    println!(
        "turn 2: {texts} text events, first text after {first:.1} s, {total:.1} s in all, \
         prompt {} tokens ({} cached), {} generated ({:.1} tok/s), answer {answer:?}",
        usage.prompt_tokens,
        usage.cached_tokens,
        usage.completion_tokens,
        usage.completion_tokens as f64 / (total - first).max(0.001),
    );
    assert!(answer.contains("Paris"), "{answer:?}");
    // The prefix of this turn, the first question, is exactly what the node served,
    // `<think>` resent or not, and it passes the reuse minimum: the cache must hit.
    assert!(
        usage.cached_tokens > 0,
        "the conversation prefix must be cached"
    );

    // The history is on disk, as the window would find it after a restart.
    let store = ChatStore::beside(&identity);
    let chats = store.list();
    assert_eq!(chats.len(), 1);
    let saved = store.load(chats[0].id).unwrap();
    assert_eq!(saved.messages.len(), 4);
    assert!(
        saved
            .messages
            .iter()
            .all(|m| !m.content.contains("<think>"))
    );
    assert_eq!(
        saved.title,
        question.chars().take(TITLE_CHARS).collect::<String>()
    );
}
