//! The web search of the app chat, for real. Both tests are ignored: the first asks
//! DuckDuckGo, the second also needs a running API with a ready model
//! (`packaging/windows/test-160.ps1` runs them with a node up).

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use iamule_control::PANEL_ORIGIN;
use iamule_desktop::chat::{self, Event, Request};
use iamule_desktop::chats::{ChatStore, Source};
use iamule_desktop::search::{self, Engine};
use iamule_desktop::session::ChatSession;

#[test]
#[ignore = "asks DuckDuckGo: needs the internet"]
fn duckduckgo_answers_a_real_query_with_sources() {
    let sources = search::run(&Engine::DuckDuckGo, "Rust programming language").expect("results");
    println!("{sources:#?}");
    assert!(!sources.is_empty() && sources.len() <= search::MAX_RESULTS);
    assert!(
        sources
            .iter()
            .all(|s| s.url.starts_with("http") && !s.title.is_empty())
    );
}

/// What one question did: the searches made and the answer.
struct Outcome {
    query: Option<String>,
    sources: usize,
    answer: String,
    cited: bool,
    seconds: f64,
}

/// Streams `request`, feeding the session; a failed answer fails the test.
fn stream(session: &mut ChatSession, generation: u64, request: &Request, api: &str) {
    let cancel = AtomicBool::new(false);
    let token = iamule_control::local_token().expect("the local token of the running API");
    chat::stream(api, PANEL_ORIGIN, &token, request, &cancel, &mut |event| {
        if let Event::Failed(why) = &event {
            panic!("the answer failed: {why:?}");
        }
        session.on_event(generation, event, 1_765_000_001);
    });
}

/// The whole cycle, with the functions the window uses: ask, search when the model
/// calls for it, ask again with the results.
fn ask(question: &str, api: &str) -> Outcome {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = ChatSession::new(store, 1_765_000_000_000);
    session.set_system(chat::system_prompt(None, None, true));
    session.set_search(true);
    let started = Instant::now();
    let (mut generation, mut request) = session.send(question, 1_765_000_000).expect("a request");
    let (mut query, mut found) = (None, Vec::<Source>::new());
    loop {
        stream(&mut session, generation, &request, api);
        let Some((due, asked)) = session.due_search() else {
            break;
        };
        let results = search::run(&Engine::DuckDuckGo, &asked);
        println!("search {asked:?}: {:?}", results.as_ref().map(Vec::len));
        found = results.clone().unwrap_or_default();
        query = Some(asked);
        (generation, request) = session
            .on_search(due, results, 1_765_000_002)
            .expect("the search is still wanted");
    }
    let messages = session.messages();
    let answer = messages.last().expect("an answer").content.clone();
    assert!(
        messages
            .iter()
            .all(|m| m.failed.is_empty() && !m.content.contains("<tool_call>")),
        "no failure, and no call left in the chat: {messages:?}"
    );
    Outcome {
        cited: found.iter().any(|s| answer.contains(&s.url)),
        sources: found.len(),
        query,
        answer,
        seconds: started.elapsed().as_secs_f64(),
    }
}

#[test]
#[ignore = "needs IAMULE_TEST_API (a running API with a ready model) and the internet"]
fn a_current_question_is_searched_and_answered_with_links() {
    let api = std::env::var("IAMULE_TEST_API").expect("IAMULE_TEST_API is not set");
    let model = std::env::var("IAMULE_TEST_MODEL_NAME").unwrap_or_else(|_| "auto".into());
    let questions = [
        "¿Cuál es la última versión estable de Rust y cuándo salió? Búscalo en internet.",
        "What is the latest stable release of the Linux kernel? Search the web.",
        "¿Qué tiempo hace hoy en Madrid?",
        "Who won the most recent Formula 1 Grand Prix?",
        // The control: nothing to look up.
        "¿Cuál es la capital de Francia?",
    ];
    let mut worked = false;
    for (n, question) in questions.iter().enumerate() {
        let outcome = ask(question, &api);
        println!(
            "RESULT | {} | model={model} | searched={} | query={} | sources={} | cited={} | seconds={:.0}",
            n + 1,
            outcome.query.is_some(),
            outcome.query.as_deref().unwrap_or("-"),
            outcome.sources,
            outcome.cited,
            outcome.seconds
        );
        println!("ANSWER {}: {}", n + 1, outcome.answer);
        worked |= n < 4 && outcome.query.is_some() && outcome.cited;
    }
    if std::env::var("IAMULE_TEST_SEARCH_STRICT").as_deref() == Ok("1") {
        assert!(worked, "no question was searched and answered with a link");
    }
}
