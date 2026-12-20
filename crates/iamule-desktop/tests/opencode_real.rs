//! OpenCode itself, set up by the same code as "Configurar OpenCode por mí", asking a
//! running API. It needs the binary and a node with a ready model, so it is ignored:
//! `packaging/windows/test-agents.ps1` runs it with everything in place.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use iamule_desktop::agent_config::{base_url, opencode_file, write_opencode};

/// How long OpenCode may take: its system prompt is thousands of tokens and a small
/// model on a PC without a free GPU is slow.
const PATIENCE: Duration = Duration::from_secs(30 * 60);

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"))
}

#[test]
#[ignore = "needs IAMULE_TEST_OPENCODE (opencode binary), IAMULE_TEST_AGENT_KEY and IAMULE_TEST_API (a running API with a ready model)"]
fn opencode_configured_by_the_app_asks_the_network() {
    let (opencode, key, api) = (
        env("IAMULE_TEST_OPENCODE"),
        env("IAMULE_TEST_AGENT_KEY"),
        env("IAMULE_TEST_API"),
    );
    let home = tempfile::tempdir().unwrap();
    let work = tempfile::tempdir().unwrap();
    let home_path = home.path().to_path_buf();
    let var = |name: &str| match name {
        "HOME" | "USERPROFILE" => Some(home_path.clone()),
        _ => None,
    };
    let file = opencode_file(&var).expect("the configuration file has a place");
    write_opencode(&file, &base_url(&api), &key).unwrap();

    let under = |folder: &str| -> PathBuf { home.path().join(folder) };
    let mut child = Command::new(opencode)
        .args([
            "run",
            "--standalone",
            "--model",
            "iamule/auto",
            "Answer with one word: what is the capital of Spain?",
        ])
        .current_dir(work.path())
        .env("HOME", home.path())
        .env("USERPROFILE", home.path())
        .env("XDG_CONFIG_HOME", home.path().join(".config"))
        .env("XDG_DATA_HOME", under("data"))
        .env("XDG_CACHE_HOME", under("cache"))
        .env("XDG_STATE_HOME", under("state"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("opencode starts");
    let drain = |mut stream: Box<dyn std::io::Read + Send>| {
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stream.read_to_string(&mut text);
            text
        })
    };
    let stdout = drain(Box::new(child.stdout.take().unwrap()));
    let stderr = drain(Box::new(child.stderr.take().unwrap()));
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if started.elapsed() > PATIENCE {
            // Only the child this test started.
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    let (stdout, stderr) = (stdout.join().unwrap(), stderr.join().unwrap());
    println!("opencode took {:.0} s", started.elapsed().as_secs_f64());
    println!(
        "--- stdout ---
{stdout}
--- stderr ---
{stderr}"
    );
    let status = status.expect("opencode did not finish in 30 minutes");
    assert!(status.success(), "opencode failed: {status}");
    assert!(!stdout.trim().is_empty(), "opencode printed no answer");
}
