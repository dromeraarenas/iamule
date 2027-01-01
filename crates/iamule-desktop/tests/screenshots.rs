//! Draws the window to PNG files with invented data: no node, no network, no screen.
//! Run by hand:
//! `IAMULE_SHOTS=<dir> cargo test -p iamule-desktop --test screenshots -- --ignored`

use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::agents::AgentsReply;
use iamule_desktop::bridge::Models;
use iamule_desktop::chat::Event;
use iamule_desktop::chats::ChatStore;
use iamule_desktop::connection::{NodeFacts, offline_notice};
use iamule_desktop::library::{Library, LibraryModel, Stars};
use iamule_desktop::session::ChatSession;
use iamule_desktop::status::{LayerStatus, Memory, NetworkModel, NetworkState, NodeShare, Status};
use iamule_desktop::view::{self, Duty, Now};
use iamule_desktop::{
    AppWindow, ChatModelState, Cover, ModelRow, NodeRow, OwnGroup, OwnPc, OwnPcs, Page, PeerRow,
    SegmentRow, StartupMark, StartupRow, Theme,
};
use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
use slint::platform::{Platform, WindowAdapter};
use slint::{ComponentHandle, PlatformError, Rgb8Pixel};

struct Screen(Rc<MinimalSoftwareWindow>);

impl Platform for Screen {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
        Ok(self.0.clone())
    }
}

fn model(id: &str, label: &str, status: &str) -> LibraryModel {
    LibraryModel {
        id: id.into(),
        label: label.into(),
        role: "ladder".into(),
        status: status.into(),
        selectable: true,
        network_can: true,
        total: Memory {
            bytes: 5 * (1 << 30),
        },
        stars: Stars {
            reasoning: Some(3),
            code: Some(2),
            agents: None,
        },
        ..LibraryModel::default()
    }
}

fn library() -> Library {
    let mut four = model("qwen3-4b", "Qwen3 4B", "listo");
    // Held whole here: covered, and nobody else is needed.
    (four.serving_here, four.network_covers) = (true, true);
    let mut nine = model("qwen3.5-9b", "Qwen3.5 9B", "listo");
    (nine.serving_net, nine.network_covers) = (true, true);
    let fourteen = model("qwen3-14b", "Qwen3 14B", "listo");
    let flash = model("glm-4.7-flash", "GLM-4.7 Flash", "no disponible");
    let mut big = model("qwen3.6-35b-a3b", "Qwen3.6 35B", "no disponible");
    big.needs_network = true;
    Library {
        models: vec![four, nine, fourteen, flash, big],
        ..Library::default()
    }
}

/// This node holds Qwen3 4B; `peers` also hold it, and one holds Qwen3.5 9B.
fn status(peers: bool) -> Status {
    let share = |local| NodeShare {
        local,
        serving: vec![(0, 36)],
        ..NodeShare::default()
    };
    let network = |id: &str, name: &str, nodes| NetworkModel {
        name: name.into(),
        id: Some(id.into()),
        layers: Some(36),
        covered: 36,
        state: NetworkState::Ready,
        tokens_per_second: None,
        nodes,
    };
    let mut status = Status::default();
    status.model.chosen = Some("qwen3-4b".into());
    status.nodes.local.layers = vec![LayerStatus {
        model: "Qwen3-4B".into(),
        tramos: vec![Default::default()],
        ..LayerStatus::default()
    }];
    status.network = vec![network("qwen3-4b", "Qwen3-4B", vec![share(true)])];
    if peers {
        status.nodes.connected = 2;
        status.network[0].nodes.push(share(false));
        let nine = network("qwen3.5-9b", "Qwen3.5-9B", vec![share(false)]);
        status.network.insert(0, nine);
    }
    status
}

struct Shot<'a> {
    name: &'a str,
    size: (u32, u32),
    fixed: Option<&'a str>,
    duty: Duty,
    peers: bool,
    picker: bool,
    stopped: bool,
}

#[test]
#[ignore = "writes pictures of the window, to look at"]
fn draw_the_window() {
    let dir = std::env::var("IAMULE_SHOTS").expect("IAMULE_SHOTS says where to write");
    std::fs::create_dir_all(&dir).unwrap();
    let screen = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
    slint::platform::set_platform(Box::new(Screen(screen.clone()))).unwrap();
    let auto = || Duty {
        can_lend: true,
        ..Duty::default()
    };
    let lent = || Duty {
        loan: Some(("qwen3-14b".into(), 700)),
        ..auto()
    };
    let shot = |name, fixed, duty| Shot {
        name,
        size: (1100, 700),
        fixed,
        duty,
        peers: true,
        picker: false,
        stopped: false,
    };
    let shots = [
        shot("1-auto-con-red", None, auto()),
        shot("2-chat-con-modelo-elegido", Some("qwen3-14b"), auto()),
        Shot {
            picker: true,
            ..shot("3-lista-abierta", None, auto())
        },
        shot("4-elegido-en-un-chat", Some("qwen3-14b"), lent()),
        Shot {
            peers: false,
            ..shot("5-pc-solo", None, auto())
        },
        Shot {
            size: (960, 600),
            ..shot("6-ventana-minima-elegido", Some("qwen3-14b"), lent())
        },
        Shot {
            size: (960, 600),
            picker: true,
            ..shot("7-ventana-minima-lista", Some("qwen3-14b"), lent())
        },
        Shot {
            stopped: true,
            picker: true,
            ..shot("8-nodo-parado", Some("qwen3-14b"), auto())
        },
    ];
    for shot in shots {
        draw(
            &screen,
            &Path::new(&dir).join(format!("{}.png", shot.name)),
            shot,
        );
    }
    for (name, size, theme, step) in [
        ("arranque-1-buscando", (1100, 700), "dark", 1),
        ("arranque-2-cargando", (1100, 700), "dark", 2),
        ("arranque-3-preparando-claro", (1100, 700), "light", 3),
        ("arranque-1920x1040", (1920, 1040), "dark", 2),
        ("arranque-960x600", (960, 600), "dark", 2),
    ] {
        let file = Path::new(&dir).join(format!("{name}.png"));
        draw_startup(&screen, &file, size, theme, step);
    }
    for (name, size, theme) in [
        ("primera-pantalla-960x600", (960, 600), "dark"),
        ("primera-pantalla-1100x700", (1100, 700), "dark"),
        ("primera-pantalla-claro", (1100, 700), "light"),
        ("primera-pantalla-1920x1040", (1920, 1040), "dark"),
    ] {
        let window = AppWindow::new().unwrap();
        iamule_desktop::i18n::select("es");
        set_theme(&window, theme);
        screen.set_size(slint::PhysicalSize::new(size.0, size.1));
        window.show().unwrap();
        window.set_welcome(true);
        save(
            &screen,
            &window,
            &Path::new(&dir).join(format!("{name}.png")),
            size,
        );
    }
    // The code of an answer, at two widths, and after the window was wider.
    for (name, widths) in [
        ("codigo", [1100, 1100]),
        ("codigo-estrecho", [960, 960]),
        ("codigo-ancho-a-estrecho", [1920, 960]),
    ] {
        draw_code(
            &screen,
            &Path::new(&dir).join(format!("{name}.png")),
            widths,
        );
    }
    for (name, size) in [
        ("sin-internet-1100x700", (1100, 700)),
        ("sin-internet-960x600", (960, 600)),
    ] {
        draw_cut_off(&screen, &Path::new(&dir).join(format!("{name}.png")), size);
    }
    draw_starting_over(&screen, &Path::new(&dir).join("se-vuelve-a-empezar.png"));
    // Files dragged over the chat.
    let file = Path::new(&dir).join("soltar-para-adjuntar.png");
    draw_chat(&screen, &file, (1100, 700), &[], false, |window, _| {
        window.global::<ChatModelState>().set_drop_hover(true);
    });
    // What loads over the box, with figures and without, and a text of many lines.
    for (name, theme, fraction, text) in [
        ("cargando", "dark", 0.64, ""),
        ("cargando-sin-cifras", "dark", -1.0, ""),
        ("cargando-claro", "light", 0.64, ""),
        ("texto-largo", "dark", 2.0, "una línea que se escribe "),
    ] {
        let file = Path::new(&dir).join(format!("{name}.png"));
        draw_chat(&screen, &file, (1100, 700), &[], false, |window, models| {
            set_theme(window, theme);
            if text.is_empty() {
                // As the app does it, so the bar stands for "Pensando…".
                models.show_loading(window, Some(("Qwen3 4B".into(), fraction)));
            }
            ElementHandle::find_by_accessible_label(window, "Mensaje")
                .next()
                .expect("the box to write in")
                .set_accessible_value(text.repeat(30));
        });
    }
    // The four tabs of Settings, and one of them light.
    for (name, tab, theme) in [
        ("ajustes-general", 0, "dark"),
        ("ajustes-privacidad", 1, "dark"),
        ("ajustes-este-pc", 2, "dark"),
        ("ajustes-modelos", 3, "dark"),
        ("ajustes-claro", 1, "light"),
    ] {
        let file = Path::new(&dir).join(format!("{name}.png"));
        draw_settings(&screen, &file, tab, theme, 1.0);
    }
    draw_downloads(&screen, &Path::new(&dir).join("descargas.png"));
    // Two questions and two answers, with the row of actions under each.
    let answered = [
        Event::Text("La Luna tira del agua y la levanta.".into()),
        Event::Done,
    ];
    for (name, theme) in [("dos-preguntas", "dark"), ("dos-preguntas-claro", "light")] {
        let file = Path::new(&dir).join(format!("{name}.png"));
        draw_two_questions(&screen, &file, &answered, theme);
    }
    for (name, busy) in [
        ("programas-sin-clave", false),
        ("programas-sin-clave-contestando", true),
    ] {
        draw_unknown(&screen, &Path::new(&dir).join(format!("{name}.png")), busy);
    }
    draw_internet_dialog(&screen, &Path::new(&dir).join("conectar-con-descargas.png"));
    for (name, size, selected) in [
        ("red-1100x700", (1100, 700), -1),
        ("red-1920x1040", (1920, 1040), -1),
        ("red-capas", (1100, 700), 1),
    ] {
        let file = Path::new(&dir).join(format!("{name}.png"));
        draw_network(&screen, &file, size, selected);
    }
    let covers = ["primavera", "verano", "otono", "invierno", "belen"];
    for (season, name) in covers.iter().enumerate() {
        for theme in ["dark", "light"] {
            let file = Path::new(&dir).join(format!("portada-{name}-{theme}.png"));
            draw_cover(&screen, &file, (1100, 700), season as i32, theme);
        }
    }
    for size in [(960, 600), (1920, 1040)] {
        let file = Path::new(&dir).join(format!("portada-{}.png", size.0));
        draw_cover(&screen, &file, size, 4, "dark");
    }
    // Scaled screens: the icons must stay sharp. Last: the scale stays on the screen.
    for (percent, scale) in [(125, 1.25), (150, 1.5)] {
        let file = Path::new(&dir).join(format!("ajustes-{percent}.png"));
        draw_settings(&screen, &file, 0, "dark", scale);
        let file = Path::new(&dir).join(format!("inicio-escala-{percent}.png"));
        draw_scaled_home(&screen, &file, scale);
    }
}

/// Chooses the theme as the app does, which also colors the standard buttons.
fn set_theme(window: &AppWindow, theme: &str) {
    window.set_theme(theme.into());
    window.global::<Theme>().set_mode(theme.into());
    slint::platform::update_timers_and_animations();
}

/// Shows the window at `scale`, `width` by `height` logical pixels, and says its
/// physical size.
fn scaled(
    screen: &Rc<MinimalSoftwareWindow>,
    window: &AppWindow,
    scale: f32,
    (width, height): (u32, u32),
) -> (u32, u32) {
    window.show().unwrap();
    window
        .window()
        .dispatch_event(slint::platform::WindowEvent::ScaleFactorChanged {
            scale_factor: scale,
        });
    let size = (
        (width as f32 * scale) as u32,
        (height as f32 * scale) as u32,
    );
    screen.set_size(slint::PhysicalSize::new(size.0, size.1));
    size
}

/// One tab of Settings.
fn draw_settings(
    screen: &Rc<MinimalSoftwareWindow>,
    file: &Path,
    tab: i32,
    theme: &str,
    scale: f32,
) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    let size = scaled(screen, &window, scale, (1100, 700));
    set_theme(&window, theme);
    window.set_page(Page::Settings);
    window.set_settings_tab(tab);
    // IAMule is on, as anyone who looks at them has it.
    window.set_running(true);
    window.set_can_stop(true);
    window.set_gpu_name("NVIDIA GeForce RTX 3060 Ti".into());
    window.set_language_names(slint::ModelRc::new(slint::VecModel::from(vec![
        "Sistema".into(),
        "Español".into(),
    ])));
    window.set_language_index(1);
    window.set_internet(theme != "light");
    // Three groups of the person's, the first unfolded, and "only my groups" on.
    let own = window.global::<OwnPcs>();
    own.set_known(true);
    own.set_code("12D3KooWinventado".into());
    own.set_level_known(true);
    own.set_level_index(1);
    // The light one with the form that adds a computer.
    own.set_adding(theme == "light");
    own.set_open("1".into());
    let group = |id: &str, name: &str, on, count| OwnGroup {
        id: id.into(),
        name: name.into(),
        on,
        count,
    };
    own.set_groups(slint::ModelRc::new(slint::VecModel::from(vec![
        group("1", "Casa", true, 2),
        group("2", "Trabajo", false, 3),
        group("3", "Amigos", true, 4),
    ])));
    let pc = |id: &str, name: &str, connected, unlisted| OwnPc {
        group: "1".into(),
        id: id.into(),
        name: name.into(),
        code: "…a7b8".into(),
        connected,
        unlisted,
    };
    own.set_rows(slint::ModelRc::new(slint::VecModel::from(vec![
        pc("1", "PC de casa", true, theme == "light"),
        pc("2", "PC del salón", false, false),
    ])));
    save(screen, &window, file, size);
}

/// The Downloads screen with one model of each kind and a download that moves.
fn draw_downloads(screen: &Rc<MinimalSoftwareWindow>, file: &Path) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(1100, 700));
    window.show().unwrap();
    window.set_page(Page::Downloads);
    let models = Models::attach(&window, iamule_control::API_HTTP);
    models.show_library(&window, Some(&library()));
    let downloads = serde_json::from_str(include_str!("fixtures/downloads.json")).unwrap();
    models.show_downloads(&window, Some(downloads));
    save(screen, &window, file, (1100, 700));
}

/// An empty chat with the cover of `season`.
fn draw_cover(
    screen: &Rc<MinimalSoftwareWindow>,
    file: &Path,
    size: (u32, u32),
    season: i32,
    theme: &str,
) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(size.0, size.1));
    set_theme(&window, theme);
    window.set_page(Page::Home);
    window.set_internet(true);
    window.set_web_search(true);
    let cover = window.global::<Cover>();
    cover.set_season(season);
    cover.set_moment(2 * i32::from(theme == "dark"));
    let chat = window.global::<ChatModelState>();
    chat.set_credits("1.234".into());
    chat.set_images(true);
    window.show().unwrap();
    save(screen, &window, file, size);
}

/// Home with an empty chat at `scale`.
fn draw_scaled_home(screen: &Rc<MinimalSoftwareWindow>, file: &Path, scale: f32) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    let size = scaled(screen, &window, scale, (1100, 700));
    window.set_page(Page::Home);
    window.set_internet(true);
    window
        .global::<ChatModelState>()
        .set_credits("1.234".into());
    save(screen, &window, file, size);
}

/// A chat of two questions, each answered with `events`.
fn draw_two_questions(
    screen: &Rc<MinimalSoftwareWindow>,
    file: &Path,
    events: &[Event],
    theme: &str,
) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(1100, 700));
    window.show().unwrap();
    window.set_page(Page::Home);
    set_theme(&window, theme);
    let chats = tempfile::tempdir().unwrap();
    let mut session = ChatSession::new(
        ChatStore::beside(&chats.path().join("identity.key")),
        1_765_000_000_000,
    );
    for question in [
        "Cuéntame cómo se forman las mareas",
        "¿Y por qué hay dos al día?",
    ] {
        let (generation, _) = session.send(question, 10).unwrap();
        for event in events {
            session.on_event(generation, event.clone(), 11);
        }
    }
    let models = Models::attach(&window, iamule_control::API_HTTP);
    models.show_chat(&window, &session, None, None, 12, &Duty::default());
    save(screen, &window, file, (1100, 700));
}

/// A chat with the text of an answer in it, after `events`, in a window of `size`
/// that `more` sets up further.
fn draw_chat(
    screen: &Rc<MinimalSoftwareWindow>,
    file: &Path,
    size: (u32, u32),
    events: &[Event],
    offline: bool,
    more: impl FnOnce(&AppWindow, &Models),
) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(size.0, size.1));
    window.show().unwrap();
    window.set_page(Page::Home);
    window.set_internet(true);
    window
        .global::<ChatModelState>()
        .set_credits("1.234".into());
    let chats = tempfile::tempdir().unwrap();
    let mut session = ChatSession::new(
        ChatStore::beside(&chats.path().join("identity.key")),
        1_765_000_000_000,
    );
    session.set_offline(offline, 10);
    let (generation, _) = session
        .send("Cuéntame cómo se forman las mareas", 10)
        .unwrap();
    let models = Models::attach(&window, iamule_control::API_HTTP);
    for event in events {
        session.on_event(generation, event.clone(), 11);
    }
    models.show_chat(&window, &session, None, None, 12, &Duty::default());
    more(&window, &models);
    save(screen, &window, file, size);
}

/// An answer cut off half written with no internet: the warning and "Reintentar".
fn draw_cut_off(screen: &Rc<MinimalSoftwareWindow>, file: &Path, size: (u32, u32)) {
    let events = [
        Event::Text("Las mareas se forman porque la Luna tira del agua y".into()),
        Event::Failed("the answer was cut off".into()),
    ];
    // The warning of the node, as `main` puts it on the window.
    let window_offline = |window: &AppWindow, _: &Models| {
        let facts = NodeFacts::from_json(&serde_json::json!({ "offline": "internet" }));
        window.set_offline_notice(offline_notice(true, Some(facts)).into());
    };
    draw_chat(screen, file, size, &events, true, window_offline);
}

/// An answer that reads the conversation again after its first text.
fn draw_starting_over(screen: &Rc<MinimalSoftwareWindow>, file: &Path) {
    let note = format!("{} (1 of 3)", iamule_control::STARTING_OVER);
    let events = [
        Event::Text("Las mareas se forman porque".into()),
        Event::Notice(note),
    ];
    draw_chat(screen, file, (1100, 700), &events, false, |_, _| {});
}

/// The agents with the programs without a key selected.
fn draw_unknown(screen: &Rc<MinimalSoftwareWindow>, file: &Path, busy: bool) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(1100, 700));
    window.show().unwrap();
    window.set_page(Page::Home);
    let models = Models::attach(&window, iamule_control::API_HTTP);
    let mut reply: AgentsReply =
        serde_json::from_str(include_str!("fixtures/agents.json")).unwrap();
    if !busy {
        reply.unknown[0].busy = None;
    }
    window.set_selected_agent("?opencode".into());
    models.show_agents(&window, &reply, &[], None, 1_765_000_120);
    save(screen, &window, file, (1100, 700));
}

/// The dialog of the switch when saying yes also starts the downloads.
fn draw_internet_dialog(screen: &Rc<MinimalSoftwareWindow>, file: &Path) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(960, 600));
    window.show().unwrap();
    window.set_page(Page::Home);
    window.set_confirm_starts_downloads(true);
    window.set_confirm_internet(true);
    save(screen, &window, file, (960, 600));
}

/// An answer with code whose lines do not fit, written piece by piece while the
/// window is `widths[0]` wide and then drawn `widths[1]` wide.
fn draw_code(screen: &Rc<MinimalSoftwareWindow>, file: &Path, widths: [u32; 2]) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(widths[0], 900));
    window.show().unwrap();
    window.set_page(Page::Home);
    let chats = tempfile::tempdir().unwrap();
    let mut session = ChatSession::new(
        ChatStore::beside(&chats.path().join("identity.key")),
        1_765_000_000_000,
    );
    let (generation, _) = session
        .send(
            "Dame la consulta para buscar redes y seguridad informática, sin los servicios de \
             red, escrita tal y como tengo que ponerla en el buscador de la biblioteca",
            10,
        )
        .unwrap();
    let models = Models::attach(&window, iamule_control::API_HTTP);
    let answer = format!(
        "Así:\n```\n(technology AND networking) AND (technology AND computer_security) NOT \
         (technology AND networking AND network_services)\n```\nVarias:\n```python\n{}\n{}\n{}\n```\n\
         Una palabra:\n```\n{}\n```\nDespués del código va este texto.",
        "result = search(query='technology AND networking', limit=100, offset=0, sort='date')",
        "print(f'found {len(result)} results for the query given by the person at the chat')",
        "# and a last comment that is also longer than the bubble of the chat can ever be",
        "x".repeat(200),
    );
    for piece in answer.split_inclusive(' ') {
        session.on_event(generation, Event::Text(piece.into()), 11);
        models.show_chat(&window, &session, None, None, 11, &Duty::default());
        slint::platform::update_timers_and_animations();
        screen.request_redraw();
        screen.draw_if_needed(|renderer| {
            let mut pixels = vec![Rgb8Pixel::default(); (widths[0] * 900) as usize];
            renderer.render(&mut pixels, widths[0] as usize);
        });
    }
    session.on_event(generation, Event::Done, 12);
    models.show_chat(&window, &session, None, None, 12, &Duty::default());
    screen.set_size(slint::PhysicalSize::new(widths[1], 900));
    save(screen, &window, file, (widths[1], 900));
}

/// The Network screen with three nodes, whose lists of models differ in length.
fn draw_network(screen: &Rc<MinimalSoftwareWindow>, file: &Path, size: (u32, u32), selected: i32) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    screen.set_size(slint::PhysicalSize::new(size.0, size.1));
    window.show().unwrap();
    window.set_page(Page::Network);
    // Name, this PC, working, what it serves, latency and priority.
    let nodes = [
        ("Este PC", true, true, "Qwen3 4B", "—", ""),
        (
            "Salón",
            false,
            true,
            "Qwen3 4B, Qwen3.5 9B",
            "12 ms",
            "Muy alta",
        ),
        (
            "…e5f6a7b8",
            false,
            false,
            "Qwen3 4B, Qwen3.5 9B, Qwen3 14B, GLM-4.7 Flash, Qwen3.6 35B",
            "48 ms",
            "Normal",
        ),
    ];
    let peers: Vec<PeerRow> = (nodes.iter())
        .map(
            |&(name, local, working, serving, latency, priority)| PeerRow {
                name: name.into(),
                local,
                working,
                serving: serving.into(),
                latency: latency.into(),
                priority: priority.into(),
                preferred: priority == "Muy alta",
                ..PeerRow::default()
            },
        )
        .collect();
    window.set_peers(peers.as_slice().into());
    let model = |name: &str,
                 spread: &str,
                 speed: &str,
                 covered: &str,
                 fraction,
                 state: &str,
                 state_kind| ModelRow {
        name: name.into(),
        spread: spread.into(),
        speed: speed.into(),
        covered: covered.into(),
        fraction,
        state: state.into(),
        state_kind,
        ..ModelRow::default()
    };
    let models = [
        model(
            "Qwen3 4B",
            "En 3 PC",
            "≈ 101,5 tok/s",
            "100 %",
            1.0,
            "Listo",
            0,
        ),
        model(
            "Qwen3.5 9B",
            "Repartido entre 2 PC",
            "≈ 13,9 tok/s",
            "100 %",
            1.0,
            "Listo",
            0,
        ),
        model("Qwen3.6 35B", "En 1 PC", "", "30 %", 0.3, "Incompleto", 2),
    ];
    window.set_models(models.as_slice().into());
    let node = |node_index, short: &str, local, text: &str| NodeRow {
        model_index: 1,
        node_index,
        short: short.into(),
        local,
        text: text.into(),
    };
    let nodes = [
        node(0, "", true, "capas 0–15"),
        node(1, "Salón", false, "capas 16–31"),
    ];
    window.set_model_nodes(nodes.as_slice().into());
    let segments = [0, 1].map(|node_index| SegmentRow {
        model_index: 1,
        node_index,
        start: node_index as f32 / 2.0,
        len: 0.5,
        kind: 0,
    });
    window.set_model_segments(segments.as_slice().into());
    window.set_selected_model(selected);
    window.set_credits("1.234".into());
    save(screen, &window, file, size);
}

/// The startup screen with the steps before `step` done; the smallest one has a problem too.
fn draw_startup(
    screen: &Rc<MinimalSoftwareWindow>,
    file: &Path,
    size: (u32, u32),
    theme: &str,
    step: usize,
) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    set_theme(&window, theme);
    screen.set_size(slint::PhysicalSize::new(size.0, size.1));
    window.show().unwrap();
    let labels = [
        "Arrancando",
        "Buscando nodos",
        "Cargando el modelo",
        "Preparándolo",
    ];
    let rows: Vec<StartupRow> = labels
        .into_iter()
        .enumerate()
        .map(|(i, label)| StartupRow {
            label: label.into(),
            mark: match i.cmp(&step) {
                std::cmp::Ordering::Less => StartupMark::Done,
                std::cmp::Ordering::Equal => StartupMark::Running,
                std::cmp::Ordering::Greater => StartupMark::Pending,
            },
            note: if i == 2 && step == 3 {
                "Qwen3.5 9B"
            } else {
                ""
            }
            .into(),
        })
        .collect();
    window.set_startup_rows(rows.as_slice().into());
    if step == 2 {
        window.set_startup_load("Qwen3.5 9B · 64 %, quedan unos 12 segundos".into());
        window.set_startup_fraction(0.64);
    }
    if size.1 == 600 {
        window.set_startup_problem("Está tardando más de lo habitual.".into());
    }
    window.set_startup_visible(true);
    save(screen, &window, file, size);
}

fn draw(screen: &Rc<MinimalSoftwareWindow>, file: &Path, shot: Shot) {
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    let (width, height) = shot.size;
    screen.set_size(slint::PhysicalSize::new(width, height));
    window.show().unwrap();
    window.set_page(Page::Home);
    window.set_internet(true);
    window
        .global::<ChatModelState>()
        .set_credits("1.234".into());

    let chats = tempfile::tempdir().unwrap();
    let mut session = ChatSession::new(
        ChatStore::beside(&chats.path().join("identity.key")),
        1_765_000_000_000,
    );
    session.set_model(shot.fixed.map(str::to_string));
    let (mut library, mut status) = (library(), status(shot.peers));
    if !shot.peers {
        (
            library.models[1].serving_net,
            library.models[1].network_covers,
        ) = (false, false);
    }
    let mut duty = shot.duty;
    if shot.stopped {
        duty.can_lend = false;
        duty.down = Some(view::Down::Stopped);
    }
    if let Some((id, _)) = &duty.loan {
        // The node already switched to the model on loan.
        let name = view::library_model(Some(&library), id)
            .unwrap()
            .label
            .clone();
        status.nodes.local.layers[0].model = name;
        duty.loading = false;
        for model in &mut library.models {
            model.serving_here = model.id == *id;
            model.network_covers |= model.serving_here;
        }
        // The other PC is the one that holds Qwen3 4B now.
        library.models[0].serving_net = true;
        // This node left Qwen3 4B to the other PC and holds the lent model.
        let mut mine = status.network[1].clone();
        mine.nodes.truncate(1);
        (mine.id, mine.name) = (Some(id.clone()), status.nodes.local.layers[0].model.clone());
        status.network[1].nodes.remove(0);
        status.network.push(mine);
    }
    let models = Rc::new(Models::attach(&window, iamule_control::API_HTTP));
    window.on_chat_model_query({
        let models = models.clone();
        move |query| models.search_chat_models(&query)
    });
    let now = Now {
        library: Some(&library),
        status: Some(&status),
        stopped: shot.stopped,
        api_up: !shot.stopped,
    };
    window.set_this_pc_line(view::this_pc_line(now, &duty, None).into());
    window.set_network_line(view::network_line(now, true).into());
    window.set_has_duty(duty.loan.is_some());
    models.show_chat(
        &window,
        &session,
        Some(&status),
        Some(&library),
        1_765_000_000,
        &duty,
    );
    if shot.picker {
        ElementHandle::find_by_accessible_label(&window, "Modelo del chat")
            .next()
            .expect("the selector")
            .invoke_accessible_default_action();
    }

    save(screen, &window, file, shot.size);
}

/// Renders the shown window to `file` and hides it.
fn save(
    screen: &Rc<MinimalSoftwareWindow>,
    window: &AppWindow,
    file: &Path,
    (width, height): (u32, u32),
) {
    let mut pixels = vec![Rgb8Pixel::default(); (width * height) as usize];
    // Twice: what changes with the first layout is drawn in the second.
    for _ in 0..2 {
        slint::platform::update_timers_and_animations();
        screen.request_redraw();
        screen.draw_if_needed(|renderer| {
            renderer.render(&mut pixels, width as usize);
        });
    }
    window.hide().unwrap();
    let rgb: Vec<u8> = pixels.iter().flat_map(|p| [p.r, p.g, p.b]).collect();
    std::fs::write(file, png(width, height, &rgb)).unwrap();
}

/// An RGB PNG, with what is already here: flate2 compresses and checksums.
fn png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let mut lines = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    for line in rgb.chunks(width as usize * 3) {
        lines.write_all(&[0]).unwrap();
        lines.write_all(line).unwrap();
    }
    let header = [
        &width.to_be_bytes()[..],
        &height.to_be_bytes(),
        &[8, 2, 0, 0, 0],
    ]
    .concat();
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (kind, data) in [
        (b"IHDR", header),
        (b"IDAT", lines.finish().unwrap()),
        (b"IEND", Vec::new()),
    ] {
        let mut crc = flate2::Crc::new();
        crc.update(kind);
        crc.update(&data);
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(kind);
        out.extend(data);
        out.extend(crc.sum().to_be_bytes());
    }
    out
}
