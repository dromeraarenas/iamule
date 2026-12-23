//! The window, driven with Slint's testing backend: no screen, no event loop.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::agents::{ActivityReply, AgentsReply, Entry};
use iamule_desktop::bridge::{Models, no_data};
use iamule_desktop::chat::Event;
use iamule_desktop::chats::{ChatStore, Usage};
use iamule_desktop::client::Fetch;
use iamule_desktop::downloads::Downloads;
use iamule_desktop::library::Library;
use iamule_desktop::session::{ChatSession, loading};
use iamule_desktop::status::Status;
use iamule_desktop::{AppWindow, ChatModelState, KeyValue, Page, StartupMark, StartupRow, Theme};
use slint::{ComponentHandle, Model};

const FIXTURE: &str = include_str!("fixtures/status.json");
const LIBRARY: &str = include_str!("fixtures/library.json");
const DOWNLOADS: &str = include_str!("fixtures/downloads.json");

fn window() -> AppWindow {
    i_slint_backend_testing::init_no_event_loop();
    // The strings these tests look for are Spanish.
    let window = AppWindow::new().expect("the window is built");
    // After the window: building it picks the system's language.
    iamule_desktop::i18n::select("es");
    window
}

/// A chat session whose notices are in Spanish, as the window's texts are.
fn spanish_session(store: ChatStore) -> ChatSession {
    iamule_desktop::i18n::select("es");
    ChatSession::new(store, 1_765_000_000_000)
}

fn attach(window: &AppWindow) -> Models {
    Models::attach(window, iamule_control::API_HTTP)
}

fn fixture() -> Status {
    serde_json::from_str(FIXTURE).expect("the fixture parses")
}

fn library_fixture() -> Library {
    serde_json::from_str(LIBRARY).expect("the library fixture parses")
}

/// The Downloads screen with two models of the fixture on this PC's disk.
fn disk_window() -> (AppWindow, Models) {
    let window = window();
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 1400));
    window.set_page(Page::Downloads);
    let models = attach(&window);
    let mut library = library_fixture();
    library.download.running = false;
    for model in &mut library.models {
        model.disk_bytes.bytes = 0;
        if model.id == "qwen3.5-0.8b" {
            model.status = "listo".into();
            model.deletable = true;
            model.disk_bytes.bytes = 1 << 30;
        } else if model.id == "qwen3-4b" {
            model.selected = true;
            model.disk_bytes.bytes = 3 << 30;
        }
    }
    models.show_library(&window, Some(&library));
    (window, models)
}

/// Collects the ids a callback fires with.
fn recorder() -> Rc<RefCell<Vec<String>>> {
    Rc::default()
}

fn find(window: &AppWindow, label: &str) -> ElementHandle {
    ElementHandle::find_by_accessible_label(window, label)
        .next()
        .unwrap_or_else(|| panic!("no element labelled {label:?}"))
}

fn click(window: &AppWindow, label: &str) {
    find(window, label).invoke_accessible_default_action();
}

fn counter() -> Rc<Cell<u32>> {
    Rc::new(Cell::new(0))
}

fn press(window: &AppWindow, key: impl Into<slint::SharedString>) {
    let text = key.into();
    let w = window.window();
    w.dispatch_event(slint::platform::WindowEvent::KeyPressed { text: text.clone() });
    w.dispatch_event(slint::platform::WindowEvent::KeyReleased { text });
}

/// Wires the callback as `main.rs` does: the chosen theme becomes the window's theme.
fn themes_applied(window: &AppWindow) -> Rc<RefCell<Vec<String>>> {
    let chosen = recorder();
    window.on_theme_chosen({
        let (chosen, weak) = (chosen.clone(), window.as_weak());
        move |theme| {
            chosen.borrow_mut().push(theme.to_string());
            weak.unwrap().set_theme(theme);
        }
    });
    chosen
}

#[test]
fn the_theme_switch_is_on_every_page_and_toggles_at_once() {
    let window = window();
    let chosen = themes_applied(&window);
    for page in [Page::Home, Page::Network, Page::Settings, Page::About] {
        window.set_page(page);
        find(&window, "Tema oscuro");
    }
    assert_eq!(
        find(&window, "Tema oscuro").accessible_checked(),
        Some(true)
    );
    click(&window, "Tema oscuro");
    slint::platform::update_timers_and_animations();
    assert_eq!(chosen.borrow().as_slice(), &["light"]);
    assert!(!window.global::<Theme>().get_dark());
    assert_eq!(
        find(&window, "Tema oscuro").accessible_checked(),
        Some(false)
    );
    click(&window, "Tema oscuro");
    assert_eq!(chosen.borrow().as_slice(), &["light", "dark"]);
}

#[test]
fn the_theme_switch_and_the_settings_selector_share_one_state() {
    let window = window();
    let _chosen = themes_applied(&window);
    window.set_page(Page::Settings);
    click(&window, "Tema oscuro");
    slint::platform::update_timers_and_animations();
    assert_eq!(
        find(&window, "Tema").accessible_value().as_deref(),
        Some("Claro")
    );
    find(&window, "Tema").set_accessible_value("Oscuro");
    slint::platform::update_timers_and_animations();
    assert_eq!(
        find(&window, "Tema oscuro").accessible_checked(),
        Some(true)
    );
}

#[test]
fn the_theme_switch_leaves_system_for_an_explicit_theme() {
    let window = window();
    let chosen = themes_applied(&window);
    window.set_theme("system".into());
    slint::platform::update_timers_and_animations();
    let dark = window.global::<Theme>().get_dark();
    assert_eq!(
        find(&window, "Tema oscuro").accessible_checked(),
        Some(dark)
    );
    click(&window, "Tema oscuro");
    assert_eq!(
        chosen.borrow().as_slice(),
        &[if dark { "light" } else { "dark" }]
    );
}

#[test]
fn the_theme_switch_works_read_only() {
    let window = window();
    let chosen = themes_applied(&window);
    window.set_read_only(true);
    assert_eq!(
        find(&window, "Tema oscuro").accessible_enabled(),
        Some(true)
    );
    click(&window, "Tema oscuro");
    assert_eq!(chosen.borrow().len(), 1);
}

#[test]
fn the_theme_switch_fits_in_the_sidebar() {
    let window = window();
    let switch = find(&window, "Tema oscuro");
    let (at, size) = (switch.absolute_position(), switch.size());
    assert!(
        at.x >= 0.0 && at.x + size.width <= 56.0,
        "x {} width {}",
        at.x,
        size.width
    );
    let settings = find(&window, "Ajustes").absolute_position();
    assert!(
        at.y + size.height <= settings.y,
        "the switch sits above the gear, apart from it"
    );
}

#[test]
fn the_theme_switch_is_reached_with_tab_and_toggled_with_space() {
    let window = window();
    let chosen = themes_applied(&window);
    window.set_page(Page::About);
    for _ in 0..60 {
        press(&window, slint::platform::Key::Tab);
        press(&window, " ");
        if !chosen.borrow().is_empty() {
            return;
        }
    }
    panic!("Tab never reached the theme switch");
}

#[test]
fn the_settings_button_is_reached_with_tab_and_opened_with_the_keyboard() {
    let window = window();
    window.set_page(Page::About);
    // Walks the focus chain pressing Space on each stop: the sidebar entries change the
    // page one after another until the gear opens Settings.
    for _ in 0..60 {
        press(&window, slint::platform::Key::Tab);
        press(&window, " ");
        if window.get_page() == Page::Settings {
            return;
        }
    }
    panic!("Tab never reached the Settings button");
}

#[test]
fn the_window_opens_on_home_in_dark() {
    let window = window();
    assert_eq!(window.get_page(), Page::Home);
    assert!(window.global::<Theme>().get_dark());
}

#[test]
fn hovering_a_sidebar_entry_shows_its_label_beside_the_bar() {
    let window = window();
    let button = find(&window, "Descargas");
    let (at, size) = (button.absolute_position(), button.size());
    window
        .window()
        .dispatch_event(slint::platform::WindowEvent::PointerMoved {
            position: slint::LogicalPosition::new(
                at.x + size.width / 2.0,
                at.y + size.height / 2.0,
            ),
        });
    let labels: Vec<_> = ElementHandle::find_by_accessible_label(&window, "Descargas").collect();
    assert_eq!(labels.len(), 2, "the button and its hint");
    assert!(
        labels
            .iter()
            .any(|label| label.absolute_position().x >= 56.0)
    );
}

#[test]
fn the_connection_hint_fits_inside_the_window() {
    let window = window();
    window.set_running(true);
    window.set_can_stop(true);
    let text = "Buscando nodos en la red local…";
    window.set_connection(text.into());
    // The layout is in logical pixels, so this holds at any scale; the testing backend cannot
    // simulate 150 % (it lays out at scale 1 whatever `ScaleFactorChanged` says), which is
    // checked on screen by the E2E captures.
    let button = find(&window, "Parar nodo");
    let (at, size) = (button.absolute_position(), button.size());
    window
        .window()
        .dispatch_event(slint::platform::WindowEvent::PointerMoved {
            position: slint::LogicalPosition::new(
                at.x + size.width / 2.0,
                at.y + size.height / 2.0,
            ),
        });
    let hint = ElementHandle::find_by_accessible_label(&window, text)
        .find(|e| e.absolute_position().x >= 56.0)
        .expect("the hint beside the bar");
    let (at, size) = (hint.absolute_position(), hint.size());
    let whole = window
        .window()
        .size()
        .to_logical(window.window().scale_factor());
    assert!(at.x + size.width <= whole.width, "cut on the right");
    assert!(
        at.y >= 0.0 && at.y + size.height <= whole.height,
        "cut vertically"
    );
}

#[test]
fn about_names_the_author_and_the_agpl_licence() {
    let window = window();
    window.set_page(Page::About);
    find(&window, "© 2026 David Romera Arenas");
    find(
        &window,
        "Software libre bajo la licencia GNU AGPL-3.0-only.",
    );
    find(&window, "Código fuente: github.com/dromeraarenas/iamule");
    assert!(
        ElementHandle::find_by_accessible_label(&window, "Licencia Apache-2.0")
            .next()
            .is_none()
    );
}

#[test]
fn the_slint_badge_on_about_has_a_contained_size() {
    let window = window();
    window.set_page(Page::About);
    let size = find(&window, "#MadeWithSlint").size();
    assert!(
        (48.0..=64.0).contains(&size.height),
        "height {}",
        size.height
    );
    assert!(size.width <= 240.0, "width {}", size.width);
}

#[test]
fn the_node_button_describes_the_connection_step() {
    let window = window();
    window.set_running(true);
    window.set_can_stop(true);
    window.set_connection("Buscando nodos en la red local…".into());
    let button = find(&window, "Parar nodo");
    assert_eq!(
        button.accessible_description().as_deref(),
        Some("Buscando nodos en la red local…")
    );
}

#[test]
fn home_shows_the_connection_step() {
    let window = window();
    window.set_connection("Conectado a 2 nodos".into());
    assert!(
        ElementHandle::find_by_accessible_label(&window, "Conectado a 2 nodos")
            .next()
            .is_some()
    );
    assert!(
        ElementHandle::find_by_accessible_label(&window, "Conexión del nodo")
            .next()
            .is_some()
    );
}

#[test]
fn every_sidebar_entry_shows_its_page() {
    let window = window();
    for (label, page) in [
        ("Inicio", Page::Home),
        ("Red", Page::Network),
        ("Descargas", Page::Downloads),
        ("Créditos", Page::Credits),
        ("Ajustes", Page::Settings),
        ("Acerca de", Page::About),
    ] {
        // Move away first, so a page that was already shown does not pass by luck.
        window.set_page(if page == Page::Home {
            Page::About
        } else {
            Page::Home
        });
        click(&window, label);
        assert_eq!(window.get_page(), page, "{label}");
    }
}

#[test]
fn the_light_theme_turns_dark_off() {
    let window = window();
    window.set_theme("light".into());
    slint::platform::update_timers_and_animations();
    assert!(!window.global::<Theme>().get_dark());
    window.set_theme("dark".into());
    slint::platform::update_timers_and_animations();
    assert!(window.global::<Theme>().get_dark());
}

#[test]
fn the_about_page_credits_slint() {
    let window = window();
    window.set_page(Page::About);
    window.set_version("0.1.0".into());
    let found = i_slint_backend_testing::ElementQuery::from_root(&window)
        .match_descendants()
        .match_predicate(|element| {
            element
                .accessible_label()
                .is_some_and(|label| label.contains("Slint"))
        })
        .find_first();
    assert!(found.is_some(), "the page must credit Slint");
}

#[test]
fn read_only_disables_the_start_and_stop_buttons_and_shows_the_notice() {
    let window = window();
    window.set_running(true);
    window.set_can_start(false);
    window.set_can_stop(false);
    window.set_read_only(true);
    let notice = "Hay un nodo de IAMule abierto fuera de la app: solo lectura.";
    window.set_notice(notice.into());
    let button = find(&window, "Iniciar nodo");
    assert_eq!(button.accessible_enabled(), Some(false));
    assert!(
        ElementHandle::find_by_accessible_label(&window, notice)
            .next()
            .is_some()
    );
}

#[test]
fn the_global_notice_is_a_band_with_its_text() {
    let window = window();
    let notice = "Hay un nodo de IAMule abierto fuera de la app: solo lectura.";
    window.set_notice(notice.into());
    find(&window, notice);
}

#[test]
fn the_start_button_fires_start_clicked() {
    let window = window();
    window.set_can_start(true);
    let clicks = counter();
    window.on_start_clicked({
        let clicks = clicks.clone();
        move || clicks.set(clicks.get() + 1)
    });
    click(&window, "Iniciar nodo");
    assert_eq!(clicks.get(), 1);
}

#[test]
fn the_stop_button_replaces_the_start_button_while_running() {
    let window = window();
    window.set_running(true);
    window.set_can_stop(true);
    let clicks = counter();
    window.on_stop_clicked({
        let clicks = clicks.clone();
        move || clicks.set(clicks.get() + 1)
    });
    click(&window, "Parar nodo");
    assert_eq!(clicks.get(), 1);
}

#[test]
fn the_internet_dialog_offers_connect_local_and_cancel() {
    let window = window();
    window.set_confirm_internet(true);
    let (connect, local, cancel) = (counter(), counter(), counter());
    window.on_internet_confirmed({
        let n = connect.clone();
        move || n.set(n.get() + 1)
    });
    window.on_local_chosen({
        let n = local.clone();
        move || n.set(n.get() + 1)
    });
    window.on_internet_cancelled({
        let n = cancel.clone();
        move || n.set(n.get() + 1)
    });
    for (label, count) in [
        ("Conectar", &connect),
        ("Solo local", &local),
        ("Cancelar", &cancel),
    ] {
        window.set_confirm_internet(true);
        click(&window, label);
        assert_eq!(count.get(), 1, "{label}");
        assert!(!window.get_confirm_internet(), "{label} closes the dialog");
    }
}

#[test]
fn the_welcome_screen_answers_with_the_mode_and_the_download_box() {
    let window = window();
    window.set_welcome(true);
    let answers = Rc::new(RefCell::new(Vec::new()));
    window.on_welcome_chosen({
        let answers = answers.clone();
        move |internet, download| answers.borrow_mut().push((internet, download))
    });
    for (label, unticks) in [
        ("Internet", false),
        ("Solo local", false),
        ("Internet", true),
    ] {
        window.set_welcome(true);
        if unticks {
            click(&window, "Descargar ya el modelo recomendado y compartirlo");
        }
        click(&window, label);
        assert!(!window.get_welcome(), "{label} closes the screen");
    }
    assert_eq!(
        *answers.borrow(),
        [(true, true), (false, true), (true, false)]
    );
}

#[test]
fn the_startup_page_lists_four_steps_and_offers_to_enter_only_with_a_problem() {
    let window = window();
    use StartupMark::{Done, Pending, Running, Skipped};
    let row = |label: &str, mark, note: &str| StartupRow {
        label: label.into(),
        mark,
        note: note.into(),
    };
    window.set_startup_rows(
        [
            row("Arrancando", Done, ""),
            row("Buscando nodos", Running, ""),
            row("Cargando el modelo", Pending, "Una nota"),
            row("Preparándolo", Skipped, ""),
        ]
        .as_slice()
        .into(),
    );
    window.set_startup_visible(true);
    for label in [
        "Arrancando",
        "Buscando nodos",
        "Cargando el modelo",
        "Preparándolo",
        "Una nota",
    ] {
        find(&window, label);
    }
    let enter = "Entrar de todos modos";
    assert!(
        ElementHandle::find_by_accessible_label(&window, enter)
            .next()
            .is_none()
    );
    let skips = counter();
    window.on_startup_skip({
        let skips = skips.clone();
        move || skips.set(skips.get() + 1)
    });
    window.set_startup_problem("Está tardando".into());
    find(&window, "Está tardando");
    click(&window, enter);
    assert_eq!(skips.get(), 1);
}

#[test]
fn the_keyboard_does_not_reach_what_the_startup_page_covers() {
    let window = window();
    window.set_can_start(true);
    window.set_startup_visible(true);
    let done = counter();
    window.on_start_clicked({
        let done = done.clone();
        move || done.set(done.get() + 1)
    });
    window.on_chat_new({
        let done = done.clone();
        move || done.set(done.get() + 1)
    });
    window.on_theme_chosen({
        let done = done.clone();
        move |_| done.set(done.get() + 1)
    });
    for _ in 0..30 {
        press(&window, slint::platform::Key::Tab);
        press(&window, " ");
        press(&window, "\n");
    }
    assert_eq!(done.get(), 0);
}

#[test]
fn home_warns_when_nobody_can_connect_and_offers_to_retry() {
    let window = window();
    window.set_reach_notice("Nadie puede conectar".into());
    let clicks = counter();
    window.on_port_retry({
        let clicks = clicks.clone();
        move || clicks.set(clicks.get() + 1)
    });
    click(&window, "Reintentar abrir el puerto");
    assert_eq!(clicks.get(), 1);
    // Waiting for the verdict: the banner stays, the button does not act.
    window.set_reach_checking(true);
    assert_eq!(
        find(&window, "Reintentar abrir el puerto").accessible_enabled(),
        Some(false)
    );
    window.set_reach_checking(false);
    window.set_reach_open(true);
    window.set_reach_notice("Puerto abierto".into());
    find(&window, "Puerto abierto");
    assert!(missing(&window, "Reintentar abrir el puerto"));
}

#[test]
fn home_asks_before_moving_up_to_a_bigger_model() {
    let window = window();
    assert!(missing(&window, "Cambiar y descargar"));
    window.set_upgrade_model("Qwen3-14B".into());
    let (yes, no) = (counter(), counter());
    window.on_upgrade_answered({
        let (yes, no) = (yes.clone(), no.clone());
        move |accepted| {
            let answers = if accepted { &yes } else { &no };
            answers.set(answers.get() + 1);
        }
    });
    find(&window, "La red puede con Qwen3-14B.");
    click(&window, "Cambiar y descargar");
    click(&window, "Ahora no");
    assert_eq!((yes.get(), no.get()), (1, 1));
}

#[test]
fn the_network_page_lists_the_peers_of_the_fixture() {
    let window = window();
    let models = attach(&window);
    models.apply(&window, &fixture());
    // This PC, the node that serves layers, and the one connected that serves none.
    assert_eq!(window.get_peers().row_count(), 3);
    assert_eq!(window.get_peers().row_data(1).unwrap().link, "Por relé");
    let idle = window.get_peers().row_data(2).unwrap();
    assert_eq!(
        (idle.serving.as_str(), idle.link.as_str()),
        ("sin capas", "Directa")
    );
    assert_eq!(window.get_peers().row_data(0).unwrap().link, "Este PC");
    assert_eq!(window.get_data_state(), "");
}

#[test]
fn opening_a_model_shows_which_node_serves_each_tramo() {
    let window = window();
    window.set_page(Page::Network);
    let models = attach(&window);
    models.apply(&window, &fixture());
    assert_eq!(window.get_selected_model(), -1);
    click(&window, "Qwen3-4B-Q4_K_M");
    assert_eq!(window.get_selected_model(), 0);
    assert_eq!(window.get_model_nodes().row_count(), 2);
    assert_eq!(window.get_model_segments().row_count(), 2);
    // Clicking again closes it.
    click(&window, "Qwen3-4B-Q4_K_M");
    assert_eq!(window.get_selected_model(), -1);
}

#[test]
fn with_the_api_down_the_page_says_there_is_no_data() {
    let window = window();
    let models = attach(&window);
    models.show(&window, &Fetch::Down);
    assert_eq!(window.get_data_state(), no_data());
    assert_eq!(window.get_peers().row_count(), 0);
}

#[test]
fn an_empty_network_shows_the_empty_state() {
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Network);
    models.show(&window, &Fetch::Down);
    find(&window, "Todavía no hay nodos en la red");
}

#[test]
fn no_models_shows_the_empty_state() {
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Network);
    let mut status = fixture();
    status.network.clear();
    models.apply(&window, &status);
    find(&window, "Ningún nodo sirve todavía ningún modelo.");
}

#[test]
fn the_last_good_rows_stay_when_the_api_stops_answering() {
    let window = window();
    let models = attach(&window);
    models.apply(&window, &fixture());
    models.show(&window, &Fetch::Starting);
    assert_eq!(window.get_peers().row_count(), 3);
    assert_eq!(window.get_data_state(), "Arrancando…");
}

#[test]
fn the_folder_hint_offers_the_picker() {
    let window = window();
    let models = attach(&window);
    models.show(&window, &Fetch::Ok(Box::new(fixture())));
    assert!(window.get_folder_hint());

    let label = "¿Ya tienes modelos descargados? Elige su carpeta";
    window.set_page(Page::Home);
    find(&window, label);
    let picks = counter();
    window.on_pick_models_folder({
        let picks = picks.clone();
        move || picks.set(picks.get() + 1)
    });
    click(&window, "Elegir carpeta…");
    assert_eq!(picks.get(), 1);

    window.set_page(Page::Downloads);
    find(&window, label);
    click(&window, "Elegir carpeta…");
    assert_eq!(picks.get(), 2);
}

#[test]
fn without_the_hint_no_picker_takes_room_on_home_or_downloads() {
    let window = window();
    let models = attach(&window);
    let mut status = fixture();
    status.models_dir.as_mut().unwrap().source = "config".into();
    models.show(&window, &Fetch::Ok(Box::new(status)));
    assert!(!window.get_folder_hint());

    for page in [Page::Home, Page::Downloads] {
        window.set_page(page);
        assert!(
            ElementHandle::find_by_accessible_label(&window, "Elegir carpeta…")
                .next()
                .is_none()
        );
    }
}

#[test]
fn the_fixture_hides_the_empty_states() {
    let (_dir, session) = session_answered();
    let (window, models) = home_shown(&session);
    window.set_page(Page::Home);
    show(&models, &window, &agents_fixture());
    models.apply(&window, &fixture());
    window.set_page(Page::Network);
    models.show(&window, &Fetch::Ok(Box::new(fixture())));
    window.set_page(Page::Network);
    models.apply(&window, &fixture());
    for title in [
        "Todavía no hay nodos en la red",
        "Aún no tienes modelos",
        "Te damos la bienvenida a IAMule",
    ] {
        assert!(missing(&window, title), "{title}");
    }
}

const AGENTS: &str = include_str!("fixtures/agents.json");
const ACTIVITY: &str = include_str!("fixtures/activity.json");
const NOW: u64 = 1_765_000_120;

fn agents_fixture() -> AgentsReply {
    serde_json::from_str(AGENTS).expect("the fixture parses")
}

fn activity_fixture() -> Vec<Entry> {
    let reply: ActivityReply = serde_json::from_str(ACTIVITY).expect("the fixture parses");
    reply.entries
}

fn agents_shown(window: &AppWindow) -> Models {
    let models = attach(window);
    window.set_page(Page::Home);
    show(&models, window, &agents_fixture());
    models
}

fn show(models: &Models, window: &AppWindow, reply: &AgentsReply) {
    models.show_agents(window, reply, &activity_fixture(), Some(&fixture()), NOW);
}

fn missing(window: &AppWindow, label: &str) -> bool {
    ElementHandle::find_by_accessible_label(window, label)
        .next()
        .is_none()
}

/// An element whose accessible value is `value`.
fn has_value(window: &AppWindow, value: &str) -> bool {
    let value = value.to_string();
    i_slint_backend_testing::ElementQuery::from_root(window)
        .match_descendants()
        .match_predicate(move |element| element.accessible_value().is_some_and(|v| v == value))
        .find_first()
        .is_some()
}

/// The strings a callback of the window was called with.
fn calls() -> Rc<RefCell<Vec<String>>> {
    Rc::default()
}

#[test]
fn the_home_page_lists_the_agents_and_those_without_a_key() {
    let window = window();
    let _models = agents_shown(&window);
    assert_eq!(window.get_agents().row_count(), 3);
    find(&window, "OpenCode");
    find(&window, "Desconocida (OpenCode)");
    find(&window, "Añadir clave");
}

#[test]
fn selecting_an_agent_shows_its_activity() {
    let window = window();
    let models = agents_shown(&window);
    let selected = calls();
    window.on_agent_selected({
        let selected = selected.clone();
        move |key| selected.borrow_mut().push(key.to_string())
    });
    click(&window, "OpenCode");
    assert_eq!(*selected.borrow(), ["opencode"]);
    assert_eq!(window.get_selected_agent(), "opencode");
    show(&models, &window, &agents_fixture());
    assert_eq!(window.get_agent_activity().row_count(), 4);
    assert_eq!(
        window.get_agent_activity().row_data(0).unwrap().note,
        "pedido qwen3-14b, no disponible: atendido por qwen3-4b"
    );
}

#[test]
fn a_selection_that_disappears_is_cleared() {
    let window = window();
    let models = agents_shown(&window);
    window.set_selected_agent("opencode".into());
    show(&models, &window, &agents_fixture());
    assert_eq!(window.get_agent_activity().row_count(), 4);
    let mut reply = agents_fixture();
    reply.agents.retain(|agent| agent.id != "opencode");
    reply.unknown.clear();
    show(&models, &window, &reply);
    assert_eq!(window.get_selected_agent(), "");
    assert_eq!(window.get_agent_activity().row_count(), 0);
    assert_eq!(window.get_agent_key(), "");
}

#[test]
fn creating_an_agent_asks_for_a_name_and_sends_it() {
    let window = window();
    let _models = agents_shown(&window);
    let created = calls();
    window.on_agent_create({
        let created = created.clone();
        move |name| created.borrow_mut().push(name.to_string())
    });
    click(&window, "+ Agente");
    find(&window, "Nombre del agente").set_accessible_value("Mi agente");
    click(&window, "Crear");
    assert_eq!(*created.borrow(), ["Mi agente"]);
    // An empty name sends nothing, and the dialog stays for the person to fix it.
    click(&window, "+ Agente");
    click(&window, "Crear");
    assert_eq!(created.borrow().len(), 1);
    find(&window, "Nombre del agente");
    click(&window, "Cancelar");
    assert!(missing(&window, "Nombre del agente"));
}

#[test]
fn adding_a_key_to_those_without_one_offers_their_kind_as_the_name() {
    let window = window();
    let _models = agents_shown(&window);
    click(&window, "Añadir clave");
    let name = find(&window, "Nombre del agente");
    assert_eq!(name.accessible_value().as_deref(), Some("OpenCode"));
}

#[test]
fn removing_access_asks_first() {
    let window = window();
    let models = agents_shown(&window);
    window.set_selected_agent("opencode".into());
    show(&models, &window, &agents_fixture());
    let revoked = calls();
    window.on_agent_revoke({
        let revoked = revoked.clone();
        move |id| revoked.borrow_mut().push(id.to_string())
    });
    click(&window, "Quitar acceso");
    assert!(revoked.borrow().is_empty(), "nothing before the answer");
    click(&window, "Cancelar");
    assert!(revoked.borrow().is_empty());
    click(&window, "Quitar acceso");
    click(&window, "Confirmar quitar acceso");
    assert_eq!(*revoked.borrow(), ["opencode"]);
}

#[test]
fn deleting_an_agent_asks_first_and_also_works_on_one_without_access() {
    let window = window();
    let models = agents_shown(&window);
    let deleted = calls();
    window.on_agent_delete({
        let deleted = deleted.clone();
        move |id| deleted.borrow_mut().push(id.to_string())
    });
    // "vscode" has no access: it is what piles up in the list.
    for id in ["opencode", "vscode"] {
        window.set_selected_agent(id.into());
        show(&models, &window, &agents_fixture());
        click(&window, "Borrar");
        click(&window, "Cancelar");
        assert!(
            deleted.borrow().iter().all(|done| done != id),
            "nothing before the answer"
        );
        click(&window, "Borrar");
        click(&window, "Confirmar borrar agente");
        assert_eq!(deleted.borrow().last().map(String::as_str), Some(id));
    }
    assert_eq!(deleted.borrow().len(), 2);
}

#[test]
fn renaming_an_agent_offers_its_name_and_sends_the_new_one() {
    let window = window();
    let models = agents_shown(&window);
    let renamed = calls();
    window.on_agent_rename({
        let renamed = renamed.clone();
        move |id, name| renamed.borrow_mut().push(format!("{id}={name}"))
    });
    let current = agents_fixture().agents[0].name.clone();
    let id = agents_fixture().agents[0].id.clone();
    window.set_selected_agent(id.as_str().into());
    show(&models, &window, &agents_fixture());
    click(&window, "Renombrar");
    let field = find(&window, "Nombre del agente");
    assert_eq!(field.accessible_value().as_deref(), Some(current.as_str()));
    field.set_accessible_value("Mi PC");
    click(&window, "Guardar");
    assert_eq!(*renamed.borrow(), [format!("{id}=Mi PC")]);
    // An empty name sends nothing.
    click(&window, "Renombrar");
    find(&window, "Nombre del agente").set_accessible_value("");
    click(&window, "Guardar");
    assert_eq!(renamed.borrow().len(), 1);
}

#[test]
fn the_requests_without_a_key_have_no_rename_or_delete() {
    let window = window();
    let models = agents_shown(&window);
    let key = window.get_agents().iter().find(|r| !r.known).unwrap().key;
    window.set_selected_agent(key);
    show(&models, &window, &agents_fixture());
    assert!(missing(&window, "Renombrar"));
    assert!(missing(&window, "Borrar"));
}

#[test]
fn configuring_opencode_asks_first_and_names_the_file() {
    let window = window();
    let models = agents_shown(&window);
    let path = "C:/Users/u/.config/opencode/opencode.json";
    window.set_opencode_path(path.into());
    window.set_selected_agent("opencode".into());
    show(&models, &window, &agents_fixture());
    let written = counter();
    window.on_opencode_configure({
        let written = written.clone();
        move || written.set(written.get() + 1)
    });
    click(&window, "Configurar OpenCode por mí");
    assert_eq!(written.get(), 0);
    let named = i_slint_backend_testing::ElementQuery::from_root(&window)
        .match_descendants()
        .match_predicate(move |element| {
            element
                .accessible_label()
                .is_some_and(|label| label.contains(path))
        })
        .find_first();
    assert!(named.is_some(), "the dialog says which file it writes");
    click(&window, "Escribir");
    assert_eq!(written.get(), 1);
}

#[test]
fn the_connection_shows_address_key_and_model() {
    let window = window();
    let models = agents_shown(&window);
    window.set_selected_agent("opencode".into());
    show(&models, &window, &agents_fixture());
    for value in [
        "http://127.0.0.1:4667/v1",
        "iam-opencode-0123456789abcdef0123456789abcdef",
        "iamule/auto",
    ] {
        assert!(has_value(&window, value), "{value}");
    }
    find(&window, "Copiar configuración");
    assert!(window.get_config_text().contains("iamule/auto"));
}

#[test]
fn choosing_the_format_changes_the_text_and_the_model_is_sent() {
    let window = window();
    let models = agents_shown(&window);
    window.set_selected_agent("opencode".into());
    show(&models, &window, &agents_fixture());
    let kinds = Rc::new(RefCell::new(Vec::new()));
    window.on_config_kind_chosen({
        let kinds = kinds.clone();
        move |kind| kinds.borrow_mut().push(kind)
    });
    click(&window, "Formato Continue");
    assert_eq!(*kinds.borrow(), [1]);
    assert_eq!(window.get_config_kind(), 1);
    show(&models, &window, &agents_fixture());
    assert!(window.get_config_text().starts_with("models:"));
    assert_eq!(
        window.get_agent_model_options().row_data(0).unwrap(),
        "Auto"
    );
}

#[test]
fn a_revoked_agent_shows_no_key_and_no_model_selector() {
    let window = window();
    let models = agents_shown(&window);
    window.set_selected_agent("vscode".into());
    show(&models, &window, &agents_fixture());
    assert_eq!(window.get_agent_key(), "");
    assert!(missing(&window, "Quitar acceso"));
    assert!(missing(&window, "Copiar configuración"));
    assert!(missing(&window, "Modelo del agente"));
}

#[test]
fn showing_the_same_agents_again_keeps_the_selection_and_the_rows() {
    let window = window();
    let models = agents_shown(&window);
    window.set_selected_agent("opencode".into());
    show(&models, &window, &agents_fixture());
    let before: Vec<_> = window.get_agents().iter().map(|row| row.key).collect();
    show(&models, &window, &agents_fixture());
    let after: Vec<_> = window.get_agents().iter().map(|row| row.key).collect();
    assert_eq!(before, after);
    assert_eq!(window.get_selected_agent(), "opencode");
    assert_eq!(window.get_agent_activity().row_count(), 4);
}

// The chats of the home screen.

/// A session over a temporary store, with the chat answered once.
fn session_answered() -> (tempfile::TempDir, ChatSession) {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    for event in [
        Event::Model("qwen3-4b".into()),
        Event::Text("Madrid".into()),
        Event::Usage(Usage {
            prompt_tokens: 20,
            completion_tokens: 3,
            cached_tokens: 8,
        }),
        Event::Done,
    ] {
        session.on_event(generation, event, 1_765_000_001);
    }
    (dir, session)
}

fn home_shown(session: &ChatSession) -> (AppWindow, Models) {
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    models.show_chat(&window, session, Some(&fixture()), None, NOW);
    models.show_summary(Some(&fixture()));
    show(&models, &window, &agents_fixture());
    (window, models)
}

#[test]
fn home_lists_chats_and_agents_with_their_buttons() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    for label in ["+ Nuevo chat", "+ Agente", "hola", "OpenCode"] {
        find(&window, label);
    }
    assert_eq!(window.get_chats().row_count(), 1);
}

#[test]
fn a_working_agent_shows_for_how_long() {
    let (_dir, session) = session_answered();
    let window = window();
    let models = attach(&window);
    models.show_chat(&window, &session, None, None, NOW);
    // 1765000000 is 3 minutes after the busy agent of the fixture started.
    models.show_agents(
        &window,
        &agents_fixture(),
        &activity_fixture(),
        None,
        1_765_000_000,
    );
    let busy: Vec<String> = window
        .get_agents()
        .iter()
        .map(|a| a.busy.to_string())
        .collect();
    assert_eq!(busy, ["Trabajando 3 min", "En cola", ""]);
    assert_eq!(window.get_agents().row_data(0).unwrap().busy_kind, 2);
    assert_eq!(window.get_agents().row_data(1).unwrap().busy_kind, 1);
}

#[test]
fn the_new_chat_button_and_a_chat_row_fire_their_callbacks() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let (news, picked) = (counter(), calls());
    window.on_chat_new({
        let news = news.clone();
        move || news.set(news.get() + 1)
    });
    window.on_chat_selected({
        let picked = picked.clone();
        move |id| picked.borrow_mut().push(id.to_string())
    });
    click(&window, "+ Nuevo chat");
    assert_eq!(news.get(), 1);
    click(&window, "hola");
    assert_eq!(*picked.borrow(), ["1765000000000"]);
}

#[test]
fn typing_a_message_and_sending_fires_chat_send_and_clears_the_input() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let sent = calls();
    window.on_chat_send({
        let sent = sent.clone();
        move |text| sent.borrow_mut().push(text.to_string())
    });
    find(&window, "Mensaje").set_accessible_value("hola otra vez");
    click(&window, "Enviar");
    assert_eq!(*sent.borrow(), ["hola otra vez"]);
    assert_eq!(
        find(&window, "Mensaje").accessible_value().as_deref(),
        Some("")
    );
}

#[test]
fn nothing_is_sent_with_an_empty_message() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    assert_eq!(find(&window, "Enviar").accessible_enabled(), Some(false));
}

#[test]
fn while_answering_the_button_stops() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let stops = counter();
    window.on_chat_stop({
        let stops = stops.clone();
        move || stops.set(stops.get() + 1)
    });
    window.set_chat_busy(true);
    assert!(missing(&window, "Enviar"));
    click(&window, "Detener");
    assert_eq!(stops.get(), 1);
}

#[test]
fn a_question_at_startup_shows_that_the_model_is_loading() {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    session.set_warming(true);
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    let why = "the API is still starting; try again shortly";
    session.on_event(generation, Event::Failed(why.into()), 1_765_000_001);
    let (window, _models) = home_shown(&session);
    find(&window, &loading());
    find(&window, "Detener");
    assert!(missing(&window, "Enviar"));
}

#[test]
fn a_failed_question_shows_why_and_retry_fires_chat_retry() {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    let why = Event::Failed("the answer was cut off".into());
    session.on_event(generation, why, 1_765_000_001);
    let (window, _models) = home_shown(&session);
    find(&window, "No se pudo responder: La respuesta se cortó");
    let retries = counter();
    window.on_chat_retry({
        let retries = retries.clone();
        move || retries.set(retries.get() + 1)
    });
    click(&window, "Reintentar");
    assert_eq!(retries.get(), 1);
}

#[test]
fn a_good_chat_has_no_retry() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    assert!(missing(&window, "Reintentar"));
}

#[test]
fn every_message_has_a_copy_button_and_the_chat_one_copies_it_all() {
    let (dir, session) = session_answered();
    let (window, models) = home_shown(&session);
    let copies = ElementHandle::find_by_accessible_label(&window, "Copiar mensaje").count();
    assert_eq!(copies, 2, "one per message");
    find(&window, "Copiar chat");

    let store = ChatStore::beside(&dir.path().join("other.key"));
    let empty = spanish_session(store);
    models.show_chat(&window, &empty, Some(&fixture()), None, NOW);
    assert!(missing(&window, "Copiar chat"));
}

#[test]
fn the_copy_buttons_work_and_the_transcript_is_the_whole_chat() {
    // The test backend does not route a keyboard paste to a text field, so what lands on
    // the clipboard is checked by the E2E script (`Get-Clipboard`, `test-161.ps1`).
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    click(&window, "Copiar mensaje");
    click(&window, "Copiar chat");
    assert_eq!(
        window.get_chat_transcript(),
        "Tú:\nhola\n\nqwen3-4b:\nMadrid"
    );
}

#[test]
fn my_messages_end_before_the_scrollbar() {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    for n in 0..15 {
        let text = if n == 0 {
            "x".repeat(300)
        } else {
            format!("pregunta {n}")
        };
        let (generation, _) = session.send(&text, 1_765_000_000 + n).unwrap();
        for event in [Event::Text(format!("respuesta {n}")), Event::Done] {
            session.on_event(generation, event, 1_765_000_001 + n);
        }
    }
    let (window, _models) = home_shown(&session);
    let theme = window.global::<Theme>();
    let list = ElementHandle::find_by_element_id(&window, "ChatPanel::list")
        .next()
        .expect("the message list");
    let right = list.absolute_position().x + list.size().width - theme.get_scrollbar();
    for n in [0, 1] {
        let label = if n == 0 {
            "x".repeat(300)
        } else {
            format!("pregunta {n}")
        };
        let bubble = find(&window, &label);
        let end = bubble.absolute_position().x + bubble.size().width;
        assert!(
            end <= right + 0.5,
            "{label:.12}: ends at {end}, the bar starts at {right}"
        );
        assert!(bubble.size().width <= theme.get_bubble_width() + 0.5);
    }
}

/// A session whose only answer is `answer`, to the person's `question`.
fn session_with(question: &str, answer: &str) -> (tempfile::TempDir, ChatSession) {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    let (generation, _) = session.send(question, 1_765_000_000).unwrap();
    for event in [Event::Text(answer.into()), Event::Done] {
        session.on_event(generation, event, 1_765_000_001);
    }
    (dir, session)
}

#[test]
fn a_search_row_says_what_was_searched_and_unfolds_its_sources() {
    use iamule_desktop::chats::Source;
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    session.set_system(iamule_desktop::chat::system_prompt(None, None, true));
    session.set_search(true);
    let (generation, _) = session.send("noticias", 1_765_000_000).unwrap();
    let call = iamule_desktop::search::call_text("noticias hoy");
    for event in [Event::Text(call), Event::Done] {
        session.on_event(generation, event, 1_765_000_001);
    }
    session.due_search().unwrap();
    let found = vec![Source {
        title: "A".into(),
        url: "https://example.org/a".into(),
        snippet: "s".into(),
    }];
    session
        .on_search(generation, Ok(found), 1_765_000_002)
        .unwrap();
    let (window, _models) = home_shown(&session);
    // 1. The row names the search, and has no "Copiar mensaje" of its own.
    find(&window, "Buscado: noticias hoy");
    let copies = ElementHandle::find_by_accessible_label(&window, "Copiar mensaje").count();
    assert_eq!(copies, 1, "only the question has its copy button");
    // 2. The source is hidden until the row is clicked.
    let source = "- [A](https://example.org/a)";
    assert!(missing(&window, source));
    click(&window, "Buscado: noticias hoy");
    find(&window, source);
}

#[test]
fn an_answer_with_markdown_is_drawn_without_its_markers() {
    let answer = "# Título\nTexto con **negrita**\n- uno\n```rust\nfn main() {}\n```";
    let (_dir, session) = session_with("hola", answer);
    let (window, _models) = home_shown(&session);
    find(&window, "Título");
    find(&window, "Copiar código");
    assert_eq!(
        find(&window, "Código").accessible_value().as_deref(),
        Some("fn main() {}")
    );
    let drawn: Vec<String> = ElementHandle::find_by_element_type_name(&window, "Text")
        .chain(ElementHandle::find_by_element_type_name(
            &window,
            "TextInput",
        ))
        .filter_map(|e| e.accessible_value().or_else(|| e.accessible_label()))
        .map(|s| s.to_string())
        .collect();
    for text in &drawn {
        assert!(!text.contains("```") && !text.starts_with("# "), "{text}");
    }
    assert_eq!(
        window
            .get_chat_messages()
            .row_data(1)
            .unwrap()
            .blocks
            .row_count(),
        3
    );
}

#[test]
fn the_person_s_own_message_is_shown_as_typed() {
    let (_dir, session) = session_with("**x**", "ok");
    let (window, _models) = home_shown(&session);
    find(&window, "**x**");
    assert_eq!(
        window
            .get_chat_messages()
            .row_data(0)
            .unwrap()
            .blocks
            .row_count(),
        0
    );
}

#[test]
fn the_chat_shows_its_messages_the_model_and_the_context() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    for label in ["Madrid", "Contexto: 23 tokens (8 ya en los nodos)"] {
        find(&window, label);
    }
    // The model the selector names answered: no line repeats it.
    assert!(missing(&window, "Modelo: Auto · qwen3-4b"));
    let mine: Vec<bool> = window.get_chat_messages().iter().map(|m| m.mine).collect();
    assert_eq!(mine, [true, false]);
}

#[test]
fn the_chat_model_selector_offers_auto_and_the_network_models() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let options: Vec<String> = window
        .get_chat_model_options()
        .iter()
        .map(|o| o.to_string())
        .collect();
    assert!(options[0].starts_with("Auto"), "{options:?}");
    assert!(options.len() > 1, "{options:?}");
    assert_eq!(window.get_chat_model_index(), 0);
    find(&window, "Modelo del chat");
}

#[test]
fn selecting_an_agent_shows_its_detail_and_a_chat_brings_the_chat_back() {
    let (_dir, session) = session_answered();
    let (window, models) = home_shown(&session);
    click(&window, "OpenCode");
    show(&models, &window, &agents_fixture());
    find(&window, "Conexión");
    assert!(missing(&window, "Mensaje"));
    click(&window, "hola");
    assert_eq!(window.get_selected_agent(), "");
    find(&window, "Mensaje");
    assert!(missing(&window, "Conexión"));
}

#[test]
fn deleting_a_chat_asks_first() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let deleted = calls();
    window.on_chat_delete({
        let deleted = deleted.clone();
        move |id| deleted.borrow_mut().push(id.to_string())
    });
    click(&window, "Borrar chat");
    assert!(deleted.borrow().is_empty());
    click(&window, "Cancelar");
    assert!(deleted.borrow().is_empty());
    click(&window, "Borrar chat");
    click(&window, "Borrar");
    assert_eq!(*deleted.borrow(), ["1765000000000"]);
}

#[test]
fn a_new_chat_has_nothing_to_delete() {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let session = spanish_session(store);
    let (window, _models) = home_shown(&session);
    assert_eq!(window.get_selected_chat(), "");
    assert!(missing(&window, "Borrar chat"));
    find(
        &window,
        "Escribe para empezar. El chat se queda en este equipo.",
    );
}

#[test]
fn the_internet_switch_asks_through_its_callback_and_shows_the_mode() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let moves = Rc::new(RefCell::new(Vec::new()));
    window.on_internet_toggled({
        let moves = moves.clone();
        move |on| moves.borrow_mut().push(on)
    });
    click(&window, "Conectar a internet");
    assert_eq!(*moves.borrow(), [true]);
    // The code decides: the switch still shows the saved mode.
    assert_eq!(
        find(&window, "Conectar a internet").accessible_checked(),
        Some(false)
    );
    window.set_internet(true);
    assert_eq!(
        find(&window, "Conectar a internet").accessible_checked(),
        Some(true)
    );
    click(&window, "Conectar a internet");
    assert_eq!(*moves.borrow(), [true, false]);
}

#[test]
fn the_internet_switch_is_disabled_read_only() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let moves = counter();
    window.on_internet_toggled({
        let moves = moves.clone();
        move |_| moves.set(moves.get() + 1)
    });
    window.set_read_only(true);
    assert_eq!(
        find(&window, "Conectar a internet").accessible_enabled(),
        Some(false)
    );
    click(&window, "Conectar a internet");
    assert_eq!(moves.get(), 0);
}

#[test]
fn the_dialog_opened_by_the_switch_offers_no_local_button() {
    let window = window();
    window.set_confirm_offers_local(false);
    window.set_confirm_internet(true);
    assert!(missing(&window, "Solo local"));
    find(&window, "Conectar");
    find(&window, "Cancelar");
}

#[test]
fn the_foot_shows_peers_credits_and_gpu() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    assert_eq!(window.get_node_summary().row_count(), 4);
    for name in ["Nodos", "Créditos", "GPU", "Red"] {
        assert!(
            window.get_node_summary().iter().any(|row| row.key == name),
            "{name}"
        );
    }
}

#[test]
fn a_growing_answer_keeps_the_rows_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    let (g, _) = session.send("hola", 1_765_000_000).unwrap();
    let window = window();
    let models = attach(&window);
    session.on_event(g, Event::Text("Mad".into()), 1_765_000_001);
    models.show_chat(&window, &session, None, None, NOW);
    assert_eq!(window.get_chat_messages().row_count(), 2);
    session.on_event(g, Event::Text("rid".into()), 1_765_000_001);
    models.show_chat(&window, &session, None, None, NOW);
    let texts: Vec<String> = window
        .get_chat_messages()
        .iter()
        .map(|m| m.text.to_string())
        .collect();
    assert_eq!(texts, ["hola", "Madrid"]);
    assert!(window.get_chat_busy());
}

#[test]
fn downloads_lists_what_is_on_this_pc_with_delete() {
    let (window, _models) = disk_window();
    for label in [
        "En este PC · ocupan 4,0 GiB",
        "Qwen3-4B",
        "Qwen3.5-0.8B",
        "en uso",
    ] {
        find(&window, label);
    }
    // The model in use has no button.
    assert!(missing(&window, "Borrar Qwen3-4B"));
}

#[test]
fn deleting_asks_first_and_cancel_fires_nothing() {
    let (window, _models) = disk_window();
    let fired = recorder();
    window.on_model_delete({
        let fired = fired.clone();
        move |id| fired.borrow_mut().push(id.to_string())
    });
    click(&window, "Borrar Qwen3.5-0.8B");
    click(&window, "Cancelar");
    assert!(fired.borrow().is_empty());
    click(&window, "Borrar Qwen3.5-0.8B");
    click(&window, "Confirmar");
    assert_eq!(*fired.borrow(), ["qwen3.5-0.8b"]);
}

#[test]
fn the_disk_list_stays_but_does_nothing_when_the_api_stops_answering() {
    let (window, models) = disk_window();
    models.show_library(&window, None);
    assert_eq!(window.get_on_disk().row_count(), 2);
    assert!(!window.get_catalogue_fresh());
    let fired = recorder();
    window.on_model_delete({
        let fired = fired.clone();
        move |id| fired.borrow_mut().push(id.to_string())
    });
    click(&window, "Borrar Qwen3.5-0.8B");
    assert!(
        missing(&window, "Confirmar"),
        "a disabled button asks nothing"
    );
    assert!(fired.borrow().is_empty());
}

#[test]
fn the_sidebar_offers_the_languages_with_their_flags() {
    let window = window();
    let names: Vec<slint::SharedString> =
        vec!["Automático".into(), "English".into(), "Español".into()];
    let codes: Vec<slint::SharedString> = vec!["system".into(), "en".into(), "es".into()];
    window.set_language_names(slint::ModelRc::new(slint::VecModel::from(names)));
    window.set_language_codes(slint::ModelRc::new(slint::VecModel::from(codes)));
    window.set_language_current("es".into());
    let chosen = Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
    window.on_language_chosen({
        let chosen = chosen.clone();
        move |code| chosen.borrow_mut().push(code.to_string())
    });
    // The list opens from the sidebar's "Idioma" and gives the code of the one picked.
    click(&window, "Idioma");
    click(&window, "English");
    assert_eq!(*chosen.borrow(), ["en"]);
}

#[test]
fn a_copy_icon_says_it_copied() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let before = ElementHandle::find_by_accessible_label(&window, "Copiar mensaje").count();
    click(&window, "Copiar mensaje");
    // The icon pressed now reads "Copiado"; the others still offer to copy.
    find(&window, "Copiado");
    assert_eq!(
        ElementHandle::find_by_accessible_label(&window, "Copiar mensaje").count(),
        before - 1
    );
}

fn downloads_fixture() -> Downloads {
    serde_json::from_str(DOWNLOADS).expect("the downloads fixture parses")
}

/// The Downloads screen with the transfers of the fixture shown.
fn downloads_window() -> (AppWindow, Models) {
    let window = window();
    // Tall enough for every row: the scroll view only offers what it shows.
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 3000));
    window.set_page(Page::Downloads);
    let models = attach(&window);
    models.show_library(&window, Some(&library_fixture()));
    models.show_downloads(&window, Some(downloads_fixture()));
    (window, models)
}

/// The entry of the sidebar for Downloads, with what a screen reader is told of it.
fn downloads_entry(window: &AppWindow) -> Option<String> {
    // "Descargas" also names the page's own title and tab: the entry is the one told something.
    ElementHandle::find_by_accessible_label(window, "Descargas")
        .filter_map(|entry| entry.accessible_description())
        .map(|d| d.to_string())
        .find(|d| !d.is_empty())
}

#[test]
fn the_downloads_page_shows_each_transfer_with_its_purpose_origin_and_progress() {
    let (window, _models) = downloads_window();
    let rows = window.get_transfers();
    assert_eq!(rows.row_count(), 6);
    let first = rows.row_data(0).unwrap();
    assert_eq!(first.purpose, "Uso como cliente");
    assert_eq!(first.origin, "Hugging Face");
    assert!(first.title.starts_with("tokenizer.json · "));
    assert!(first.progress.contains("faltan"), "{}", first.progress);
    // What the page paints: the title and its line of purpose and origin.
    find(&window, &first.title);
    find(&window, "Uso como cliente · Hugging Face");
    let serving = rows.row_data(2).unwrap();
    assert!(
        serving.purpose.contains("capas 12 a 17"),
        "{}",
        serving.purpose
    );
    assert!(serving.peers.contains("…abcd1234"));
}

#[test]
fn a_stopped_download_shows_its_reason_and_a_resume_button_that_orders_it() {
    let (window, _models) = downloads_window();
    let ordered = recorder();
    window.on_download_resume({
        let ordered = ordered.clone();
        move |id| ordered.borrow_mut().push(id.to_string())
    });
    let stopped = window.get_transfers().row_data(4).unwrap();
    assert!(stopped.reason.contains("503"), "{}", stopped.reason);
    find(&window, &stopped.reason);
    click(&window, &format!("Reanudar {}", stopped.title));
    assert_eq!(ordered.borrow().as_slice(), &["qwen3-4b"]);
}

#[test]
fn a_download_that_cannot_be_resumed_has_no_resume_button() {
    let (window, _models) = downloads_window();
    let rows = window.get_transfers();
    let mut downloads = downloads_fixture();
    downloads.rows[4].resume = None;
    downloads.rows[4].by = "node".into();
    let models = attach(&window);
    models.show_downloads(&window, Some(downloads));
    let stopped = window.get_transfers().row_data(4).unwrap();
    assert_eq!(stopped.resume, "");
    assert_eq!(stopped.hint, "El nodo lo reintenta al arrancar.");
    find(&window, &stopped.hint);
    assert!(
        ElementHandle::find_by_accessible_label(&window, &format!("Reanudar {}", stopped.title))
            .next()
            .is_none()
    );
    drop(rows);
}

#[test]
fn the_sidebar_marks_downloads_while_one_runs_on_every_page() {
    let window = window();
    for page in [
        Page::Home,
        Page::Network,
        Page::Downloads,
        Page::Credits,
        Page::Settings,
        Page::About,
    ] {
        window.set_page(page);
        window.set_downloads_active(true);
        assert_eq!(
            downloads_entry(&window).as_deref(),
            Some("Hay una descarga en marcha")
        );
        window.set_downloads_active(false);
        assert_eq!(downloads_entry(&window), None);
    }
}

#[test]
fn the_page_lights_the_sidebar_only_while_something_runs() {
    let (window, models) = downloads_window();
    assert!(window.get_downloads_active());
    let mut idle = downloads_fixture();
    idle.active = false;
    models.show_downloads(&window, Some(idle));
    assert!(!window.get_downloads_active());
    // Without an answer the dot goes out and the rows are cleared.
    models.show_downloads(&window, Some(downloads_fixture()));
    models.show_downloads(&window, None);
    assert!(!window.get_downloads_active());
    assert_eq!(window.get_transfers().row_count(), 0);
}

#[test]
fn the_sent_tab_lists_what_this_node_gave() {
    let (window, _models) = downloads_window();
    click(&window, "Enviado");
    assert_eq!(window.get_sent().row_count(), 1);
    find(&window, &window.get_sent_total());
    find(&window, "…abcd1234");
    // The transfers are not drawn on this tab.
    assert!(
        ElementHandle::find_by_accessible_label(&window, "Uso como cliente · Hugging Face")
            .next()
            .is_none()
    );
}

#[test]
fn the_finished_download_says_what_it_is_ready_for() {
    let (window, _models) = downloads_window();
    let banner = window.get_downloads_banner();
    assert!(
        banner.starts_with("Listo para usar como cliente"),
        "{banner}"
    );
    find(&window, &banner);
}

#[test]
fn read_only_hides_the_resume_button() {
    let (window, _models) = downloads_window();
    let stopped = window.get_transfers().row_data(4).unwrap();
    let label = format!("Reanudar {}", stopped.title);
    find(&window, &label);
    window.set_read_only(true);
    assert!(
        ElementHandle::find_by_accessible_label(&window, &label)
            .next()
            .is_none()
    );
}

#[test]
fn without_data_the_downloads_page_says_so() {
    let window = window();
    window.set_page(Page::Downloads);
    window.set_data_state(no_data().into());
    let models = attach(&window);
    models.show_downloads(&window, None);
    find(&window, &no_data());
}

#[test]
fn chat_model_selector_shows_status_and_download_link() {
    let (_dir, session) = session_answered();
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library_fixture()),
        NOW,
    );
    let options: Vec<String> = window
        .get_chat_model_options()
        .iter()
        .map(|o| o.to_string())
        .collect();
    let library = library_fixture();
    // The draft is not a choice.
    assert_eq!(options.len(), library.models.len(), "{options:?}");
    assert!(options[0].starts_with("Auto"), "{options:?}");
    // Names only: the rest is bar, icons and help.
    assert!(
        options[1..].iter().all(|o| !o.contains(" · ")),
        "{options:?}"
    );
    assert_eq!(window.get_chat_model_index(), 0);
    // Closed, Auto has the stars of the model it uses.
    let closed = find(&window, "Modelo del chat");
    let said = closed.accessible_description().unwrap();
    assert!(said.starts_with("Razonamiento ★★☆☆ · "), "{said}");
    // Regression: a fixed 300 px cut the three ratings. It takes the width of its line,
    // without leaving the window at its minimum size.
    window.window().set_size(slint::PhysicalSize::new(960, 600));
    let closed = find(&window, "Modelo del chat");
    let (left, width) = (closed.absolute_position().x, closed.size().width);
    assert!(width > 300.0, "{width}");
    assert!(left + width <= 960.0, "{left} + {width}");
}

#[test]
fn chat_model_selector_resolves_rows_by_position_and_links_to_downloads() {
    let (_dir, mut session) = session_answered();
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    let library = library_fixture();
    models.show_chat(&window, &session, Some(&fixture()), Some(&library), NOW);

    // Row 0 is Auto and every other row is the catalogue model in the same position,
    // whatever its label says about its state.
    assert_eq!(models.chat_model_id(0), "auto");
    let choices = library.models.iter().filter(|m| m.role != "draft");
    for (row, model) in choices.enumerate() {
        assert_eq!(models.chat_model_id(row as i32 + 1), model.id);
    }
    assert_eq!(models.chat_model_id(-1), "auto");
    assert_eq!(models.chat_model_id(999), "auto");

    // Nothing is being waited for: no action line and no link.
    assert!(missing(&window, "Ver descargas"));

    // Waiting for the chosen model shows what happens, apart from the notice, and a link.
    session.set_waiting_notice("Descargando 40 %");
    models.show_chat(&window, &session, Some(&fixture()), Some(&library), NOW);
    assert!(window.get_chat_action().contains("40 %"));
    assert_eq!(window.get_chat_notice(), "");
    click(&window, "Ver descargas");
    assert_eq!(window.get_page(), Page::Downloads);
}

#[test]
fn the_chat_model_picker_filters_by_name_and_chooses_by_position() {
    let (_dir, session) = session_answered();
    let window = window();
    let models = Rc::new(attach(&window));
    window.set_page(Page::Home);
    window.on_chat_model_query({
        let models = models.clone();
        move |query| models.search_chat_models(&query)
    });
    let chosen = counter();
    let last = Rc::new(Cell::new(-1));
    window.on_chat_model_chosen({
        let (chosen, last) = (chosen.clone(), last.clone());
        move |index| {
            chosen.set(chosen.get() + 1);
            last.set(index);
        }
    });
    let library = library_fixture();
    models.show_chat(&window, &session, Some(&fixture()), Some(&library), NOW);
    let labels: Vec<String> = window
        .get_chat_model_options()
        .iter()
        .map(|o| o.to_string())
        .collect();
    // Closed: no list.
    assert!(missing(&window, &labels[1]));
    // Open: Auto first and every model.
    click(&window, "Modelo del chat");
    assert!(labels.iter().all(|label| has(&window, label)), "{labels:?}");
    assert_eq!(window.get_chat_model_rows().row_data(0).unwrap().index, 0);
    // Typing narrows it, whatever the case.
    let target = library.models[0].label.to_uppercase();
    models.search_chat_models(&target);
    let rows = window.get_chat_model_rows();
    assert!(rows.row_count() >= 1 && rows.row_count() < labels.len());
    assert!(has(&window, &labels[1]));
    let other = labels
        .iter()
        .find(|label| !label.to_lowercase().contains(&target.to_lowercase()))
        .expect("a model that does not match");
    assert!(missing(&window, other));
    // Choosing a row sends its place in the full list.
    let row = (0..rows.row_count())
        .map(|i| rows.row_data(i).unwrap())
        .find(|row| row.index == 1)
        .expect("the first catalogue model matches");
    click(&window, &row.label);
    assert_eq!(chosen.get(), 1);
    assert_eq!(models.chat_model_id(last.get()), library.models[0].id);
    // Chosen: the list closes.
    assert!(missing(&window, &row.label));
}

#[test]
fn the_chat_model_picker_closes_without_choosing() {
    let (_dir, session) = session_answered();
    let window = window();
    let models = Rc::new(attach(&window));
    window.set_page(Page::Home);
    window.on_chat_model_query({
        let models = models.clone();
        move |query| models.search_chat_models(&query)
    });
    let chosen = counter();
    window.on_chat_model_chosen({
        let chosen = chosen.clone();
        move |_| chosen.set(chosen.get() + 1)
    });
    let library = library_fixture();
    models.show_chat(&window, &session, Some(&fixture()), Some(&library), NOW);
    let model = window
        .get_chat_model_options()
        .row_data(1)
        .unwrap()
        .to_string();
    // Enter with nothing typed only closes: the chat keeps its model.
    click(&window, "Modelo del chat");
    assert!(has(&window, &model));
    press(&window, "\n");
    assert!(missing(&window, &model));
    // Esc closes it too.
    click(&window, "Modelo del chat");
    press(&window, slint::platform::Key::Escape);
    assert!(missing(&window, &model));
    // Another chat on screen closes it.
    click(&window, "Modelo del chat");
    window.set_selected_chat("42".into());
    // `changed` callbacks run when the event loop next evaluates.
    slint::platform::update_timers_and_animations();
    assert!(missing(&window, &model));
    assert_eq!(chosen.get(), 0);
}

#[test]
fn the_question_waiting_for_the_model_is_shown_as_pending() {
    let (_dir, mut session) = session_answered();
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    let library = library_fixture();
    session.set_model(Some(library.models[0].id.clone()));
    assert!(session.queue_send("hola"));
    models.show_chat(&window, &session, Some(&fixture()), Some(&library), NOW);
    assert_eq!(window.get_chat_pending(), "hola");
    find(&window, "Pendiente de enviar: hola");
    // Dropped (another model): gone from the transcript and given back to the field.
    session.set_model(None);
    assert_eq!(session.take_discarded().as_deref(), Some("hola"));
    models.show_chat(&window, &session, Some(&fixture()), Some(&library), NOW);
    assert_eq!(window.get_chat_pending(), "");
}

/// A window whose updater offers `version` (the switch on).
fn update_window(version: &str) -> AppWindow {
    let window = window();
    window.set_check_updates(true);
    window.set_update_version(version.into());
    window
}

fn has(window: &AppWindow, label: &str) -> bool {
    ElementHandle::find_by_accessible_label(window, label)
        .next()
        .is_some()
}

#[test]
fn the_update_icon_appears_only_with_a_newer_version() {
    let window = window();
    window.set_check_updates(true);
    assert!(!has(&window, "Actualización disponible: 0.12.1"));
    window.set_update_version("0.12.1".into());
    assert!(has(&window, "Actualización disponible: 0.12.1"));
    // The panel is closed: its button is not there yet.
    assert!(!has(&window, "Actualizar a 0.12.1"));
}

#[test]
fn the_update_icon_is_absent_with_updates_switched_off() {
    let window = update_window("0.12.1");
    window.set_update_network("0.13.0".into());
    window.set_check_updates(false);
    assert!(!has(&window, "Actualización disponible: 0.12.1"));
    assert!(!has(&window, "Hay una versión de red más nueva: 0.13.0"));
}

#[test]
fn the_update_icon_hides_when_updates_are_switched_off_even_while_busy() {
    let window = update_window("0.12.1");
    window.set_update_busy(true);
    window.set_check_updates(false);
    assert!(!has(&window, "Actualización disponible: 0.12.1"));
}

#[test]
fn clicking_the_update_icon_opens_the_panel_with_versions_notes_and_the_button() {
    let window = update_window("0.12.1");
    window.set_version("0.12.0".into());
    window.set_update_notes("• Faster chat".into());
    click(&window, "Actualización disponible: 0.12.1");
    assert!(has(&window, "IAMule 0.12.0 → 0.12.1"));
    assert!(has(&window, "• Faster chat"));
    assert!(has(&window, "Actualizar a 0.12.1"));
    assert!(has(&window, "Novedades"));
}

#[test]
fn the_panel_button_asks_for_the_same_confirmation_as_settings() {
    let window = update_window("0.12.1");
    let started = counter();
    window.on_update_confirmed({
        let started = started.clone();
        move || started.set(started.get() + 1)
    });
    click(&window, "Actualización disponible: 0.12.1");
    click(&window, "Actualizar a 0.12.1");
    assert!(window.get_confirm_update(), "the #175 dialog opens");
    assert_eq!(started.get(), 0, "nothing starts before the confirmation");
    click(&window, "Actualizar");
    assert_eq!(started.get(), 1);
}

#[test]
fn the_release_notes_button_opens_the_release_page() {
    let window = update_window("0.12.1");
    let page = "https://github.com/dromeraarenas/iamule/releases/tag/v0.12.1";
    window.set_update_page(page.into());
    let opened = recorder();
    window.on_update_page_opened({
        let opened = opened.clone();
        move |url| opened.borrow_mut().push(url.to_string())
    });
    click(&window, "Actualización disponible: 0.12.1");
    click(&window, "Novedades");
    assert_eq!(*opened.borrow(), [page]);
}

#[test]
fn while_downloading_the_panel_shows_the_progress_and_the_button_waits() {
    let window = update_window("0.12.1");
    window.set_update_busy(true);
    window.set_update_status("Descargando IAMule 0.12.1: 40 %".into());
    click(&window, "Actualización disponible: 0.12.1");
    assert!(has(&window, "Descargando IAMule 0.12.1: 40 %"));
    assert!(
        !find(&window, "Actualizar a 0.12.1")
            .accessible_enabled()
            .unwrap_or(true)
    );
}

#[test]
fn a_failed_update_shows_why_and_offers_a_retry() {
    let window = update_window("0.12.1");
    let why = "No se ha actualizado: la firma de la versión no es válida";
    window.set_update_failed(true);
    window.set_update_status(why.into());
    let icon = find(&window, "Actualización disponible: 0.12.1");
    assert_eq!(icon.accessible_description().unwrap(), why);
    click(&window, "Actualización disponible: 0.12.1");
    assert!(has(&window, why));
    assert!(
        find(&window, "Actualizar a 0.12.1")
            .accessible_enabled()
            .unwrap_or(false)
    );
}

#[test]
fn a_newer_network_alone_shows_the_icon_without_an_update_button() {
    let window = window();
    window.set_check_updates(true);
    window.set_update_network("0.13.0".into());
    click(&window, "Hay una versión de red más nueva: 0.13.0");
    assert!(has(&window, "Novedades"));
    assert!(!has(&window, "Actualizar a 0.13.0"));
}

#[test]
fn the_update_icon_is_reached_with_tab_and_opened_with_space() {
    let window = update_window("0.12.1");
    window.set_page(Page::About);
    for _ in 0..60 {
        press(&window, slint::platform::Key::Tab);
        press(&window, " ");
        if has(&window, "Actualizar a 0.12.1") {
            return;
        }
    }
    panic!("Tab never reached the update icon");
}

#[test]
fn check_now_asks_github_even_with_the_switch_off() {
    let window = window();
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 3000));
    window.set_page(Page::Settings);
    window.set_check_updates(false);
    let asked = counter();
    window.on_update_check_clicked({
        let asked = asked.clone();
        move || asked.set(asked.get() + 1)
    });
    click(&window, "Buscar ahora");
    assert_eq!(asked.get(), 1);
    window.set_update_checking(true);
    assert_eq!(
        find(&window, "Buscar ahora").accessible_enabled(),
        Some(false),
        "not twice while it is asking"
    );
}

#[test]
fn saying_no_to_an_update_is_told_and_starts_nothing() {
    let window = update_window("0.12.1");
    let (declined, started) = (counter(), counter());
    window.on_update_declined({
        let declined = declined.clone();
        move || declined.set(declined.get() + 1)
    });
    window.on_update_confirmed({
        let started = started.clone();
        move || started.set(started.get() + 1)
    });
    window.set_confirm_update(true);
    click(&window, "Cancelar");
    assert_eq!((declined.get(), started.get()), (1, 0));
    assert!(!window.get_confirm_update());
}

#[test]
fn a_failed_download_is_said_only_in_the_chat_of_its_model() {
    let (_dir, session) = session_answered();
    let window = window();
    let models = attach(&window);
    let mut library = library_fixture();
    library.download.running = false;
    library.download.error = Some("the download failed".into());
    library.download.id = Some("hy3".into());
    let mut status = fixture();
    status.model.chosen = Some("qwen3-4b".into());
    models.show_library(&window, Some(&library));
    models.show_chat(&window, &session, Some(&status), Some(&library), NOW);
    let state = window.global::<ChatModelState>();
    assert_eq!(state.get_failed(), "");
    assert_eq!(window.get_catalogue_notice(), "La última descarga falló.");
    status.model.chosen = Some("hy3".into());
    models.show_chat(&window, &session, Some(&status), Some(&library), NOW);
    assert_eq!(state.get_failed(), "La última descarga falló.");
}

#[test]
fn the_selector_shows_the_download_of_a_model_closed_and_in_its_row() {
    let (_dir, session) = session_answered();
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    let mut status = fixture();
    status.model.chosen = Some("qwen3-4b".into());
    let mut library = library_fixture();
    library.download.running = false;
    for model in &mut library.models {
        model.downloading = false;
    }
    models.show_library(&window, Some(&library));
    models.show_chat(&window, &session, Some(&status), Some(&library), NOW);
    // The node fetches the layers of a model on its own: the chat is on Auto.
    let downloads = |done: u64| -> Downloads {
        serde_json::from_value(serde_json::json!({"rows": [{
            "by": "node", "model": "qwen3.5-0.8b", "purpose": "serving",
            "state": "downloading", "done": done, "total": 100,
        }]}))
        .unwrap()
    };
    // Closed, Auto says which model it is; its row is named after the model.
    let closed = "Descarga de Auto · Qwen3.5-0.8B";
    let row = "Descarga de Qwen3.5-0.8B";
    assert!(missing(&window, closed));
    models.show_downloads(&window, Some(downloads(43)));
    let value =
        |window: &AppWindow, bar: &str| find(window, bar).accessible_value().unwrap().to_string();
    assert_eq!(value(&window, closed), "43 %");
    // Open: its row has it too, and the next poll moves both.
    click(&window, "Modelo del chat");
    models.show_downloads(&window, Some(downloads(60)));
    assert_eq!(value(&window, closed), "60 %");
    assert_eq!(value(&window, row), "60 %");
    models.show_downloads(&window, Some(Downloads::default()));
    assert!(missing(&window, closed));
    assert!(missing(&window, row));
}

/// Regression: a long explanation made the Credits screen scroll sideways.
#[test]
fn a_long_credit_explanation_wraps_inside_the_window() {
    let window = window();
    window.window().set_size(slint::PhysicalSize::new(960, 600));
    window.set_page(Page::Credits);
    let long = "who has done more work goes first ".repeat(12);
    let rows = [
        KeyValue {
            key: "Prioridad".into(),
            value: long.as_str().into(),
        },
        KeyValue {
            key: "Capas servidas".into(),
            value: "1".into(),
        },
    ];
    window.set_credit_rows(slint::ModelRc::new(slint::VecModel::from(rows.to_vec())));
    let value = find(&window, &long);
    let (left, size) = (value.absolute_position().x, value.size());
    assert!(left + size.width <= 960.0, "{left} + {}", size.width);
    let one_line = find(&window, "Capas servidas").size().height;
    assert!(size.height > one_line, "{} <= {one_line}", size.height);
}
