//! The window, driven with Slint's testing backend: no screen, no event loop.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use i_slint_backend_testing::{AccessibleRole, ElementHandle};
use iamule_control::Level;
use iamule_desktop::agents::{ActivityReply, AgentsReply, Entry};
use iamule_desktop::bridge::{Draft, Models, no_data};
use iamule_desktop::chat::Event;
use iamule_desktop::chats::{Attachment, ChatStore, Usage};
use iamule_desktop::client::Fetch;
use iamule_desktop::downloads::Downloads;
use iamule_desktop::library::Library;
use iamule_desktop::scope::{Choice, Coverage, Coverages, OwnGroup, OwnPeer, OwnPeers, OwnScope};
use iamule_desktop::session::{ChatSession, loading};
use iamule_desktop::status::{Preparing, Status};
use iamule_desktop::view::{self, DownloadQuestion};
use iamule_desktop::{
    AppWindow, ChatModelState, OwnPcs, Page, PeerRow, StartupMark, StartupRow, Theme,
};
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
fn settings_stay_together_in_a_tall_window() {
    let window = window();
    window.set_page(Page::Settings);
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 1000));
    window.show().unwrap();
    assert!(find(&window, "Buscar ahora").size().height < 48.0);
    assert!(find(&window, "Acerca de").size().height < 48.0);
}

#[test]
fn the_theme_is_chosen_in_settings() {
    let window = window();
    let chosen = themes_applied(&window);
    assert!(missing(&window, "Tema oscuro"));
    window.set_page(Page::Settings);
    find(&window, "Tema").set_accessible_value("Claro");
    slint::platform::update_timers_and_animations();
    assert_eq!(chosen.borrow().as_slice(), &["light"]);
    assert!(!window.global::<Theme>().get_dark());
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
fn the_sidebar_is_the_same_on_every_page() {
    let window = window();
    let place = || {
        ["IAMule", "Nuevo chat", "Red", "Descargas", "Ajustes"].map(|label| {
            // A page may have the same title as its entry, further right.
            ElementHandle::find_by_accessible_label(&window, label)
                .map(|entry| (entry.absolute_position(), entry.size()))
                .find(|(at, _)| at.x < 250.0)
        })
    };
    let home = place();
    assert!(home.iter().all(Option::is_some), "{home:?}");
    for page in [Page::Network, Page::Downloads, Page::Settings, Page::About] {
        window.set_page(page);
        assert_eq!(place(), home, "{page:?}");
    }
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
fn every_sidebar_entry_shows_its_page() {
    let window = window();
    for (label, page) in [
        ("Inicio", Page::Home),
        ("Red", Page::Network),
        ("Descargas", Page::Downloads),
        ("Ajustes", Page::Settings),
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
fn about_is_opened_from_settings_and_the_credits_lead_to_the_network() {
    let window = window();
    window.set_page(Page::Settings);
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 3000));
    click(&window, "Acerca de");
    assert_eq!(window.get_page(), Page::About);
    window.set_page(Page::Home);
    click(&window, "Créditos");
    assert_eq!(window.get_page(), Page::Network);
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
    window.set_page(Page::Settings);
    window.set_running(true);
    window.set_can_start(false);
    window.set_can_stop(false);
    window.set_read_only(true);
    let notice = "Hay un nodo de IAMule abierto fuera de la app: solo lectura.";
    window.set_notice(notice.into());
    let button = find(&window, "Iniciar IAMule");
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
fn the_review_notice_is_a_band_on_home_and_network() {
    let window = window();
    let notice = "Revisando los modelos que ya tienes: 12 de 57 GB.";
    window.set_review_notice(notice.into());
    for page in [Page::Home, Page::Network] {
        window.set_page(page);
        find(&window, notice);
    }
    window.set_page(Page::Settings);
    assert!(missing(&window, notice));
}

#[test]
fn the_start_button_fires_start_clicked() {
    let window = window();
    window.set_page(Page::Settings);
    window.set_can_start(true);
    let clicks = counter();
    window.on_start_clicked({
        let clicks = clicks.clone();
        move || clicks.set(clicks.get() + 1)
    });
    click(&window, "Iniciar IAMule");
    assert_eq!(clicks.get(), 1);
}

#[test]
fn the_stop_button_replaces_the_start_button_while_running() {
    let window = window();
    window.set_page(Page::Settings);
    window.set_running(true);
    window.set_can_stop(true);
    let clicks = counter();
    window.on_stop_clicked({
        let clicks = clicks.clone();
        move || clicks.set(clicks.get() + 1)
    });
    // What the switch is for is said under its name, and changes with it.
    let on = "Si lo apagas, no podrás chatear y este PC dejará de colaborar con los demás.";
    find(&window, on);
    click(&window, "Parar IAMule");
    assert_eq!(clicks.get(), 1);
    window.set_running(false);
    assert!(missing(&window, on));
    find(
        &window,
        "Enciéndelo para chatear y colaborar con los demás.",
    );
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
fn the_internet_dialog_says_when_saying_yes_starts_downloads() {
    let window = window();
    window.set_confirm_internet(true);
    let said = "IAMule también descargará por su cuenta lo que necesite del modelo que recomiende la red. Puedes quitarlo en Ajustes.";
    assert!(missing(&window, said));
    window.set_confirm_starts_downloads(true);
    find(&window, said);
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
        assert_eq!(window.get_welcome_download_touched(), unticks);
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

/// Four steps, with these marks; the note goes with the model, as the app does.
fn startup_rows(marks: [StartupMark; 4], note: &str) -> slint::ModelRc<StartupRow> {
    let labels = ["Arrancando", "Buscando nodos", "Cargando", "Calentando"];
    let rows: Vec<StartupRow> = labels
        .into_iter()
        .zip(marks)
        .enumerate()
        .map(|(i, (label, mark))| StartupRow {
            label: label.into(),
            mark,
            note: if i == 2 { note } else { "" }.into(),
        })
        .collect();
    rows.as_slice().into()
}

/// The step under way is also the title: this is the one of the list, under it.
fn startup_step(window: &AppWindow, label: &str) -> ElementHandle {
    ElementHandle::find_by_accessible_label(window, label)
        .last()
        .unwrap_or_else(|| panic!("no step {label:?}"))
}

#[test]
fn the_startup_steps_are_centred_and_stay_put_when_their_texts_change() {
    use StartupMark::{Done, Pending, Running};
    let window = window();
    window.set_startup_rows(startup_rows([Done, Done, Pending, Pending], ""));
    window.set_startup_visible(true);
    for (width, height) in [(960, 600), (1920, 1040)] {
        window
            .window()
            .set_size(slint::PhysicalSize::new(width, height));
        window.set_startup_rows(startup_rows([Done, Done, Pending, Pending], ""));
        let first = startup_step(&window, "Arrancando").absolute_position();
        let last = startup_step(&window, "Calentando");
        let right = width as f32 - (last.absolute_position().x + last.size().width);
        // The mark before the first label is all that sets them apart.
        assert!(
            first.x > right && first.x - right < 32.0,
            "{} and {right}",
            first.x
        );
        window.set_startup_rows(startup_rows([Done, Done, Running, Pending], "Una nota"));
        window.set_startup_load("Qwen3 4B · 64 %".into());
        window.set_startup_problem("Está tardando".into());
        assert_eq!(
            startup_step(&window, "Arrancando").absolute_position(),
            first
        );
        // Everything fits under the road, even in the smallest window.
        let enter = find(&window, "Entrar de todos modos");
        let foot = enter.absolute_position().y + enter.size().height;
        assert!(foot <= height as f32, "{foot} of {height}");
        window.set_startup_load("".into());
        window.set_startup_problem("".into());
    }
}

#[test]
fn the_startup_road_advances_with_the_steps() {
    use StartupMark::{Done, Pending, Running, Skipped};
    let window = window();
    window.set_startup_visible(true);
    let mut before = -1;
    for (marks, fraction) in [
        ([Running, Pending, Pending, Pending], 0.0),
        ([Done, Running, Pending, Pending], 0.0),
        ([Done, Done, Running, Pending], 0.0),
        ([Done, Done, Running, Pending], 0.5),
        ([Done, Done, Done, Running], 1.0),
        ([Done, Done, Skipped, Skipped], 0.0),
    ] {
        window.set_startup_rows(startup_rows(marks, ""));
        window.set_startup_fraction(fraction);
        let value = find(&window, "Preparando…")
            .accessible_value()
            .expect("the road says how far it is");
        let way: i32 = value
            .parse()
            .unwrap_or_else(|_| panic!("{value:?} is not a percentage"));
        assert!(
            way > before && way <= 100,
            "{marks:?}: {way} after {before}"
        );
        before = way;
    }
    assert_eq!(before, 100);
}

#[test]
fn the_columns_of_the_network_tables_line_up_with_their_headers() {
    let window = window();
    window.set_page(Page::Network);
    let peer = |name: &str, serving: &str| PeerRow {
        name: name.into(),
        serving: serving.into(),
        latency: "12 ms".into(),
        priority: "Alta".into(),
        ..PeerRow::default()
    };
    let long = "Qwen3 4B, Qwen3.5 9B, Qwen3 14B, GLM-4.7 Flash, Qwen3.6 35B, GPT-OSS 20B";
    window.set_peers([peer("uno", "corto"), peer("dos", long)].as_slice().into());
    for width in [1100, 1920] {
        window
            .window()
            .set_size(slint::PhysicalSize::new(width, 1040));
        let lefts = |label: &str| -> Vec<f32> {
            ElementHandle::find_by_accessible_label(&window, label)
                .map(|e| e.absolute_position().x)
                .collect()
        };
        for (header, cell) in [("Modelo", "corto"), ("Modelo", long), ("Latencia", "12 ms")] {
            let header_at = lefts(header);
            assert!(!header_at.is_empty(), "{header}");
            assert!(
                lefts(cell).iter().any(|x| (x - header_at[0]).abs() <= 1.0),
                "{header} at {} and {cell:?} at {:?}, {width} wide",
                header_at[0],
                lefts(cell)
            );
        }
    }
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
fn home_asks_before_downloading_a_model_the_network_can_use() {
    let window = window();
    assert!(missing(&window, "Ahora no"));
    window.set_upgrade_model("Qwen3-14B".into());
    window.set_upgrade_size("3,1 GB".into());
    let (yes, no) = (counter(), counter());
    window.on_upgrade_answered({
        let (yes, no) = (yes.clone(), no.clone());
        move |accepted| {
            let answers = if accepted { &yes } else { &no };
            answers.set(answers.get() + 1);
        }
    });
    find(
        &window,
        "La red puede usar Qwen3-14B. Para ayudar, este PC tiene que descargar hasta 3,1 GB.",
    );
    click(&window, "Descargar");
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
    // This PC has no priority with itself; a PC without history is attended as anyone.
    assert_eq!(window.get_peers().row_data(0).unwrap().priority, "");
    let idle = window.get_peers().row_data(2).unwrap();
    assert_eq!(idle.serving, "nada");
    assert_eq!(idle.priority, "Normal");
    assert_eq!(window.get_data_state(), "");
}

#[test]
fn opening_a_model_shows_which_node_serves_each_tramo() {
    let window = window();
    window.set_page(Page::Network);
    let models = attach(&window);
    models.apply(&window, &fixture());
    assert_eq!(window.get_selected_model(), -1);
    // Not the text of the PC that serves it: the row of the model, which is a button.
    let press_model = || {
        ElementHandle::find_by_accessible_label(&window, "Qwen3-4B-Q4_K_M")
            .find(|e| e.accessible_role() == Some(AccessibleRole::Button))
            .expect("the row of the model")
            .invoke_accessible_default_action();
    };
    press_model();
    assert_eq!(window.get_selected_model(), 0);
    assert_eq!(window.get_model_nodes().row_count(), 2);
    assert_eq!(window.get_model_segments().row_count(), 2);
    // Its layers open over the page, and close.
    find(&window, "Repartido entre 2 PC · ≈ 13,9 tok/s");
    click(&window, "Cerrar");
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
    find(&window, "Todavía no hay otros PC en la red");
}

#[test]
fn no_models_shows_the_empty_state() {
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Network);
    let mut status = fixture();
    status.network.clear();
    models.apply(&window, &status);
    find(&window, "Todavía no hay ningún modelo en la red.");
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
        "Todavía no hay otros PC en la red",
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

#[test]
fn the_agent_page_turns_the_brake_off_only_after_asking_and_takes_folders_back() {
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    window.set_selected_agent("opencode".into());
    let mut reply = agents_fixture();
    // An API that holds nothing says nothing of a brake: no switch.
    show(&models, &window, &reply);
    assert!(missing(&window, "Preguntar antes de órdenes peligrosas"));
    reply.agents[0].brake = Some(true);
    reply.agents[0].folders = vec!["/project".into()];
    show(&models, &window, &reply);
    let asked = calls();
    window.on_agent_brake_chosen({
        let asked = asked.clone();
        move |id, on| asked.borrow_mut().push(format!("{id} {on}"))
    });
    window.on_agent_folder_removed({
        let asked = asked.clone();
        move |id, folder| asked.borrow_mut().push(format!("{id} {folder}"))
    });
    click(&window, "Preguntar antes de órdenes peligrosas");
    assert!(asked.borrow().is_empty());
    click(&window, "Dejar de preguntar");
    click(&window, "Quitar la carpeta /project");
    assert_eq!(*asked.borrow(), ["opencode false", "opencode /project"]);
}

/// The home screen with the level `level` saved, none of whose PCs holds a model.
fn leveled(level: Level, fixed: Option<&str>) -> (AppWindow, Models) {
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    let empty = Coverage::default();
    let mut status = fixture();
    status.own_scope = Some(OwnScope {
        level: level.as_str().into(),
        coverage: Coverages {
            this_pc: empty.clone(),
            my_pcs: empty.clone(),
            network: empty,
        },
    });
    let mut choice = Choice::default();
    choice.read(Some(level), Instant::now());
    models.show_level(
        &window,
        &choice,
        Some(&status),
        None,
        &view::Duty::default(),
        Draft {
            fixed,
            pictured: false,
        },
    );
    (window, models)
}

#[test]
fn the_chat_offers_no_level() {
    let (window, _models) = leveled(Level::Network, None);
    for label in ["Solo este PC", "Solo mis grupos", "Toda la red"] {
        assert!(missing(&window, label), "{label}");
    }
}

fn a_limit_opens_privacy(level: Level, line: &str) {
    let (window, _models) = leveled(level, None);
    click(&window, line);
    assert_eq!(window.get_page(), Page::Settings);
    assert_eq!(window.get_settings_tab(), 1);
}

#[test]
fn the_limit_to_this_pc_is_said_at_the_foot_and_opens_privacy() {
    a_limit_opens_privacy(Level::ThisPc, "Solo este PC");
}

#[test]
fn the_limit_to_my_computers_is_said_at_the_foot_and_opens_privacy() {
    a_limit_opens_privacy(Level::MyPcs, "Solo mis grupos");
}

#[test]
fn only_my_computers_is_one_switch_and_with_none_listed_means_this_pc() {
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Settings);
    window.set_settings_tab(1);
    let pcs = window.global::<OwnPcs>();
    pcs.set_level_known(true);
    let chosen = calls();
    pcs.on_level_chosen({
        let chosen = chosen.clone();
        move |at| chosen.borrow_mut().push(at.to_string())
    });
    // The level, whether a computer is listed, whether the switch is on, and the level
    // pressing it asks for.
    for (level, listed, on, asked) in [
        (2, false, false, "0"),
        (2, true, false, "1"),
        (0, false, true, "2"),
        (1, true, true, "2"),
    ] {
        pcs.set_level_index(level);
        let groups = vec![OwnGroup {
            on: true,
            peers: listed.then(OwnPeer::default).into_iter().collect(),
            ..Default::default()
        }];
        let me = Some("12D3me".into());
        models.show_own_pcs(&window, Some(&OwnPeers { me, groups }));
        let switch = find(&window, "Solo mis grupos");
        assert_eq!(switch.accessible_checked(), Some(on), "{level} {listed}");
        click(&window, "Solo mis grupos");
        assert_eq!(chosen.borrow_mut().pop().as_deref(), Some(asked));
    }
}

#[test]
fn a_load_is_a_bar_over_the_box_with_its_percentage() {
    let window = window();
    window.set_page(Page::Home);
    let state = window.global::<ChatModelState>();
    let bar = |label| ElementHandle::find_by_accessible_label(&window, label).next();
    assert!(bar("Cargando modelo").is_none());
    state.set_progress("Cargando modelo".into());
    state.set_fraction(0.64);
    let shown = bar("Cargando modelo 64 %").expect("the bar");
    let box_top = find(&window, "Mensaje").absolute_position().y;
    assert!(shown.absolute_position().y < box_top);
    // No figures: the bar moves and says no percentage.
    state.set_fraction(-1.0);
    assert!(bar("Cargando modelo").is_some());
    state.set_progress("".into());
    assert!(bar("Cargando modelo").is_none(), "gone once loaded");
}

#[test]
fn the_box_grows_with_the_text_up_to_eight_lines() {
    let window = window();
    window.set_page(Page::Home);
    let height = |text: &str| {
        find(&window, "Mensaje").set_accessible_value(text);
        slint::platform::update_timers_and_animations();
        find(&window, "Mensaje").size().height
    };
    let one = height("hola");
    assert!(height("a\nb\nc") > 2.0 * one);
    assert!(height(&"palabra ".repeat(100)) > one);
    let most = height(&"a\n".repeat(30));
    assert!(most <= 8.0 * one + 1.0, "{most} {one}");
    assert_eq!(height(""), one);
}

#[test]
fn enter_sends_and_shift_enter_breaks_the_line() {
    let window = window();
    window.set_page(Page::Home);
    let sent = calls();
    window.on_chat_send({
        let sent = sent.clone();
        move |text| sent.borrow_mut().push(text.to_string())
    });
    click(&window, "Mensaje");
    press(&window, "a");
    let shift = |down: bool| {
        let text: slint::SharedString = slint::platform::Key::Shift.into();
        window.window().dispatch_event(if down {
            slint::platform::WindowEvent::KeyPressed { text }
        } else {
            slint::platform::WindowEvent::KeyReleased { text }
        });
    };
    shift(true);
    press(&window, slint::platform::Key::Return);
    shift(false);
    press(&window, "b");
    assert!(sent.borrow().is_empty());
    press(&window, slint::platform::Key::Return);
    assert_eq!(*sent.borrow(), ["a\nb"]);
}

#[test]
fn what_the_question_waits_for_is_said_where_the_answer_goes() {
    let window = window();
    window.set_page(Page::Home);
    let state = window.global::<ChatModelState>();
    state.set_waiting("Pensando…".into());
    find(&window, "Pensando…");
    state.set_waiting("".into());
    assert!(missing(&window, "Pensando…"));
}

#[test]
fn a_model_the_allowed_pcs_lack_is_warned_about_and_can_still_be_sent() {
    let (window, _models) = leveled(Level::MyPcs, Some("qwen3-4b"));
    let warning = window.global::<ChatModelState>().get_level_warning();
    assert!(warning.contains("qwen3-4b"), "{warning}");
    find(&window, &warning);
    find(&window, "Mensaje").set_accessible_value("hola");
    assert_eq!(find(&window, "Enviar").accessible_enabled(), Some(true));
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
    find(&window, "Programas sin clave (OpenCode)");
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
    click(&window, "Añadir agente");
    find(&window, "Nombre del agente").set_accessible_value("Mi agente");
    click(&window, "Crear");
    assert_eq!(*created.borrow(), ["Mi agente"]);
    // An empty name sends nothing, and the dialog stays for the person to fix it.
    click(&window, "Añadir agente");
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
fn programs_without_a_key_are_taken_off_the_list_after_asking() {
    let window = window();
    let models = agents_shown(&window);
    let deleted = calls();
    window.on_agent_delete({
        let deleted = deleted.clone();
        move |id| deleted.borrow_mut().push(id.to_string())
    });
    window.set_selected_agent("?opencode".into());
    show(&models, &window, &agents_fixture());
    // Not while one of them is being answered: its row would stay.
    assert!(missing(&window, "Quitar de la lista"));
    let mut idle = agents_fixture();
    idle.unknown[0].busy = None;
    show(&models, &window, &idle);
    assert!(missing(&window, "Borrar"));
    click(&window, "Quitar de la lista");
    click(&window, "Cancelar");
    assert!(deleted.borrow().is_empty(), "nothing before the answer");
    click(&window, "Quitar de la lista");
    click(&window, "Confirmar que se quita");
    assert_eq!(*deleted.borrow(), ["?opencode"]);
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
    models.show_chat(
        &window,
        session,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    models.show_summary(&window, Some(&fixture()));
    show(&models, &window, &agents_fixture());
    (window, models)
}

#[test]
fn home_lists_chats_and_agents_with_their_buttons() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    for label in ["Nuevo chat", "Añadir agente", "hola", "OpenCode"] {
        find(&window, label);
    }
    assert_eq!(window.get_chats().row_count(), 1);
}

#[test]
fn a_working_agent_shows_for_how_long() {
    let (_dir, session) = session_answered();
    let window = window();
    let models = attach(&window);
    models.show_chat(&window, &session, None, None, NOW, &view::Duty::default());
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
    click(&window, "Nuevo chat");
    assert_eq!(news.get(), 1);
    click(&window, "hola");
    assert_eq!(*picked.borrow(), ["1765000000000"]);
}

#[test]
fn a_suggestion_of_the_empty_chat_writes_the_question_and_keeps_what_was_written() {
    let window = window();
    let attached = counter();
    window.on_chat_attach({
        let attached = attached.clone();
        move || attached.set(attached.get() + 1)
    });
    let written = || find(&window, "Mensaje").accessible_value().unwrap();
    click(&window, "Resumir un documento");
    assert_eq!(attached.get(), 1);
    assert_eq!(written(), "Resume este documento.");
    click(&window, "Escribir un correo");
    assert_eq!(written(), "Resume este documento.");
}

#[test]
fn the_suggestions_leave_when_the_chat_has_messages() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let chip = ElementHandle::find_by_accessible_label(&window, "Resumir un documento").next();
    assert!(chip.is_none());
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
fn editing_a_queued_question_says_which_one() {
    let (_dir, mut session) = session_answered();
    assert!(session.queue_send("luego", 1_765_000_002));
    let asked = session.queued().next().unwrap().asked.to_string();
    let (window, _models) = home_shown(&session);
    let editing = calls();
    window.on_chat_queue_editing({
        let editing = editing.clone();
        move |id| editing.borrow_mut().push(id.to_string())
    });
    click(&window, "Editar");
    assert_eq!(*editing.borrow(), [asked]);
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
    // One button: it only stops while the answer is being written.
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
    // Said by the bar over the box, not by a line of text.
    find(&window, "Cargando modelo");
    assert!(missing(&window, &loading()));
    find(&window, "Detener");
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
    find(&window, "No se pudo responder: Se paró antes de terminar.");
    let retries = counter();
    window.on_chat_retry({
        let retries = retries.clone();
        move || retries.set(retries.get() + 1)
    });
    click(&window, AGAIN);
    assert_eq!(retries.get(), 1);
}

#[test]
fn a_good_chat_can_write_its_last_answer_again_and_shows_no_failure() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    find(&window, AGAIN);
    assert!(missing(&window, "Has parado la respuesta."));
}

#[test]
fn a_half_written_answer_that_failed_says_so_once_at_its_foot() {
    let (_dir, mut session) = empty_session();
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    session.on_event(generation, Event::Text("Mad".into()), 1_765_000_001);
    let why = "12D3KooWx, which was writing the answer, stopped: no word for 60s";
    session.on_event(generation, Event::Failed(why.into()), 1_765_000_001);
    let (window, _models) = home_shown(&session);
    find(
        &window,
        "La respuesta se cortó: El equipo que estaba escribiendo la respuesta se ha parado.",
    );
    assert!(missing(
        &window,
        "No se pudo responder: El equipo que estaba escribiendo la respuesta se ha parado."
    ));
    find(&window, AGAIN);
}

#[test]
fn a_stopped_question_offers_to_answer_it() {
    let (_dir, mut session) = empty_session();
    session.send("hola", 1_765_000_000).unwrap();
    session.stop(1_765_000_001);
    let (window, _models) = home_shown(&session);
    find(&window, "Has parado la respuesta.");
    let retries = counter();
    window.on_chat_retry({
        let retries = retries.clone();
        move || retries.set(retries.get() + 1)
    });
    click(&window, AGAIN);
    assert_eq!(retries.get(), 1);
}

/// Moves the mouse over the button to answer again of `session`, and presses it.
fn answer_again_with_the_mouse(session: &ChatSession) {
    use slint::platform::{PointerEventButton::Left, WindowEvent};
    let (window, _models) = home_shown(session);
    let retries = counter();
    window.on_chat_retry({
        let retries = retries.clone();
        move || retries.set(retries.get() + 1)
    });
    let button = find(&window, AGAIN);
    let (at, size) = (button.absolute_position(), button.size());
    let position = slint::LogicalPosition::new(at.x + size.width / 2.0, at.y + size.height / 2.0);
    let w = window.window();
    for _ in 0..3 {
        w.dispatch_event(WindowEvent::PointerMoved { position });
        assert_eq!(find(&window, AGAIN).absolute_position(), at);
    }
    w.dispatch_event(WindowEvent::PointerPressed {
        position,
        button: Left,
    });
    w.dispatch_event(WindowEvent::PointerReleased {
        position,
        button: Left,
    });
    assert_eq!(retries.get(), 1);
}

#[test]
fn the_button_to_answer_again_stays_under_the_mouse_after_a_stop() {
    let (_dir, mut session) = empty_session();
    session.send("hola", 1_765_000_000).unwrap();
    session.stop(1_765_000_001);
    answer_again_with_the_mouse(&session);
}

#[test]
fn the_button_to_answer_again_stays_under_the_mouse_below_an_answer() {
    let (_dir, session) = session_answered();
    answer_again_with_the_mouse(&session);
}

#[test]
fn a_long_failure_is_shown_whole_in_a_narrow_window() {
    let (_dir, mut session) = empty_session();
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    let why = "a reason that does not fit in one line ".repeat(8);
    session.on_event(
        generation,
        Event::Failed(why.as_str().into()),
        1_765_000_001,
    );
    let (window, _models) = home_shown(&session);
    window.window().set_size(slint::PhysicalSize::new(960, 700));
    let said = format!("No se pudo responder: {why}");
    let wide = find(&window, &said).size().height;
    window.window().set_size(slint::PhysicalSize::new(720, 700));
    let narrow = find(&window, &said).size().height;
    // Every line is inside: narrower, it takes more of them.
    assert!(narrow > wide, "{narrow} {wide}");
}

#[test]
fn audio_can_always_be_attached_and_images_only_if_the_model_sees() {
    let (_dir, mut session) = empty_session();
    let (window, models) = home_shown(&session);
    let asked = recorder();
    window.global::<ChatModelState>().on_attach_only({
        let asked = asked.clone();
        move |kind| asked.borrow_mut().push(kind.to_string())
    });
    click(&window, "Adjuntar audio");
    let images = "Este modelo no entiende imágenes";
    assert_eq!(find(&window, images).accessible_enabled(), Some(false));
    let mut library = library_fixture();
    for model in &mut library.models {
        model.images = model.id == "qwen3-4b";
    }
    session.set_model(Some("qwen3-4b".into()));
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
    click(&window, "Adjuntar imágenes");
    assert_eq!(asked.borrow().as_slice(), &["2", "1"]);
}

#[test]
fn reading_says_how_far_it_is_and_can_be_cancelled() {
    let (_dir, mut session) = empty_session();
    session.set_reading(true);
    session.set_reading_note("Pasando el audio a texto: 42 %".into());
    let (window, _models) = home_shown(&session);
    find(&window, "Pasando el audio a texto: 42 %");
    let cancelled = counter();
    window.global::<ChatModelState>().on_cancel_reading({
        let cancelled = cancelled.clone();
        move || cancelled.set(cancelled.get() + 1)
    });
    click(&window, "Cancelar");
    assert_eq!(cancelled.get(), 1);
}

#[test]
fn a_picture_attached_says_who_receives_it() {
    let (_dir, mut session) = empty_session();
    session.attach(Attachment {
        name: "gato.png".into(),
        images: vec!["AAAA".into()],
        sight_only: true,
        ..Attachment::default()
    });
    let (window, _models) = home_shown(&session);
    find(&window, "Fichero adjunto: gato.png");
    find(
        &window,
        "El ordenador que coordina la respuesta recibe las imágenes y los fotogramas del vídeo. El audio original no sale nunca de este PC: solo su texto.",
    );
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
    models.show_chat(
        &window,
        &empty,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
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
fn the_chat_shows_its_messages() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    find(&window, "Madrid");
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

/// The answered chat of `session_answered` and, after it, a second one titled "adiós",
/// open; `done` if its answer ended.
fn two_chats(done: bool) -> (tempfile::TempDir, ChatSession) {
    let (dir, mut session) = session_answered();
    session.new_chat(1_765_000_100_000);
    let (generation, _) = session.send("adiós", 1_765_000_100).unwrap();
    if done {
        session.on_event(generation, Event::Text("Chao".into()), 1_765_000_101);
        session.on_event(generation, Event::Done, 1_765_000_101);
    }
    (dir, session)
}

#[test]
fn deleting_a_chat_from_the_list_asks_first_naming_it() {
    let (_dir, session) = two_chats(true);
    let (window, _models) = home_shown(&session);
    let (deleted, selected) = (calls(), calls());
    window.on_chat_delete({
        let deleted = deleted.clone();
        move |id| deleted.borrow_mut().push(id.to_string())
    });
    window.on_chat_selected({
        let selected = selected.clone();
        move |id| selected.borrow_mut().push(id.to_string())
    });
    // One place to delete: the list.
    assert!(missing(&window, "Borrar chat"));
    click(&window, "Borrar chat: adiós");
    find(
        &window,
        "“adiós” se borra de este equipo y no se puede recuperar.",
    );
    click(&window, "Cancelar");
    assert!(deleted.borrow().is_empty());
    click(&window, "Borrar chat: adiós");
    click(&window, "Borrar");
    assert_eq!(*deleted.borrow(), ["1765000100000"]);
    // Another one than the open one: it is not chosen.
    click(&window, "Borrar chat: hola");
    click(&window, "Borrar");
    assert_eq!(*deleted.borrow(), ["1765000100000", "1765000000000"]);
    assert!(selected.borrow().is_empty());
    assert_eq!(window.get_selected_chat(), "1765000100000");
}

#[test]
fn a_chat_that_is_being_answered_can_be_deleted_from_the_list() {
    let (_dir, session) = two_chats(false);
    let (window, _models) = home_shown(&session);
    let deleted = calls();
    window.on_chat_delete({
        let deleted = deleted.clone();
        move |id| deleted.borrow_mut().push(id.to_string())
    });
    click(&window, "Borrar chat: adiós");
    click(&window, "Borrar");
    assert_eq!(*deleted.borrow(), ["1765000100000"]);
}

#[test]
fn a_new_chat_has_nothing_to_delete() {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let session = spanish_session(store);
    let (window, _models) = home_shown(&session);
    assert_eq!(window.get_selected_chat(), "");
    assert!(missing(&window, "Borrar chat: Chat nuevo"));
    find(
        &window,
        "El chat se guarda en este equipo, y quien responda puede leerlo.",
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
fn a_growing_answer_keeps_the_rows_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let mut session = spanish_session(store);
    let (g, _) = session.send("hola", 1_765_000_000).unwrap();
    let window = window();
    let models = attach(&window);
    session.on_event(g, Event::Text("Mad".into()), 1_765_000_001);
    models.show_chat(&window, &session, None, None, NOW, &view::Duty::default());
    assert_eq!(window.get_chat_messages().row_count(), 2);
    session.on_event(g, Event::Text("rid".into()), 1_765_000_001);
    models.show_chat(&window, &session, None, None, NOW, &view::Duty::default());
    let texts: Vec<String> = window
        .get_chat_messages()
        .iter()
        .map(|m| m.text.to_string())
        .collect();
    assert_eq!(texts, ["hola", "Madrid"]);
    assert!(window.get_chat_busy());
}

#[test]
fn a_missing_file_is_asked_with_download_and_cancel() {
    let window = window();
    let models = attach(&window);
    let answers: Rc<RefCell<Vec<i32>>> = Rc::default();
    window.global::<ChatModelState>().on_answer({
        let answers = answers.clone();
        move |answer| answers.borrow_mut().push(answer)
    });
    models.show_question(
        &window,
        Some(DownloadQuestion {
            title: "Falta un fichero".into(),
            text: "Texto".into(),
            download: false,
            network: false,
            file: true,
        }),
    );
    find(&window, "Cancelar");
    click(&window, "Descargar");
    assert_eq!(*answers.borrow(), [2]);
}

#[test]
fn a_model_that_cannot_be_had_offers_auto() {
    let window = window();
    let chosen = Rc::new(RefCell::new(Vec::new()));
    let state = window.global::<ChatModelState>();
    window.on_chat_model_chosen({
        let chosen = chosen.clone();
        move |index| chosen.borrow_mut().push(index)
    });
    assert!(missing(&window, "Usar Auto"));
    state.set_blocked("Nadie lo sirve.".into());
    find(&window, "Nadie lo sirve.");
    click(&window, "Usar Auto");
    assert_eq!(*chosen.borrow(), [0]);
}

#[test]
fn pinning_a_model_of_this_pc_asks_first() {
    let (window, _models) = disk_window();
    let fired = recorder();
    window.on_model_pin({
        let fired = fired.clone();
        move |id| fired.borrow_mut().push(id.to_string())
    });
    let pin = "Fijar este PC a Qwen3.5-0.8B";
    let question = "Este PC servirá solo Qwen3.5-0.8B, necesite lo que necesite la red, \
                    hasta que vuelvas a Auto.";
    assert!(missing(&window, question));
    click(&window, pin);
    find(&window, question);
    click(&window, "Cancelar");
    assert!(fired.borrow().is_empty());
    click(&window, pin);
    click(&window, "Confirmar");
    assert_eq!(*fired.borrow(), ["qwen3.5-0.8b"]);
    window.set_read_only(true);
    assert!(missing(&window, pin));
}

#[test]
fn what_this_pc_serves_by_wish_is_said_on_every_page() {
    let window = window();
    let fired = counter();
    // A model loaded for a chat; a pin says "Volver a Auto".
    let now = "Volver ya a Auto";
    window.on_back_to_auto({
        let fired = fired.clone();
        move || fired.set(fired.get() + 1)
    });
    let text = "Tu PC: fijado a Qwen3-4B · sirviendo Qwen3-4B";
    for page in [
        Page::Home,
        Page::Network,
        Page::Downloads,
        Page::Settings,
        Page::About,
    ] {
        window.set_page(page);
        window.set_this_pc_line(text.into());
        window.set_has_duty(false);
        assert_eq!(missing(&window, text), page == Page::Home, "{page:?}");
        assert!(missing(&window, now), "{page:?}");
        window.set_has_duty(true);
        find(&window, now);
    }
    click(&window, now);
    assert_eq!(fired.get(), 1);
    // A pin of a node run by hand cannot be changed; a loan of ours can be ended.
    window.set_read_only(true);
    let enabled = || find(&window, now).accessible_enabled();
    window.set_duty_pinned(true);
    let pinned = find(&window, "Volver a Auto");
    assert_eq!(pinned.accessible_enabled(), Some(false));
    window.set_duty_pinned(false);
    assert_eq!(enabled(), Some(true));
    window.set_can_back_to_auto(false);
    assert_eq!(enabled(), Some(false));
    // A failed order is said wherever the person is, with a band about the duty or not.
    window.set_has_duty(false);
    window.set_duty_error("No se pudo guardar".into());
    for page in [Page::Home, Page::Downloads, Page::About] {
        window.set_page(page);
        find(&window, "No se pudo guardar");
    }
}

#[test]
fn the_return_to_auto_is_told_once_with_the_way_back() {
    let window = window();
    let (again, seen) = (counter(), counter());
    window.on_pin_again({
        let again = again.clone();
        move || again.set(again.get() + 1)
    });
    window.on_unpinned_seen({
        let seen = seen.clone();
        move || seen.set(seen.get() + 1)
    });
    assert!(missing(&window, "Volver a fijarlo"));
    let text = "Este PC estaba fijado a Qwen3-4B y ha vuelto a Auto.";
    window.set_unpinned_text(text.into());
    window.set_page(Page::Settings);
    find(&window, text);
    // Without an API there is nobody to pin it with.
    assert_eq!(
        find(&window, "Volver a fijarlo").accessible_enabled(),
        Some(false)
    );
    window.set_can_pin_again(true);
    click(&window, "Volver a fijarlo");
    click(&window, "Entendido");
    assert_eq!((again.get(), seen.get()), (1, 1));
}

#[test]
fn downloads_lists_what_is_on_this_pc_with_delete() {
    let (window, _models) = disk_window();
    for label in ["4,0 GiB", "Qwen3-4B", "Qwen3.5-0.8B", "en uso"] {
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
    let rows = window.get_on_disk().row_count();
    models.show_library(&window, None);
    assert_eq!(window.get_on_disk().row_count(), rows);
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

/// The stopped transfer of the fixture alone, as `model`'s.
fn stopped_download(model: &str, resume: Option<&str>, by: &str) -> Downloads {
    let mut json: serde_json::Value =
        serde_json::from_str(DOWNLOADS).expect("the downloads fixture parses");
    let mut row = json["rows"][4].clone();
    row["model"] = model.into();
    row["resume"] = resume.into();
    row["by"] = by.into();
    json["rows"] = serde_json::Value::Array(vec![row]);
    json["active"] = false.into();
    serde_json::from_value(json).expect("a downloads answer")
}

/// The Downloads screen with a model missing whose download stopped.
fn stopped_window(resume: Option<&str>, by: &str) -> (AppWindow, Models) {
    let (window, models) = downloads_window();
    models.show_downloads(&window, Some(stopped_download("qwen3.5-0.8b", resume, by)));
    (window, models)
}

const RESUME: &str = "Reanudar Qwen3.5-0.8B";

#[test]
fn a_stopped_download_shows_its_reason_and_a_resume_button_that_orders_it() {
    let (window, _models) = stopped_window(Some("qwen3.5-0.8b"), "api");
    let ordered = recorder();
    window.on_download_resume({
        let ordered = ordered.clone();
        move |id| ordered.borrow_mut().push(id.to_string())
    });
    let row = (window.get_on_disk().iter())
        .find(|row| row.id == "qwen3.5-0.8b")
        .unwrap();
    assert!(row.reason.contains("503"), "{}", row.reason);
    find(&window, &row.reason);
    click(&window, RESUME);
    assert_eq!(ordered.borrow().as_slice(), &["qwen3.5-0.8b"]);
}

#[test]
fn a_download_that_stopped_and_is_no_models_still_shows_its_error() {
    let (window, models) = downloads_window();
    models.show_downloads(&window, Some(stopped_download("", None, "api")));
    assert_eq!(window.get_transfers().row_count(), 1);
    let stopped = window.get_transfers().row_data(0).unwrap();
    find(&window, &stopped.title);
    find(&window, &stopped.reason);
}

#[test]
fn a_download_that_cannot_be_resumed_has_no_resume_button() {
    let (window, _models) = stopped_window(None, "node");
    let hint = "El nodo lo reintenta al arrancar.";
    find(&window, hint);
    assert!(missing(&window, RESUME));
}

#[test]
fn the_sidebar_marks_downloads_while_one_runs_on_every_page() {
    let window = window();
    for page in [
        Page::Home,
        Page::Network,
        Page::Downloads,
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
fn only_a_download_that_stopped_is_told_above_the_models() {
    let (window, _models) = downloads_window();
    let banner = window.get_downloads_banner();
    assert!(
        banner.starts_with("Listo para usar como cliente"),
        "{banner}"
    );
    assert!(missing(&window, &banner), "the row's tick says it");
    window.set_downloads_banner_warn(true);
    find(&window, &banner);
}

#[test]
fn read_only_hides_the_resume_button() {
    let (window, _models) = stopped_window(Some("qwen3.5-0.8b"), "api");
    find(&window, RESUME);
    window.set_read_only(true);
    assert!(missing(&window, RESUME));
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
        &view::Duty::default(),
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
    // As wide as its name needs,
    // without leaving the window at its minimum size.
    window.window().set_size(slint::PhysicalSize::new(960, 600));
    let closed = find(&window, "Modelo del chat");
    let (left, width) = (closed.absolute_position().x, closed.size().width);
    assert!(width > 100.0, "{width}");
    assert!(left + width <= 960.0, "{left} + {width}");
}

#[test]
fn chat_model_selector_resolves_rows_by_position_and_links_to_downloads() {
    let (_dir, mut session) = session_answered();
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    let library = library_fixture();
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );

    // Row 0 is Auto and every other row is the catalogue model in the same position,
    // whatever its label says about its state.
    assert_eq!(models.chat_model_id(0), "auto");
    let choices = library.models.iter().filter(|m| m.role != "draft");
    for (row, model) in choices.enumerate() {
        assert_eq!(models.chat_model_id(row as i32 + 1), model.id);
    }
    assert_eq!(models.chat_model_id(-1), "auto");
    assert_eq!(models.chat_model_id(999), "auto");

    // Nothing is being waited for: no bar.
    assert!(missing(&window, "Cargando modelo"));

    // Waiting for the chosen model to load shows the bar, which leads nowhere.
    session.set_waiting_notice("40 %");
    session.set_waiting_loads(true);
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
    assert_eq!(window.get_chat_notice(), "");
    click(&window, "Cargando modelo");
    assert_eq!(window.get_page(), Page::Home);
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
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty {
            can_lend: true,
            ..view::Duty::default()
        },
    );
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
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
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
    assert!(session.queue_send("hola", 1_765_000_000));
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
    assert_eq!(window.get_chat_queue().row_count(), 1);
    find(&window, "Pendiente de enviar: hola");
    // Given up: gone from the queue and back to the field.
    session.cancel_waiting();
    assert_eq!(session.take_discarded().as_deref(), Some("hola"));
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
    assert_eq!(window.get_chat_queue().row_count(), 0);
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

/// The entry of the sidebar for Settings, with what a screen reader is told of it.
fn settings_entry(window: &AppWindow) -> Option<String> {
    ElementHandle::find_by_accessible_label(window, "Ajustes")
        .filter_map(|entry| entry.accessible_description())
        .map(|d| d.to_string())
        .find(|d| !d.is_empty())
}

const WAITING: Option<&str> = Some("Hay una actualización");

#[test]
fn settings_is_marked_only_with_something_newer_and_updates_on() {
    let window = window();
    window.set_check_updates(true);
    assert_eq!(settings_entry(&window), None);
    window.set_update_version("0.12.1".into());
    assert_eq!(settings_entry(&window).as_deref(), WAITING);
    window.set_check_updates(false);
    assert_eq!(settings_entry(&window), None);
    window.set_update_version("".into());
    window.set_update_network("0.13.0".into());
    window.set_check_updates(true);
    assert_eq!(settings_entry(&window).as_deref(), WAITING);
}

/// `update_window` with the General tab of Settings open, tall enough for all of it.
fn update_settings(version: &str) -> AppWindow {
    let window = update_window(version);
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 3000));
    window.set_page(Page::Settings);
    window
}

#[test]
fn general_has_the_notes_and_the_button_that_updates() {
    let window = update_settings("0.12.1");
    window.set_update_notes("• Faster chat".into());
    let started = counter();
    window.on_update_confirmed({
        let started = started.clone();
        move || started.set(started.get() + 1)
    });
    assert!(has(&window, "• Faster chat"));
    click(&window, "Actualizar a 0.12.1");
    assert!(window.get_confirm_update(), "the #175 dialog opens");
    assert_eq!(started.get(), 0, "nothing starts before the confirmation");
    click(&window, "Actualizar");
    assert_eq!(started.get(), 1);
}

#[test]
fn the_release_notes_button_opens_the_release_page() {
    let window = update_settings("0.12.1");
    let page = "https://github.com/dromeraarenas/iamule/releases/tag/v0.12.1";
    window.set_update_page(page.into());
    let opened = recorder();
    window.on_update_page_opened({
        let opened = opened.clone();
        move |url| opened.borrow_mut().push(url.to_string())
    });
    click(&window, "Novedades");
    assert_eq!(*opened.borrow(), [page]);
}

#[test]
fn an_update_shows_its_progress_and_after_a_failure_can_be_tried_again() {
    let window = update_settings("0.12.1");
    window.set_update_busy(true);
    window.set_update_status("Descargando IAMule 0.12.1: 40 %".into());
    let button = || find(&window, "Actualizar a 0.12.1");
    assert_eq!(button().accessible_enabled(), Some(false));
    window.set_update_busy(false);
    window.set_update_failed(true);
    window.set_update_status("No se ha actualizado".into());
    assert!(has(&window, "No se ha actualizado"));
    assert_eq!(button().accessible_enabled(), Some(true));
}

#[test]
fn a_newer_network_alone_has_notes_but_no_update_button() {
    let window = update_settings("");
    window.set_update_network("0.13.0".into());
    assert!(has(&window, "Novedades"));
    assert!(!has(&window, "Actualizar a 0.13.0"));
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
    models.show_chat(
        &window,
        &session,
        Some(&status),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
    let state = window.global::<ChatModelState>();
    assert_eq!(state.get_failed(), "");
    assert_eq!(window.get_catalogue_notice(), "La última descarga falló.");
    status.model.chosen = Some("hy3".into());
    models.show_chat(
        &window,
        &session,
        Some(&status),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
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
    models.show_chat(
        &window,
        &session,
        Some(&status),
        Some(&library),
        NOW,
        &view::Duty::default(),
    );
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
    // The bar of a download opens the downloads.
    click(&window, "Descargando modelo 60 %");
    assert_eq!(window.get_page(), Page::Downloads);
    window.set_page(Page::Home);
    models.show_downloads(&window, Some(Downloads::default()));
    assert!(missing(&window, closed));
    assert!(missing(&window, row));
}

fn attachment(name: &str) -> Attachment {
    Attachment {
        name: name.into(),
        text: "x".into(),
        ..Attachment::default()
    }
}

fn empty_session() -> (tempfile::TempDir, ChatSession) {
    let dir = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&dir.path().join("identity.key"));
    let session = spanish_session(store);
    (dir, session)
}

const ATTACH: &str = "Adjuntar ficheros de texto, código, PDF, imágenes, audio y vídeo";
const AGAIN: &str = "Volver a generar la respuesta";

#[test]
fn the_chips_of_the_attached_files_show_and_go() {
    let (_dir, mut session) = empty_session();
    session.attach(attachment("a.txt"));
    session.attach(attachment("b.txt"));
    let (window, models) = home_shown(&session);
    find(&window, "Fichero adjunto: a.txt");
    let dropped = recorder();
    window.on_chat_detach({
        let dropped = dropped.clone();
        move |at| dropped.borrow_mut().push(at.to_string())
    });
    click(&window, "Quitar b.txt");
    assert_eq!(dropped.borrow().as_slice(), &["1"]);
    session.detach(1);
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    assert!(missing(&window, "Fichero adjunto: b.txt"));
    find(&window, "Fichero adjunto: a.txt");
}

#[test]
fn a_sent_message_keeps_its_chips_and_only_a_failed_one_can_drop_them() {
    let (_dir, mut session) = empty_session();
    session.attach(attachment("a.txt"));
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    let (window, models) = home_shown(&session);
    find(&window, "Fichero adjunto: a.txt");
    assert!(missing(&window, "Quitar a.txt"));
    let why = Event::Failed("the answer was cut off".into());
    session.on_event(generation, why, 1_765_000_001);
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    let dropped = counter();
    window.on_chat_detach_failed({
        let dropped = dropped.clone();
        move |_, _| dropped.set(dropped.get() + 1)
    });
    click(&window, "Quitar a.txt");
    assert_eq!(dropped.get(), 1);
    // Also after another question: it may be why the conversation does not fit.
    let (generation, _) = session.send("otra", 1_765_000_002).unwrap();
    session.on_event(generation, Event::Done, 1_765_000_003);
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    click(&window, "Quitar a.txt");
    assert_eq!(dropped.get(), 2);
}

#[test]
fn files_can_be_attached_while_answering() {
    let (_dir, mut session) = empty_session();
    let (window, models) = home_shown(&session);
    let asked = counter();
    window.on_chat_attach({
        let asked = asked.clone();
        move || asked.set(asked.get() + 1)
    });
    click(&window, ATTACH);
    assert_eq!(asked.get(), 1);
    session.send("hola", 1_765_000_000).unwrap();
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    // They go with a question that joins the queue.
    click(&window, ATTACH);
    assert_eq!(asked.get(), 2);
}

#[test]
fn what_the_model_does_not_take_is_shown_disabled() {
    let (_dir, session) = empty_session();
    let (window, _models) = home_shown(&session);
    let images = find(&window, "Este modelo no entiende imágenes");
    assert_eq!(images.accessible_enabled(), Some(false));
}

#[test]
fn the_privacy_notice_of_attachments_closes_for_good() {
    let (_dir, session) = empty_session();
    let (window, _models) = home_shown(&session);
    let notice = "Los ficheros adjuntos viajan con la conversación: el nodo que coordina \
                  la respuesta puede leerlos.";
    assert!(missing(&window, notice));
    window.set_chat_file_warning(true);
    find(&window, notice);
    click(&window, "Entendido");
    assert!(!window.get_chat_file_warning());
    assert!(missing(&window, notice));
}

fn with_code(answer: &str) -> (tempfile::TempDir, ChatSession) {
    let (dir, mut session) = empty_session();
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    session.on_event(generation, Event::Text(answer.into()), 1_765_000_001);
    session.on_event(generation, Event::Done, 1_765_000_001);
    (dir, session)
}

#[test]
fn a_block_and_the_whole_answer_can_be_saved() {
    let (_dir, session) = with_code("mira\n\n```python\nprint(1)\n```");
    let (window, _models) = home_shown(&session);
    let saved = recorder();
    window.on_chat_save_block({
        let saved = saved.clone();
        move |number, lang, text| saved.borrow_mut().push(format!("{number} {lang} {text}"))
    });
    window.on_chat_save_answer({
        let saved = saved.clone();
        move |text| saved.borrow_mut().push(text.to_string())
    });
    click(&window, "Guardar código");
    // The two ways of saving show once asked for.
    assert!(missing(&window, "Documento"));
    click(&window, "Guardar respuesta");
    click(&window, "Documento");
    assert_eq!(
        saved.borrow().as_slice(),
        &["2 python print(1)", "mira\n\n```python\nprint(1)\n```"]
    );
    assert!(missing(&window, "Abrir sin scripts"));
}

#[test]
fn a_page_or_a_drawing_can_be_opened() {
    let (_dir, page) = with_code("```html\n<b/>\n```");
    let (window, models) = home_shown(&page);
    let opened = recorder();
    window.on_chat_open_block({
        let opened = opened.clone();
        move |lang, text| opened.borrow_mut().push(format!("{lang} {text}"))
    });
    click(&window, "Abrir sin scripts");
    let (_dir, drawing) = with_code("```SVG\n<svg/>\n```");
    models.show_chat(
        &window,
        &drawing,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    click(&window, "Abrir sin scripts");
    assert_eq!(opened.borrow().as_slice(), &["html <b/>", "SVG <svg/>"]);
}

#[test]
fn a_cut_answer_says_so_under_it() {
    let (_dir, mut session) = empty_session();
    let (generation, _) = session.send("hola", 1_765_000_000).unwrap();
    session.on_event(generation, Event::Text("Mad".into()), 1_765_000_001);
    session.on_event(generation, Event::Cut, 1_765_000_001);
    session.on_event(generation, Event::Done, 1_765_000_001);
    let (window, _models) = home_shown(&session);
    find(
        &window,
        "La respuesta se ha cortado porque ha llegado al límite de longitud.",
    );
}

#[test]
fn nothing_can_be_sent_while_files_are_read() {
    let (_dir, mut session) = empty_session();
    let (window, models) = home_shown(&session);
    let sent = counter();
    window.on_chat_send({
        let sent = sent.clone();
        move |_| sent.set(sent.get() + 1)
    });
    find(&window, "Mensaje").set_accessible_value("hola");
    session.set_reading(true);
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    find(&window, "Leyendo los ficheros…");
    assert_eq!(find(&window, "Enviar").accessible_enabled(), Some(false));
    session.set_reading(false);
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        None,
        NOW,
        &view::Duty::default(),
    );
    assert!(missing(&window, "Leyendo los ficheros…"));
    click(&window, "Enviar");
    assert_eq!(sent.get(), 1);
}

#[test]
fn an_answer_can_be_saved_as_pdf() {
    let long = "Madrid. ".repeat(30);
    let (_dir, session) = with_code(&long);
    let (window, _models) = home_shown(&session);
    let saved = recorder();
    window.on_chat_save_pdf({
        let saved = saved.clone();
        move |text| saved.borrow_mut().push(text.to_string())
    });
    click(&window, "Guardar respuesta");
    click(&window, "PDF");
    assert_eq!(saved.borrow().as_slice(), &[long.trim()]);
}

#[test]
fn preparing_the_next_model_is_said_without_making_the_chat_wait() {
    let window = window();
    let mut status = fixture();
    status.preparing = Some(Preparing {
        serving: "Qwen3-4B.gguf".into(),
        model: "Next-9B.gguf".into(),
        id: None,
        done_bytes: 1,
        total_bytes: 2,
        ready: false,
    });
    let library = library_fixture();
    let now = view::Now {
        library: Some(&library),
        status: Some(&status),
        stopped: false,
        api_up: true,
    };
    let line = view::this_pc_line(now, &view::Duty::default(), None);
    assert!(line.contains("preparando Next-9B, 50 %"), "{line}");
    window.set_this_pc_line(line.as_str().into());
    window.set_page(Page::Network);
    find(&window, &line);
}

#[test]
fn the_chat_says_what_this_pc_and_the_network_serve() {
    let (_dir, mut session) = session_answered();
    let window = window();
    let models = attach(&window);
    window.set_page(Page::Home);
    window.window().set_size(slint::PhysicalSize::new(960, 600));
    let (mine, network) = (
        "Tu PC: Qwen3-4B, porque lo elegiste en un chat · vuelve a Auto en 12 min",
        "La red: Qwen3-4B (2 PC, contando el tuyo)",
    );
    window.set_this_pc_line(mine.into());
    window.set_network_line(network.into());
    window.set_has_duty(true);
    let library = library_fixture();
    session.set_model(Some("qwen3-4b".into()));
    models.show_chat(
        &window,
        &session,
        Some(&fixture()),
        Some(&library),
        NOW,
        &view::Duty {
            can_lend: true,
            ..view::Duty::default()
        },
    );
    assert!(missing(&window, mine), "no band over the chat");
    assert_eq!(
        find(&window, "Volver ya a Auto")
            .accessible_description()
            .as_deref(),
        Some(mine)
    );
    window.set_page(Page::Network);
    find(&window, mine);
    find(&window, network);
    window.set_page(Page::Home);
    // With the list open the box to write in stays inside the window.
    click(&window, "Modelo del chat");
    let row = find(&window, "Qwen3-4B");
    let said = row.accessible_description().unwrap();
    assert!(
        said.starts_with("Lo cargará tu PC mientras lo uses · Razonamiento"),
        "{said}"
    );
    let field = find(&window, "Mensaje");
    let bottom = field.absolute_position().y + field.size().height;
    assert!(bottom <= 600.0, "{bottom}");
}

#[test]
fn switching_chats_while_one_is_answered_shows_only_the_rows_of_the_chosen_one() {
    let (_dir, mut session) = empty_session();
    let short = session.open().id;
    let (generation, _) = session.send("corta", 1_765_000_000).unwrap();
    session.on_event(generation, Event::Text("breve".into()), 1_765_000_001);
    session.on_event(generation, Event::Done, 1_765_000_001);
    session.new_chat(1_765_000_100_000);
    let long = session.open().id;
    for n in 0..5 {
        let (generation, _) = session.send(&format!("larga {n}"), 1_765_000_100).unwrap();
        session.on_event(generation, Event::Text(format!("vale {n}")), 1_765_000_101);
        session.on_event(generation, Event::Done, 1_765_000_101);
    }
    let (generation, _) = session.send("sigue", 1_765_000_102).unwrap();
    session.on_event(generation, Event::Text("a medias".into()), 1_765_000_103);
    let (window, models) = home_shown(&session);
    let show = |session: &ChatSession| {
        models.show_chat(
            &window,
            session,
            Some(&fixture()),
            None,
            NOW,
            &view::Duty::default(),
        )
    };
    let texts = || -> Vec<String> {
        (window.get_chat_messages().iter())
            .map(|row| row.text.to_string())
            .collect()
    };
    assert_eq!(texts().len(), 12);
    assert!(session.select(short));
    // The answer goes on in the other chat.
    session.on_event(generation, Event::Text(" y sigue".into()), 1_765_000_104);
    show(&session);
    assert_eq!(texts(), ["corta", "breve"]);
    let blocks: Vec<usize> = (window.get_chat_messages().iter())
        .map(|row| row.blocks.row_count())
        .collect();
    assert_eq!(blocks, [0, 1]);
    find(&window, "breve");
    assert!(missing(&window, "a medias y sigue"));
    assert!(session.select(long));
    show(&session);
    assert_eq!(texts().len(), 12);
    assert_eq!(texts()[11], "a medias y sigue");
    assert!(missing(&window, "breve"));
}

#[test]
fn only_the_chat_on_screen_takes_dropped_files() {
    let window = window();
    window.set_page(Page::Home);
    assert!(window.get_chat_takes_drops());
    for page in [Page::Settings, Page::Network, Page::Downloads, Page::About] {
        window.set_page(page);
        assert!(!window.get_chat_takes_drops(), "{page:?}");
    }
    window.set_page(Page::Home);
    window.set_welcome(true);
    assert!(!window.get_chat_takes_drops());
    window.set_welcome(false);
    window.set_startup_visible(true);
    assert!(!window.get_chat_takes_drops());
    window.set_startup_visible(false);
    window.set_confirm_internet(true);
    assert!(!window.get_chat_takes_drops());
    window.set_confirm_internet(false);
    window.global::<ChatModelState>().set_ask_title("?".into());
    assert!(!window.get_chat_takes_drops());
    window.global::<ChatModelState>().set_ask_title("".into());
    window.set_chat_file_warning(true);
    assert!(!window.get_chat_takes_drops());
    window.set_chat_file_warning(false);
    // The paperclip is busy with the files of this chat.
    window.global::<ChatModelState>().set_reading(true);
    assert!(!window.get_chat_takes_drops());
    window.global::<ChatModelState>().set_reading(false);
    window.set_home_deleting_id("1".into());
    assert!(!window.get_chat_takes_drops());
    window.set_home_deleting_id("".into());
    // The dialog the page itself opens reaches the window.
    click(&window, "Añadir agente");
    assert!(!window.get_chat_takes_drops());
    window.set_home_naming(false);
    assert!(window.get_chat_takes_drops());
    window.set_selected_agent("opencode".into());
    assert!(!window.get_chat_takes_drops());
}

#[test]
fn files_over_the_chat_highlight_it_with_drop_to_attach() {
    let window = window();
    window.set_page(Page::Home);
    let named = |text: &str| ElementHandle::find_by_accessible_label(&window, text).count();
    assert_eq!(named("Suelta para adjuntar"), 0);
    window.global::<ChatModelState>().set_drop_hover(true);
    assert_eq!(named("Suelta para adjuntar"), 1);
    window.global::<ChatModelState>().set_drop_hover(false);
    assert_eq!(named("Suelta para adjuntar"), 0);
}

#[test]
fn the_folder_notice_is_in_spanish_and_english() {
    // `Drop to attach` is Slint's: the highlight test reads it on screen.
    let msgid = "{} was not attached: it is a folder.";
    for code in ["es", "en"] {
        assert!(iamule_desktop::i18n::has_message(code, msgid), "{code}");
    }
}

#[test]
fn a_new_chat_shows_the_question_that_waits_instead_of_the_welcome() {
    let (_dir, mut session) = empty_session();
    assert!(session.queue_send("luego", 1_765_000_000));
    let (window, _models) = home_shown(&session);
    find(&window, "Pendiente de enviar: luego");
    assert!(missing(&window, "Te damos la bienvenida a IAMule"));
}

#[test]
fn a_load_bar_stands_for_thinking_and_starts_over_with_another_model() {
    let (_dir, mut session) = empty_session();
    session.send("hola", 1_765_000_000).unwrap();
    let (window, models) = home_shown(&session);
    find(&window, "Pensando…");
    models.show_loading(&window, Some(("uno".into(), 0.8)));
    slint::platform::update_timers_and_animations();
    assert!(missing(&window, "Pensando…"), "said by the bar");
    find(&window, "Cargando modelo 80 %");
    models.show_loading(&window, Some(("dos".into(), 0.5)));
    slint::platform::update_timers_and_animations();
    find(&window, "Cargando modelo 50 %");
}

#[test]
fn a_question_shows_one_bar_until_its_first_word() {
    let (_dir, mut session) = empty_session();
    let (asked, _) = session.send("hola", 1_765_000_000).unwrap();
    let (window, models) = home_shown(&session);
    let state = window.global::<ChatModelState>();
    let show = |session: &ChatSession| {
        let duty = view::Duty::default();
        models.show_chat(&window, session, Some(&fixture()), None, NOW, &duty);
    };
    models.show_loading(&window, Some(("uno".into(), 0.8)));
    // The model is there: what answers with it loads next, on the same bar.
    models.show_loading(&window, None);
    assert_eq!(state.get_progress(), "Cargando modelo");
    assert_eq!(state.get_fraction(), view::FULL);
    let note = "loading what coordinating Qwen3-4B-Q4_K_M.gguf (10%) takes";
    session.on_event(asked, Event::Notice(note.into()), 1_765_000_001);
    show(&session);
    assert_eq!(state.get_fraction(), view::FULL);
    assert_eq!(state.get_progress_of(), "uno");
    session.on_event(asked, Event::Text("Hola".into()), 1_765_000_002);
    show(&session);
    assert_eq!(state.get_progress(), "");
}

#[test]
fn a_press_meant_to_send_does_not_stop_the_answer_it_starts() {
    let (_dir, session) = session_answered();
    let (window, _models) = home_shown(&session);
    let stops = counter();
    window.on_chat_stop({
        let stops = stops.clone();
        move || stops.set(stops.get() + 1)
    });
    find(&window, "Mensaje").set_accessible_value("otra");
    click(&window, "Enviar");
    window.set_chat_busy(true);
    click(&window, "Detener");
    assert_eq!(stops.get(), 0);
    // The first tick starts the timer; the second is past its time.
    i_slint_backend_testing::mock_elapsed_time(std::time::Duration::from_millis(1));
    i_slint_backend_testing::mock_elapsed_time(std::time::Duration::from_millis(500));
    click(&window, "Detener");
    assert_eq!(stops.get(), 1);
}

#[test]
fn a_list_that_cannot_be_read_leaves_the_switches_where_they_were() {
    let (window, models) = leveled(Level::MyPcs, None);
    models.show_own_pcs(&window, Some(&OwnPeers::default()));
    models.show_own_pcs(&window, None);
    window.set_page(Page::Settings);
    window.set_settings_tab(1);
    find(&window, "Solo mis grupos");
}
