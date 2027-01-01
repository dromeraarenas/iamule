//! Tests of the Settings page driven with Slint's testing backend.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::bridge::Models;
use iamule_desktop::scope::{OwnGroup, OwnPeer, OwnPeers};
use iamule_desktop::{AppWindow, OwnPcs, Page};
use slint::ComponentHandle;

fn window() -> AppWindow {
    i_slint_backend_testing::init_no_event_loop();
    // The strings these tests look for are Spanish.
    let window = AppWindow::new().expect("the window is built");
    // After the window: building it picks the system's language.
    iamule_desktop::i18n::select("es");
    window.set_page(Page::Settings);
    // Tall enough for the longest tab: the testing backend hides what the ScrollView clips.
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 1400));
    window
}

const GENERAL: i32 = 0;
const PRIVACY: i32 = 1;
const THIS_PC: i32 = 2;
const MODELS: i32 = 3;

/// The window with a tab of Settings open.
fn window_at(tab: i32) -> AppWindow {
    let window = window();
    window.set_settings_tab(tab);
    window
}

fn find(window: &AppWindow, label: &str) -> ElementHandle {
    ElementHandle::find_by_accessible_label(window, label)
        .next()
        .unwrap_or_else(|| panic!("no element labelled {label:?}"))
}

fn click(window: &AppWindow, label: &str) {
    find(window, label).invoke_accessible_default_action();
}

fn missing(window: &AppWindow, label: &str) -> bool {
    ElementHandle::find_by_accessible_label(window, label)
        .next()
        .is_none()
}

fn counter() -> Rc<Cell<u32>> {
    Rc::new(Cell::new(0))
}

fn calls() -> Rc<RefCell<Vec<String>>> {
    Rc::default()
}

/// A group on, with one computer, and another off with one too.
fn two_groups() -> OwnPeers {
    let group = |id, name: &str, on, pc: &str| OwnGroup {
        id,
        name: name.into(),
        on,
        peers: vec![OwnPeer {
            id: format!("12D3{pc}"),
            name: pc.into(),
            connected: false,
            unlisted: false,
        }],
    };
    OwnPeers {
        me: Some("12D3me".into()),
        groups: vec![
            group(1, "Casa", true, "Salón"),
            group(2, "Trabajo", false, "Mesa"),
        ],
    }
}

/// The Privacy tab showing [`two_groups`], and what its buttons ask for.
fn groups_shown() -> (AppWindow, Models, Rc<RefCell<Vec<String>>>) {
    let window = window_at(PRIVACY);
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 3000));
    let models = Models::attach(&window, iamule_control::API_HTTP);
    models.show_own_pcs(&window, Some(&two_groups()));
    let asked = calls();
    let pcs = window.global::<OwnPcs>();
    pcs.on_add({
        let asked = asked.clone();
        move |group, id, name| asked.borrow_mut().push(format!("add {group} {id} {name}"))
    });
    pcs.on_remove({
        let asked = asked.clone();
        move |group, id| asked.borrow_mut().push(format!("remove {group} {id}"))
    });
    pcs.on_invite({
        let asked = asked.clone();
        move |group| asked.borrow_mut().push(format!("invite {group}"))
    });
    pcs.on_create_group({
        let asked = asked.clone();
        move |name| asked.borrow_mut().push(format!("create {name}"))
    });
    pcs.on_rename_group({
        let asked = asked.clone();
        move |group, name| asked.borrow_mut().push(format!("rename {group} {name}"))
    });
    pcs.on_switch_group({
        let asked = asked.clone();
        move |group, on| asked.borrow_mut().push(format!("switch {group} {on}"))
    });
    pcs.on_remove_group({
        let asked = asked.clone();
        move |group| asked.borrow_mut().push(format!("delete {group}"))
    });
    (window, models, asked)
}

#[test]
fn a_group_shows_its_computers_and_adds_and_removes() {
    let (window, models, asked) = groups_shown();
    // The first group starts unfolded, the others folded.
    assert!(missing(&window, "Quitar el equipo Mesa"));
    click(&window, "Copiar código de Casa");
    assert_eq!(asked.borrow_mut().pop().as_deref(), Some("invite 1"));
    find(&window, "Fuera de tu red");
    window.set_internet(true);
    find(&window, "No conectado");
    // Connected, but it has to list this computer too: that is said beside it.
    let mut refusing = two_groups();
    refusing.groups[0].peers[0].connected = true;
    refusing.groups[0].peers[0].unlisted = true;
    models.show_own_pcs(&window, Some(&refusing));
    find(&window, "No tiene este PC: añádelo otra vez");
    models.show_own_pcs(&window, Some(&two_groups()));
    click(&window, "Quitar el equipo Salón");
    // The form is closed until asked for.
    assert!(missing(&window, "Código del otro equipo"));
    click(&window, "Añadir un equipo al grupo Casa");
    find(&window, "Código del otro equipo").set_accessible_value("wrong");
    click(&window, "Cancelar");
    assert!(missing(&window, "Código del otro equipo"));
    assert_eq!(window.global::<OwnPcs>().get_new_code(), "");
    click(&window, "Añadir un equipo al grupo Casa");
    find(&window, "Código del otro equipo").set_accessible_value("12D3new");
    find(&window, "Nombre (opcional)").set_accessible_value("Portátil");
    // A new reading of the list leaves the form as it was.
    models.show_own_pcs(&window, Some(&refusing));
    click(&window, "Añadir");
    assert_eq!(
        *asked.borrow(),
        ["remove 1 12D3Salón", "add 1 12D3new Portátil"]
    );
    // Not twice while the other computer answers.
    window.global::<OwnPcs>().set_adding_now(true);
    find(&window, "Añadiendo…");
    assert!(missing(&window, "Añadir"));
}

#[test]
fn groups_are_switched_made_renamed_and_deleted() {
    let (window, _models, asked) = groups_shown();
    let switch = |name: &str| find(&window, name).accessible_checked();
    assert_eq!(switch("Encender el grupo Casa"), Some(true));
    assert_eq!(switch("Encender el grupo Trabajo"), Some(false));
    click(&window, "Encender el grupo Trabajo");
    click(&window, "Desplegar el grupo Trabajo");
    find(&window, "Quitar el equipo Mesa");
    assert!(missing(&window, "Quitar el equipo Salón"));
    click(&window, "Cambiar el nombre del grupo Trabajo");
    find(&window, "Nombre del grupo").set_accessible_value("Taller");
    click(&window, "Guardar el nombre del grupo Trabajo");
    // One with computers is not deleted at the first press.
    click(&window, "Borrar el grupo Trabajo");
    click(&window, "Confirmar el borrado del grupo Trabajo");
    click(&window, "Nuevo grupo");
    find(&window, "Nombre del grupo nuevo").set_accessible_value("Amigos");
    click(&window, "Crear");
    assert_eq!(
        *asked.borrow(),
        [
            "switch 2 true",
            "rename 2 Taller",
            "delete 2",
            "create Amigos"
        ]
    );
    // With "only my groups" off, anyone answers: the switches say nothing.
    window.global::<OwnPcs>().set_level_index(2);
    let casa = find(&window, "Encender el grupo Casa");
    assert_eq!(casa.accessible_enabled(), Some(false));
}

const TABS: [(&str, &[&str]); 4] = [
    ("General", &["Tema", "Seguir en la bandeja al cerrar"]),
    (
        "Privacidad",
        &[
            "Conectar a internet",
            "Red local",
            "Solo agentes con clave",
            "Buscar en internet desde el chat",
            "Decir al modelo el hardware de este equipo",
        ],
    ),
    (
        "Este PC",
        &[
            "Compartir mi GPU y memoria",
            "RAM para IAMule",
            "Memoria de la GPU para IAMule",
        ],
    ),
    (
        "Modelos",
        &["Descargar trozos de modelos", "Carpeta de modelos"],
    ),
];

#[test]
fn each_tab_shows_its_settings_and_only_those() {
    let window = window();
    for (tab, settings) in TABS {
        click(&window, tab);
        assert_eq!(find(&window, tab).accessible_checked(), Some(true), "{tab}");
        for setting in settings {
            find(&window, setting);
        }
        for (other, settings) in TABS {
            for setting in settings.iter().filter(|_| other != tab) {
                assert!(missing(&window, setting), "{setting} is not in {tab}");
            }
        }
    }
}

#[test]
fn the_keyboard_moves_among_the_tabs_and_the_last_one_is_kept() {
    let window = window();
    click(&window, "General");
    let press = |key: slint::platform::Key| {
        let text: slint::SharedString = key.into();
        window
            .window()
            .dispatch_event(slint::platform::WindowEvent::KeyPressed { text: text.clone() });
        window
            .window()
            .dispatch_event(slint::platform::WindowEvent::KeyReleased { text });
    };
    // Tab reaches the first tab; the arrows move from there.
    press(slint::platform::Key::Tab);
    press(slint::platform::Key::RightArrow);
    assert_eq!(window.get_settings_tab(), PRIVACY);
    press(slint::platform::Key::LeftArrow);
    assert_eq!(window.get_settings_tab(), GENERAL);
    press(slint::platform::Key::LeftArrow);
    assert_eq!(window.get_settings_tab(), MODELS);
    window.set_page(Page::Home);
    window.set_page(Page::Settings);
    assert_eq!(window.get_settings_tab(), MODELS);
}

#[test]
fn the_defaults_are_local_sharing_tray_on_and_no_key_needed() {
    let window = window();
    window.set_settings_tab(PRIVACY);
    let internet = find(&window, "Conectar a internet").accessible_checked();
    window.set_settings_tab(THIS_PC);
    let share = find(&window, "Compartir mi GPU y memoria").accessible_checked();
    window.set_settings_tab(GENERAL);
    let tray = find(&window, "Seguir en la bandeja al cerrar").accessible_checked();
    window.set_settings_tab(PRIVACY);
    let key = find(&window, "Solo agentes con clave").accessible_checked();
    assert_eq!(
        (internet, share, tray, key),
        (Some(false), Some(true), Some(true), Some(false))
    );
}

#[test]
fn the_settings_internet_switch_is_the_same_one_as_home() {
    let window = window_at(PRIVACY);
    let called = Rc::new(Cell::new(None));
    window.on_internet_toggled({
        let called = called.clone();
        move |on| called.set(Some(on))
    });
    let on = || find(&window, "Conectar a internet").accessible_checked();
    click(&window, "Conectar a internet");
    assert_eq!(called.get(), Some(true));
    // The code decides: the switch and its text still show the saved mode.
    assert_eq!(on(), Some(false));
    find(&window, "Red local");
    assert!(missing(&window, "Internet"));
    window.set_internet(true);
    assert_eq!(on(), Some(true));
    find(&window, "Internet");
    assert!(missing(&window, "Red local"));
    click(&window, "Conectar a internet");
    assert_eq!(called.get(), Some(false));
}

#[test]
fn the_sharing_switch_asks_through_its_callback_and_shows_what_is_saved() {
    let window = window_at(THIS_PC);
    let called = Rc::new(Cell::new(None));
    window.on_share_toggled({
        let called = called.clone();
        move |on| called.set(Some(on))
    });
    click(&window, "Compartir mi GPU y memoria");
    assert_eq!(called.get(), Some(false));
    assert_eq!(
        find(&window, "Compartir mi GPU y memoria").accessible_checked(),
        Some(true)
    );
    window.set_share(false);
    assert_eq!(
        find(&window, "Compartir mi GPU y memoria").accessible_checked(),
        Some(false)
    );
    click(&window, "Compartir mi GPU y memoria");
    assert_eq!(called.get(), Some(true));
}

#[test]
fn the_download_switch_asks_through_its_callback_and_shows_what_is_saved() {
    let window = window_at(MODELS);
    let called = Rc::new(Cell::new(None));
    window.on_download_toggled({
        let called = called.clone();
        move |on| called.set(Some(on))
    });
    click(&window, "Descargar trozos de modelos");
    assert_eq!(called.get(), Some(false));
    assert_eq!(
        find(&window, "Descargar trozos de modelos").accessible_checked(),
        Some(true)
    );
    window.set_download(false);
    assert_eq!(
        find(&window, "Descargar trozos de modelos").accessible_checked(),
        Some(false)
    );
}

#[test]
fn the_tray_switch_fires_its_callback() {
    let window = window();
    let called = Rc::new(Cell::new(None));
    window.on_tray_toggled({
        let called = called.clone();
        move |on| called.set(Some(on))
    });
    click(&window, "Seguir en la bandeja al cerrar");
    assert_eq!(called.get(), Some(false));
}

#[test]
fn the_hardware_switch_is_off_by_default_and_fires_its_callback() {
    let window = window_at(PRIVACY);
    let label = "Decir al modelo el hardware de este equipo";
    assert_eq!(find(&window, label).accessible_checked(), Some(false));
    let called = Rc::new(Cell::new(None));
    window.on_hardware_toggled({
        let called = called.clone();
        move |on| called.set(Some(on))
    });
    click(&window, label);
    assert_eq!(called.get(), Some(true));
}

#[test]
fn the_web_search_switch_says_where_searches_go_and_fires_its_callback() {
    let window = window_at(PRIVACY);
    assert!(!window.get_web_search());
    let hint = "Las búsquedas salen de este equipo hacia el buscador elegido (DuckDuckGo, o tu instancia SearXNG). Con Internet viene encendido; con Solo local, solo si lo enciendes tú.";
    assert!(!missing(&window, hint));
    let seen = calls();
    window.on_search_toggled({
        let seen = seen.clone();
        move |on| seen.borrow_mut().push(on.to_string())
    });
    click(&window, "Buscar en internet desde el chat");
    assert_eq!(*seen.borrow(), ["true"]);
    assert!(
        !window.get_web_search(),
        "the switch shows what is saved, not the click"
    );
}

#[test]
fn the_searxng_field_sends_what_was_typed() {
    let window = window_at(PRIVACY);
    // Only asked for while the chat searches.
    window.set_web_search(true);
    let seen = calls();
    window.on_searxng_chosen({
        let seen = seen.clone();
        move |url| seen.borrow_mut().push(url.to_string())
    });
    window.set_searxng_text("https://searx.example.org".into());
    click(&window, "Guardar instancia SearXNG");
    assert_eq!(*seen.borrow(), ["https://searx.example.org"]);
}

#[test]
fn the_key_switch_is_disabled_until_the_api_says_its_value() {
    let window = window_at(PRIVACY);
    window.set_require_key_known(false);
    assert_eq!(
        find(&window, "Solo agentes con clave").accessible_enabled(),
        Some(false)
    );
    let called = counter();
    window.on_require_key_toggled({
        let called = called.clone();
        move |_| called.set(called.get() + 1)
    });
    click(&window, "Solo agentes con clave");
    assert_eq!(called.get(), 0);
    assert!(!missing(&window, "Arranca el nodo para cambiarlo."));

    window.set_require_key_known(true);
    click(&window, "Solo agentes con clave");
    assert_eq!(called.get(), 1);
}

#[test]
fn the_key_switch_shows_what_the_api_says_not_the_click() {
    let window = window_at(PRIVACY);
    window.set_require_key_known(true);
    let called = Rc::new(Cell::new(None));
    window.on_require_key_toggled({
        let called = called.clone();
        move |on| called.set(Some(on))
    });
    click(&window, "Solo agentes con clave");
    assert_eq!(called.get(), Some(true));
    assert_eq!(
        find(&window, "Solo agentes con clave").accessible_checked(),
        Some(false)
    );
    window.set_require_key(true);
    assert_eq!(
        find(&window, "Solo agentes con clave").accessible_checked(),
        Some(true)
    );
}

#[test]
fn read_only_disables_internet_sharing_and_the_folder() {
    let window = window_at(PRIVACY);
    window.set_require_key_known(true);
    window.set_read_only(true);
    let clicks = counter();
    window.on_internet_toggled({
        let clicks = clicks.clone();
        move |_| clicks.set(clicks.get() + 1)
    });
    window.on_share_toggled({
        let clicks = clicks.clone();
        move |_| clicks.set(clicks.get() + 1)
    });
    window.on_require_key_toggled({
        let clicks = clicks.clone();
        move |_| clicks.set(clicks.get() + 1)
    });
    for (tab, label) in [
        (PRIVACY, "Conectar a internet"),
        (PRIVACY, "Solo agentes con clave"),
        (THIS_PC, "Compartir mi GPU y memoria"),
    ] {
        window.set_settings_tab(tab);
        assert_eq!(find(&window, label).accessible_enabled(), Some(false));
        click(&window, label);
    }
    assert_eq!(clicks.get(), 0);
    window.set_settings_tab(MODELS);
    let add = find(&window, "Añadir carpeta");
    assert_eq!(add.accessible_enabled(), Some(false));

    window.set_settings_tab(GENERAL);
    assert_eq!(
        find(&window, "Seguir en la bandeja al cerrar").accessible_enabled(),
        Some(true)
    );
    assert_eq!(find(&window, "Tema").accessible_enabled(), Some(true));
}

#[test]
fn the_theme_selector_has_control_height() {
    let window = window();
    let height = find(&window, "Tema").size().height;
    assert!(
        height < 48.0,
        "the theme ComboBox should not stretch with the row (got {height}px)"
    );
}

#[test]
fn choosing_a_theme_sends_its_name_and_the_selector_follows_the_theme() {
    let window = window();
    let themes = calls();
    window.on_theme_chosen({
        let themes = themes.clone();
        move |theme| themes.borrow_mut().push(theme.to_string())
    });
    find(&window, "Tema").set_accessible_value("Claro");
    assert_eq!(themes.borrow().as_slice(), &["light"]);
    find(&window, "Tema").set_accessible_value("Del sistema");
    assert_eq!(themes.borrow().as_slice(), &["light", "system"]);

    window.set_theme("system".into());
    assert_eq!(
        find(&window, "Tema").accessible_value().as_deref(),
        Some("Del sistema")
    );
}

/// What Rust gives the selector: the system choice, then each language by its own name.
fn offer_languages(window: &AppWindow) {
    let options = iamule_desktop::settings::language_options();
    let names: Vec<slint::SharedString> = options.iter().map(|(_, name)| name.into()).collect();
    let codes: Vec<slint::SharedString> = options.iter().map(|(code, _)| code.into()).collect();
    window.set_language_names(slint::ModelRc::new(slint::VecModel::from(names)));
    window.set_language_codes(slint::ModelRc::new(slint::VecModel::from(codes)));
}

#[test]
fn the_language_selector_lists_system_english_and_spanish() {
    let window = window();
    offer_languages(&window);
    find(&window, "Idioma");
    window.set_language_index(0);
    assert_eq!(
        find(&window, "Idioma").accessible_value().as_deref(),
        Some("Del sistema")
    );
    for (index, name) in [(1, "English"), (2, "Español")] {
        window.set_language_index(index);
        assert_eq!(
            find(&window, "Idioma").accessible_value().as_deref(),
            Some(name)
        );
    }
}

#[test]
fn choosing_a_language_by_name_is_sent_and_the_selector_follows_it() {
    let window = window();
    offer_languages(&window);
    let languages = calls();
    window.on_language_named({
        let languages = languages.clone();
        move |name| languages.borrow_mut().push(name.to_string())
    });
    find(&window, "Idioma").set_accessible_value("English");
    assert_eq!(languages.borrow().as_slice(), &["English"]);
    find(&window, "Idioma").set_accessible_value("Del sistema");
    assert_eq!(languages.borrow().as_slice(), &["English", "Del sistema"]);

    window.set_language_index(2);
    assert_eq!(
        find(&window, "Idioma").accessible_value().as_deref(),
        Some("Español")
    );
}

#[test]
fn a_folder_cannot_be_added_before_the_list_is_known() {
    let window = window_at(MODELS);
    find(&window, "Carpeta de modelos").set_accessible_value("D:\\c");
    assert_eq!(
        find(&window, "Añadir carpeta").accessible_enabled(),
        Some(false)
    );
}

#[test]
fn the_folders_are_listed_and_edited() {
    let window = window_at(MODELS);
    let list = |names: &[&str]| {
        let rows: Vec<slint::SharedString> = names.iter().map(|n| (*n).into()).collect();
        slint::ModelRc::new(slint::VecModel::from(rows))
    };
    window.set_models_folders(list(&["D:\\a", "D:\\b"]));
    find(&window, "D:\\a");
    find(&window, "D:\\b");
    assert_eq!(
        find(&window, "Añadir carpeta").accessible_enabled(),
        Some(false),
        "nothing typed"
    );

    let sent = calls();
    window.on_models_folder_chosen({
        let sent = sent.clone();
        move |folder| sent.borrow_mut().push(format!("add {folder}"))
    });
    window.on_models_folder_removed({
        let sent = sent.clone();
        move |index| sent.borrow_mut().push(format!("remove {index}"))
    });
    window.on_models_folder_raised({
        let sent = sent.clone();
        move |index| sent.borrow_mut().push(format!("raise {index}"))
    });
    find(&window, "Carpeta de modelos").set_accessible_value("D:\\c");
    click(&window, "Añadir carpeta");
    // The first folder cannot go up; the second can, and any can go.
    let ups: Vec<_> = ElementHandle::find_by_accessible_label(&window, "Subir").collect();
    assert_eq!(ups.len(), 2);
    assert_eq!(ups[0].accessible_enabled(), Some(false));
    ups[1].invoke_accessible_default_action();
    let removes: Vec<_> = ElementHandle::find_by_accessible_label(&window, "Quitar").collect();
    removes[0].invoke_accessible_default_action();
    assert_eq!(
        sent.borrow().as_slice(),
        &["add D:\\c", "raise 1", "remove 0"]
    );

    // The last folder stays.
    window.set_models_folders(list(&["D:\\a"]));
    let removes: Vec<_> = ElementHandle::find_by_accessible_label(&window, "Quitar").collect();
    assert_eq!(removes[0].accessible_enabled(), Some(false));
}

#[test]
fn the_pick_button_asks_for_the_native_dialog() {
    let window = window_at(MODELS);
    let picks = counter();
    window.on_pick_models_folder({
        let picks = picks.clone();
        move || picks.set(picks.get() + 1)
    });
    click(&window, "Elegir carpeta…");
    assert_eq!(picks.get(), 1);

    window.set_read_only(true);
    assert_eq!(
        find(&window, "Elegir carpeta…").accessible_enabled(),
        Some(false)
    );

    window.set_read_only(false);
    window.set_models_folder_locked(true);
    assert_eq!(
        find(&window, "Elegir carpeta…").accessible_enabled(),
        Some(false)
    );
}

#[test]
fn a_locked_folder_cannot_be_changed() {
    let window = window_at(MODELS);
    window.set_models_folder_locked(true);
    assert_eq!(
        find(&window, "Carpeta de modelos").accessible_enabled(),
        Some(false)
    );
    assert_eq!(
        find(&window, "Añadir carpeta").accessible_enabled(),
        Some(false)
    );
    assert!(
        i_slint_backend_testing::ElementQuery::from_root(&window)
            .match_descendants()
            .match_predicate(|el| el
                .accessible_label()
                .is_some_and(|l| l.contains("IAMULE_MODELS_DIR")))
            .find_first()
            .is_some()
    );
}

#[test]
fn the_settings_notice_is_shown_when_there_is_one() {
    let window = window();
    let text = "Guardado. Se aplicará cuando reinicies el nodo.";
    assert!(missing(&window, text));
    window.set_settings_notice(text.into());
    find(&window, text);
}

#[test]
fn the_network_section_does_not_shadow_the_sidebar_entry() {
    let window = window();
    let named: Vec<_> = ElementHandle::find_by_accessible_label(&window, "Red").collect();
    assert_eq!(named.len(), 1, "only the sidebar button is called Red");
    named[0].invoke_accessible_default_action();
    assert_eq!(window.get_page(), Page::Network);
}

#[test]
fn the_memory_sliders_show_the_saved_shares_and_save_both() {
    let window = window_at(THIS_PC);
    let ram = find(&window, "RAM para IAMule");
    let gpu = find(&window, "Memoria de la GPU para IAMule");
    assert_eq!(ram.accessible_value().as_deref(), Some("70"));
    assert_eq!(gpu.accessible_value().as_deref(), Some("90"));
    find(&window, "70 %");
    find(&window, "90 %");
    let saved = calls();
    window.on_memory_shares_chosen({
        let saved = saved.clone();
        move |ram, gpu| saved.borrow_mut().push(format!("{ram} {gpu}"))
    });
    // Nothing to save until a slider moves.
    let save = "Guardar el reparto de memoria";
    assert_eq!(find(&window, save).accessible_enabled(), Some(false));
    find(&window, "RAM para IAMule").set_accessible_value("55");
    assert_eq!(find(&window, save).accessible_enabled(), Some(true));
    find(&window, "55 %");
    click(&window, "Guardar el reparto de memoria");
    assert_eq!(*saved.borrow(), ["55 90"]);
    // What the window saves comes back as the shown share.
    window.set_ram_share(55);
    window.set_gpu_share(80);
    assert_eq!(
        find(&window, "RAM para IAMule")
            .accessible_value()
            .as_deref(),
        Some("55")
    );
    assert_eq!(
        find(&window, "Memoria de la GPU para IAMule")
            .accessible_value()
            .as_deref(),
        Some("80")
    );
}

#[test]
fn a_share_fixed_by_a_variable_says_so_in_place_of_its_hint() {
    let window = window_at(THIS_PC);
    let shown = |label: &str| ElementHandle::find_by_accessible_label(&window, label).count();
    let fixed = "La variable IAMULE_GPU_SHARE fija este reparto.";
    let hint = "Parte de la memoria libre (más la que IAMule ya usa) que puede tomar el nodo.";
    assert_eq!(shown(fixed), 0);
    let hints = shown(hint);
    assert!(hints > 0);
    window.set_gpu_share_fixed(fixed.into());
    assert!(shown(fixed) > 0, "the notice is shown");
    assert!(shown(hint) < hints, "in place of the GPU hint");
    assert!(shown(hint) > 0, "the RAM hint stays");
}
