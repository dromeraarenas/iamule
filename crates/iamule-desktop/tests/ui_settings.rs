//! Tests of the Settings page driven with Slint's testing backend.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::{AppWindow, Page};
use slint::ComponentHandle;

fn window() -> AppWindow {
    i_slint_backend_testing::init_no_event_loop();
    // The strings these tests look for are Spanish.
    let window = AppWindow::new().expect("the window is built");
    // After the window: building it picks the system's language.
    iamule_desktop::i18n::select("es");
    window.set_page(Page::Settings);
    // Tall enough for the six cards: the testing backend hides what the ScrollView clips.
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 1400));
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

#[test]
fn the_settings_page_lists_its_settings() {
    let window = window();
    find(&window, "Conectar a internet");
    find(&window, "Compartir mi GPU y memoria");
    find(&window, "Seguir en la bandeja al cerrar");
    find(&window, "Solo agentes con clave");
    find(&window, "Tema");
    find(&window, "Carpeta de modelos");
    find(&window, "Decir al modelo el hardware de este equipo");
    find(&window, "Buscar en internet desde el chat");
    assert!(missing(&window, "Llegará en una próxima versión."));
}

#[test]
fn the_defaults_are_local_sharing_tray_on_and_no_key_needed() {
    let window = window();
    let internet = find(&window, "Conectar a internet").accessible_checked();
    let share = find(&window, "Compartir mi GPU y memoria").accessible_checked();
    let tray = find(&window, "Seguir en la bandeja al cerrar").accessible_checked();
    let key = find(&window, "Solo agentes con clave").accessible_checked();
    assert_eq!(
        (internet, share, tray, key),
        (Some(false), Some(true), Some(true), Some(false))
    );
}

#[test]
fn the_settings_internet_switch_is_the_same_one_as_home() {
    let window = window();
    let called = Rc::new(Cell::new(None));
    window.on_internet_toggled({
        let called = called.clone();
        move |on| called.set(Some(on))
    });
    click(&window, "Conectar a internet");
    assert_eq!(called.get(), Some(true));
    assert_eq!(
        find(&window, "Conectar a internet").accessible_checked(),
        Some(false)
    );
    window.set_internet(true);
    assert_eq!(
        find(&window, "Conectar a internet").accessible_checked(),
        Some(true)
    );
}

#[test]
fn the_sharing_switch_asks_through_its_callback_and_shows_what_is_saved() {
    let window = window();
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
    let window = window();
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
    let window = window();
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
fn the_web_search_switch_is_off_by_default_says_where_searches_go_and_fires_its_callback() {
    let window = window();
    assert!(!window.get_web_search());
    let hint = "Las búsquedas salen de este equipo hacia el buscador elegido (DuckDuckGo, o tu instancia SearXNG). Apagado por defecto; vale para los chats nuevos.";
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
    let window = window();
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
    let window = window();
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
    let window = window();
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
    let window = window();
    window.set_require_key_known(true);
    window.set_read_only(true);
    let internet = find(&window, "Conectar a internet");
    let share = find(&window, "Compartir mi GPU y memoria");
    let key = find(&window, "Solo agentes con clave");
    let change = find(&window, "Añadir carpeta");
    assert_eq!(internet.accessible_enabled(), Some(false));
    assert_eq!(share.accessible_enabled(), Some(false));
    assert_eq!(key.accessible_enabled(), Some(false));
    assert_eq!(change.accessible_enabled(), Some(false));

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
    click(&window, "Conectar a internet");
    click(&window, "Compartir mi GPU y memoria");
    click(&window, "Solo agentes con clave");
    assert_eq!(clicks.get(), 0);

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
    let window = window();
    find(&window, "Carpeta de modelos").set_accessible_value("D:\\c");
    assert_eq!(
        find(&window, "Añadir carpeta").accessible_enabled(),
        Some(false)
    );
}

#[test]
fn the_folders_are_listed_and_edited() {
    let window = window();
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
    let window = window();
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
    let window = window();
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

const SECTIONS: [(&str, &[&str]); 6] = [
    ("Sección Apariencia", &["Tema"]),
    (
        "Sección Red",
        &["Conectar a internet", "Solo agentes con clave"],
    ),
    ("Sección Modelos y carpetas", &["Carpeta de modelos"]),
    ("Sección Rendimiento y GPU", &["Compartir mi GPU y memoria"]),
    (
        "Sección Memoria",
        &["RAM para IAMule", "Memoria de la GPU para IAMule"],
    ),
    ("Sección Avanzado", &["Seguir en la bandeja al cerrar"]),
];

#[test]
fn the_settings_are_grouped_in_six_titled_sections_in_order() {
    let window = window();
    let mut previous_bottom = 0.0;
    for (section, settings) in SECTIONS {
        let group = find(&window, section);
        let (top, bottom) = (
            group.absolute_position().y,
            group.absolute_position().y + group.size().height,
        );
        assert!(
            top >= previous_bottom,
            "{section} comes after the section before it"
        );
        for setting in settings {
            let y = find(&window, setting).absolute_position().y;
            assert!(top <= y && y < bottom, "{setting} belongs to {section}");
        }
        previous_bottom = bottom;
    }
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
    let window = window();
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
    let window = window();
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
