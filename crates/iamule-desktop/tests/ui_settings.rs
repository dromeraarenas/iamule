//! Tests of the Settings page driven with Slint's testing backend.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::{AppWindow, Page};
use slint::ComponentHandle;

fn window() -> AppWindow {
    i_slint_backend_testing::init_no_event_loop();
    let window = AppWindow::new().expect("the window is built");
    window.set_page(Page::Settings);
    // Tall enough for the five cards: the testing backend hides what the ScrollView clips.
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 1000));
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

fn has_value(window: &AppWindow, value: &str) -> bool {
    let value = value.to_string();
    i_slint_backend_testing::ElementQuery::from_root(window)
        .match_descendants()
        .match_predicate(move |element| element.accessible_value().is_some_and(|v| v == value))
        .find_first()
        .is_some()
}

fn counter() -> Rc<Cell<u32>> {
    Rc::new(Cell::new(0))
}

fn calls() -> Rc<RefCell<Vec<String>>> {
    Rc::default()
}

#[test]
fn the_settings_page_lists_the_six_settings() {
    let window = window();
    find(&window, "Conectar a internet");
    find(&window, "Compartir mi GPU y memoria");
    find(&window, "Seguir en la bandeja al cerrar");
    find(&window, "Solo agentes con clave");
    find(&window, "Tema");
    find(&window, "Carpeta de modelos");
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
    let change = find(&window, "Cambiar carpeta");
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

#[test]
fn the_folder_is_shown_and_a_new_one_is_sent() {
    let window = window();
    window.set_models_folder("D:\\a".into());
    assert!(has_value(&window, "D:\\a"));
    assert_eq!(
        find(&window, "Cambiar carpeta").accessible_enabled(),
        Some(false)
    );

    let sent = calls();
    window.on_models_folder_chosen({
        let sent = sent.clone();
        move |folder| sent.borrow_mut().push(folder.to_string())
    });
    find(&window, "Carpeta de modelos").set_accessible_value("D:\\b");
    assert_eq!(
        find(&window, "Cambiar carpeta").accessible_enabled(),
        Some(true)
    );
    click(&window, "Cambiar carpeta");
    assert_eq!(sent.borrow().as_slice(), &["D:\\b"]);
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
        find(&window, "Cambiar carpeta").accessible_enabled(),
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

const SECTIONS: [(&str, &[&str]); 5] = [
    ("Sección Apariencia", &["Tema"]),
    (
        "Sección Red",
        &["Conectar a internet", "Solo agentes con clave"],
    ),
    ("Sección Modelos y carpetas", &["Carpeta de modelos"]),
    ("Sección Rendimiento y GPU", &["Compartir mi GPU y memoria"]),
    ("Sección Avanzado", &["Seguir en la bandeja al cerrar"]),
];

#[test]
fn the_settings_are_grouped_in_five_titled_sections_in_order() {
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
