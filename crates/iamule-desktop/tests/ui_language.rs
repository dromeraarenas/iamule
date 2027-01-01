//! Switching the language retranslates a window that is already open. It has its own
//! test binary: the language is process-wide, and the other UI tests need Spanish.

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::{AppWindow, Page, i18n};
use slint::ComponentHandle;

fn has_label(window: &AppWindow, label: &str) -> bool {
    ElementHandle::find_by_accessible_label(window, label)
        .next()
        .is_some()
}

#[test]
fn switching_language_retranslates_the_window() {
    i_slint_backend_testing::init_no_event_loop();
    let window = AppWindow::new().expect("the window is built");
    // After the window: building it picks the system's language.
    i18n::select("es");
    window.set_page(Page::Settings);
    window
        .window()
        .set_size(slint::PhysicalSize::new(1100, 1000));
    assert!(has_label(&window, "Idioma") && !has_label(&window, "Language"));

    i18n::select("en");
    assert!(
        has_label(&window, "Language"),
        "the open window is retranslated"
    );
    assert!(!has_label(&window, "Idioma"), "nothing is left in Spanish");
    assert_eq!(i18n::tr("nothing"), "nothing");

    i18n::select("es");
    assert!(has_label(&window, "Idioma"));
    assert_eq!(i18n::tr("nothing"), "nada");
}
