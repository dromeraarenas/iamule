//! Theme contrast checks for the desktop UI.

use std::fs;
use std::path::{Path, PathBuf};

use iamule_desktop::Theme;
use slint::{Color, ComponentHandle};

fn window() -> iamule_desktop::AppWindow {
    i_slint_backend_testing::init_no_event_loop();
    // The strings these tests look for are Spanish.
    let window = iamule_desktop::AppWindow::new().expect("the window is built");
    // After the window: building it picks the system's language.
    iamule_desktop::i18n::select("es");
    window
}

fn mode(window: &iamule_desktop::AppWindow, value: &str) {
    window.global::<Theme>().set_mode(value.into());
}

fn contrast(a: Color, b: Color) -> f32 {
    fn channel(value: f32) -> f32 {
        if value <= 0.03928 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }

    fn luminance(color: Color) -> f32 {
        let red = channel(color.red() as f32 / 255.0);
        let green = channel(color.green() as f32 / 255.0);
        let blue = channel(color.blue() as f32 / 255.0);
        0.2126 * red + 0.7152 * green + 0.0722 * blue
    }

    let a = luminance(a);
    let b = luminance(b);
    if a > b {
        (a + 0.05) / (b + 0.05)
    } else {
        (b + 0.05) / (a + 0.05)
    }
}

fn collect_slint_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("the UI folder exists") {
        let entry = entry.expect("the UI folder is readable");
        let path = entry.path();
        if path.is_dir() {
            collect_slint_files(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "slint") {
            files.push(path);
        }
    }
}

fn hardcodes_in(path: &Path) -> Vec<String> {
    let text = fs::read_to_string(path).expect("the file is readable");
    let mut hits = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        if hexes(line).iter().any(|hex| hex.len() >= 7) {
            hits.push(hit(path, line_number, line));
        }
        for key in [
            "font-size:",
            "border-radius:",
            "spacing:",
            "padding:",
            "padding-left:",
            "padding-right:",
            "padding-top:",
            "padding-bottom:",
        ] {
            let value = line
                .split_once(key)
                .map(|(_, rest)| rest.split(';').next().unwrap_or("").trim())
                .unwrap_or("");
            if value.ends_with("px")
                && value[..value.len() - 2]
                    .trim()
                    .chars()
                    .all(|c| c.is_ascii_digit())
            {
                hits.push(hit(path, line_number, line));
            }
        }
    }
    hits
}

fn hit(path: &Path, line_number: usize, line: &str) -> String {
    format!("{}:{}:{}", path.display(), line_number + 1, line.trim())
}

fn hexes(line: &str) -> Vec<String> {
    let chars: Vec<char> = line.chars().collect();
    let mut values = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '#' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_hexdigit() {
                j += 1;
            }
            values.push(chars[i..j].iter().collect());
            i = j;
        } else {
            i += 1;
        }
    }
    values
}

fn theme_palette(theme: &str, name: &str) -> (String, String) {
    let line = theme
        .lines()
        .find(|line| line.contains(&format!("out property <color> {name}:")))
        .unwrap_or_else(|| panic!("missing theme token {name}"));
    let values = hexes(line);
    let dark = values
        .first()
        .unwrap_or_else(|| panic!("theme token {name} is missing the dark color"))
        .clone();
    let light = values
        .get(1)
        .unwrap_or_else(|| panic!("theme token {name} is missing the light color"))
        .clone();
    (dark, light)
}

fn css_var(style: &str, name: &str) -> String {
    let line = style
        .lines()
        .find(|line| line.contains(&format!("--{name}:")))
        .unwrap_or_else(|| panic!("missing CSS variable {name}"));
    hexes(line)
        .into_iter()
        .next()
        .expect("the variable has a color")
}

#[test]
fn text_and_accent_meet_aa_in_both_modes() {
    let window = window();
    for mode_name in ["dark", "light"] {
        mode(&window, mode_name);
        let theme = window.global::<Theme>();
        let background = theme.get_background();
        let surface = theme.get_surface();
        for (name, color) in [
            ("text", theme.get_text()),
            ("muted", theme.get_muted()),
            ("accent-text", theme.get_accent_text()),
            ("ok", theme.get_ok()),
            ("warn", theme.get_warn()),
            ("bad", theme.get_bad()),
        ] {
            assert!(
                contrast(color, background) >= 4.5,
                "{name} on background in {mode_name} mode falls below AA"
            );
            assert!(
                contrast(color, surface) >= 4.5,
                "{name} on surface in {mode_name} mode falls below AA"
            );
        }
    }
}

#[test]
fn accent_on_text_buttons_meets_aa() {
    let window = window();
    for mode_name in ["dark", "light"] {
        mode(&window, mode_name);
        let theme = window.global::<Theme>();
        assert!(
            contrast(theme.get_on_accent(), theme.get_accent()) >= 4.5,
            "on-accent on accent in {mode_name} mode falls below AA"
        );
    }
}

#[test]
fn every_scrolling_list_leaves_room_for_its_scrollbar() {
    let mut files = Vec::new();
    collect_slint_files(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("ui"),
        &mut files,
    );
    let mut lacking = Vec::new();
    for path in files {
        if path.file_name().is_some_and(|name| name == "theme.slint") {
            continue;
        }
        let text = fs::read_to_string(&path).expect("the file is readable");
        let lists = text.matches("ScrollView {").count() + text.matches("ListView {").count();
        let margins = text.matches("Theme.scrollbar").count();
        if lists != margins {
            lacking.push(format!(
                "{}: {lists} lists, {margins} margins",
                path.display()
            ));
        }
    }
    assert!(lacking.is_empty(), "{}", lacking.join("\n"));
}

#[test]
fn no_screen_hardcodes_colours_or_sizes() {
    let mut files = Vec::new();
    collect_slint_files(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("ui"),
        &mut files,
    );
    let hardcodes: Vec<_> = files
        .into_iter()
        .filter(|path| path.file_name().is_some_and(|name| name != "theme.slint"))
        .flat_map(|path| hardcodes_in(&path))
        .collect();
    assert!(
        hardcodes.is_empty(),
        "screen files still contain hardcoded colours or sizes:\n{}",
        hardcodes.join("\n")
    );
}

#[test]
fn hardcodes_in_detects_fixed_sizes_with_units() {
    let path = std::env::temp_dir().join("iamule-theme-hardcode-test.slint");
    fs::write(&path, "Text { font-size: 18px; }\n").expect("the temp file is writable");
    let hits = hardcodes_in(&path);
    let _ = fs::remove_file(&path);
    assert!(!hits.is_empty(), "a fixed px font size should be reported");
}

#[test]
fn the_web_panel_uses_the_slint_palette() {
    let theme = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("ui/theme.slint"))
        .expect("the theme file is readable");
    let html =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../iamule/ui/index.html"))
            .expect("the panel HTML is readable");
    let (dark, light) = html
        .split_once("@media (prefers-color-scheme: light) {")
        .expect("the light palette block exists");
    for (name, css_name) in [
        ("background", "bg"),
        ("surface", "surface"),
        ("text", "text"),
        ("muted", "muted"),
        ("accent", "accent"),
        ("border", "border"),
    ] {
        let (dark_value, light_value) = theme_palette(&theme, name);
        assert_eq!(
            css_var(dark, css_name),
            dark_value,
            "{name} in the dark palette"
        );
        assert_eq!(
            css_var(light, css_name),
            light_value,
            "{name} in the light palette"
        );
    }
}
