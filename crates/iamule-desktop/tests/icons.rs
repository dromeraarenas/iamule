//! Tests for the IAMule icon assets.

fn asset(name: &str) -> Vec<u8> {
    let path = format!("{}/../../assets/icon/{}", env!("CARGO_MANIFEST_DIR"), name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"))
}

#[test]
fn the_svg_is_small_flat_and_self_contained() {
    let svg = String::from_utf8(asset("iamule.svg")).unwrap();
    assert!(svg.len() <= 16 * 1024, "{} bytes", svg.len());
    assert!(svg.contains(r#"viewBox="0 0 64 64""#));
    for banned in [
        "<image", "<text", "<filter", "<mask", "Gradient", "href", "<style",
    ] {
        assert!(!svg.contains(banned), "the icon must not use {banned}");
    }
    // Few colours: every colour is a 6-digit hex literal, and there are at most 4.
    let colours: std::collections::BTreeSet<&str> = svg
        .match_indices('#')
        .filter_map(|(i, _)| svg.get(i..i + 7))
        .collect();
    assert!((2..=4).contains(&colours.len()), "{colours:?}");
}

#[test]
fn the_ico_holds_the_six_windows_sizes() {
    let ico = asset("iamule.ico");
    assert_eq!(&ico[..4], [0, 0, 1, 0]);
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    // A width byte of 0 means 256.
    let mut sizes: Vec<u32> = (0..count)
        .map(|i| match ico[6 + 16 * i] {
            0 => 256,
            w => w as u32,
        })
        .collect();
    sizes.sort_unstable();
    assert_eq!(sizes, [16, 24, 32, 48, 64, 256]);
}

#[test]
fn the_icns_is_a_well_formed_container_with_the_mac_sizes() {
    let icns = asset("iamule.icns");
    assert_eq!(&icns[..4], b"icns");
    assert_eq!(
        u32::from_be_bytes(icns[4..8].try_into().unwrap()) as usize,
        icns.len()
    );
    let mut types = Vec::new();
    let mut at = 8;
    while at < icns.len() {
        let len = u32::from_be_bytes(icns[at + 4..at + 8].try_into().unwrap()) as usize;
        assert_eq!(
            &icns[at + 8..at + 16],
            b"\x89PNG\r\n\x1a\n",
            "every entry is a PNG"
        );
        types.push(String::from_utf8_lossy(&icns[at..at + 4]).into_owned());
        at += len;
    }
    assert_eq!(at, icns.len());
    assert_eq!(
        types,
        [
            "icp4", "icp5", "ic07", "ic08", "ic09", "ic10", "ic11", "ic12", "ic13", "ic14"
        ]
    );
}

#[test]
fn the_linux_pngs_have_their_size_and_alpha() {
    for size in [16u32, 24, 32, 48, 64, 128, 256, 512] {
        let png = asset(&format!("png/iamule-{size}.png"));
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let width = u32::from_be_bytes(png[16..20].try_into().unwrap());
        let height = u32::from_be_bytes(png[20..24].try_into().unwrap());
        assert_eq!(
            (width, height, png[25]),
            (size, size, 6),
            "iamule-{size}.png"
        );
    }
}

#[test]
fn the_icon_files_stay_light() {
    let total: usize = ["iamule.svg", "iamule.ico", "iamule.icns"]
        .iter()
        .map(|name| asset(name).len())
        .sum();
    assert!(total <= 400 * 1024, "{total} bytes");
}

#[test]
fn the_ui_uses_no_illustrations() {
    let ui = format!("{}/ui", env!("CARGO_MANIFEST_DIR"));
    assert!(!std::path::Path::new(&format!("{ui}/illustrations")).exists());
    for entry in std::fs::read_dir(&ui).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "slint") {
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(!text.contains(".png"), "{} uses a picture", path.display());
        }
    }
}

fn ui_icon(name: &str) -> String {
    let path = format!("{}/ui/icons/{}", env!("CARGO_MANIFEST_DIR"), name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"))
}

#[test]
fn the_settings_icon_is_a_gear_and_the_sun_is_its_own_icon() {
    let (gear, sun, moon) = (
        ui_icon("settings.svg"),
        ui_icon("sun.svg"),
        ui_icon("moon.svg"),
    );
    for (name, svg) in [("settings", &gear), ("sun", &sun), ("moon", &moon)] {
        assert!(svg.contains(r#"viewBox="0 0 24 24""#), "{name}");
        assert!(
            svg.contains("#ffffff"),
            "{name}: white strokes, for colorize"
        );
        assert!(svg.len() <= 1024, "{name}: {} bytes", svg.len());
    }
    assert_ne!(gear, sun, "the gear must not be the old sun drawing");
    // The gear has a rim besides its hub; the sun has only its disc.
    assert_eq!(gear.matches("<circle").count(), 2);
    assert_eq!(sun.matches("<circle").count(), 1);
}
