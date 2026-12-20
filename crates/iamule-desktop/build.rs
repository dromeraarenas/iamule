fn main() {
    // The debug info (names of the elements) is what lets the tests find buttons
    // by their label; it costs a few kilobytes in the binary.
    let config = slint_build::CompilerConfiguration::new()
        .with_style("fluent".into())
        .with_debug_info(true)
        // Plain msgids (no component-name context): one .po entry per English text.
        .with_default_translation_context(slint_build::DefaultTranslationContext::None)
        .with_bundled_translations("lang");
    slint_build::compile_with_config("ui/app.slint", config).expect("the Slint UI compiles");

    embed_catalogues();

    println!("cargo:rerun-if-changed=../../assets/icon/iamule.ico");

    // The icon Explorer, the taskbar and the shortcuts show for the executable.
    #[cfg(windows)]
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        winresource::WindowsResource::new()
            .set_icon("../../assets/icon/iamule.ico")
            .set("FileDescription", "IAMule")
            .set("ProductName", "IAMule")
            .compile()
            .expect("the Windows resource compiles");
    }
}

/// Writes `catalogues.rs`: every `lang/<code>/LC_MESSAGES/iamule-desktop.po`
/// embedded as `(code, text)`, so the Rust texts read the very catalogues Slint
/// bundles and a new language is just a new `.po`.
fn embed_catalogues() {
    println!("cargo:rerun-if-changed=lang");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("lang");
    let mut entries = Vec::new();
    for dir in std::fs::read_dir(&root).expect("the lang directory exists") {
        let dir = dir.expect("readable lang entry").path();
        let po = dir.join("LC_MESSAGES").join("iamule-desktop.po");
        if po.is_file() {
            let code = dir.file_name().unwrap().to_string_lossy().into_owned();
            entries.push((code, po));
        }
    }
    entries.sort();
    let mut out = String::from("pub const CATALOGUES: &[(&str, &str)] = &[\n");
    for (code, po) in entries {
        out.push_str(&format!(
            "    ({code:?}, include_str!({:?})),\n",
            po.display().to_string()
        ));
    }
    out.push_str("];\n");
    let target = std::path::Path::new(&std::env::var_os("OUT_DIR").unwrap()).join("catalogues.rs");
    std::fs::write(target, out).expect("catalogues.rs is written");
}
