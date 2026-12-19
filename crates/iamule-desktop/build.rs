fn main() {
    // The debug info (names of the elements) is what lets the tests find buttons
    // by their label; it costs a few kilobytes in the binary.
    let config = slint_build::CompilerConfiguration::new()
        .with_style("fluent".into())
        .with_debug_info(true);
    slint_build::compile_with_config("ui/app.slint", config).expect("the Slint UI compiles");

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
