fn main() {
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
