//! The executable carries the IAMule icon as a Windows resource.
#![cfg(windows)]

#[test]
fn the_exe_carries_the_icon() {
    let ico = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/icon/iamule.ico"
    ))
    .unwrap();
    // The 256 px image is the entry whose width byte is 0; bytes 8..12 and 12..16 of
    // its directory entry are the size and the offset of its data.
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    let entry = (0..count)
        .map(|i| 6 + 16 * i)
        .find(|&at| ico[at] == 0)
        .unwrap();
    let size = u32::from_le_bytes(ico[entry + 8..entry + 12].try_into().unwrap()) as usize;
    let offset = u32::from_le_bytes(ico[entry + 12..entry + 16].try_into().unwrap()) as usize;
    let image = &ico[offset..offset + size];
    let exe = std::fs::read(env!("CARGO_BIN_EXE_iamule-app")).unwrap();
    assert!(
        exe.windows(image.len()).any(|w| w == image),
        "iamule-app.exe has no icon resource"
    );
}
