//! Reading PDF files, with the app itself as the child process that extracts their text.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::thread;
use std::time::{Duration, Instant};

use iamule_desktop::attach::{self, MAX_PDF_BYTES, Readers, Refused};
use iamule_desktop::chats::{Attachment, AttachmentKind};
use iamule_desktop::media::MediaReader;
use iamule_desktop::pdftext::{CHILD_ARG, PdfReader};

fn reader() -> PdfReader {
    PdfReader::new(env!("CARGO_BIN_EXE_iamule-app").into())
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn read(name: &str) -> Result<Attachment, Refused> {
    attach::read(&fixture(name), &reader())
}

#[test]
fn a_pdf_gives_its_text() {
    let attachment = read("text.pdf").unwrap();
    assert!(
        attachment.text.contains("Hello from a PDF of IAMule."),
        "{attachment:?}"
    );
    assert!(attachment.text.contains("Second line."), "{attachment:?}");
    assert_eq!(attachment.name, "text.pdf");
    assert_eq!(attachment.kind, AttachmentKind::Text);
}

#[test]
fn a_form_drawn_by_a_page_is_read() {
    let text = read("form.pdf").unwrap().text;
    assert_eq!(text.matches("Inside a form.").count(), 2, "{text:?}");
}

#[test]
fn a_scanned_pdf_is_said_to_be_images() {
    assert_eq!(read("scanned.pdf"), Err(Refused::ScannedPdf));
}

#[test]
fn an_encrypted_pdf_is_said_to_need_a_password() {
    assert_eq!(read("encrypted.pdf"), Err(Refused::LockedPdf));
    assert!(Refused::LockedPdf.text("a.pdf").contains("a.pdf"));
}

#[test]
fn a_pdf_that_kills_its_reader_is_only_refused() {
    // The library overflows its stack on the second.
    for name in ["broken.pdf", "self-drawing.pdf"] {
        assert_eq!(read(name), Err(Refused::BrokenPdf), "{name}");
    }
}

#[test]
fn a_page_the_library_cannot_take_is_left_to_be_read_as_scanned() {
    // It panics on the only page of this one.
    assert_eq!(read("no-media-box.pdf"), Err(Refused::ScannedPdf));
    let dir = tempfile::tempdir().unwrap();
    // And on a font with one of the encodings of Chinese that PDF defines.
    let page = |font: u8, content: u8| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
             /Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>"
        )
    };
    let content = |shown: &str| {
        let drawn = format!("BT /F1 12 Tf 72 700 Td {shown} Tj ET");
        format!("<< /Length {} >>\nstream\n{drawn}\nendstream", drawn.len())
    };
    let (latin, chinese) = (content("(Plain page.)"), content("<4F60597D>"));
    let fonts = [
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        "<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light /Encoding /UniGB-UCS2-H \
         /DescendantFonts [9 0 R] >>",
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /STSong-Light /DW 1000 /CIDSystemInfo \
         << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> >>",
    ];
    let write = |name: &str, kids: &str, count: u8| {
        let pages = format!("<< /Type /Pages /Kids [{kids}] /Count {count} >>");
        let (first, second) = (page(7, 5), page(8, 6));
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            &pages,
            &first,
            &second,
            &latin,
            &chinese,
            fonts[0],
            fonts[1],
            fonts[2],
        ];
        let path = dir.path().join(name);
        write_pdf(&path, &objects.map(str::as_bytes));
        path
    };
    let path = write("mixed.pdf", "3 0 R 4 0 R", 2);
    let mixed = attach::read(&path, &reader()).unwrap();
    assert!(mixed.text.contains("Plain page."), "{mixed:?}");
    // With nobody to read the other page yet, it is said that it does not go.
    let mut unknown = readers(false, 0);
    unknown.listed = false;
    let read = picked(&[path], &unknown);
    assert!(read[0].is_ok());
    assert!(read[1].as_ref().unwrap_err().contains("mixed.pdf"));
    let only = write("only.pdf", "4 0 R", 1);
    assert_eq!(attach::read(&only, &reader()), Err(Refused::ScannedPdf));
}

#[test]
fn a_pdf_that_never_ends_is_killed_in_time() {
    // The library climbs this page's tree for ever.
    let patient = PdfReader {
        patience: Duration::from_secs(2),
        ..reader()
    };
    let asked = Instant::now();
    let read = attach::read(&fixture("parent-loop.pdf"), &patient);
    assert_eq!(read, Err(Refused::SlowPdf));
    assert!(
        asked.elapsed() < Duration::from_secs(10),
        "{:?}",
        asked.elapsed()
    );
}

#[test]
fn a_reader_left_alone_ends_by_itself() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_iamule-app"))
        .arg(CHILD_ARG)
        .arg(fixture("parent-loop.pdf"))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    thread::sleep(Duration::from_secs(1));
    let while_watched = child.try_wait().unwrap();
    // What happens when the app is gone.
    drop(child.stdin.take());
    let since = Instant::now();
    let ended = loop {
        let ended = child.try_wait().unwrap();
        if ended.is_some() || since.elapsed() > Duration::from_secs(10) {
            break ended;
        }
        thread::sleep(Duration::from_millis(50));
    };
    let _ = child.kill();
    let _ = child.wait();
    assert!(while_watched.is_none(), "{while_watched:?}");
    assert!(ended.is_some());
}

/// A PDF of one page whose content, `size` bytes once inflated, is a few kilobytes.
fn bomb(path: &Path, size: usize) {
    let mut packed = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    let chunk = "q Q\n".repeat(1 << 18);
    for _ in 0..size.div_ceil(chunk.len()) {
        packed.write_all(chunk.as_bytes()).unwrap();
    }
    let packed = packed.finish().unwrap();
    let mut stream = format!(
        "<< /Length {} /Filter /FlateDecode >>\nstream\n",
        packed.len()
    )
    .into_bytes();
    stream.extend(packed);
    stream.extend(b"\nendstream");
    let objects: [&[u8]; 4] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R >>",
        &stream,
    ];
    write_pdf(path, &objects);
}

/// A PDF of `objects`, numbered from 1, the first one its catalog.
fn write_pdf(path: &Path, objects: &[&[u8]]) {
    let mut data = b"%PDF-1.5\n".to_vec();
    let mut offsets = Vec::new();
    for (n, body) in objects.iter().enumerate() {
        offsets.push(data.len());
        data.extend(format!("{} 0 obj\n", n + 1).bytes());
        data.extend(*body);
        data.extend(b"\nendobj\n");
    }
    let xref = data.len();
    let size = objects.len() + 1;
    data.extend(format!("xref\n0 {size}\n0000000000 65535 f \n").bytes());
    for offset in offsets {
        data.extend(format!("{offset:010} 00000 n \n").bytes());
    }
    let trailer = format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");
    data.extend(trailer.bytes());
    fs::write(path, data).unwrap();
}

#[test]
fn a_reader_that_takes_too_much_memory_is_killed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bomb.pdf");
    bomb(&path, 40 << 20);
    assert!(fs::metadata(&path).unwrap().len() < 1 << 20);
    let reader = PdfReader {
        memory: 150 << 20,
        ..reader()
    };
    let asked = Instant::now();
    assert_eq!(attach::read(&path, &reader), Err(Refused::HeavyPdf));
    assert!(
        asked.elapsed() < Duration::from_secs(15),
        "{:?}",
        asked.elapsed()
    );
}

#[test]
fn a_pdf_over_its_own_limit_is_refused_unread() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big.PDF");
    let sparse = fs::File::create(&path).unwrap();
    sparse.set_len(MAX_PDF_BYTES + 1).unwrap();
    assert_eq!(attach::read(&path, &reader()), Err(Refused::TooBig));
}

#[test]
fn a_pdf_whose_text_is_too_long_is_refused() {
    let short = PdfReader {
        max_text: 5,
        ..reader()
    };
    let read = attach::read(&fixture("text.pdf"), &short);
    assert_eq!(read, Err(Refused::TooBig));
}

#[test]
fn the_picked_files_share_one_time_limit() {
    let none_left = PdfReader {
        patience: Duration::ZERO,
        ..reader()
    };
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().join("notes.txt");
    fs::write(&notes, "hi").unwrap();
    let impatient = Readers {
        pdf: none_left,
        ..readers(false, 0)
    };
    let read = picked(
        &[fixture("text.pdf"), notes, fixture("form.pdf")],
        &impatient,
    );
    let slow = |name: &str| Refused::SlowPdf.text(name);
    assert_eq!(read[0], Err(slow("text.pdf")));
    assert!(read[1].is_ok());
    assert_eq!(read[2], Err(slow("form.pdf")));
}

#[test]
fn each_picked_file_is_attached_or_said() {
    // A scanned one needs the node's executable: without the list of models it is said.
    let mut unknown = readers(false, 0);
    unknown.listed = false;
    let read = picked(&[fixture("text.pdf"), fixture("scanned.pdf")], &unknown);
    assert_eq!(read.len(), 2);
    assert!(read[0].is_ok());
    assert!(read[1].as_ref().unwrap_err().contains("scanned.pdf"));
}

/// This test binary standing in for `iamule read-media` on a PDF of 13 pages.
#[test]
#[ignore = "the stand-in child of the tests below"]
fn the_media_child() {
    let args: Vec<String> = std::env::args().collect();
    let pages = args.iter().position(|arg| arg == "--pages").unwrap();
    let pages: usize = args[pages + 1].parse().unwrap();
    let see = args.iter().any(|arg| arg == "--see");
    let images = vec![r#""AAAA""#; if see { pages } else { 0 }].join(",");
    // The test harness leaves its own line open.
    println!();
    println!(
        r#"{{"done":{{"text":"pages of the PDF","images":[{images}],"ocr":{},"left_out":"{}-13"}}}}"#,
        !see,
        pages + 1
    );
    std::process::exit(0);
}

fn readers(sees: bool, used: usize) -> Readers {
    let mut media = MediaReader::new(std::env::current_exe().unwrap());
    media.before = [
        "--exact",
        "the_media_child",
        "--ignored",
        "--nocapture",
        "--",
    ]
    .map(Into::into)
    .to_vec();
    Readers {
        pdf: reader(),
        media,
        sees,
        seeing: vec!["Qwen3.5 9B".into()],
        listed: true,
        used: (used, 0),
    }
}

fn picked(paths: &[PathBuf], readers: &Readers) -> Vec<Result<Attachment, String>> {
    let cancel = AtomicBool::new(false);
    attach::read_picked(paths, readers, &cancel, &mut |_| {})
}

fn pick(readers: &Readers) -> Vec<Result<Attachment, String>> {
    picked(&[fixture("scanned.pdf")], readers)
}

#[test]
fn a_scanned_pdf_goes_as_pictures_to_a_model_that_sees() {
    let read = pick(&readers(true, 0));
    let file = read[0].as_ref().unwrap();
    assert_eq!((file.name.as_str(), file.images.len()), ("scanned.pdf", 8));
    assert!(file.sight_only && !file.spoken);
    let said = read[1].as_ref().unwrap_err();
    assert!(said.contains("9-13"), "{said}");
}

#[test]
fn a_scanned_pdf_takes_only_the_room_that_is_left() {
    let read = pick(&readers(true, 5));
    assert_eq!(read[0].as_ref().unwrap().images.len(), 3);
    assert!(read[1].as_ref().unwrap_err().contains("4-13"));
}

#[test]
fn a_scanned_pdf_for_a_blind_model_goes_as_text() {
    let read = pick(&readers(false, 0));
    let file = read[0].as_ref().unwrap();
    assert!(file.images.is_empty() && !file.sight_only && !file.spoken);
}

#[test]
fn a_scanned_pdf_waits_for_the_list_of_models() {
    let mut unknown = readers(false, 0);
    unknown.listed = false;
    let read = pick(&unknown);
    let why = read[0].as_ref().unwrap_err();
    assert!(why.contains("scanned.pdf"), "{why}");
}
