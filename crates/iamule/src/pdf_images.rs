//! Scanned and illustrated PDF pages, drawn as images for the vision models.
//!
//! [`PdfImages`] opens a PDF and classifies every page without decoding any
//! image; [`PdfImages::render`] draws the ones asked for, one at a time.
//!
//! Sizes of the file and of each drawn page are bounded, but decoding the images
//! inside a page is not: run this in a process that can be killed, never in the
//! node's.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use hayro::hayro_interpret::font::{FontData, FontQuery, GlyphRun};
use hayro::hayro_interpret::hayro_cmap::{BfString, CidFamily};
use hayro::hayro_interpret::util::TransformExt;
use hayro::hayro_interpret::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, InterpreterWarning, Paint, SoftMask, interpret_page,
};
use hayro::hayro_syntax::page::Page;
use hayro::hayro_syntax::{LoadPdfError, Pdf};
use hayro::kurbo::{BezPath, Rect};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings};

#[cfg(test)]
use crate::vision::RgbImage;

/// Largest file that is read.
const MAX_BYTES: u64 = 256 << 20;
/// Largest number of pages that are classified.
const MAX_PAGES: usize = 2000;
/// Longest side of a drawn page, in pixels.
const MAX_SIDE: u32 = 1536;
/// Longest side of a page drawn to read its small print.
const OCR_SIDE: u32 = 2400;
/// A small page is not blown up beyond this resolution.
const MAX_DPI: f32 = 200.0;
/// A page with text whose images cover less than this stays a text page.
const MIN_IMAGE_SHARE: f32 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageKind {
    /// Nothing is drawn.
    Blank,
    /// Text, with at most small pictures such as a logo. Vector drawings are not
    /// measured, so a page with text and a chart made of strokes is one too.
    Text,
    /// No text: a picture or strokes.
    Scan,
    /// Text and pictures, including a scan with a hidden OCR layer.
    Mixed,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PageInfo {
    pub kind: PageKind,
    /// Glyphs with Unicode text other than white space.
    pub text_chars: usize,
    /// Fraction of the page covered by images, at most 1.
    pub image_share: f32,
}

/// A drawn page: packed 8-bit RGB on white.
pub struct PageImage {
    pub page: usize,
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

#[cfg(test)]
impl PageImage {
    pub fn image(&self) -> RgbImage<'_> {
        RgbImage {
            width: self.width,
            height: self.height,
            pixels: &self.rgb,
        }
    }
}

/// A PDF with every page classified; nothing is drawn until `render`.
pub struct PdfImages {
    pdf: Pdf,
    pages: Vec<PageInfo>,
    /// Longest side of the pages that are drawn.
    side: u32,
}

impl PdfImages {
    /// `keep_going` gets the fraction done and stops the work by returning false.
    pub fn open(path: &Path, keep_going: &dyn Fn(f32) -> bool) -> Result<Self> {
        let read = || format!("cannot read {}", path.display());
        let len = std::fs::metadata(path).with_context(read)?.len();
        check_size(len)?;
        let data = std::fs::read(path).with_context(read)?;
        Self::from_bytes(data, keep_going)
    }

    pub fn from_bytes(data: Vec<u8>, keep_going: &dyn Fn(f32) -> bool) -> Result<Self> {
        check_size(data.len() as u64)?;
        let data = Arc::new(data);
        let pdf = load(&data)?;
        let count = pdf.pages().len();
        ensure!(count > 0, "the PDF has no pages");
        ensure!(
            count <= MAX_PAGES,
            "the PDF has {count} pages; at most {MAX_PAGES} are read"
        );
        let cache = InterpreterCache::new();
        let mut pages = Vec::with_capacity(count);
        for (i, page) in pdf.pages().iter().enumerate() {
            // A page that panics is taken for a scan, so that drawing it is tried.
            let info =
                catch_unwind(AssertUnwindSafe(|| classify(page, &cache))).unwrap_or(PageInfo {
                    kind: PageKind::Scan,
                    text_chars: 0,
                    image_share: 0.0,
                });
            pages.push(info);
            ensure!(keep_going((i + 1) as f32 / count as f32), "cancelled");
        }
        // hayro keeps each page's decompressed content once read: parse again, so
        // that classifying does not leave that of every page in memory.
        drop(cache);
        drop(pdf);
        Ok(Self {
            pdf: load(&data)?,
            pages,
            side: MAX_SIDE,
        })
    }

    pub fn pages(&self) -> &[PageInfo] {
        &self.pages
    }

    /// The `Scan` and `Mixed` pages, in order, numbered from 1.
    #[cfg(test)]
    pub fn candidates(&self) -> Vec<usize> {
        (1..)
            .zip(&self.pages)
            .filter(|(_, page)| matches!(page.kind, PageKind::Scan | PageKind::Mixed))
            .map(|(number, _)| number)
            .collect()
    }

    /// Draws the pages from now on as large as reading their text takes.
    pub fn sharpen(&mut self) {
        self.side = OCR_SIDE;
    }

    /// Draws `pages` in order and hands each to `each`; returns the pages that
    /// could not be drawn.
    pub fn render(
        &self,
        pages: &[usize],
        keep_going: &dyn Fn(f32) -> bool,
        each: &mut dyn FnMut(PageImage) -> Result<()>,
    ) -> Result<Vec<usize>> {
        self.check_pages(pages)?;
        let cache = RenderCache::new();
        let mut failed = Vec::new();
        for (i, &number) in pages.iter().enumerate() {
            let page = &self.pdf.pages()[number - 1];
            match catch_unwind(AssertUnwindSafe(|| draw(page, number, self.side, &cache))) {
                Ok(Some(image)) => each(image)?,
                _ => failed.push(number),
            }
            ensure!(keep_going((i + 1) as f32 / pages.len() as f32), "cancelled");
        }
        Ok(failed)
    }

    fn check_pages(&self, pages: &[usize]) -> Result<()> {
        let count = self.pages.len();
        if let Some(page) = pages.iter().find(|&&page| page == 0 || page > count) {
            bail!("page {page} does not exist: the PDF has {count} pages");
        }
        Ok(())
    }
}

fn check_size(len: u64) -> Result<()> {
    ensure!(
        len <= MAX_BYTES,
        "the PDF is larger than {} MiB",
        MAX_BYTES >> 20
    );
    Ok(())
}

/// `None` if a side of the page would be less than one pixel, or if one of its
/// images cannot be decoded: hayro would leave a white hole in its place.
fn draw<'a>(
    page: &'a Page<'a>,
    number: usize,
    side: u32,
    cache: &RenderCache<'a>,
) -> Option<PageImage> {
    let (width, height) = page.render_dimensions();
    let scale = (side as f32 / width.max(height)).min(MAX_DPI / 72.0);
    if width * scale < 1.0 || height * scale < 1.0 {
        return None;
    }
    let broken = Arc::new(AtomicBool::new(false));
    let flag = broken.clone();
    let settings = InterpreterSettings {
        warning_sink: Arc::new(move |warning| {
            if matches!(warning, InterpreterWarning::ImageDecodeFailure) {
                flag.store(true, Ordering::Relaxed);
            }
        }),
        font_resolver: Arc::new(font_for),
        ..InterpreterSettings::default()
    };
    let pixmap = hayro::render(
        page,
        cache,
        &settings,
        &RenderSettings::default(),
        &PixmapSettings {
            x_scale: scale,
            y_scale: scale,
            bg_color: WHITE,
        },
    );
    if broken.load(Ordering::Relaxed) {
        return None;
    }
    // Opaque on a white background, so the alpha byte is dropped.
    let rgb = pixmap
        .data()
        .iter()
        .flat_map(|pixel| [pixel.r, pixel.g, pixel.b])
        .collect();
    Some(PageImage {
        page: number,
        width: pixmap.width().into(),
        height: pixmap.height().into(),
        rgb,
    })
}

/// The font drawn for one that the PDF names and does not carry. The stand-ins of hayro
/// have no Chinese, Japanese or Korean and would draw other signs: those come from this
/// PC or are not drawn.
fn font_for(query: &FontQuery) -> Option<(FontData, u32)> {
    let query = match query {
        FontQuery::Standard(font) => return Some(font.get_font_data()),
        FontQuery::Fallback(query) => query,
    };
    let family = query.character_collection.as_ref().map(|c| &c.family);
    let Some(names) = family.and_then(east_asian) else {
        return Some(query.pick_standard_font().get_font_data());
    };
    let data = system_fonts(names).find_map(|path| std::fs::read(path).ok())?;
    Some((Arc::new(data), 0))
}

/// The files of Windows, macOS and Linux with the characters of `family`, best first;
/// `None` if it is not an East Asian one.
fn east_asian(family: &CidFamily) -> Option<&'static [&'static str]> {
    Some(match family {
        CidFamily::AdobeGB1 => &["msyh.ttc", "simsun.ttc", "STHeiti Light.ttc", NOTO_CJK],
        CidFamily::AdobeCNS1 => &["msjh.ttc", "mingliub.ttc", "STHeiti Light.ttc", NOTO_CJK],
        CidFamily::AdobeJapan1 => &[
            "YuGothR.ttc",
            "msgothic.ttc",
            "ヒラギノ角ゴシック W3.ttc",
            NOTO_CJK,
        ],
        CidFamily::AdobeKorea1 => &["malgun.ttf", "AppleSDGothicNeo.ttc", NOTO_CJK],
        _ => return None,
    })
}

const NOTO_CJK: &str = "NotoSansCJK-Regular.ttc";

/// Where each file of `names` may be, in their order.
fn system_fonts(names: &'static [&'static str]) -> impl Iterator<Item = PathBuf> {
    let windows = std::env::var_os("SystemRoot").map(|root| Path::new(&root).join("Fonts"));
    let others = [
        "/System/Library/Fonts",
        "/usr/share/fonts/opentype/noto",
        "/usr/share/fonts/noto-cjk",
        "/usr/share/fonts/google-noto-cjk",
    ];
    let dirs: Vec<PathBuf> = windows
        .into_iter()
        .chain(others.map(PathBuf::from))
        .collect();
    (names.iter()).flat_map(move |name| dirs.iter().map(|dir| dir.join(name)).collect::<Vec<_>>())
}

fn load(data: &Arc<Vec<u8>>) -> Result<Pdf> {
    let unreadable = || anyhow!("not a readable PDF");
    catch_unwind(|| Pdf::new(data.clone()))
        .map_err(|_| unreadable())?
        .map_err(|error| match error {
            LoadPdfError::Decryption(_) => anyhow!("the PDF is protected with a password"),
            LoadPdfError::Invalid => unreadable(),
        })
}

/// Interprets the page only to count: no image is decoded.
fn classify<'a>(page: &'a Page<'a>, cache: &InterpreterCache<'a>) -> PageInfo {
    let (width, height) = page.render_dimensions();
    let bounds = Rect::new(0.0, 0.0, width.into(), height.into());
    let mut context = Context::new(
        page.initial_transform(true).to_kurbo(),
        bounds,
        cache,
        page.xref(),
        InterpreterSettings::default(),
    );
    let mut counter = Counter {
        bounds,
        text_chars: 0,
        image_area: 0.0,
        drew: false,
    };
    interpret_page(page, &mut context, &mut counter);
    let image_share = (counter.image_area / bounds.area()).min(1.0) as f32;
    let kind = match counter.text_chars {
        0 if !counter.drew => PageKind::Blank,
        0 => PageKind::Scan,
        _ if image_share < MIN_IMAGE_SHARE => PageKind::Text,
        _ => PageKind::Mixed,
    };
    PageInfo {
        kind,
        text_chars: counter.text_chars,
        image_share,
    }
}

struct Counter {
    /// The page, in the coordinates of the drawing operations.
    bounds: Rect,
    text_chars: usize,
    image_area: f64,
    drew: bool,
}

impl<'a> Device<'a> for Counter {
    fn draw_path(&mut self, _: &BezPath, props: DrawProps<'a>, _: &DrawMode) {
        // White paint is the background some generators draw on every page.
        let white = matches!(&props.paint, Paint::Color(color)
            if color.to_rgba().to_rgba8()[..3] == [255; 3]);
        self.drew |= !white;
    }

    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, _: DrawProps<'a>, _: &DrawMode) {
        for glyph in run.glyphs() {
            let blank = match glyph.as_unicode() {
                Some(BfString::Char(c)) => c.is_whitespace(),
                Some(BfString::String(s)) => s.chars().all(char::is_whitespace),
                // Something is drawn, but it cannot be read as text.
                None => {
                    self.drew = true;
                    continue;
                }
            };
            if !blank {
                self.drew = true;
                self.text_chars += 1;
            }
        }
    }

    fn draw_image(&mut self, image: Image<'a, '_>, props: ImageDrawProps<'a>) {
        // The transform maps the image's pixels to the page. Only what falls on
        // the page counts; clip paths are not taken into account.
        let (width, height) = (f64::from(image.width()), f64::from(image.height()));
        let on_page = props
            .transform
            .transform_rect_bbox(Rect::new(0.0, 0.0, width, height))
            .intersect(self.bounds)
            .area();
        let area = props.transform.determinant().abs() * width * height;
        self.drew |= on_page > 0.0;
        self.image_area += area.min(on_page);
    }

    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'a>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One page of a generated test PDF.
    struct Sheet {
        content: &'static str,
        size: (u32, u32),
        rotate: u32,
    }

    fn sheet(content: &'static str) -> Sheet {
        Sheet {
            content,
            size: (200, 100),
            rotate: 0,
        }
    }

    const TEXT: &str = "BT /F1 24 Tf 20 40 Td (Hello 254) Tj ET";
    const SCAN: &str = "q 200 0 0 100 0 0 cm /Im1 Do Q";
    const MIXED: &str = "BT /F1 24 Tf 20 40 Td (Hello 254) Tj ET q 100 0 0 100 0 0 cm /Im1 Do Q";
    const LOGO: &str = "BT /F1 24 Tf 20 40 Td (Hello 254) Tj ET q 10 0 0 10 0 0 cm /Im1 Do Q";
    const OCR: &str = "BT 3 Tr /F1 24 Tf 20 40 Td (Hello 254) Tj ET q 200 0 0 100 0 0 cm /Im1 Do Q";
    const DRAWING: &str = "0 0 100 50 re f";
    const BLANK: &str = "";
    const BROKEN: &str = "q 200 0 0 100 0 0 cm /Im2 Do Q";

    fn go(_: f32) -> bool {
        true
    }

    fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
        let mut out = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
        out.extend_from_slice(data);
        out.extend_from_slice(b"\nendstream");
        out
    }

    /// A PDF 1.4 with the given pages. All of them share `/F1` (Helvetica), `/Im1`
    /// (2×2: red, green / blue, white) and `/Im2` (a JPEG that is not one).
    fn pdf_with_trailer(pages: &[Sheet], trailer: &str) -> Vec<u8> {
        let image = "/Type /XObject /Subtype /Image /Width 2 /Height 2 \
                     /ColorSpace /DeviceRGB /BitsPerComponent 8";
        let kids: Vec<String> = (0..pages.len())
            .map(|i| format!("{} 0 R", 6 + 2 * i))
            .collect();
        let mut objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            format!(
                "<< /Type /Pages /Kids [{}] /Count {} >>",
                kids.join(" "),
                pages.len()
            )
            .into_bytes(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
            stream(image, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]),
            stream(&format!("{image} /Filter /DCTDecode"), b"not a jpeg"),
        ];
        for (i, page) in pages.iter().enumerate() {
            let (w, h) = page.size;
            objects.push(
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Rotate {} \
                     /Resources << /Font << /F1 3 0 R >> \
                     /XObject << /Im1 4 0 R /Im2 5 0 R >> >> /Contents {} 0 R >>",
                    page.rotate,
                    7 + 2 * i
                )
                .into_bytes(),
            );
            objects.push(stream("", page.content.as_bytes()));
        }
        assemble_pdf(objects, trailer)
    }

    /// A one-page PDF with a 1×1 image in a custom color space covering the whole page.
    fn color_space_pdf(
        color_space: &str,
        sample: &[u8],
        decode: &str,
        extra_objects: Vec<Vec<u8>>,
    ) -> Vec<u8> {
        let image = format!(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 \
             /ColorSpace {color_space} /BitsPerComponent 8 {decode}"
        );
        let mut objects = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [5 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
            stream(&image, sample),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] \
             /Resources << /Font << /F1 3 0 R >> /XObject << /Im1 4 0 R >> >> \
             /Contents 6 0 R >>"
                .to_vec(),
            stream("", b"q 200 0 0 100 0 0 cm /Im1 Do Q"),
        ];
        objects.extend(extra_objects);
        assemble_pdf(objects, "")
    }

    fn assemble_pdf(objects: Vec<Vec<u8>>, trailer: &str) -> Vec<u8> {
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, object) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend(format!("{} 0 obj\n", i + 1).into_bytes());
            out.extend_from_slice(object);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        let size = objects.len() + 1;
        out.extend(format!("xref\n0 {size}\n0000000000 65535 f \n").into_bytes());
        for offset in offsets {
            out.extend(format!("{offset:010} 00000 n \n").into_bytes());
        }
        out.extend(
            format!(
                "trailer\n<< /Size {size} /Root 1 0 R {trailer} >>\nstartxref\n{xref}\n%%EOF\n"
            )
            .into_bytes(),
        );
        out
    }

    fn pdf(pages: &[Sheet]) -> Vec<u8> {
        pdf_with_trailer(pages, "")
    }

    fn doc(pages: &[Sheet]) -> PdfImages {
        PdfImages::from_bytes(pdf(pages), &go).unwrap()
    }

    fn error(result: Result<PdfImages>) -> String {
        result.err().expect("an error").to_string()
    }

    #[test]
    fn pages_are_classified_by_text_and_image_cover() {
        let all = doc(&[
            sheet(TEXT),
            sheet(SCAN),
            sheet(MIXED),
            sheet(BLANK),
            sheet(DRAWING),
        ]);
        let kinds: Vec<_> = all.pages().iter().map(|p| p.kind).collect();
        assert_eq!(
            kinds,
            [
                PageKind::Text,
                PageKind::Scan,
                PageKind::Mixed,
                PageKind::Blank,
                PageKind::Scan
            ]
        );
        assert_eq!(all.pages()[0].text_chars, 8); // "Hello254"
        assert!((all.pages()[1].image_share - 1.0).abs() < 0.01);
        assert!((all.pages()[2].image_share - 0.5).abs() < 0.01);
        assert_eq!(all.candidates(), [2, 3, 5]);
    }

    #[test]
    fn a_scan_with_hidden_ocr_text_is_mixed() {
        let doc = doc(&[sheet(OCR)]);
        assert_eq!(doc.pages()[0].kind, PageKind::Mixed);
        assert_eq!(doc.pages()[0].text_chars, 8);
    }

    #[test]
    fn a_white_background_or_blank_text_leaves_a_page_blank() {
        let doc = doc(&[
            sheet("1 1 1 rg 0 0 200 100 re f"),
            sheet("BT /F1 24 Tf 20 40 Td (   ) Tj ET"),
        ]);
        assert!(doc.pages().iter().all(|p| p.kind == PageKind::Blank));
    }

    #[test]
    fn a_picture_off_the_page_does_not_count() {
        let doc = doc(&[sheet(
            "BT /F1 24 Tf 20 40 Td (Hello 254) Tj ET q 200 0 0 100 500 0 cm /Im1 Do Q",
        )]);
        assert_eq!(doc.pages()[0].kind, PageKind::Text);
        assert_eq!(doc.pages()[0].image_share, 0.0);
    }

    #[test]
    fn a_small_logo_does_not_make_a_text_page_an_image() {
        let doc = doc(&[sheet(LOGO)]);
        assert_eq!(doc.pages()[0].kind, PageKind::Text);
        assert!(doc.candidates().is_empty());
    }

    #[test]
    fn chinese_without_its_font_is_drawn_with_one_of_this_pc_or_not_at_all() {
        let bytes = include_bytes!("../tests/data/chinese-without-its-font.pdf");
        let doc = PdfImages::from_bytes(bytes.to_vec(), &go).unwrap();
        let mut dark = 0;
        doc.render(&[1], &go, &mut |page| {
            dark = page.rgb.chunks(3).filter(|pixel| pixel[0] < 128).count();
            Ok(())
        })
        .unwrap();
        let names = east_asian(&CidFamily::AdobeGB1).unwrap();
        if system_fonts(names).any(|path| path.is_file()) {
            // Its 20 characters, not a stray sign or two.
            assert!(dark > 2000, "{dark}");
        } else {
            assert_eq!(dark, 0);
        }
    }

    #[test]
    fn junk_empty_and_truncated_files_do_not_panic() {
        for junk in [&b"not a pdf"[..], &b""[..]] {
            let message = error(PdfImages::from_bytes(junk.to_vec(), &go));
            assert!(message.contains("not a readable PDF"), "{message}");
        }
        let whole = pdf(&[sheet(MIXED), sheet(SCAN)]);
        for len in [20, whole.len() / 3, whole.len() / 2, whole.len() - 20] {
            // Either outcome is fine; what matters is that it returns.
            let _ = PdfImages::from_bytes(whole[..len].to_vec(), &go);
        }
    }

    #[test]
    fn a_password_protected_pdf_says_so() {
        let key = "00112233445566778899aabbccddeeff".repeat(2);
        let trailer = format!(
            "/Encrypt << /Filter /Standard /V 1 /R 2 /O <{key}> /U <{key}> /P -4 >> \
             /ID [<0011> <0011>]"
        );
        let data = pdf_with_trailer(&[sheet(TEXT)], &trailer);
        let message = error(PdfImages::from_bytes(data, &go));
        assert!(message.contains("password"), "{message}");
    }

    #[test]
    fn opening_stops_when_asked() {
        let data = pdf(&[sheet(TEXT), sheet(SCAN)]);
        assert_eq!(error(PdfImages::from_bytes(data, &|_| false)), "cancelled");
    }

    #[test]
    fn a_missing_file_and_an_oversized_file_are_errors() {
        assert!(PdfImages::open(Path::new("no-such-file.pdf"), &go).is_err());
        assert!(check_size(MAX_BYTES).is_ok());
        assert_eq!(
            check_size(MAX_BYTES + 1).unwrap_err().to_string(),
            "the PDF is larger than 256 MiB"
        );

        // A sparse file is sized without writing its bytes, so rejecting it also
        // shows that `open` checks the size before reading.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oversized.pdf");
        std::fs::File::create(&path)
            .unwrap()
            .set_len(MAX_BYTES + 1)
            .unwrap();
        let result = PdfImages::open(&path, &go);
        assert_eq!(error(result), "the PDF is larger than 256 MiB");
    }

    fn drawn(doc: &PdfImages, pages: &[usize]) -> (Vec<PageImage>, Vec<usize>) {
        let mut images = Vec::new();
        let failed = doc
            .render(pages, &go, &mut |image| {
                images.push(image);
                Ok(())
            })
            .unwrap();
        (images, failed)
    }

    fn pixel(image: &PageImage, x: u32, y: u32) -> &[u8] {
        &image.rgb[((y * image.width + x) * 3) as usize..][..3]
    }

    fn near(pixel: &[u8], want: [u8; 3]) -> bool {
        pixel.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 8)
    }

    #[test]
    fn a_scanned_page_becomes_its_picture() {
        let doc = doc(&[sheet(TEXT), sheet(SCAN)]);
        let (images, failed) = drawn(&doc, &[2]);
        assert!(failed.is_empty());
        let p = &images[0];
        assert_eq!((p.page, p.width, p.height), (2, 555, 277)); // 200×100 pt at 200 dpi
        assert_eq!(p.rgb.len(), (p.width * p.height * 3) as usize);
        // The quadrants of the 2×2 image.
        let (left, right) = (p.width / 8, 7 * p.width / 8);
        let (top, bottom) = (p.height / 8, 7 * p.height / 8);
        assert!(near(pixel(p, left, top), [255, 0, 0]));
        assert!(near(pixel(p, right, top), [0, 255, 0]));
        assert!(near(pixel(p, left, bottom), [0, 0, 255]));
        assert!(near(pixel(p, right, bottom), [255, 255, 255]));
        let image = p.image();
        assert_eq!(
            (image.width, image.height, image.pixels.len()),
            (555, 277, p.rgb.len())
        );
    }

    #[test]
    fn lab_cmyk_and_icc_fallbacks_are_converted_by_formula() {
        let center = |data| {
            let doc = PdfImages::from_bytes(data, &go).unwrap();
            let (images, failed) = drawn(&doc, &[1]);
            assert!(failed.is_empty());
            let p = &images[0];
            pixel(p, p.width / 2, p.height / 2).to_vec()
        };

        // /Decode maps raw L to 0..100 and a/b to -128..127, so the encoded bytes
        // are L, a+128, b+128. Neutral Lab must be neutral sRGB (no double scaling).
        let lab_decode = "/Decode [0 100 -128 127 -128 127]";
        assert!(near(
            &center(color_space_pdf(
                "[/Lab << >>]",
                &[128, 128, 128],
                lab_decode,
                vec![]
            )),
            [120, 120, 120]
        ));
        assert!(near(
            &center(color_space_pdf(
                "[/Lab << >>]",
                &[128, 178, 108],
                lab_decode,
                vec![]
            )),
            [186, 80, 156]
        ));

        // A non-D50 /WhitePoint must not tint neutrals (chromatic adaptation).
        assert!(near(
            &center(color_space_pdf(
                "[/Lab << /WhitePoint [0.9505 1.0 1.089] >>]",
                &[128, 128, 128],
                lab_decode,
                vec![]
            )),
            [120, 120, 120]
        ));

        // CMYK formula: (255 - c) * (255 - k) / 255, rounded.
        let cmyk = color_space_pdf("/DeviceCMYK", &[0, 128, 255, 64], "", vec![]);
        assert!(near(&center(cmyk), [191, 95, 0]));

        // ICCBased falls back to the alternate space or to a basic space by /N.
        let icc_pdf = |n: u8, extra: &str, sample: &[u8]| {
            color_space_pdf(
                "[/ICCBased 7 0 R]",
                sample,
                "",
                vec![stream(&format!("/N {n} {extra}"), &[0; 4])],
            )
        };
        assert!(near(
            &center(icc_pdf(3, "/Alternate /DeviceRGB", &[10, 20, 30])),
            [10, 20, 30]
        ));
        assert!(near(&center(icc_pdf(3, "", &[10, 20, 30])), [10, 20, 30]));
        assert!(near(
            &center(icc_pdf(4, "", &[0, 128, 255, 64])),
            [191, 95, 0]
        ));

        // A profile whose data color space is Lab is converted as Lab, not as RGB.
        let mut header = [0; 128];
        header[16..20].copy_from_slice(b"Lab ");
        let lab_icc = color_space_pdf(
            "[/ICCBased 7 0 R]",
            &[128, 178, 108],
            "",
            vec![stream("/N 3", &header)],
        );
        assert!(near(&center(lab_icc), [186, 80, 156]));
    }

    /// A 1×1 JP2 with an RGB ICC profile and four channels (no `cdef` box).
    /// Its packets are empty, so every sample is 128.
    fn rgba_icc_jp2() -> Vec<u8> {
        fn boxed(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
            let mut out = (data.len() as u32 + 8).to_be_bytes().to_vec();
            out.extend_from_slice(kind);
            out.extend_from_slice(data);
            out
        }
        fn segment(marker: u8, data: &[u8]) -> Vec<u8> {
            let mut out = vec![0xFF, marker];
            out.extend((data.len() as u16 + 2).to_be_bytes());
            out.extend_from_slice(data);
            out
        }

        let mut siz = vec![0, 0];
        for v in [1_u32, 1, 0, 0, 1, 1, 0, 0] {
            siz.extend(v.to_be_bytes());
        }
        siz.extend([0, 4]);
        siz.extend([7, 1, 1].repeat(4));
        let mut codestream = vec![0xFF, 0x4F];
        codestream.extend(segment(0x51, &siz));
        // LRCP, one layer, no decomposition, 64×64 code blocks, reversible.
        codestream.extend(segment(0x52, &[0, 0, 0, 1, 0, 0, 4, 4, 0, 1]));
        codestream.extend(segment(0x5C, &[0x40, 0x40]));
        // One tile part: SOT, SOD and one empty packet per component.
        codestream.extend(segment(0x90, &[0, 0, 0, 0, 0, 18, 0, 1]));
        codestream.extend([0xFF, 0x93, 0, 0, 0, 0, 0xFF, 0xD9]);

        let mut profile = [0; 128];
        profile[16..20].copy_from_slice(b"RGB ");
        let ihdr = [0, 0, 0, 1, 0, 0, 0, 1, 0, 4, 7, 7, 0, 0];
        let colr = [&[2, 0, 0][..], &profile].concat();
        let header = [boxed(b"ihdr", &ihdr), boxed(b"colr", &colr)].concat();
        [
            boxed(b"jP  ", &[0x0D, 0x0A, 0x87, 0x0A]),
            boxed(b"ftyp", b"jp2 \0\0\0\0jp2 "),
            boxed(b"jp2h", &header),
            boxed(b"jp2c", &codestream),
        ]
        .concat()
    }

    #[test]
    fn a_jpx_icc_profile_decides_its_color_channels() {
        let mut pdf = color_space_pdf("null", &rgba_icc_jp2(), "/Filter /JPXDecode", vec![]);
        let at = pdf
            .windows(16)
            .position(|w| w == b"/ColorSpace null")
            .unwrap();
        pdf[at..at + 16].fill(b' ');
        let doc = PdfImages::from_bytes(pdf, &go).unwrap();
        let (images, failed) = drawn(&doc, &[1]);
        assert!(failed.is_empty());
        let p = &images[0];
        // The fourth channel is alpha, not black ink.
        assert!(near(pixel(p, p.width / 2, p.height / 2), [128, 128, 128]));
    }

    #[test]
    fn a_mixed_page_shows_its_text_too() {
        const PICTURE_ONLY: &str = "q 100 0 0 100 0 0 cm /Im1 Do Q";
        let doc = doc(&[sheet(MIXED), sheet(PICTURE_ONLY)]);
        let (images, _) = drawn(&doc, &[1, 2]);
        // Right of the picture, where only the text reaches.
        let right = |image: &PageImage| -> usize {
            (0..image.height)
                .flat_map(|y| (image.width / 2 + 2..image.width).map(move |x| (x, y)))
                .filter(|&(x, y)| !near(pixel(image, x, y), [255, 255, 255]))
                .count()
        };
        assert!(right(&images[0]) > 0);
        assert_eq!(right(&images[1]), 0);
    }

    #[test]
    fn page_images_are_bounded_and_upright() {
        let sized = |size, rotate| Sheet {
            size,
            rotate,
            ..sheet(SCAN)
        };
        let doc = doc(&[
            sized((5000, 10000), 0),
            sized((10, 10), 0),
            sized((200, 100), 90),
        ]);
        let (images, failed) = drawn(&doc, &[1, 2, 3]);
        assert!(failed.is_empty());
        let sizes: Vec<_> = images.iter().map(|i| (i.width, i.height)).collect();
        assert_eq!(sizes, [(768, 1536), (27, 27), (277, 555)]);
    }

    #[test]
    fn a_page_too_thin_to_draw_is_reported() {
        let thin = Sheet {
            size: (3, 100_000),
            ..sheet(SCAN)
        };
        let doc = doc(&[thin]);
        let (images, failed) = drawn(&doc, &[1]);
        assert!(images.is_empty());
        assert_eq!(failed, [1]);
    }

    #[test]
    fn pages_come_in_the_order_asked_and_can_be_stopped() {
        let doc = doc(&[sheet(SCAN), sheet(TEXT), sheet(SCAN)]);
        let (images, _) = drawn(&doc, &[3, 1]);
        assert_eq!(images.iter().map(|i| i.page).collect::<Vec<_>>(), [3, 1]);
        let cancelled = doc.render(&[1, 3], &|_| false, &mut |_| Ok(()));
        assert_eq!(cancelled.unwrap_err().to_string(), "cancelled");
        let refused = doc.render(&[1], &go, &mut |_| bail!("no room"));
        assert_eq!(refused.unwrap_err().to_string(), "no room");
    }

    #[test]
    fn a_broken_image_does_not_stop_the_other_pages() {
        let file = doc(&[sheet(BROKEN), sheet(SCAN)]);
        let (images, failed) = drawn(&file, &[1, 2]);
        let good = images.iter().find(|i| i.page == 2).expect("page 2");
        assert!(near(pixel(good, 0, 0), [255, 0, 0]));
        // Its image cannot be decoded: reported, not handed over as a white page.
        assert_eq!(images.len(), 1);
        assert_eq!(failed, [1]);
        // Also when the same image comes back on a later page.
        let twice = doc(&[sheet(BROKEN), sheet(BROKEN)]);
        assert_eq!(drawn(&twice, &[1, 2]).1, [1, 2]);
    }

    #[test]
    fn a_page_that_does_not_exist_is_an_error() {
        let doc = doc(&[sheet(TEXT), sheet(SCAN)]);
        let result = doc.render(&[7], &go, &mut |_| Ok(()));
        assert_eq!(
            result.unwrap_err().to_string(),
            "page 7 does not exist: the PDF has 2 pages"
        );
    }

    fn env_path(name: &str) -> std::path::PathBuf {
        std::env::var(name).expect(name).into()
    }

    #[test]
    #[ignore = "needs a vision model, its mmproj and the ggml libraries"]
    fn page_images_encode_with_a_real_mmproj() {
        let libs = env_path("IAMULE_GGML_DIR");
        let text_gguf = env_path("IAMULE_TEST_MODEL");
        let mmproj = env_path("IAMULE_TEST_MMPROJ");
        crate::backends::fetch_vision(&libs).unwrap();

        let (images, failed) = drawn(&doc(&[sheet(SCAN), sheet(MIXED)]), &[1, 2]);
        assert!(failed.is_empty());
        let vision = crate::vision::Vision::open(&libs, &text_gguf, &mmproj, 256).unwrap();
        let encoded: Vec<_> = images
            .iter()
            .map(|page| {
                let started = std::time::Instant::now();
                let out = vision.encode(&page.image()).unwrap();
                eprintln!(
                    "page {}: {}x{} pixels, {} rows of {} ({:.2}s)",
                    page.page,
                    page.width,
                    page.height,
                    out.positions.len(),
                    out.width,
                    started.elapsed().as_secs_f32()
                );
                assert!(!out.rows.is_empty());
                assert!(out.rows.iter().all(|v| v.is_finite()));
                assert_eq!(out.rows.len(), out.positions.len() * out.width);
                out.rows
            })
            .collect();
        assert_ne!(encoded[0], encoded[1]);
    }

    #[test]
    #[ignore = "needs real PDF files in IAMULE_TEST_PDF_DIR"]
    fn reads_real_pdfs() {
        let mut files: Vec<_> = std::fs::read_dir(env_path("IAMULE_TEST_PDF_DIR"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "pdf"))
            .collect();
        files.sort();
        let out = std::env::var_os("IAMULE_TEST_OUT").map(std::path::PathBuf::from);
        let (mut without_text, mut mixed) = (0, 0);
        for file in &files {
            let name = file.file_stem().unwrap().to_string_lossy();
            let started = std::time::Instant::now();
            let doc = PdfImages::open(file, &go).unwrap();
            let count = |kind| doc.pages().iter().filter(|p| p.kind == kind).count();
            let chosen: Vec<usize> = doc.candidates().into_iter().take(4).collect();
            eprintln!(
                "{name}: {} pages (blank {}, text {}, scan {}, mixed {}), candidates {:?}, \
                 chosen {:?} ({:.2}s)",
                doc.pages().len(),
                count(PageKind::Blank),
                count(PageKind::Text),
                count(PageKind::Scan),
                count(PageKind::Mixed),
                doc.candidates(),
                chosen,
                started.elapsed().as_secs_f32()
            );
            without_text += usize::from(doc.pages().iter().all(|p| p.text_chars == 0));
            mixed += count(PageKind::Mixed);
            let started = std::time::Instant::now();
            let failed = doc
                .render(&chosen, &go, &mut |page| {
                    eprintln!("  page {}: {}x{}", page.page, page.width, page.height);
                    assert!(page.width.max(page.height) <= MAX_SIDE);
                    assert!(page.rgb.chunks(3).any(|p| p != &page.rgb[..3]));
                    if let Some(out) = &out {
                        std::fs::create_dir_all(out)?;
                        let mut ppm =
                            format!("P6\n{} {}\n255\n", page.width, page.height).into_bytes();
                        ppm.extend_from_slice(&page.rgb);
                        std::fs::write(out.join(format!("{name}-p{}.ppm", page.page)), ppm)?;
                    }
                    Ok(())
                })
                .unwrap();
            eprintln!(
                "  drawn in {:.2}s, failed {failed:?}",
                started.elapsed().as_secs_f32()
            );
            assert!(failed.is_empty(), "pages failed to render: {failed:?}");
        }
        assert!(without_text > 0, "no PDF without text in the folder");
        assert!(mixed > 0, "no mixed page in the folder");
    }

    #[test]
    fn vendored_hayro_has_no_icc_assets() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let dirs = ["vendor/hayro-interpret", "vendor/hayro-jpeg2000"];
        let mut icc = Vec::new();
        for dir in dirs {
            let path = root.join(dir);
            assert!(
                path.is_dir(),
                "vendored crate is missing: {}",
                path.display()
            );
            collect_icc_files(&path, &mut icc);
        }
        assert!(
            icc.is_empty(),
            "vendored hayro crates must not contain ICC profile assets: {icc:?}"
        );
    }

    fn collect_icc_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_icc_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("icc") {
                out.push(path);
            }
        }
    }
}
