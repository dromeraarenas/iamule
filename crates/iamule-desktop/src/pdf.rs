//! A PDF of an answer, with the fonts of this PC: none is carried in the executable.

use std::collections::BTreeSet;
use std::panic::AssertUnwindSafe;

use fontdb::{Database, Family, Query, Weight};
use krilla::Document;
use krilla::geom::Point;
use krilla::metadata::Metadata;
use krilla::page::PageSettings;
use krilla::text::{Font, TextDirection};

use crate::i18n::{fill, tr};
use crate::markdown::{self, Block};

// A4 with margins of 20 mm, in points.
const PAGE_WIDTH: f32 = 595.28;
const PAGE_HEIGHT: f32 = 841.89;
const MARGIN: f32 = 56.69;
const TEXT_WIDTH: f32 = PAGE_WIDTH - 2.0 * MARGIN;
const BODY: f32 = 11.0;
const CODE: f32 = 9.5;
/// The height of a line for each point of its size.
const LEADING: f32 = 1.4;
/// The space between two blocks, and between two paragraphs.
const GAP: f32 = 8.0;

/// The faces looked for, the first this PC has: Windows, macOS and Linux names.
const SANS: [&str; 5] = [
    "Arial",
    "Helvetica",
    "DejaVu Sans",
    "Liberation Sans",
    "Noto Sans",
];
const MONO: [&str; 5] = [
    "Consolas",
    "Menlo",
    "DejaVu Sans Mono",
    "Liberation Mono",
    "Courier New",
];

/// The faces looked in first, after those of [`SANS`], for what the face of a style
/// lacks: Chinese, Japanese, Korean, symbols and emoji. Any other face comes after.
const SPARE: [&str; 13] = [
    "Microsoft YaHei",
    "Yu Gothic",
    "Malgun Gothic",
    "Segoe UI Symbol",
    "Segoe UI Emoji",
    "PingFang SC",
    "Hiragino Sans",
    "Apple SD Gothic Neo",
    "Apple Symbols",
    "Noto Sans CJK SC",
    "Noto Sans Symbols2",
    "Noto Emoji",
    "Noto Sans",
];
/// Faces with a glyph for everything that draws nothing of use.
const BLANK: [&str; 2] = ["LastResort", "Adobe Blank"];
/// The most characters named in the notice of those that could not be written.
const NAMED: usize = 10;

#[derive(Debug, Clone, Copy)]
enum Style {
    Body,
    Bold,
    Code,
}

/// A line already cut to the width of the page.
struct Line {
    text: String,
    style: Style,
    size: f32,
    /// Space over it, unless it opens a page.
    gap: f32,
}

/// A font of this PC, as it is embedded and as it is measured.
struct Typeface<'a> {
    font: Font,
    metrics: ttf_parser::Face<'a>,
}

impl<'a> Typeface<'a> {
    fn new(data: &'a (Vec<u8>, u32)) -> Option<Self> {
        Some(Self {
            font: Font::new(data.0.clone().into(), data.1)?,
            metrics: ttf_parser::Face::parse(&data.0, data.1).ok()?,
        })
    }

    /// The width of `text` at `size`, without kerning.
    fn width(&self, text: &str, size: f32) -> f32 {
        let seen = text.chars().filter(|c| !unseen(*c));
        seen.map(|c| self.advance(c)).sum::<f32>() * size
    }

    /// The width of `c` for each point of its size.
    fn advance(&self, c: char) -> f32 {
        let glyph = self.metrics.glyph_index(c).unwrap_or_default();
        let units = self.metrics.glyph_hor_advance(glyph).unwrap_or_default();
        f32::from(units) / f32::from(self.metrics.units_per_em())
    }
}

/// Whether a face has something to draw for `c`: glyph 0 is the empty box.
fn has(face: &ttf_parser::Face, c: char) -> bool {
    face.glyph_index(c).is_some_and(|glyph| glyph.0 != 0)
}

/// Whether `c` only changes how its neighbours are drawn (a joiner, a variation of an
/// emoji): it goes with them, whatever the face.
fn unseen(c: char) -> bool {
    matches!(c, '\u{200b}'..='\u{200f}' | '\u{2060}' | '\u{fe00}'..='\u{fe0f}' | '\u{feff}')
}

/// Whether a line is read from right to left: its first letter is Hebrew or Arabic.
fn right_to_left(text: &str) -> bool {
    let first = text.chars().find(|c| c.is_alphabetic());
    let hebrew_or_arabic =
        |c| matches!(c, '\u{590}'..='\u{8ff}' | '\u{fb1d}'..='\u{fdff}' | '\u{fe70}'..='\u{fefc}');
    first.is_some_and(hebrew_or_arabic)
}

/// The face of a style, and those of the characters it lacks.
struct Faces<'a> {
    own: Typeface<'a>,
    spare: &'a [Typeface<'a>],
}

impl<'a> Faces<'a> {
    fn of(&self, c: char) -> &Typeface<'a> {
        if has(&self.own.metrics, c) {
            return &self.own;
        }
        let spare = self.spare.iter().find(|face| has(&face.metrics, c));
        spare.unwrap_or(&self.own)
    }

    /// The width of `text` at `size`, without kerning.
    fn width(&self, text: &str, size: f32) -> f32 {
        let seen = text.chars().filter(|c| !unseen(*c));
        seen.map(|c| self.of(c).advance(c)).sum::<f32>() * size
    }

    /// `text` in stretches of one face each, as they go on the paper from left to right.
    /// A space stays with what it follows.
    fn runs<'t>(&self, text: &'t str) -> Vec<(&Typeface<'a>, &'t str)> {
        let mut runs: Vec<(&Typeface, &str)> = Vec::new();
        let mut start = 0;
        for (at, c) in text.char_indices() {
            let end = at + c.len_utf8();
            match runs.last_mut() {
                Some((face, run))
                    if unseen(c)
                        || (c.is_whitespace() && has(&face.metrics, c))
                        || std::ptr::eq(*face, self.of(c)) =>
                {
                    *run = &text[start..end];
                }
                _ => {
                    start = at;
                    runs.push((self.of(c), &text[at..end]));
                }
            }
        }
        if right_to_left(text) {
            runs.reverse();
        }
        runs
    }

    /// `text` cut wherever it no longer fits.
    fn cut(&self, text: &str, size: f32) -> Vec<String> {
        let mut lines = vec![String::new()];
        let mut width = 0.0;
        for c in text.chars() {
            let next = self.width(c.encode_utf8(&mut [0; 4]), size);
            let line = lines.last_mut().expect("never empty");
            if width + next > TEXT_WIDTH && !line.is_empty() {
                lines.push(c.to_string());
                width = next;
            } else {
                line.push(c);
                width += next;
            }
        }
        lines
    }

    /// `text` cut between words; a word wider than the page is cut too. The indentation
    /// stays on the first line.
    fn wrap(&self, text: &str, size: f32) -> Vec<String> {
        let words = text.trim_start();
        let mut line = text[..text.len() - words.len()].to_string();
        let mut lines = Vec::new();
        for word in words.split_whitespace() {
            let space = if line.trim().is_empty() { "" } else { " " };
            let longer = format!("{line}{space}{word}");
            if self.width(&longer, size) <= TEXT_WIDTH {
                line = longer;
                continue;
            }
            if !line.trim().is_empty() {
                lines.push(line);
            }
            let mut pieces = self.cut(word, size);
            line = pieces.pop().unwrap_or_default();
            lines.append(&mut pieces);
        }
        lines.push(line);
        lines
    }
}

/// The data of the first face of `names` this PC has; failing that any of the generic
/// family, and failing that any face at all.
fn face_data(
    fonts: &Database,
    names: &[&str],
    generic: Family,
    weight: Weight,
) -> Option<(Vec<u8>, u32)> {
    let mut families: Vec<Family> = names.iter().map(|name| Family::Name(name)).collect();
    families.push(generic);
    let id = fonts
        .query(&Query {
            families: &families,
            weight,
            ..Query::default()
        })
        .or_else(|| fonts.faces().next().map(|face| face.id))?;
    fonts.with_face_data(id, |data, index| (data.to_vec(), index))
}

/// Faces of this PC that have between them the characters of `missing`, taking out of it
/// those they have.
fn spare_data(fonts: &Database, missing: &mut BTreeSet<char>) -> Vec<(Vec<u8>, u32)> {
    let named = SANS.iter().chain(&SPARE).filter_map(|name| {
        fonts.query(&Query {
            families: &[Family::Name(name)],
            ..Query::default()
        })
    });
    let blank = |name: &str| BLANK.iter().any(|blank| name.contains(blank));
    let any = (fonts.faces())
        .filter(|face| !face.families.iter().any(|(name, _)| blank(name)))
        .map(|face| face.id);
    let mut found = Vec::new();
    for id in named.chain(any) {
        if missing.is_empty() {
            break;
        }
        let taken = fonts.with_face_data(id, |data, index| {
            let face = ttf_parser::Face::parse(data, index).ok()?;
            let had: Vec<char> = missing.iter().copied().filter(|c| has(&face, *c)).collect();
            // One that cannot be embedded is of no use.
            if had.is_empty() || Font::new(data.to_vec().into(), index).is_none() {
                return None;
            }
            Some((had, (data.to_vec(), index)))
        });
        if let Some((had, data)) = taken.flatten() {
            missing.retain(|c| !had.contains(c));
            found.push(data);
        }
    }
    found
}

/// A tab as spaces, and no control characters: a font has nothing to draw for them.
fn printable(line: &str) -> String {
    line.replace('\t', "    ")
        .chars()
        .filter(|c| !c.is_control())
        .collect()
}

/// `[text](address)` as "text (address)": on paper there is nothing to press.
fn linked(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    while let Some(middle) = rest.find("](") {
        let (before, after) = (&rest[..middle], &rest[middle + 2..]);
        // The address ends at the parenthesis that closes it, not at one of its own.
        let mut open = 0;
        let end = after.find(|c| {
            match c {
                '(' => open += 1,
                ')' if open == 0 => return true,
                ')' => open -= 1,
                _ => {}
            }
            false
        });
        match (before.rfind('['), end) {
            (Some(start), Some(end)) => {
                let lead = &before[..start];
                out.push_str(lead.strip_suffix('!').unwrap_or(lead));
                out.push_str(&format!("{} ({})", &before[start + 1..], &after[..end]));
                rest = &after[end + 1..];
            }
            _ => {
                out.push_str(&rest[..middle + 2]);
                rest = after;
            }
        }
    }
    out + rest
}

/// The blocks as the window shows them, cut into lines. Inline Markdown goes as plain
/// text.
fn layout(blocks: &[Block], faces: &[Faces; 3]) -> Vec<Line> {
    let mut lines = Vec::new();
    for block in blocks {
        let mut gap = GAP;
        let mut add = |text: Vec<String>, style, size, gap: &mut f32| {
            for text in text {
                lines.push(Line {
                    text,
                    style,
                    size,
                    gap: std::mem::take(gap),
                });
            }
        };
        match block {
            Block::Heading { level, text } => {
                let size = match level {
                    1 => 18.0,
                    2 => 15.0,
                    _ => 13.0,
                };
                let text = printable(&markdown::plain(text));
                let wrapped = faces[Style::Bold as usize].wrap(&text, size);
                add(wrapped, Style::Bold, size, &mut gap);
            }
            Block::Text(text) => {
                for line in text.lines() {
                    if line.trim().is_empty() {
                        gap = GAP;
                        continue;
                    }
                    // A `*` or `+` bullet would go away with the emphasis markers.
                    let item = line.trim_start();
                    let line = match item.strip_prefix("* ").or_else(|| item.strip_prefix("+ ")) {
                        Some(rest) => format!("{}- {rest}", &line[..line.len() - item.len()]),
                        None => line.to_string(),
                    };
                    let line = printable(&markdown::plain(&linked(&line)));
                    let wrapped = faces[Style::Body as usize].wrap(&line, BODY);
                    add(wrapped, Style::Body, BODY, &mut gap);
                }
            }
            Block::Code { text, .. } => {
                for line in text.lines() {
                    let cut = faces[Style::Code as usize].cut(&printable(line), CODE);
                    add(cut, Style::Code, CODE, &mut gap);
                }
            }
        }
    }
    lines
}

/// Each page's lines with the height of their baseline.
fn paginate(lines: &[Line]) -> Vec<Vec<(f32, &Line)>> {
    let mut pages = vec![Vec::new()];
    let mut y = MARGIN;
    for line in lines {
        let page = pages.last_mut().expect("never empty");
        if !page.is_empty() {
            y += line.gap;
        }
        if y + line.size * LEADING > PAGE_HEIGHT - MARGIN && !page.is_empty() {
            pages.push(Vec::new());
            y = MARGIN;
        }
        let page = pages.last_mut().expect("never empty");
        page.push((y + line.size, line));
        y += line.size * LEADING;
    }
    pages
}

/// The PDF of an answer cut into `blocks`; `title` goes in the document's properties.
/// With it, what to tell the person if some characters could not be written.
pub fn render(blocks: &[Block], title: &str) -> Result<(Vec<u8>, Option<String>), String> {
    let mut fonts = Database::new();
    fonts.load_system_fonts();
    render_with(&fonts, blocks, title)
}

/// Runs the making of a PDF: a panic in it is a notice, not a silence.
pub fn guarded(work: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    std::panic::catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| {
        Err(tr(
            "The PDF could not be made: something went wrong while writing it.",
        ))
    })
}

fn render_with(
    fonts: &Database,
    blocks: &[Block],
    title: &str,
) -> Result<(Vec<u8>, Option<String>), String> {
    let no_font = || tr("No font was found on this PC to write the PDF.");
    let data = [
        face_data(fonts, &SANS, Family::SansSerif, Weight::NORMAL),
        face_data(fonts, &SANS, Family::SansSerif, Weight::BOLD),
        face_data(fonts, &MONO, Family::Monospace, Weight::NORMAL),
    ];
    let [Some(body), Some(bold), Some(code)] = &data else {
        return Err(no_font());
    };
    let own = [
        Typeface::new(body).ok_or_else(no_font)?,
        Typeface::new(bold).ok_or_else(no_font)?,
        Typeface::new(code).ok_or_else(no_font)?,
    ];
    let mut missing: BTreeSet<char> = (blocks.iter())
        .flat_map(|block| match block {
            Block::Heading { text, .. } | Block::Text(text) | Block::Code { text, .. } => {
                text.chars()
            }
        })
        .filter(|c| !c.is_control() && !unseen(*c))
        .filter(|c| !own.iter().all(|face| has(&face.metrics, *c)))
        .collect();
    let spare = spare_data(fonts, &mut missing);
    let spare: Vec<Typeface> = spare.iter().filter_map(Typeface::new).collect();
    let faces = own.map(|own| Faces { own, spare: &spare });
    let lost = (!missing.is_empty()).then(|| {
        let mut named: Vec<String> = missing.iter().take(NAMED).map(char::to_string).collect();
        if missing.len() > NAMED {
            named.push("…".into());
        }
        let why = tr("The PDF was saved, but no font of this PC has these characters: {}");
        fill(&why, &[&named.join(" ")])
    });
    let lines = layout(blocks, &faces);
    let size = PageSettings::from_wh(PAGE_WIDTH, PAGE_HEIGHT).expect("A4 is a page size");
    let mut document = Document::new();
    document.set_metadata(Metadata::new().title(title.to_string()));
    for lines in paginate(&lines) {
        let mut page = document.start_page_with(size.clone());
        let mut surface = page.surface();
        for (baseline, line) in lines {
            if line.text.trim().is_empty() {
                continue;
            }
            // Indentation is drawn as a shift: not every reader keeps leading spaces.
            let face = &faces[line.style as usize];
            let text = line.text.trim_start();
            let indent = &line.text[..line.text.len() - text.len()];
            let mut x = MARGIN + face.width(indent, line.size);
            for (typeface, run) in face.runs(text) {
                surface.draw_text(
                    Point::from_xy(x, baseline),
                    typeface.font.clone(),
                    line.size,
                    run,
                    false,
                    TextDirection::Auto,
                );
                x += typeface.width(run, line.size);
            }
        }
        surface.finish();
        page.finish();
    }
    document
        .finish()
        .map(|bytes| (bytes, lost))
        .map_err(|_| tr("The PDF could not be made with the fonts of this PC."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markdown::blocks;
    use pdf_extract::{MediaBox, OutputDev, OutputError, Transform};

    /// The text and the number of pages of a PDF, read back.
    fn read_back(bytes: &[u8]) -> (String, usize) {
        let text = pdf_extract::extract_text_from_mem(bytes).expect("the PDF reads");
        let document = pdf_extract::Document::load_mem(bytes).expect("the PDF loads");
        (text, document.get_pages().len())
    }

    /// The letters only: where lines break is not what these tests are about.
    fn letters(text: &str) -> String {
        text.chars().filter(|c| !c.is_whitespace()).collect()
    }

    /// Where each character of a PDF is drawn.
    #[derive(Default)]
    struct Positions(Vec<(f64, f64)>);

    impl OutputDev for Positions {
        fn begin_page(
            &mut self,
            _: u32,
            _: &MediaBox,
            _: Option<(f64, f64, f64, f64)>,
        ) -> Result<(), OutputError> {
            Ok(())
        }
        fn end_page(&mut self) -> Result<(), OutputError> {
            Ok(())
        }
        fn output_character(
            &mut self,
            trm: &Transform,
            _: f64,
            _: f64,
            _: f64,
            _: &str,
        ) -> Result<(), OutputError> {
            self.0.push((trm.m31, trm.m32));
            Ok(())
        }
        fn begin_word(&mut self) -> Result<(), OutputError> {
            Ok(())
        }
        fn end_word(&mut self) -> Result<(), OutputError> {
            Ok(())
        }
        fn end_line(&mut self) -> Result<(), OutputError> {
            Ok(())
        }
    }

    /// The number of lines drawn, after checking that nothing leaves the margins.
    fn drawn_lines(bytes: &[u8]) -> usize {
        let document = pdf_extract::Document::load_mem(bytes).expect("the PDF loads");
        let mut positions = Positions::default();
        pdf_extract::output_doc(&document, &mut positions).expect("the PDF reads");
        let mut heights = Vec::new();
        for (x, y) in positions.0 {
            assert!((56.0..=f64::from(PAGE_WIDTH - MARGIN)).contains(&x), "{x}");
            heights.push(y.round() as i64);
        }
        heights.sort_unstable();
        heights.dedup();
        heights.len()
    }

    #[test]
    fn the_pdf_holds_the_text_of_the_answer() {
        let answer = "# Informe anual\n\nEl **año** que viene será más largo.\n\n\
                      - uno\n- dos\n\n```rust\nfn main() {\n\tprintln!();\n}\n```";
        let (bytes, lost) = render(&blocks(answer), "chat").unwrap();
        assert_eq!(lost, None);
        assert!(bytes.starts_with(b"%PDF-"));
        let (text, pages) = read_back(&bytes);
        assert_eq!(pages, 1);
        for wanted in [
            "Informe anual",
            "El año que viene será más largo.",
            "- uno",
            "fn main() {",
            "println!();",
        ] {
            assert!(
                letters(&text).contains(&letters(wanted)),
                "{wanted:?} in {text:?}"
            );
        }
        assert!(!text.contains("**"), "{text:?}");
    }

    #[test]
    fn a_long_answer_takes_several_pages() {
        let answer = (0..150)
            .map(|n| format!("Paragraph number {n}."))
            .collect::<Vec<_>>()
            .join("\n\n");
        let (text, pages) = read_back(&render(&blocks(&answer), "chat").unwrap().0);
        assert!(pages > 2, "{pages}");
        assert!(letters(&text).contains(&letters("Paragraph number 149.")));
    }

    #[test]
    fn a_long_line_of_code_is_wrapped_not_cut() {
        let line = format!("let x = \"{}END\";", "abcdefghij".repeat(40));
        let answer = format!("```\n{line}\n```");
        let (bytes, _) = render(&blocks(&answer), "chat").unwrap();
        let (text, _) = read_back(&bytes);
        assert!(letters(&text).contains(&letters(&line)), "{text:?}");
        assert!(drawn_lines(&bytes) > 3);
    }

    #[test]
    fn a_long_paragraph_is_wrapped_by_words() {
        let paragraph = "palabra ".repeat(100);
        let (bytes, _) = render(&blocks(&paragraph), "chat").unwrap();
        let (text, _) = read_back(&bytes);
        assert_eq!(text.matches("palabra").count(), 100, "{text:?}");
        assert!(drawn_lines(&bytes) > 3);
    }

    #[test]
    fn a_character_no_font_has_does_not_stop_the_pdf() {
        let (bytes, lost) = render(&blocks("Hola 🙂 \u{10ffff} adiós"), "chat").unwrap();
        let (text, _) = read_back(&bytes);
        assert!(text.contains("Hola") && text.contains("adiós"), "{text:?}");
        let lost = lost.expect("it is said");
        assert!(lost.contains('\u{10ffff}') && !lost.contains('H'), "{lost}");
    }

    #[test]
    fn a_line_goes_the_way_of_its_first_letter() {
        assert!(right_to_left("1. مرحبا 👋 بالعالم"));
        assert!(right_to_left("// שלום world"));
        assert!(!right_to_left("Hola مرحبا"));
        assert!(!right_to_left("👋 123"));
    }

    #[test]
    fn the_stretches_of_a_line_from_right_to_left_are_turned_round() {
        let mut fonts = Database::new();
        fonts.load_system_fonts();
        let data = face_data(&fonts, &SANS, Family::SansSerif, Weight::NORMAL).unwrap();
        let mut missing = BTreeSet::from(['你', 'م']);
        let spare = spare_data(&fonts, &mut missing);
        let spare: Vec<Typeface> = spare.iter().filter_map(Typeface::new).collect();
        let own = Typeface::new(&data).unwrap();
        let faces = Faces { own, spare: &spare };
        let said =
            |text| -> Vec<&str> { faces.runs(text).into_iter().map(|(_, run)| run).collect() };
        assert_eq!(said("hola").concat(), "hola");
        // Without a font for both on this PC there is nothing to turn round.
        if missing.is_empty() {
            assert_eq!(said("hola 你 a"), ["hola ", "你 ", "a"]);
            assert_eq!(said("م 你 م"), ["م", "你 ", "م "]);
        }
    }

    #[test]
    fn what_the_font_lacks_is_written_with_another_or_said() {
        let mut fonts = Database::new();
        fonts.load_system_fonts();
        let mut missing = BTreeSet::from(['你', '好']);
        spare_data(&fonts, &mut missing);
        let (bytes, lost) = render(&blocks("Hola 你好 adiós"), "chat").unwrap();
        let (text, _) = read_back(&bytes);
        assert_eq!(lost.is_none(), missing.is_empty(), "{lost:?}");
        assert_eq!(
            letters(&text).contains("Hola你好adiós"),
            missing.is_empty(),
            "{text:?}"
        );
    }

    #[test]
    fn a_panic_while_writing_is_said() {
        let why = guarded(|| panic!("a font the library cannot take")).unwrap_err();
        assert!(why.contains("PDF"), "{why}");
        assert_eq!(guarded(|| Err("no".into())), Err("no".to_string()));
    }

    #[test]
    fn a_link_shows_its_text_and_address() {
        assert_eq!(
            linked("see [the page](https://a.example/x_(1)) and ![a cat](cat.png) [1] (no)"),
            "see the page (https://a.example/x_(1)) and a cat (cat.png) [1] (no)"
        );
        assert_eq!(linked("[half](open"), "[half](open");
    }

    #[test]
    fn without_a_font_nothing_is_made() {
        let none = Database::new();
        let why = render_with(&none, &blocks("hi"), "chat").unwrap_err();
        assert!(!why.is_empty());
    }
}
