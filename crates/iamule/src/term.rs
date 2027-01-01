//! What the terminal can show: whether there is one, colour, width, language and the mule.
//! Output that is not a terminal is read by scripts and programs: [`stdout`] and
//! [`stderr`] say `None` then, and whoever asks writes what it always wrote.

use std::io::IsTerminal;

/// Narrower than this, or of unknown width, the drawings are left out.
const ART_COLUMNS: usize = 80;

pub type Rgb = [u8; 3];
pub const BLUE: Rgb = [0x4f, 0x8c, 0xff];
pub const CYAN: Rgb = [0x9d, 0xf3, 0xff];
pub const GREY: Rgb = [0x8b, 0x90, 0xa0];
pub const GREEN: Rgb = [0x4a, 0xde, 0x80];
pub const AMBER: Rgb = [0xff, 0xcb, 0x57];
pub const RED: Rgb = [0xfb, 0x71, 0x85];
const TRACK: Rgb = [0x2a, 0x2e, 0x38];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Es,
    En,
}

impl Lang {
    pub fn pick<'a>(self, es: &'a str, en: &'a str) -> &'a str {
        match self {
            Self::Es => es,
            Self::En => en,
        }
    }

    /// A number as written in this language.
    pub fn number(self, number: String) -> String {
        match self {
            Self::Es => number.replace('.', ","),
            Self::En => number,
        }
    }
}

/// Spanish when the locale in force (`LC_ALL`, `LC_MESSAGES`, `LANG`) is Spanish;
/// `system` when none of them is set, as usual on Windows.
fn language(var: &dyn Fn(&str) -> Option<String>, system: Lang) -> Lang {
    let locale = ["LC_ALL", "LC_MESSAGES", "LANG"]
        .into_iter()
        .find_map(|name| var(name).filter(|value| !value.is_empty()));
    match locale {
        Some(locale) if locale.starts_with("es") => Lang::Es,
        Some(_) => Lang::En,
        None => system,
    }
}

/// The language of the texts shown to a person.
pub fn lang() -> Lang {
    language(&|name| std::env::var(name).ok(), system_lang())
}

fn system_lang() -> Lang {
    match sys_locale::get_locale() {
        Some(locale) if locale.starts_with("es") => Lang::Es,
        _ => Lang::En,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
    Full,
    /// The 256 colour palette, for a terminal without 24-bit colour.
    Indexed,
}

/// The colour the environment allows.
fn depth(var: &dyn Fn(&str) -> Option<String>) -> Option<Depth> {
    let no_color = var("NO_COLOR").is_some_and(|value| !value.is_empty());
    if no_color || var("TERM").as_deref() == Some("dumb") {
        None
    } else if cfg!(windows)
        || var("COLORTERM").is_some_and(|depth| depth == "truecolor" || depth == "24bit")
    {
        Some(Depth::Full)
    } else {
        // A terminal that does not say it has more, as that of macOS.
        Some(Depth::Indexed)
    }
}

/// A terminal a person reads.
#[derive(Debug, Clone, Copy)]
pub struct Term {
    /// `None` writes plain text: no escape sequence at all.
    pub colour: Option<Depth>,
    pub width: Option<u16>,
    pub lang: Lang,
}

/// `console` says whether the terminal takes ANSI sequences, and its width.
fn detect(
    terminal: bool,
    var: &dyn Fn(&str) -> Option<String>,
    console: impl FnOnce() -> (bool, Option<u16>),
    lang: Lang,
) -> Option<Term> {
    if !terminal {
        return None;
    }
    let (ansi, width) = console();
    Some(Term {
        colour: depth(var).filter(|_| ansi),
        width,
        lang,
    })
}

pub fn stdout() -> Option<Term> {
    let var = |name: &str| std::env::var(name).ok();
    let terminal = std::io::stdout().is_terminal();
    detect(terminal, &var, || console(false), lang())
}

pub fn stderr() -> Option<Term> {
    let var = |name: &str| std::env::var(name).ok();
    let terminal = std::io::stderr().is_terminal();
    detect(terminal, &var, || console(true), lang())
}

/// Whether what is asked or warned of on stderr is read by a person in Spanish.
pub fn spanish() -> bool {
    stderr().is_some_and(|term| term.lang == Lang::Es)
}

/// Turns ANSI sequences on, which a Windows console does not take by itself.
#[cfg(windows)]
fn console(stderr: bool) -> (bool, Option<u16>) {
    use windows::Win32::System::Console::{
        CONSOLE_MODE, CONSOLE_SCREEN_BUFFER_INFO, ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        GetConsoleMode, GetConsoleScreenBufferInfo, GetStdHandle, STD_ERROR_HANDLE,
        STD_OUTPUT_HANDLE, SetConsoleMode,
    };

    let stream = if stderr {
        STD_ERROR_HANDLE
    } else {
        STD_OUTPUT_HANDLE
    };
    // SAFETY: the handle is this process's own and the pointers are to locals.
    unsafe {
        let Ok(handle) = GetStdHandle(stream) else {
            return (false, None);
        };
        let mut mode = CONSOLE_MODE(0);
        let ansi = GetConsoleMode(handle, &mut mode).is_ok()
            && SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING).is_ok();
        let mut info = CONSOLE_SCREEN_BUFFER_INFO::default();
        let width = GetConsoleScreenBufferInfo(handle, &mut info)
            .ok()
            .and_then(|()| u16::try_from(info.srWindow.Right - info.srWindow.Left + 1).ok());
        (ansi, width)
    }
}

#[cfg(unix)]
fn console(stderr: bool) -> (bool, Option<u16>) {
    let stream = if stderr {
        libc::STDERR_FILENO
    } else {
        libc::STDOUT_FILENO
    };
    // SAFETY: `size` is the structure this request fills.
    let width = unsafe {
        let mut size: libc::winsize = std::mem::zeroed();
        let read = libc::ioctl(stream, libc::TIOCGWINSZ, &mut size) == 0;
        (read && size.ws_col > 0).then_some(size.ws_col)
    };
    (true, width)
}

/// The sequence that picks `rgb` for the text (`layer` 38) or behind it (48).
fn escape(depth: Depth, layer: u8, [r, g, b]: Rgb) -> String {
    match depth {
        Depth::Full => format!("\x1b[{layer};2;{r};{g};{b}m"),
        Depth::Indexed => {
            let step = |v: u8| (u16::from(v) * 5 + 127) / 255;
            let index = 16 + 36 * step(r) + 6 * step(g) + step(b);
            format!("\x1b[{layer};5;{index}m")
        }
    }
}

const RESET: &str = "\x1b[0m";

/// The columns `line` takes: its characters without the colour sequences.
fn columns(line: &str) -> usize {
    let mut in_escape = false;
    line.chars()
        .filter(|&c| {
            let shown = !in_escape && c != '\x1b';
            in_escape = (in_escape && c != 'm') || c == '\x1b';
            shown
        })
        .count()
}

impl Term {
    pub fn paint(&self, rgb: Rgb, text: &str) -> String {
        match self.colour {
            Some(depth) => format!("{}{text}{RESET}", escape(depth, 38, rgb)),
            None => text.into(),
        }
    }

    /// Bold in the terminal's own colour, readable on light and dark backgrounds.
    pub fn strong(&self, text: &str) -> String {
        match self.colour {
            Some(_) => format!("\x1b[1m{text}{RESET}"),
            None => text.into(),
        }
    }

    /// A bar of `cells`, those `filled` in `rgb`. Without colour the empty ones are dots.
    pub fn bar(&self, cells: usize, filled: impl Fn(usize) -> bool, rgb: Rgb) -> String {
        (0..cells)
            .map(|cell| match (filled(cell), self.colour) {
                (true, _) => self.paint(rgb, "━"),
                (false, Some(_)) => self.paint(TRACK, "━"),
                (false, None) => "·".into(),
            })
            .collect()
    }

    /// `lines` with the drawing `art` on their left, the first line `top` rows down.
    /// Without colour, or where both do not fit, the lines alone.
    pub fn beside(&self, art: &[&str], lines: &[String], top: usize) -> String {
        let art_columns = art.first().map_or(0, |row| row.len());
        let longest = lines.iter().map(|line| columns(line)).max().unwrap_or(0);
        let needed = (2 + art_columns + 3 + longest).max(ART_COLUMNS);
        let fits = self.width.is_some_and(|width| usize::from(width) >= needed);
        let Some(depth) = self.colour.filter(|_| fits) else {
            return lines
                .iter()
                .map(|line| match line.as_str() {
                    "" => "\n".into(),
                    line => format!("  {line}\n"),
                })
                .collect();
        };
        let drawn = draw(art, depth);
        let blank = " ".repeat(art_columns);
        (0..drawn.len().max(lines.len() + top))
            .map(|row| {
                let picture = drawn.get(row).unwrap_or(&blank);
                let text = row
                    .checked_sub(top)
                    .and_then(|i| lines.get(i))
                    .map_or("", String::as_str);
                format!("  {picture}   {text}\n")
            })
            .collect()
    }
}

/// Two rows of pixels per line of text, with half blocks.
fn draw(art: &[&str], depth: Depth) -> Vec<String> {
    let colour = |pixel: u8| (pixel != b'.').then(|| PALETTE[usize::from(pixel - b'a')]);
    art.chunks(2)
        .map(|rows| {
            let top = rows[0].as_bytes();
            let bottom = rows.get(1).map_or(&[][..], |row| row.as_bytes());
            (0..top.len())
                .map(|x| {
                    let above = colour(top[x]);
                    let below = bottom.get(x).and_then(|&pixel| colour(pixel));
                    match (above, below) {
                        (None, None) => " ".into(),
                        (Some(a), Some(b)) => {
                            format!("{}{}▀{RESET}", escape(depth, 38, a), escape(depth, 48, b))
                        }
                        (Some(a), None) => format!("{}▀{RESET}", escape(depth, 38, a)),
                        (None, Some(b)) => format!("{}▄{RESET}", escape(depth, 38, b)),
                    }
                })
                .collect()
        })
        .collect()
}

/// The colours of the drawings, by the letter that stands for each (`a` first).
const PALETTE: [Rgb; 12] = [
    [16, 40, 96],
    [32, 96, 232],
    [72, 136, 248],
    [120, 168, 248],
    [136, 72, 40],
    [152, 240, 248],
    [168, 200, 248],
    [184, 104, 48],
    [208, 136, 192],
    [224, 152, 80],
    [248, 224, 168],
    [248, 248, 248],
];

/// The mule, a letter per pixel; `.` lets the background through.
pub const MULE: &[&str] = &[
    "..................................",
    ".....................bb...........",
    "..............cc.....bb...........",
    "..............ccc...bcbb..........",
    "..............cbcc..bccb..........",
    "..............cbbc.bcccb..........",
    "..............cbbc.bccbb..........",
    "..............cbbc.bccb...........",
    "..............cbbaaaccb...........",
    "..............ccaaaaacb...........",
    "..............acaaaaaccc..........",
    ".............aaccccccbccc.........",
    "............aaacccccbllbc.........",
    "............aacccccclaalcc........",
    "...........aaacccccclaaabggg......",
    "...........aaaccccccbllbggggg.....",
    "...........aaacccccccccgggglgg....",
    "..........aaaaccccciiccggggggg....",
    "..........aaaaccccciiccggggggg....",
    "..........aaaaccccccccccggagg.....",
    "..........cecccccccccccc.g........",
    ".......ccdeeccccccccc.............",
    "......cdddeeccccccccc.............",
    ".....cddhhhhhhcccccccc............",
    "....bccchhhhhhhccccccc............",
    "...bbcccjhhhhhjccccccc............",
    "...b.cccjjkkjjjccfcccc............",
    "...a.cccjjjjjjjccccccc............",
    "..aa..bccjjjjjcccccccb............",
    "..aa..cccbbbbbbbbbccc.............",
    "..aa..cccbbbbbbbbbcccc............",
    "..a...ccc.bbbbbbb..ccc............",
    ".....ccc...bbbbbb..ccc............",
    ".....acc...bbbbb....ca............",
    ".....aaa...aaaaaa...aaa...........",
    "...............a..................",
];

/// The mule's head.
pub const HEAD: &[&str] = &[
    "....................",
    "...c......b.........",
    "...cc....bbb........",
    "..cccc..bbcb........",
    "..cbbc..bccb........",
    "..cbbc..bccb........",
    "..cbbbcbcccb........",
    "..cbbbcbccbb........",
    "...cbaaaacb.........",
    "...caaaaacc.........",
    "..aaccaaaacc........",
    ".aaccccccblbc.......",
    ".aacccccllalcc......",
    "aaaccccclaaabcc.....",
    "aaacccccblaaggggg...",
    "aaaccccccblbggglgg..",
    "aaccccccicccgggggg..",
    "aaccccciiiccgggggg..",
    "aaccccccccccgaggg...",
    "ccccccccccccgggg....",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&str, &str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn the_locale_in_force_picks_the_language() {
        let locale = |pairs: &[(&str, &str)], system| language(&env(pairs), system);
        assert_eq!(locale(&[("LANG", "es_ES.UTF-8")], Lang::En), Lang::Es);
        assert_eq!(locale(&[("LANG", "en_US.UTF-8")], Lang::Es), Lang::En);
        assert_eq!(locale(&[], Lang::En), Lang::En);
        assert_eq!(locale(&[], Lang::Es), Lang::Es);
        assert_eq!(
            locale(&[("LC_ALL", "C"), ("LANG", "es_ES.UTF-8")], Lang::En),
            Lang::En
        );
        assert_eq!(
            locale(
                &[("LC_ALL", ""), ("LC_MESSAGES", "es_MX"), ("LANG", "en_US")],
                Lang::En
            ),
            Lang::Es
        );
    }

    #[test]
    fn what_is_not_a_terminal_is_left_as_it_was() {
        let never = || panic!("the console is not even looked at");
        assert!(detect(false, &env(&[]), never, Lang::En).is_none());
    }

    #[test]
    fn colour_needs_a_console_that_takes_it_and_an_environment_that_wants_it() {
        let colour = |pairs: &[(&str, &str)], ansi| {
            detect(true, &env(pairs), || (ansi, None), Lang::En)
                .unwrap()
                .colour
        };
        let full = ("COLORTERM", "truecolor");
        assert_eq!(colour(&[full], true), Some(Depth::Full));
        assert_eq!(colour(&[full, ("NO_COLOR", "")], true), Some(Depth::Full));
        assert_eq!(colour(&[("NO_COLOR", "1")], true), None);
        assert_eq!(colour(&[("TERM", "dumb")], true), None);
        assert_eq!(colour(&[], false), None);
        // Windows' console has them all; elsewhere the terminal says so.
        let unsaid = if cfg!(windows) {
            Depth::Full
        } else {
            Depth::Indexed
        };
        assert_eq!(colour(&[], true), Some(unsaid));
    }

    #[test]
    fn plain_text_carries_no_escape_sequence() {
        let plain = Term {
            colour: None,
            width: Some(120),
            lang: Lang::En,
        };
        let text = format!(
            "{}{}{}",
            plain.paint(BLUE, "a"),
            plain.strong("b"),
            plain.bar(4, |i| i < 2, GREEN)
        );
        assert_eq!(text, "ab━━··");
        assert_eq!(plain.beside(MULE, &["x".into(), "".into()], 0), "  x\n\n");
    }

    #[test]
    fn the_drawings_are_left_out_of_a_narrow_window() {
        let term = |width| Term {
            colour: Some(Depth::Full),
            width,
            lang: Lang::En,
        };
        let lines = [term(None).paint(BLUE, "hello")];
        for narrow in [None, Some(79)] {
            let text = term(narrow).beside(MULE, &lines, 3);
            assert_eq!(text, format!("  {}\n", lines[0]));
        }
        let text = term(Some(80)).beside(MULE, &lines, 3);
        assert_eq!(text.lines().count(), MULE.len() / 2);
        assert!(text.contains('▀'));
        assert!(text.lines().all(|line| columns(line) <= 80), "{text}");
        assert!(text.lines().nth(3).unwrap().ends_with(&lines[0]));
    }

    #[test]
    fn the_drawings_are_well_formed() {
        for art in [MULE, HEAD] {
            assert_eq!(art.len() % 2, 0);
            for row in art {
                assert_eq!(row.len(), art[0].len());
                assert!(
                    row.bytes()
                        .all(|b| b == b'.' || usize::from(b.wrapping_sub(b'a')) < PALETTE.len())
                );
            }
        }
    }
}
