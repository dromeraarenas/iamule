//! Interface language: the gettext catalogues in `lang/` (the same files Slint
//! bundles) read for the texts Rust puts on screen. The source language is
//! English, so a text with no translation shows as its own msgid. Rust texts
//! live under the `rust` context; Slint's have none.

use std::collections::HashMap;
use std::fmt::Display;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

include!(concat!(env!("OUT_DIR"), "/catalogues.rs"));

const SOURCE_LANGUAGE: &str = "en";
/// The `msgctxt` of the texts Rust shows (Slint's have none).
#[doc(hidden)]
pub const RUST_CONTEXT: &str = "rust";

/// One parsed `.po`: `(context, msgid)` to its msgstr forms.
struct Catalogue {
    code: &'static str,
    /// The messages of the `rust` context, by msgid (the Slint ones are Slint's).
    entries: HashMap<String, Vec<String>>,
    /// The decimal separator of the language.
    decimal: String,
    /// `plural=n > 1` languages (French) differ from the `n != 1` default.
    plural_from_two: bool,
}

impl Catalogue {
    fn find(&self, msgid: &str, form: usize) -> Option<&str> {
        self.entries
            .get(msgid)?
            .get(form)
            .map(String::as_str)
            .filter(|text| !text.is_empty())
    }

    fn plural_form(&self, n: u64) -> usize {
        let plural = if self.plural_from_two { n > 1 } else { n != 1 };
        usize::from(plural)
    }
}

fn catalogues() -> &'static [Catalogue] {
    static ALL: OnceLock<Vec<Catalogue>> = OnceLock::new();
    ALL.get_or_init(|| {
        CATALOGUES
            .iter()
            .map(|(code, text)| parse_po(code, text))
            .collect()
    })
}

fn index_of(code: &str) -> Option<usize> {
    catalogues().iter().position(|c| c.code == code)
}

fn catalogue(code: &str) -> Option<&'static Catalogue> {
    index_of(code).map(|i| &catalogues()[i])
}

/// The language in use: an index into the catalogues. Unit tests run in Spanish
/// (the language the tests' strings are written in).
static CURRENT: AtomicUsize = AtomicUsize::new(usize::MAX);

fn current_catalogue() -> Option<&'static Catalogue> {
    let mut index = CURRENT.load(Ordering::Relaxed);
    if index == usize::MAX {
        let default = if cfg!(test) { "es" } else { SOURCE_LANGUAGE };
        index = index_of(default)?;
    }
    catalogues().get(index)
}

/// The code of the language in use.
pub fn current() -> &'static str {
    current_catalogue().map_or(SOURCE_LANGUAGE, |c| c.code)
}

/// Switches the language (Rust texts and the bundled Slint ones). An unknown
/// code is ignored.
pub fn select(code: &str) {
    let Some(index) = index_of(code) else { return };
    CURRENT.store(index, Ordering::Relaxed);
    let _ = slint::select_bundled_translation(catalogues()[index].code);
}

/// Whether the app has a catalogue for `code`.
pub fn has_language(code: &str) -> bool {
    index_of(code).is_some()
}

/// Sets the language from the saved choice, `IAMULE_LANG` (`env`) and the system, as
/// [`resolve`] says, and returns its code.
pub fn apply(saved: &str, env: Option<&str>) -> &'static str {
    let code = resolve(saved, env, system_language().as_deref());
    select(code);
    code
}

/// The languages the app has, as `(code, own name)`, in code order.
pub fn languages() -> Vec<(&'static str, String)> {
    catalogues()
        .iter()
        .map(|c| (c.code, tr_in(c.code, "language-name")))
        .collect()
}

/// Which language to use. First that names a language we have wins:
/// the `IAMULE_LANG` variable, the saved choice, the system language; else English.
pub fn resolve(saved: &str, env: Option<&str>, system: Option<&str>) -> &'static str {
    [env, Some(saved), system]
        .into_iter()
        .flatten()
        .find_map(known)
        .unwrap_or(SOURCE_LANGUAGE)
}

/// `es`, `es-MX`, `es_MX.UTF-8` -> the catalogue code `es`; `system`, empty and
/// strangers -> `None`.
fn known(text: &str) -> Option<&'static str> {
    let language: String = text
        .trim()
        .chars()
        .take_while(char::is_ascii_alphabetic)
        .collect::<String>()
        .to_ascii_lowercase();
    index_of(&language).map(|i| catalogues()[i].code)
}

/// The language of the system, as the OS reports it (`es-ES`).
pub fn system_language() -> Option<String> {
    sys_locale::get_locale()
}

/// The text for `msgid` in the language in use.
pub fn tr(msgid: &str) -> String {
    translate(current_catalogue(), msgid)
}

/// Whether the catalogue of `code` has a translation of the Rust text `msgid`.
#[doc(hidden)]
pub fn has_message(code: &str, msgid: &str) -> bool {
    catalogue(code).is_some_and(|c| c.find(msgid, 0).is_some())
}

/// The text for `msgid` in a given language.
pub fn tr_in(code: &str, msgid: &str) -> String {
    translate(catalogue(code), msgid)
}

fn translate(catalogue: Option<&Catalogue>, msgid: &str) -> String {
    catalogue
        .and_then(|c| c.find(msgid, 0))
        .unwrap_or(msgid)
        .to_string()
}

/// The singular or plural text for `n`, with `{}` replaced by `n`.
pub fn tr_n(one: &str, many: &str, n: u64) -> String {
    let catalogue = current_catalogue();
    let form = catalogue.map_or(usize::from(n != 1), |c| c.plural_form(n));
    let text = catalogue
        .and_then(|c| c.find(one, form))
        .unwrap_or(if n == 1 { one } else { many });
    fill(text, &[&n])
}

/// Replaces each `{}` of `text` with the next of `args` (none left: nothing).
pub fn fill(text: &str, args: &[&dyn Display]) -> String {
    let mut parts = text.split("{}");
    let mut out = parts.next().unwrap_or_default().to_string();
    let mut args = args.iter();
    for part in parts {
        if let Some(arg) = args.next() {
            out.push_str(&arg.to_string());
        }
        out.push_str(part);
    }
    out
}

/// A number with the decimal separator of the language in use.
pub fn decimal(value: f64, digits: usize) -> String {
    with_separator(current_catalogue(), value, digits)
}

/// A number with the decimal separator of a given language.
pub fn decimal_in(code: &str, value: f64, digits: usize) -> String {
    with_separator(catalogue(code), value, digits)
}

fn with_separator(catalogue: Option<&Catalogue>, value: f64, digits: usize) -> String {
    let number = format!("{value:.digits$}");
    match catalogue {
        Some(c) => number.replace('.', &c.decimal),
        None => number,
    }
}

/// One message of a `.po`. Public only so the tests of the catalogues can check them.
#[doc(hidden)]
#[derive(Debug, Default, Clone, PartialEq)]
pub struct PoEntry {
    pub context: String,
    pub msgid: String,
    pub plural: Option<String>,
    /// `msgstr` or `msgstr[n]`, in order.
    pub forms: Vec<String>,
    /// Marked `#, fuzzy`: a guess nobody checked.
    pub fuzzy: bool,
}

/// Reads a `.po`: `msgctxt`, `msgid`, `msgid_plural`, `msgstr` / `msgstr[n]`,
/// multi-line strings and the usual escapes. Comments are skipped, `fuzzy` flags kept.
#[doc(hidden)]
pub fn read_po(text: &str) -> Vec<PoEntry> {
    #[derive(Clone, Copy)]
    enum Field {
        Context,
        Id,
        Plural,
        Str(usize),
    }

    let mut entries = Vec::new();
    let mut entry = PoEntry::default();
    let mut field = Field::Id;
    // The flag comes before the message it is about: kept until that one starts.
    let mut fuzzy = false;
    for line in text.lines().map(str::trim) {
        if line.starts_with("#,") && line.contains("fuzzy") {
            fuzzy = true;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, rest) = match line.split_once(' ') {
            Some((key, rest)) if !line.starts_with('"') => (key, rest),
            _ => ("", line),
        };
        let value = unquote(rest);
        match key {
            "msgctxt" | "msgid" => {
                // A new message starts when its first line comes after a msgstr.
                if !entry.forms.is_empty() {
                    entries.push(std::mem::take(&mut entry));
                }
                if entry.context.is_empty() && entry.msgid.is_empty() {
                    entry.fuzzy = std::mem::take(&mut fuzzy);
                }
                if key == "msgctxt" {
                    field = Field::Context;
                    entry.context = value;
                } else {
                    field = Field::Id;
                    entry.msgid = value;
                }
            }
            "msgid_plural" => {
                field = Field::Plural;
                entry.plural = Some(value);
            }
            "" => match field {
                Field::Context => entry.context.push_str(&value),
                Field::Id => entry.msgid.push_str(&value),
                Field::Plural => entry
                    .plural
                    .get_or_insert_with(String::new)
                    .push_str(&value),
                Field::Str(n) => entry.forms[n].push_str(&value),
            },
            _ => {
                let Some(n) = key.strip_prefix("msgstr") else {
                    continue;
                };
                let n = n.trim_matches(['[', ']']).parse().unwrap_or(0);
                if entry.forms.len() <= n {
                    entry.forms.resize(n + 1, String::new());
                }
                entry.forms[n] = value;
                field = Field::Str(n);
            }
        }
    }
    if !entry.forms.is_empty() {
        entries.push(entry);
    }
    entries
}

fn parse_po(code: &'static str, text: &str) -> Catalogue {
    let mut header = String::new();
    let mut entries = HashMap::new();
    for entry in read_po(text) {
        if entry.msgid.is_empty() && entry.context.is_empty() {
            header = entry.forms.concat();
        } else if entry.context == RUST_CONTEXT {
            entries.insert(entry.msgid, entry.forms);
        }
    }
    let decimal = entries
        .get("decimal-separator")
        .and_then(|forms| forms.first())
        .filter(|text| !text.is_empty())
        .cloned()
        .unwrap_or_else(|| ".".into());
    Catalogue {
        code,
        entries,
        decimal,
        plural_from_two: {
            let header = header.replace(' ', "");
            header.contains("plural=n>1") || header.contains("plural=(n>1)")
        },
    }
}

/// The text between the quotes of a `.po` string line, unescaped.
fn unquote(text: &str) -> String {
    let text = text.trim();
    let inner = text.strip_prefix('"').unwrap_or(text);
    let inner = inner.strip_suffix('"').unwrap_or(inner);
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_prefers_env_then_saved_then_system_then_english() {
        assert_eq!(resolve("es", Some("en"), Some("es-ES")), "en");
        assert_eq!(resolve("en", None, Some("es-ES")), "en");
        assert_eq!(resolve("system", None, Some("es-ES")), "es");
        assert_eq!(resolve("system", None, Some("es_MX.UTF-8")), "es");
        assert_eq!(resolve("system", None, Some("pt-BR")), "en");
        assert_eq!(resolve("system", None, Some("")), "en");
        assert_eq!(resolve("system", None, None), "en");
        // A corrupt saved choice or a stray variable falls through to the next.
        assert_eq!(resolve("\u{1}\u{fffd}zz", None, Some("es-ES")), "es");
        assert_eq!(resolve("system", Some("xx"), Some("es")), "es");
    }

    #[test]
    fn an_untranslated_msgid_falls_back_to_the_source_text() {
        assert_eq!(tr("No such text anywhere"), "No such text anywhere");
        assert_eq!(
            tr_in("es", "No such text anywhere"),
            "No such text anywhere"
        );
        assert_eq!(tr_in("zz", "language-name"), "language-name");
        assert_eq!(tr_n("{} nothing", "{} nothings", 3), "3 nothings");
    }

    #[test]
    fn plurals_follow_the_language() {
        let po = "msgctxt \"rust\"\nmsgid \"{} request\"\nmsgid_plural \"{} requests\"\n\
                  msgstr[0] \"{} petición\"\nmsgstr[1] \"{} peticiones\"\n";
        let catalogue = parse_po("es", po);
        assert_eq!(
            catalogue.find("{} request", catalogue.plural_form(1)),
            Some("{} petición")
        );
        assert_eq!(
            catalogue.find("{} request", catalogue.plural_form(3)),
            Some("{} peticiones")
        );
        assert_eq!(catalogue.plural_form(0), 1);
        let french = parse_po(
            "fr",
            "msgid \"\"\nmsgstr \"Plural-Forms: nplurals=2; plural=n > 1;\\n\"\n",
        );
        assert_eq!(french.plural_form(0), 0);
        assert_eq!(french.plural_form(2), 1);
        assert_eq!(fill("{} of {}", &[&1, &"two"]), "1 of two");
    }

    #[test]
    fn decimals_use_the_separator_of_the_language() {
        assert_eq!(decimal_in("es", 1.5, 1), "1,5");
        assert_eq!(decimal_in("en", 1.5, 1), "1.5");
        assert_eq!(decimal_in("en", 2.0, 0), "2");
    }

    #[test]
    fn po_parser_reads_context_escapes_and_multiline_strings() {
        let po = "# comment\n#, fuzzy\nmsgctxt \"rust\"\nmsgid \"a\\\"b\"\nmsgstr \"\"\n\"line one\\n\"\n\"two\\ttab\"\n\n\
                  msgid \"plain\"\nmsgstr \"sin contexto\"\n";
        let catalogue = parse_po("es", po);
        assert_eq!(catalogue.find("a\"b", 0), Some("line one\ntwo\ttab"));
        // Only the `rust` context is readable from Rust; the other is Slint's.
        assert_eq!(catalogue.find("plain", 0), None);
    }

    #[test]
    fn a_fuzzy_flag_marks_the_message_after_it() {
        let po = "msgid \"a\"\nmsgstr \"x\"\n\n#, fuzzy\nmsgid \"b\"\nmsgstr \"y\"\n\nmsgid \"c\"\nmsgstr \"z\"\n";
        let fuzzy: Vec<_> = read_po(po).into_iter().map(|e| e.fuzzy).collect();
        assert_eq!(fuzzy, [false, true, false]);
    }

    #[test]
    fn the_catalogues_name_their_languages() {
        let languages = languages();
        assert!(languages.contains(&("en", "English".to_string())));
        assert!(languages.contains(&("es", "Español".to_string())));
    }
}
