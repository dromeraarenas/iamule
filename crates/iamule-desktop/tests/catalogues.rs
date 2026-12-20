//! The catalogues in `lang/` against the texts in the code: every text the window can
//! say is translated in every language, and nothing is left over. Adding a language is
//! adding a `.po`; this is what it has to pass.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use iamule_desktop::i18n::{CATALOGUES, PoEntry, RUST_CONTEXT, read_po};

fn crate_file(path: &str) -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()
}

fn files_in(dir: &str, extension: &str) -> Vec<(String, String)> {
    let mut found: Vec<_> = fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join(dir))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == extension))
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name, fs::read_to_string(path).unwrap())
        })
        .collect();
    found.sort();
    found
}

/// The string literal that starts at `text` (which begins with `"`), unescaped, and
/// what comes after it.
fn literal(text: &str) -> Option<(String, &str)> {
    let mut chars = text.strip_prefix('"')?.char_indices();
    let mut out = String::new();
    while let Some((at, c)) = chars.next() {
        match c {
            '"' => return Some((out, &text[at + 2..])),
            '\\' => match chars.next()?.1 {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

/// What follows each `call(` in `source` that is a whole word (not `str(`, `.str(`...).
fn after_calls<'a>(source: &'a str, call: &str) -> Vec<&'a str> {
    let needle = format!("{call}(");
    source
        .match_indices(&needle)
        .filter(|(at, _)| {
            !source[..*at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
        })
        .map(|(at, _)| source[at + needle.len()..].trim_start())
        .collect()
}

/// `(context, msgid, plural)` of every `@tr(...)` of a Slint file. The context is
/// empty: the catalogues carry no component names.
fn slint_messages(source: &str) -> Vec<(String, Option<String>)> {
    source
        .match_indices("@tr(")
        .filter_map(|(at, _)| {
            let (id, rest) = literal(source[at + 4..].trim_start())?;
            let plural = rest
                .trim_start()
                .strip_prefix('|')
                .and_then(|rest| literal(rest.trim_start()))
                .map(|(plural, _)| plural);
            Some((id, plural))
        })
        .collect()
}

/// The `tr("...")` and `tr_n("...", "...", n)` of the code that is not a test.
fn rust_messages(source: &str) -> Vec<(String, Option<String>)> {
    let source = source.split("#[cfg(test)]").next().unwrap();
    let mut found = Vec::new();
    for rest in after_calls(source, "tr") {
        if let Some((id, _)) = literal(rest) {
            found.push((id, None));
        }
    }
    for rest in after_calls(source, "tr_n") {
        let Some((one, rest)) = literal(rest) else {
            continue;
        };
        if let Some((many, _)) = literal(rest.trim_start_matches(',').trim_start()) {
            found.push((one, Some(many)));
        }
    }
    found
}

/// Every message the code asks for: `(context, msgid, plural)`.
fn used_messages() -> BTreeSet<(String, String, Option<String>)> {
    let mut used = BTreeSet::new();
    for (_, source) in files_in("ui", "slint") {
        for (id, plural) in slint_messages(&source) {
            used.insert((String::new(), id, plural));
        }
    }
    for (name, source) in files_in("src", "rs") {
        if name == "i18n.rs" {
            continue;
        }
        for (id, plural) in rust_messages(&source) {
            used.insert((RUST_CONTEXT.to_string(), id, plural));
        }
    }
    used
}

fn catalogue(code: &str) -> Vec<PoEntry> {
    let (_, text) = CATALOGUES.iter().find(|(c, _)| *c == code).unwrap();
    read_po(text)
}

fn placeholders(text: &str) -> usize {
    text.matches("{}").count() + text.matches("{n}").count()
}

#[test]
fn the_catalogues_are_english_and_spanish_at_least() {
    let codes: Vec<_> = CATALOGUES.iter().map(|(code, _)| *code).collect();
    assert!(codes.contains(&"en") && codes.contains(&"es"), "{codes:?}");
}

#[test]
fn every_tr_string_is_translated_in_every_language() {
    let used = used_messages();
    assert!(used.len() > 200, "the scan found only {} texts", used.len());
    let mut problems = Vec::new();
    for (code, _) in CATALOGUES {
        let entries = catalogue(code);
        for (context, id, plural) in &used {
            let entry = entries
                .iter()
                .find(|e| e.context == *context && e.msgid == *id);
            let wanted_forms = if plural.is_some() { 2 } else { 1 };
            match entry {
                None => problems.push(format!("{code}: missing {context:?} {id:?}")),
                Some(e) if e.plural != *plural => {
                    problems.push(format!("{code}: plural of {id:?} differs: {:?}", e.plural))
                }
                Some(e) if e.forms.len() < wanted_forms || e.forms.iter().any(String::is_empty) => {
                    problems.push(format!("{code}: untranslated {id:?}"))
                }
                Some(_) => {}
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn no_catalogue_has_stale_or_fuzzy_entries() {
    let used = used_messages();
    // The names of the language itself are read by code, not through a `tr`.
    let by_code = ["language-name", "decimal-separator"];
    // Messages that reach `tr` through a variable (a table of failures): found as
    // plain string literals in the source.
    let sources: String = files_in("src", "rs").into_iter().map(|(_, s)| s).collect();
    let mut problems = Vec::new();
    for (code, _) in CATALOGUES {
        for entry in catalogue(code) {
            if entry.msgid.is_empty() {
                continue;
            }
            if entry.fuzzy {
                problems.push(format!("{code}: fuzzy {:?}", entry.msgid));
            }
            let known = used
                .iter()
                .any(|(c, id, _)| *c == entry.context && *id == entry.msgid);
            let quoted = format!("{:?}", entry.msgid);
            let by_literal = entry.context == RUST_CONTEXT && sources.contains(&quoted);
            if !known && !by_literal && !by_code.contains(&entry.msgid.as_str()) {
                problems.push(format!("{code}: stale {:?}", entry.msgid));
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn placeholders_match_between_msgid_and_msgstr() {
    let mut problems = Vec::new();
    for (code, _) in CATALOGUES {
        for entry in catalogue(code) {
            for (form, text) in entry.forms.iter().enumerate() {
                // Plural forms may say the number in words ("one request"), so only
                // the singular is held to the msgid's count when there is a plural.
                let wanted = if entry.plural.is_some() && form == 1 {
                    placeholders(entry.plural.as_deref().unwrap())
                } else {
                    placeholders(&entry.msgid)
                };
                let singular_in_words = entry.plural.is_some() && form == 0;
                if !text.is_empty() && !singular_in_words && placeholders(text) != wanted {
                    problems.push(format!("{code}: {:?} -> {text:?}", entry.msgid));
                }
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn the_template_lists_every_message_of_the_catalogues() {
    let template = read_po(&crate_file("lang/iamule-desktop.pot"));
    let keys = |entries: &[PoEntry]| -> BTreeSet<(String, String)> {
        entries
            .iter()
            .map(|e| (e.context.clone(), e.msgid.clone()))
            .collect()
    };
    let template = keys(&template);
    for (code, _) in CATALOGUES {
        assert_eq!(keys(&catalogue(code)), template, "{code} vs the template");
    }
}

#[test]
fn the_scanner_reads_the_calls_it_looks_for() {
    assert_eq!(
        slint_messages(r#"text: @tr("A {}", x); t: @tr("{n} a" | "{n} as" % n);"#),
        [
            ("A {}".to_string(), None),
            ("{n} a".to_string(), Some("{n} as".to_string()))
        ]
    );
    assert_eq!(
        rust_messages(r#"let a = tr("Hi \"you\""); b = tr_n("{} x", "{} xs", n); c = str("no");"#),
        [
            ("Hi \"you\"".to_string(), None),
            ("{} x".to_string(), Some("{} xs".to_string()))
        ]
    );
}
