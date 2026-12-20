//! The Markdown of the model's answers, ready to draw.
//!
//! Slint draws bold, italics, strikethrough, inline code, links and lists
//! (`StyledText`), but not headings, quotes, tables, images, rules or HTML: it refuses
//! the whole text if one of them shows up. So the answer is cut into blocks here:
//! headings and code blocks are drawn by their own elements, and the rest goes to
//! `StyledText` after escaping what Slint does not take. No window code here.

use slint::StyledText;

/// A piece of an answer, to draw as one element.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    /// Paragraphs and lists, still as Markdown (see [`styled`]).
    Text(String),
    Heading {
        level: u8,
        text: String,
    },
    Code {
        lang: String,
        text: String,
    },
}

/// The fence that opens a code block: its character and what follows it.
fn fence(line: &str) -> Option<(char, &str)> {
    let line = line.trim_start();
    let c = ["```", "~~~"]
        .into_iter()
        .find(|fence| line.starts_with(fence))?
        .chars()
        .next()?;
    let rest = line.trim_start_matches(c);
    // A backtick fence with another backtick on its line is inline code, not a fence.
    (c != '`' || !rest.contains('`')).then_some((c, rest))
}

/// `(level, text)` of an ATX heading (`## Title ##`); `#hashtag` and `#` alone are not.
fn heading(line: &str) -> Option<(u8, &str)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    let rest = line[hashes..].strip_prefix(' ')?;
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = rest.trim();
    // Closing hashes count only after a space: `## C#` is the title "C#".
    let unclosed = rest.trim_end_matches('#');
    let text = if unclosed.is_empty() || unclosed.ends_with(' ') {
        unclosed.trim_end()
    } else {
        rest
    };
    (!text.is_empty()).then_some((hashes as u8, text))
}

/// A horizontal rule or a setext underline: nothing to draw.
fn is_rule(line: &str) -> bool {
    let line = line.trim();
    let same = |c: char| line.chars().all(|x| x == c);
    (!line.is_empty() && same('=')) || (line.len() >= 3 && ['-', '*', '_'].into_iter().any(same))
}

/// Cuts an answer into blocks. Tolerates what a streaming answer looks like half
/// written: an open code block runs to the end.
pub fn blocks(source: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut text: Vec<&str> = Vec::new();
    let mut code: Option<(char, String, Vec<&str>)> = None;
    let flush = |text: &mut Vec<&str>, blocks: &mut Vec<Block>| {
        let joined = text.join("\n");
        text.clear();
        if !joined.trim().is_empty() {
            blocks.push(Block::Text(joined.trim().to_string()));
        }
    };
    let close = |code: (char, String, Vec<&str>), blocks: &mut Vec<Block>| {
        let (_, lang, lines) = code;
        let body = lines.join("\n");
        if !body.trim().is_empty() {
            blocks.push(Block::Code {
                lang,
                text: body.trim_end().to_string(),
            });
        }
    };
    for line in source.lines() {
        if let Some((open, _, lines)) = code.as_mut() {
            if fence(line).is_some_and(|(c, rest)| c == *open && rest.trim().is_empty()) {
                close(code.take().expect("inside a code block"), &mut blocks);
            } else {
                lines.push(line);
            }
        } else if let Some((c, rest)) = fence(line) {
            flush(&mut text, &mut blocks);
            code = Some((c, rest.trim().to_string(), Vec::new()));
        } else if let Some((level, title)) = heading(line) {
            flush(&mut text, &mut blocks);
            blocks.push(Block::Heading {
                level,
                text: title.to_string(),
            });
        } else if !is_rule(line) {
            text.push(line);
        }
    }
    match code {
        Some(open) => close(open, &mut blocks),
        None => flush(&mut text, &mut blocks),
    }
    blocks
}

/// What `StyledText` would refuse, escaped so it shows as written.
fn escaped(markdown: &str) -> String {
    let mut out = String::with_capacity(markdown.len());
    for line in markdown.split_inclusive('\n') {
        let body = line.trim_start();
        if body.starts_with('>') {
            out.push_str(&line[..line.len() - body.len()]);
            out.push('\\');
            out.push_str(body);
        } else {
            out.push_str(line);
        }
    }
    escape_outside_code(&out)
}

/// Escapes `<` and `![` except inside backticks, where a backslash would show.
fn escape_outside_code(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (at, part) in text.split('`').enumerate() {
        if at > 0 {
            out.push('`');
        }
        if at % 2 == 0 {
            out.push_str(&part.replace('<', "\\<").replace("![", "\\!["));
        } else {
            out.push_str(part);
        }
    }
    out
}

/// The Markdown as styled text; if Slint still refuses it, as plain text. Never empty
/// for a text that has something in it.
pub fn styled(markdown: &str) -> StyledText {
    StyledText::from_markdown(&escaped(markdown))
        .unwrap_or_else(|_| StyledText::from_plain_text(&plain(markdown)))
}

/// The text without its inline markers (`**`, `__`, `*`, `_`, `` ` ``, `~~`). A `_` or
/// `*` between two letters or digits (`snake_case`) is part of the word.
pub fn plain(markdown: &str) -> String {
    let chars: Vec<char> = markdown.chars().collect();
    let word = |at: Option<&char>| at.is_some_and(|c| c.is_alphanumeric());
    let mut out = String::with_capacity(markdown.len());
    let mut at = 0;
    while at < chars.len() {
        let c = chars[at];
        let next = chars.get(at + 1);
        let inside_word = at > 0 && word(chars.get(at - 1)) && word(next);
        match c {
            '~' if next == Some(&'~') => at += 1,
            '`' => {}
            '*' | '_' if !inside_word => {}
            _ => out.push(c),
        }
        at += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(lang: &str, text: &str) -> Block {
        Block::Code {
            lang: lang.into(),
            text: text.into(),
        }
    }

    #[test]
    fn headings_code_and_text_come_as_separate_blocks() {
        let source = "# Title\nSome **bold** text\n- one\n- two\n```rust\nfn main() {}\n```\nafter";
        assert_eq!(
            blocks(source),
            [
                Block::Heading {
                    level: 1,
                    text: "Title".into()
                },
                Block::Text("Some **bold** text\n- one\n- two".into()),
                code("rust", "fn main() {}"),
                Block::Text("after".into()),
            ]
        );
    }

    #[test]
    fn a_code_block_still_being_written_runs_to_the_end() {
        assert_eq!(
            blocks("```\nlet a = 1;\nlet b"),
            [code("", "let a = 1;\nlet b")]
        );
        assert_eq!(
            blocks("text\n```rust"),
            [Block::Text("text".into())],
            "nothing in it yet"
        );
    }

    #[test]
    fn markers_inside_a_code_block_are_left_alone() {
        assert_eq!(
            blocks("```\n# not a heading\n**x**\n```"),
            [code("", "# not a heading\n**x**")]
        );
        assert_eq!(
            blocks("~~~\n```\n~~~"),
            [code("", "```")],
            "another fence is text"
        );
    }

    #[test]
    fn heading_levels_closing_hashes_and_non_headings() {
        assert_eq!(
            blocks("### Three ###"),
            [Block::Heading {
                level: 3,
                text: "Three".into()
            }]
        );
        for text in ["#hashtag", "#", "####### seven"] {
            assert_eq!(blocks(text), [Block::Text(text.into())], "{text}");
        }
    }

    #[test]
    fn a_hash_that_ends_the_title_is_part_of_it() {
        for (source, title) in [("## C#", "C#"), ("# F# y C#", "F# y C#"), ("# C# ##", "C#")] {
            assert_eq!(
                blocks(source),
                [Block::Heading {
                    level: source.bytes().take_while(|&b| b == b'#').count() as u8,
                    text: title.into()
                }],
                "{source}"
            );
        }
    }

    #[test]
    fn a_backtick_fence_with_more_backticks_on_its_line_is_text() {
        assert_eq!(
            blocks(
                "```código``` y más
sigue"
            ),
            [Block::Text(
                "```código``` y más
sigue"
                    .into()
            )]
        );
    }

    #[test]
    fn inline_code_keeps_its_angle_brackets() {
        for source in ["`Vec<T>`", "`#include <stdio.h>` y `a![b]`"] {
            assert_eq!(styled(source), StyledText::from_markdown(source).unwrap());
        }
        assert_eq!(escaped("a <b> `c<d>`"), "a \\<b> `c<d>`");
    }

    #[test]
    fn rules_and_setext_underlines_are_dropped() {
        assert_eq!(blocks("a\n---\nb\n===\n***"), [Block::Text("a\nb".into())]);
        assert_eq!(
            blocks("- item\n* item"),
            [Block::Text("- item\n* item".into())]
        );
    }

    #[test]
    fn blank_input_and_blank_blocks_give_nothing() {
        assert!(blocks("").is_empty());
        assert!(blocks("\n\n").is_empty());
    }

    #[test]
    fn what_slint_cannot_draw_falls_back_to_readable_text() {
        // None of these may come out empty or panic.
        for source in [
            "a <br> b",
            "> quoted",
            "![img](x.png)",
            "| a | b |\n|---|---|",
            "**never closed",
            "<font color=\"zzz\">x</font>",
        ] {
            assert_ne!(styled(source), StyledText::default(), "{source}");
        }
    }

    #[test]
    fn bold_text_is_parsed_not_shown_with_its_markers() {
        assert_ne!(styled("**a**"), StyledText::from_plain_text("**a**"));
    }

    #[test]
    fn plain_drops_the_inline_markers() {
        assert_eq!(plain("**a** _b_ `c` ~~d~~"), "a b c d");
        assert_eq!(plain("snake_case"), "snake_case");
    }
}
