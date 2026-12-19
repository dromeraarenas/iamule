//! Drafts looked up in the conversation itself (prompt lookup decoding): when
//! its last few tokens appeared before, what followed them then is proposed
//! now. It runs no model, so it drafts for any target (with a small draft
//! model, GLM's MTP layer or nothing), and checked like any draft it leaves
//! the text as it was. The run proposed grows while it keeps being right (an
//! answer copying from its prompt: code being edited, a quote) and starts
//! short again after a miss, so a wrong guess costs a few rows of one call.

use crate::generate::CHECKED_MAX;

/// The shortest run of last tokens looked for: shorter ones match by chance.
const LOOKUP_NGRAM_MIN: usize = 3;
/// The longest run of last tokens looked for; the longest match wins.
const LOOKUP_NGRAM_MAX: usize = 5;
/// Tokens proposed the first time, and again after a miss.
const LOOKUP_FIRST: usize = 4;
/// The most tokens proposed per call: a check stays row by row.
pub const LOOKUP_MAX: usize = CHECKED_MAX;

/// What followed, where it last appeared before, the longest run of
/// `LOOKUP_NGRAM_MAX` down to `LOOKUP_NGRAM_MIN` tokens that ends `tokens`: at
/// most `max` tokens, none if no such run appeared before.
fn continuation(tokens: &[u32], max: usize) -> &[u32] {
    if max == 0 || tokens.len() < LOOKUP_NGRAM_MIN {
        return &[];
    }
    // One pass back over where an earlier run could end (`end`, exclusive):
    // the first end found with the longest match is the latest one.
    let (mut best, mut from) = (LOOKUP_NGRAM_MIN - 1, 0);
    // Later ends cannot reach `LOOKUP_NGRAM_MIN` matches.
    for end in (LOOKUP_NGRAM_MIN..=tokens.len() - LOOKUP_NGRAM_MIN).rev() {
        // The earlier run must end before the current suffix begins: in a run
        // of repeated tokens, matching inside the suffix itself would propose
        // only its last token, however long the block grew.
        let matched = (1..=LOOKUP_NGRAM_MAX.min(end).min(tokens.len() - end))
            .take_while(|&i| tokens[end - i] == tokens[tokens.len() - i])
            .count();
        if matched > best {
            (best, from) = (matched, end);
            if best == LOOKUP_NGRAM_MAX {
                break;
            }
        }
    }
    if best < LOOKUP_NGRAM_MIN {
        return &[];
    }
    &tokens[from..(from + max).min(tokens.len())]
}

/// The lookup of one turn: how long a run it proposes now.
#[derive(Debug, Clone)]
pub struct Lookup {
    max: usize,
    block: usize,
}

impl Lookup {
    /// Proposing at most `max` tokens per call (0: never; at most [`LOOKUP_MAX`]).
    pub fn new(max: usize) -> Self {
        let max = max.min(LOOKUP_MAX);
        Self {
            max,
            block: LOOKUP_FIRST.min(max),
        }
    }

    /// The run it proposes to follow `tokens` (the prompt and what the target
    /// confirmed), at most `room` tokens; empty if there is none.
    pub fn propose<'a>(&self, tokens: &'a [u32], room: usize) -> &'a [u32] {
        continuation(tokens, self.block.min(room))
    }

    /// The target accepted `accepted` of the `proposed` tokens it proposed
    /// last: all of them doubles the next run (up to its most), a miss starts
    /// it short again.
    pub fn checked(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        self.block = if accepted >= proposed {
            (self.block * 2).min(self.max)
        } else {
            LOOKUP_FIRST.min(self.max)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::ROWWISE_MAX;

    #[test]
    fn what_followed_the_last_tokens_before_is_proposed() {
        // [1, 2, 3] ends the tokens and appeared at 0: what followed it then.
        assert_eq!(continuation(&[1, 2, 3, 4, 5, 1, 2, 3], 15), [4, 5, 1, 2, 3]);
    }

    #[test]
    fn a_run_of_repeated_tokens_proposes_a_real_suffix() {
        // Six and eight equal tokens: an overlapping match would propose only
        // the last token, so a long block would shrink to one row.
        assert_eq!(
            continuation(&[1, 2, 3, 4, 5, 9, 9, 9, 9, 9, 9], 15),
            [9, 9, 9]
        );
        assert_eq!(
            continuation(&[1, 2, 3, 4, 5, 9, 9, 9, 9, 9, 9, 9, 9], 15),
            [9, 9, 9, 9]
        );
    }

    #[test]
    fn at_most_max_tokens_are_proposed() {
        assert_eq!(continuation(&[1, 2, 3, 4, 5, 1, 2, 3], 2), [4, 5]);
        assert!(continuation(&[1, 2, 3, 4, 5, 1, 2, 3], 0).is_empty());
    }

    #[test]
    fn the_latest_occurrence_is_followed() {
        assert_eq!(
            continuation(&[1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3], 15),
            [8, 1, 2, 3]
        );
    }

    #[test]
    fn the_longest_match_wins() {
        // [9, 1, 2, 3] appeared at 0; [1, 2, 3] alone, later at 6.
        let tokens = [9, 1, 2, 3, 7, 5, 1, 2, 3, 8, 9, 1, 2, 3];
        assert_eq!(continuation(&tokens, 15), [7, 5, 1, 2, 3, 8, 9, 1, 2, 3]);
    }

    #[test]
    fn runs_shorter_than_the_minimum_are_not_looked_for() {
        // [1, 2] appeared before, [9, 1, 2] did not.
        assert!(continuation(&[1, 2, 9, 1, 2], 15).is_empty());
    }

    #[test]
    fn nothing_to_look_up_in_too_few_tokens() {
        assert!(continuation(&[], 15).is_empty());
        assert!(continuation(&[1, 2, 3], 15).is_empty());
    }

    #[test]
    fn the_run_grows_while_right_and_starts_short_after_a_miss() {
        let mut look = Lookup::new(LOOKUP_MAX);
        assert_eq!(look.block, LOOKUP_FIRST);
        look.checked(4, 4);
        assert_eq!(look.block, 8);
        look.checked(8, 8);
        assert_eq!(look.block, LOOKUP_MAX);
        look.checked(15, 15);
        assert_eq!(look.block, LOOKUP_MAX);
        look.checked(15, 3);
        assert_eq!(look.block, LOOKUP_FIRST);
        // Nothing proposed: nothing learned.
        look.checked(0, 0);
        assert_eq!(look.block, LOOKUP_FIRST);
        // A shorter run than the block, all of it right, still grows it.
        look.checked(2, 2);
        assert_eq!(look.block, 8);
    }

    #[test]
    fn a_lookup_proposes_within_its_block_and_the_room_left() {
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3];
        let look = Lookup::new(LOOKUP_MAX);
        assert_eq!(look.propose(&tokens, 15), [4, 5, 6, 7]);
        assert_eq!(look.propose(&tokens, 2), [4, 5]);
        assert!(Lookup::new(0).propose(&tokens, 15).is_empty());
        let mut small = Lookup::new(2);
        assert_eq!(small.propose(&tokens, 15), [4, 5]);
        small.checked(2, 2);
        assert_eq!(small.block, 2);
    }

    #[test]
    fn the_longest_run_keeps_a_check_row_by_row() {
        assert_eq!(LOOKUP_MAX + 1, ROWWISE_MAX);
        let mut look = Lookup::new(99);
        for _ in 0..5 {
            look.checked(look.block, look.block);
        }
        assert_eq!(look.block, LOOKUP_MAX);
    }
}
