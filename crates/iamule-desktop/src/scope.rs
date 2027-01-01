//! Who may receive the person's questions: what the API says of each level, the
//! choice made in the window and what it says about both. Plain data, no window.

use std::time::Instant;

use iamule_control::Level;
use serde::Deserialize;

use crate::chat::Closed;
use crate::i18n::{fill, tr};
use crate::view::short_peer;

/// The levels, in the order the chat offers them.
const LEVELS: [Level; 3] = [Level::ThisPc, Level::MyPcs, Level::Network];

/// The `own_scope` of `GET /api/status`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct OwnScope {
    pub level: String,
    pub coverage: Coverages,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Coverages {
    pub this_pc: Coverage,
    pub my_pcs: Coverage,
    pub network: Coverage,
}

/// What a level lets a question reach now.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Coverage {
    /// The models the PCs it allows hold whole that Auto may take.
    pub models: Vec<String>,
    /// Those that only who chooses them gets.
    pub by_hand: Vec<String>,
    /// Those of all of them that read pictures.
    pub vision: Vec<String>,
    /// Why none can be asked at all, if so.
    pub cause: Option<String>,
}

impl Coverage {
    /// The models the PCs hold whole, whoever chooses them.
    pub fn held(&self) -> impl Iterator<Item = &String> {
        self.models.iter().chain(&self.by_hand)
    }
}

impl OwnScope {
    pub fn level(&self) -> Option<Level> {
        Level::parse(&self.level)
    }

    pub fn coverage(&self, level: Level) -> &Coverage {
        match level {
            Level::ThisPc => &self.coverage.this_pc,
            Level::MyPcs => &self.coverage.my_pcs,
            Level::Network => &self.coverage.network,
        }
    }
}

/// `GET /api/own-peers`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct OwnPeers {
    /// This PC's code; `None` while IAMule is not running on it.
    pub me: Option<String>,
    pub groups: Vec<OwnGroup>,
}

impl OwnPeers {
    /// The PCs of every group, each once.
    pub fn computers(&self) -> Vec<OwnPeer> {
        let mut seen: Vec<OwnPeer> = Vec::new();
        for pc in self.groups.iter().flat_map(|group| &group.peers) {
            if !seen.iter().any(|other| other.id == pc.id) {
                seen.push(pc.clone());
            }
        }
        seen
    }

    /// Whether no PC is in a group that is on: the questions can go to this one alone.
    pub fn none_on(&self) -> bool {
        !(self.groups.iter()).any(|group| group.on && !group.peers.is_empty())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct OwnGroup {
    pub id: u64,
    /// Empty for the one a list without groups is read as.
    pub name: String,
    pub on: bool,
    pub peers: Vec<OwnPeer>,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct OwnPeer {
    pub id: String,
    pub name: String,
    pub connected: bool,
    /// It said it does not have this PC on its own list.
    pub unlisted: bool,
}

impl OwnPeer {
    /// What the window calls it: its name, or the end of its code.
    pub fn shown(&self) -> String {
        match self.name.is_empty() {
            true => short_peer(&self.id),
            false => self.name.clone(),
        }
    }
}

pub fn index_of(level: Level) -> i32 {
    let at = LEVELS.iter().position(|&listed| listed == level);
    at.map_or(-1, |at| at as i32)
}

pub fn level_at(index: i32) -> Option<Level> {
    usize::try_from(index)
        .ok()
        .and_then(|index| LEVELS.get(index).copied())
}

/// Whether `level` keeps questions among chosen PCs.
pub fn closed(level: Option<Level>) -> bool {
    level.is_some_and(|level| level != Level::Network)
}

fn level_name(level: Level) -> String {
    match level {
        Level::ThisPc => tr("Only this PC"),
        Level::MyPcs => tr("Only my groups"),
        Level::Network => tr("The whole network"),
    }
}

/// The level of the window: the one saved, or the one just chosen while it is
/// being saved.
#[derive(Debug, Default)]
pub struct Choice {
    /// `None` while the API has not said one (or is older than this app).
    saved: Option<Level>,
    pending: Option<Level>,
    /// The number of the last choice, and the highest one the API has answered.
    chosen: u64,
    answered: u64,
    /// The level of the last choice and why it was not saved, until another is made
    /// or a status says it was.
    failed: Option<(Level, String)>,
    /// When the API last answered a save: a status asked before is stale.
    confirmed: Option<Instant>,
    notice: String,
}

impl Choice {
    pub fn shown(&self) -> Option<Level> {
        self.pending.or(self.saved)
    }

    /// Why the last choice was not saved; empty if it was.
    pub fn notice(&self) -> &str {
        &self.notice
    }

    /// The level a status asked at `asked` says.
    pub fn read(&mut self, level: Option<Level>, asked: Instant) {
        if self.confirmed.is_none_or(|at| asked >= at) {
            self.saved = level;
            // It was saved and only the answer was lost.
            if self.failed.as_ref().is_some_and(|f| Some(f.0) == level) {
                self.failed = None;
                self.notice.clear();
            }
            self.say_not_saved();
        }
    }

    /// The person chose `level`: the number to save it with, `None` if there is
    /// nothing to save.
    pub fn choose(&mut self, level: Level) -> Option<u64> {
        let shown = self.shown()?;
        // After a save that failed, the same level may be asked for again.
        if shown == level && self.failed.is_none() {
            return None;
        }
        self.pending = Some(level);
        self.failed = None;
        self.notice.clear();
        self.chosen += 1;
        Some(self.chosen)
    }

    /// The API answered the save number `number`, of `level`. Only the answer to
    /// the last one ends the wait. If that one failed, the narrower of what was
    /// chosen and what was saved holds until a status says which it is.
    pub fn done(&mut self, number: u64, level: Level, result: Result<(), &str>, now: Instant) {
        let late = number < self.answered;
        self.answered = self.answered.max(number);
        self.confirmed = Some(now);
        let narrower = self.saved.map_or(level, |saved| saved.min(level));
        if late {
            // Older than one already answered: it only counts if that one failed,
            // and then it may only narrow.
            if result.is_ok() && self.failed.is_some() {
                self.saved = Some(narrower);
                self.say_not_saved();
            }
        } else if number < self.chosen {
            if result.is_ok() {
                self.saved = Some(level);
            }
        } else {
            self.pending = None;
            match result {
                Ok(()) => self.saved = Some(level),
                Err(why) => {
                    self.saved = Some(narrower);
                    self.failed = Some((level, why.to_string()));
                    self.say_not_saved();
                }
            }
        }
    }

    fn say_not_saved(&mut self) {
        if let Some(((_, why), saved)) = self.failed.as_ref().zip(self.saved) {
            self.notice = fill(
                &tr("Not saved: {} Your questions still go to: {}."),
                &[why, &level_name(saved)],
            );
        }
    }
}

/// What to say before a question is sent when the PCs `level` allows may not
/// answer it; empty for nothing. `model` is the one fixed in the chat, as id and
/// name (`None` is Auto); `loads_here`: this PC is to load it; `pictured`: the
/// question carries pictures.
pub fn warning(
    scope: &OwnScope,
    level: Level,
    model: Option<(&str, &str)>,
    loads_here: bool,
    pictured: bool,
) -> String {
    if level == Level::Network {
        return String::new();
    }
    let coverage = scope.coverage(level);
    match coverage.cause.as_deref() {
        Some(iamule_control::EMPTY_LIST_CAUSE) => {
            return tr(
                "No computer is in a group that is on: add one or turn a group on in Settings, or turn off “Only my groups”.",
            );
        }
        Some(iamule_control::NO_NODE_CAUSE) => {
            return tr("Start IAMule on this computer to use this option.");
        }
        _ => {}
    }
    let here = level == Level::ThisPc;
    match model {
        _ if loads_here => String::new(),
        Some((id, name)) if !coverage.held().any(|m| m == id) => fill(
            &match here {
                true => tr(
                    "This PC does not have the whole of {} ready, so it may not be able to answer.",
                ),
                false => tr(
                    "Your computers do not have the whole of {} ready between them, so they may not be able to answer.",
                ),
            },
            &[&name],
        ),
        None if coverage.models.is_empty() => match here {
            true => {
                tr("This PC does not have any whole model ready, so it may not be able to answer.")
            }
            false => tr(
                "Your computers do not have any whole model ready, so they may not be able to answer.",
            ),
        },
        Some((id, name)) if pictured && !coverage.vision.iter().any(|m| m == id) => fill(
            &match here {
                true => tr(
                    "This PC has {} ready but cannot read pictures with it, so it may not be able to answer.",
                ),
                false => tr(
                    "Your computers have {} ready but cannot read pictures with it, so they may not be able to answer.",
                ),
            },
            &[&name],
        ),
        None if pictured && coverage.vision.is_empty() => match here {
            true => {
                tr("No model this PC has ready can read pictures, so it may not be able to answer.")
            }
            false => tr(
                "No model your computers have ready can read pictures, so they may not be able to answer.",
            ),
        },
        _ => String::new(),
    }
}

/// Whether a refusal for `cause` may go away by itself while IAMule starts or
/// loads a model.
pub fn may_pass(cause: &str) -> bool {
    matches!(
        cause,
        iamule_control::NO_NODE_CAUSE
            | iamule_control::NOT_COVERED_CAUSE
            | iamule_control::UNREACHABLE_CAUSE
    )
}

/// A question no allowed PC answered, in the person's words. `names`: the listed
/// PCs, as code and name.
pub fn refused(closed: &Closed, names: &[(String, String)]) -> String {
    match closed.cause.as_str() {
        iamule_control::NO_NODE_CAUSE => {
            tr("IAMule is not running on this computer. Start it and try again.")
        }
        iamule_control::EMPTY_LIST_CAUSE => tr(
            "No computer is in a group that is on. Add one or turn a group on in Settings, under “Privacy”, or turn off “Only my groups”.",
        ),
        iamule_control::NOT_LISTED_CAUSE => {
            let named = |id: &String| {
                let listed = names.iter().find(|(code, _)| code == id);
                listed.map_or_else(|| short_peer(id), |(_, name)| name.clone())
            };
            let who: Vec<String> = closed.peers.iter().map(named).collect();
            let who = match who.is_empty() {
                true => tr("The other computer"),
                false => who.join(", "),
            };
            fill(
                &tr(
                    "{} does not have this computer in any of its groups. Add it again in Settings, “Privacy”, with a new code from it.",
                ),
                &[&who],
            )
        }
        iamule_control::NOT_COVERED_CAUSE => tr(
            "The computers allowed do not have the whole model between them. Turn on more of them, choose a smaller model, or change who can answer you in Settings.",
        ),
        iamule_control::UNREACHABLE_CAUSE => tr(
            "None of the computers allowed could answer. Check that they are on, connected and have the same version of IAMule, and try again.",
        ),
        iamule_control::LOCAL_API_CAUSE => tr(
            "IAMule on this computer was started in a way that uses the whole network. Turn off the limit in Settings, or start it normally.",
        ),
        _ => tr(
            "The computers allowed could not answer. Try again, or change who can answer you in Settings.",
        ),
    }
}

/// Why the API did not save the level or change the list, in the person's words.
pub fn order_refusal(status: u16, code: Option<&str>) -> String {
    match code {
        Some(iamule_control::BAD_ID_CODE) => {
            tr("That is not a computer’s code. Copy it whole from the other computer.")
        }
        Some(iamule_control::OWN_ID_CODE) => {
            tr("That is the code of this computer. Paste the one of the other computer.")
        }
        Some(iamule_control::INVITE_OVER_CODE) => {
            tr("That code is no longer valid. Copy a new one on the other computer.")
        }
        Some(iamule_control::PC_UNREACHABLE_CODE) => tr(
            "The other computer was not found. Check that it is on, with IAMule open and up to date, and try again.",
        ),
        Some(iamule_control::DUPLICATE_CODE) => tr("That computer is already in the group."),
        Some(iamule_control::FULL_CODE) => tr("No more computers fit in your groups."),
        Some(iamule_control::BAD_NAME_CODE) => tr("That name is empty or too long."),
        Some(iamule_control::NO_NODE_CODE) => tr("Start IAMule on this computer first."),
        Some(iamule_control::NO_GROUP_CODE) => tr("That group no longer exists."),
        Some(iamule_control::MANY_GROUPS_CODE) => tr("No more groups fit."),
        Some(iamule_control::LIST_FILE_CODE) => tr("The groups could not be read or written."),
        Some(iamule_control::UNKNOWN_SCOPE_CODE) => {
            tr("IAMule on this computer does not know that option. Update it.")
        }
        _ if status == 404 => tr("That computer was no longer in the group."),
        _ => tr("IAMule could not do it."),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn scope(models: &[&str], cause: Option<&str>) -> OwnScope {
        let coverage = Coverage {
            models: models.iter().map(|m| m.to_string()).collect(),
            by_hand: Vec::new(),
            vision: Vec::new(),
            cause: cause.map(str::to_string),
        };
        OwnScope {
            level: "my_pcs".into(),
            coverage: Coverages {
                this_pc: coverage.clone(),
                my_pcs: coverage,
                network: Coverage::default(),
            },
        }
    }

    #[test]
    fn a_choice_that_is_not_saved_goes_back_and_says_so() {
        let mut choice = Choice::default();
        assert!(
            choice.choose(Level::ThisPc).is_none(),
            "the API has said no level"
        );
        let start = Instant::now();
        choice.read(Some(Level::Network), start);
        let number = choice.choose(Level::MyPcs).unwrap();
        assert_eq!(choice.shown(), Some(Level::MyPcs));
        choice.done(number, Level::MyPcs, Err("boom."), start);
        // The narrower of the two, until a status says which was saved.
        assert_eq!(choice.shown(), Some(Level::MyPcs));
        choice.read(Some(Level::Network), start);
        assert_eq!(choice.shown(), Some(Level::Network));
        assert!(
            choice.notice().contains("Toda la red"),
            "{}",
            choice.notice()
        );
        assert!(choice.choose(Level::ThisPc).is_some());
        assert_eq!(choice.notice(), "");
    }

    #[test]
    fn a_status_asked_before_the_save_does_not_undo_it() {
        let mut choice = Choice::default();
        let start = Instant::now();
        choice.read(Some(Level::Network), start);
        let number = choice.choose(Level::ThisPc).unwrap();
        choice.done(
            number,
            Level::ThisPc,
            Ok(()),
            start + Duration::from_secs(2),
        );
        choice.read(Some(Level::Network), start + Duration::from_secs(1));
        assert_eq!(choice.shown(), Some(Level::ThisPc));
        choice.read(Some(Level::MyPcs), start + Duration::from_secs(3));
        assert_eq!(choice.shown(), Some(Level::MyPcs));
    }

    /// A window saved on the whole network where "this PC", "network" and "this PC"
    /// were pressed in a row, with the numbers of the three orders.
    fn pressed_thrice() -> (Choice, [u64; 3], Instant) {
        let mut choice = Choice::default();
        let now = Instant::now();
        choice.read(Some(Level::Network), now);
        let numbers = [Level::ThisPc, Level::Network, Level::ThisPc]
            .map(|level| choice.choose(level).unwrap());
        (choice, numbers, now)
    }

    #[test]
    fn an_answer_to_an_earlier_order_does_not_end_the_wait() {
        let (mut choice, [first, second, third], now) = pressed_thrice();
        for (number, level) in [(first, Level::ThisPc), (second, Level::Network)] {
            choice.done(number, level, Ok(()), now);
            assert_eq!(choice.shown(), Some(Level::ThisPc), "after {number}");
        }
        choice.done(third, Level::ThisPc, Ok(()), now);
        assert_eq!(choice.shown(), Some(Level::ThisPc));
    }

    #[test]
    fn a_last_order_that_fails_leaves_the_narrower_level() {
        let (mut choice, [first, second, third], now) = pressed_thrice();
        choice.done(first, Level::ThisPc, Err("lost."), now);
        choice.done(second, Level::Network, Ok(()), now);
        assert_eq!(choice.shown(), Some(Level::ThisPc));
        assert_eq!(choice.notice(), "");
        choice.done(third, Level::ThisPc, Err("boom."), now);
        assert_eq!(choice.shown(), Some(Level::ThisPc));
        assert!(!choice.notice().is_empty());
        assert!(choice.choose(Level::ThisPc).is_some(), "may be tried again");
    }

    #[test]
    fn a_status_that_shows_the_level_was_saved_takes_the_notice_back() {
        let (mut choice, [_, _, third], now) = pressed_thrice();
        choice.done(third, Level::ThisPc, Err("lost."), now);
        choice.read(Some(Level::Network), now);
        assert!(!choice.notice().is_empty());
        choice.read(Some(Level::ThisPc), now);
        assert_eq!(choice.notice(), "");
        assert_eq!(choice.shown(), Some(Level::ThisPc));
    }

    #[test]
    fn answers_out_of_order_keep_what_was_chosen_last() {
        let (mut choice, [first, second, third], now) = pressed_thrice();
        choice.done(third, Level::ThisPc, Ok(()), now);
        choice.done(second, Level::Network, Ok(()), now);
        choice.done(first, Level::ThisPc, Ok(()), now);
        assert_eq!(choice.shown(), Some(Level::ThisPc));
        // The last fails before an earlier one succeeds: nothing gets wider.
        let (mut choice, [_, second, third], now) = pressed_thrice();
        choice.done(third, Level::ThisPc, Err("boom."), now);
        choice.done(second, Level::Network, Ok(()), now);
        assert_eq!(choice.shown(), Some(Level::ThisPc));
    }

    #[test]
    fn a_level_that_may_not_answer_is_warned_about() {
        let model = Some(("qwen3-4b", "Qwen3 4B"));
        let held = scope(&["qwen3-4b"], None);
        assert_eq!(warning(&held, Level::MyPcs, model, false, false), "");
        assert_eq!(warning(&held, Level::MyPcs, None, false, false), "");
        let lacking = scope(&[], None);
        assert!(warning(&lacking, Level::MyPcs, model, false, false).contains("Qwen3 4B"));
        assert!(!warning(&lacking, Level::MyPcs, None, false, false).is_empty());
        assert_eq!(warning(&lacking, Level::MyPcs, model, true, false), "");
        assert_eq!(warning(&lacking, Level::Network, model, false, false), "");
        // One Auto never takes is there for who chooses it, and for nobody else.
        let mut by_hand = scope(&[], None);
        by_hand.coverage.my_pcs.by_hand = vec!["qwen3-4b".into()];
        assert_eq!(warning(&by_hand, Level::MyPcs, model, false, false), "");
        assert!(!warning(&by_hand, Level::MyPcs, None, false, false).is_empty());
        let empty = scope(&[], Some("empty_list"));
        let said = warning(&empty, Level::MyPcs, model, true, false);
        assert!(said.contains("grupo encendido"), "{said}");
    }

    #[test]
    fn pictures_no_allowed_pc_reads_are_warned_about() {
        let mut scope = scope(&["qwen"], None);
        let model = Some(("qwen", "Qwen"));
        let said = |scope: &OwnScope, model, pictured| {
            warning(scope, Level::MyPcs, model, false, pictured)
        };
        assert_eq!(said(&scope, model, false), "");
        assert!(said(&scope, model, true).contains("Qwen"));
        assert!(said(&scope, None, true).contains("imágenes"));
        scope.coverage.my_pcs.vision = vec!["qwen".into()];
        assert_eq!(said(&scope, model, true), "");
        assert_eq!(said(&scope, None, true), "");
    }

    #[test]
    fn every_cause_is_said_in_words_of_the_window() {
        let other = "12D3KooWAbcdefgh12345678".to_string();
        let names = [(other.clone(), "Salón".to_string())];
        let say = |cause: &str, peers: &[String]| {
            let closed = Closed {
                cause: cause.into(),
                peers: peers.to_vec(),
            };
            refused(&closed, &names)
        };
        let generic = say("something new", &[]);
        for cause in [
            "no_node",
            "empty_list",
            "not_listed",
            "not_covered",
            "unreachable",
            "local_api",
        ] {
            assert_ne!(say(cause, &[]), generic, "{cause}");
        }
        assert!(say("not_listed", &[other]).starts_with("Salón "));
        let unknown = say("not_listed", &["12D3KooWzzzz87654321".into()]);
        assert!(unknown.starts_with("…87654321 "), "{unknown}");
    }

    #[test]
    fn the_index_of_a_level_gives_it_back() {
        for level in LEVELS {
            assert_eq!(level_at(index_of(level)), Some(level));
        }
        assert_eq!(level_at(-1), None);
        assert_eq!(level_at(3), None);
    }
}
