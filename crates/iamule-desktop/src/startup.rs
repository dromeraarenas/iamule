//! The startup screen's logic: which of its four steps are done, and when to leave
//! it. No window code here.

use std::time::{Duration, Instant};

use iamule_control::{Idle, Startup};

use crate::StartupMark;
use crate::i18n::tr;

/// How long without progress before the screen offers to leave it.
pub const STALL: Duration = Duration::from_secs(60);

/// What the app knows at one poll.
#[derive(Debug, Clone, Copy, Default)]
pub struct Seen<'a> {
    pub phase: Option<&'a Startup>,
    /// The API answered anything, even that it is starting.
    pub api_answering: bool,
    /// The app has the status and the list of models.
    pub ready_api: bool,
    /// Why a process is gone.
    pub failed: Option<&'a str>,
}

/// What the screen shows.
#[derive(Debug, Clone, PartialEq)]
pub struct View {
    /// Starting, looking for nodes, loading the model, preparing it.
    pub marks: [StartupMark; 4],
    /// The id of the model being loaded.
    pub model: Option<String>,
    /// One line under the two steps of the model.
    pub note: Option<String>,
    /// Why to offer to enter before everything is ready.
    pub problem: Option<String>,
    /// A process is gone: nothing is under way.
    pub stopped: bool,
    pub enter: bool,
}

/// Why this start loads nothing, if it does not.
fn note(phase: &Startup) -> Option<String> {
    Some(match phase {
        Startup::Reviewing => tr("Reviewing the models you already have…"),
        Startup::Downloading => tr("Downloading in the background: follow it in Downloads."),
        Startup::Nothing {
            why: Idle::NotSharing,
        } => tr("This PC is not sharing."),
        Startup::Nothing {
            why: Idle::NoDownload,
        } => tr("Downloads are not allowed: nothing to load."),
        Startup::Nothing {
            why: Idle::NothingToTake,
        } => tr("Nothing to load: the network covers it or there is no room here."),
        _ => return None,
    })
}

/// The screen while it is shown: it remembers when it last moved.
pub struct Splash {
    marks: Option<[StartupMark; 4]>,
    /// Bytes read of the model loading: growing, it is not stalled.
    read: u64,
    since: Instant,
    drawn: Option<View>,
}

impl Splash {
    pub fn new(now: Instant) -> Self {
        Self {
            marks: None,
            read: 0,
            since: now,
            drawn: None,
        }
    }

    /// Whether `view` differs from the last one drawn, which it becomes: redrawing
    /// the same rows would restart the spinner.
    pub fn redraw(&mut self, view: &View) -> bool {
        let changed = self.drawn.as_ref() != Some(view);
        if changed {
            self.drawn = Some(view.clone());
        }
        changed
    }

    pub fn view(&mut self, seen: &Seen, now: Instant) -> View {
        let alive = seen.phase.is_some() || seen.api_answering || seen.ready_api;
        let started = if alive {
            StartupMark::Done
        } else {
            StartupMark::Running
        };
        let network = match (seen.ready_api, alive) {
            (true, _) => StartupMark::Done,
            (false, true) => StartupMark::Running,
            (false, false) => StartupMark::Pending,
        };
        let (load, prepare) = match seen.phase {
            Some(Startup::Loading { .. }) => (StartupMark::Running, StartupMark::Pending),
            Some(Startup::Warming { .. }) => (StartupMark::Done, StartupMark::Running),
            Some(Startup::Ready) => (StartupMark::Done, StartupMark::Done),
            Some(Startup::Reviewing | Startup::Downloading | Startup::Nothing { .. }) => {
                (StartupMark::Skipped, StartupMark::Skipped)
            }
            // The network is there and the node decides what to load: something moves.
            Some(Startup::Starting) if seen.ready_api => {
                (StartupMark::Running, StartupMark::Pending)
            }
            Some(Startup::Switching | Startup::Starting) | None => {
                (StartupMark::Pending, StartupMark::Pending)
            }
        };
        let marks = [started, network, load, prepare];
        let read = match seen.phase {
            Some(Startup::Loading {
                progress: Some(progress),
                ..
            }) => progress.done,
            _ => 0,
        };
        if self.marks != Some(marks) || self.read != read {
            self.marks = Some(marks);
            self.read = read;
            self.since = now;
        }
        let stalled = now.duration_since(self.since) >= STALL;
        View {
            marks,
            // With a bar, its line names it.
            model: match seen.phase {
                Some(
                    Startup::Loading {
                        model,
                        progress: None,
                    }
                    | Startup::Warming { model },
                ) => Some(model.clone()),
                _ => None,
            },
            note: seen.phase.and_then(note),
            problem: seen
                .failed
                .map(str::to_string)
                .or_else(|| stalled.then(|| tr("It is taking longer than usual."))),
            stopped: seen.failed.is_some(),
            // A node of an earlier version says no phase: the API is all there is.
            enter: seen.ready_api
                && !matches!(
                    seen.phase,
                    Some(Startup::Starting | Startup::Loading { .. } | Startup::Warming { .. })
                ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StartupMark::{Done, Pending, Running, Skipped};

    fn loading() -> Startup {
        Startup::Loading {
            model: "qwen3-4b".into(),
            progress: None,
        }
    }

    fn warming() -> Startup {
        Startup::Warming {
            model: "qwen3-4b".into(),
        }
    }

    fn see(seen: Seen) -> View {
        let now = Instant::now();
        Splash::new(now).view(&seen, now)
    }

    fn ready_api(phase: Option<&Startup>) -> Seen<'_> {
        Seen {
            phase,
            api_answering: true,
            ready_api: true,
            failed: None,
        }
    }

    fn early(phase: Option<&Startup>) -> Seen<'_> {
        Seen {
            phase,
            ..Seen::default()
        }
    }

    #[test]
    fn each_phase_marks_its_steps() {
        assert_eq!(
            see(Seen::default()).marks,
            [Running, Pending, Pending, Pending]
        );
        let answering = Seen {
            api_answering: true,
            ..Seen::default()
        };
        assert_eq!(see(answering).marks, [Done, Running, Pending, Pending]);
        assert_eq!(
            see(early(Some(&Startup::Starting))).marks,
            [Done, Running, Pending, Pending]
        );
        assert_eq!(
            see(ready_api(Some(&Startup::Starting))).marks,
            [Done, Done, Running, Pending]
        );
        assert_eq!(
            see(ready_api(Some(&loading()))).marks,
            [Done, Done, Running, Pending]
        );
        assert_eq!(see(ready_api(Some(&loading()))).model.unwrap(), "qwen3-4b");
        assert_eq!(
            see(ready_api(Some(&warming()))).marks,
            [Done, Done, Done, Running]
        );
        assert_eq!(
            see(ready_api(Some(&Startup::Ready))).marks,
            [Done, Done, Done, Done]
        );
        assert!(see(ready_api(Some(&Startup::Ready))).enter);
        assert!(!see(ready_api(Some(&loading()))).enter);
        assert!(!see(ready_api(Some(&warming()))).enter);
        assert!(!see(ready_api(Some(&Startup::Starting))).enter);
    }

    #[test]
    fn ready_before_the_api_does_not_enter() {
        let view = see(early(Some(&Startup::Ready)));
        assert_eq!(view.marks, [Done, Running, Done, Done]);
        assert!(!view.enter);
    }

    #[test]
    fn nothing_and_downloading_enter_with_a_note() {
        let cases = [
            (Startup::Reviewing, "Reviewing the models you already have…"),
            (
                Startup::Downloading,
                "Downloading in the background: follow it in Downloads.",
            ),
            (
                Startup::Nothing {
                    why: Idle::NotSharing,
                },
                "This PC is not sharing.",
            ),
            (
                Startup::Nothing {
                    why: Idle::NoDownload,
                },
                "Downloads are not allowed: nothing to load.",
            ),
            (
                Startup::Nothing {
                    why: Idle::NothingToTake,
                },
                "Nothing to load: the network covers it or there is no room here.",
            ),
        ];
        for (phase, note) in cases {
            let view = see(ready_api(Some(&phase)));
            assert_eq!(view.marks, [Done, Done, Skipped, Skipped], "{phase:?}");
            assert_eq!(view.note, Some(tr(note)), "{phase:?}");
            assert!(view.enter, "{phase:?}");
        }
    }

    #[test]
    fn the_same_view_is_drawn_only_once() {
        let now = Instant::now();
        let mut splash = Splash::new(now);
        let view = splash.view(&Seen::default(), now);
        assert!(splash.redraw(&view));
        assert!(!splash.redraw(&view));
        let next = splash.view(&ready_api(None), now);
        assert!(splash.redraw(&next));
    }

    #[test]
    fn a_node_without_phases_enters_when_the_api_is_ready() {
        assert!(see(ready_api(None)).enter);
        assert!(!see(early(None)).enter);
    }

    #[test]
    fn a_failed_process_offers_to_enter_at_once() {
        let view = see(Seen {
            failed: Some("the node stopped"),
            ..Seen::default()
        });
        assert_eq!(view.problem.as_deref(), Some("the node stopped"));
    }

    #[test]
    fn sixty_seconds_without_progress_offer_to_enter() {
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let mut splash = Splash::new(start);
        let phase = Startup::Starting;
        assert_eq!(splash.view(&early(Some(&phase)), at(0)).problem, None);
        assert_eq!(splash.view(&early(Some(&phase)), at(59)).problem, None);
        assert_eq!(
            splash.view(&early(Some(&phase)), at(60)).problem,
            Some(tr("It is taking longer than usual."))
        );
        // A step moves: the count starts again.
        let phase = loading();
        assert_eq!(splash.view(&early(Some(&phase)), at(61)).problem, None);
        assert_eq!(splash.view(&early(Some(&phase)), at(120)).problem, None);
        assert!(splash.view(&early(Some(&phase)), at(121)).problem.is_some());
    }
}
