//! Which ready model Auto sends a request to.
//!
//! Pure decisions: how heavy a request looks (`weigh`), how loaded each model is as this
//! API sees it (`Load`), and which of the ready models gets the request (`pick`). Nothing
//! here touches the network or the disk, and no request text is ever kept.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::models::ModelId;

/// Characters of text from which a request counts as a long context.
pub const HEAVY_CHARS: usize = 6000;
/// More messages than this is a long conversation.
pub const HEAVY_MESSAGES: usize = 8;
/// An answer this short is a completion: latency outranks capability.
pub const COMPLETION_TOKENS: usize = 64;
/// Answers in flight at once that make a model saturated.
pub const SATURATED_IN_FLIGHT: usize = 2;
/// A first token this late, measured or still awaited, means a queue.
pub const SLOW_FIRST_TOKEN: Duration = Duration::from_secs(15);

/// What a request looks like, without its text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Shape {
    /// Characters of every message's text.
    pub chars: usize,
    pub messages: usize,
    /// It offers tools, or carries tool calls or their results.
    pub tools: bool,
    /// Some message has a fenced code block.
    pub code: bool,
    pub max_tokens: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Weight {
    Light,
    Heavy,
}

/// How heavy a request is. Monotonic in `chars` and `messages`, so a conversation that
/// grows never goes back to light (switching model would drop the nodes' cache).
pub fn weigh(shape: &Shape) -> Weight {
    if shape.tools {
        return Weight::Heavy;
    }
    if shape.max_tokens.is_some_and(|max| max <= COMPLETION_TOKENS) {
        return Weight::Light;
    }
    if shape.chars >= HEAVY_CHARS || shape.code || shape.messages > HEAVY_MESSAGES {
        Weight::Heavy
    } else {
        Weight::Light
    }
}

#[derive(Default)]
struct State {
    next_id: u64,
    flights: Vec<FlightState>,
    /// The last time to first token measured, per model.
    last_first_token: Vec<(ModelId, Duration)>,
}

struct FlightState {
    id: u64,
    model: ModelId,
    began: Instant,
    first_token: bool,
}

/// What this API sees of each model's load. Memory only; nothing goes to the network.
#[derive(Default)]
pub struct Load {
    state: Mutex<State>,
}

/// One answer in flight; dropping it takes it out.
pub struct Flight {
    load: Arc<Load>,
    id: u64,
}

impl Load {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn begin(self: &Arc<Self>, model: ModelId, now: Instant) -> Flight {
        let mut state = self.lock();
        let id = state.next_id;
        state.next_id += 1;
        state.flights.push(FlightState {
            id,
            model,
            began: now,
            first_token: false,
        });
        Flight {
            load: Arc::clone(self),
            id,
        }
    }

    #[cfg(test)]
    pub fn in_flight(&self, model: ModelId) -> usize {
        self.lock()
            .flights
            .iter()
            .filter(|f| f.model == model)
            .count()
    }

    /// Whether a new request for `model` would likely queue. Idle is never saturated.
    pub fn saturated(&self, model: ModelId, now: Instant) -> bool {
        let state = self.lock();
        let mine = || state.flights.iter().filter(|f| f.model == model);
        let count = mine().count();
        if count >= SATURATED_IN_FLIGHT {
            return true;
        }
        if count == 0 {
            return false;
        }
        let waiting_long = mine()
            .any(|f| !f.first_token && now.saturating_duration_since(f.began) >= SLOW_FIRST_TOKEN);
        let measured_slow = state
            .last_first_token
            .iter()
            .any(|&(m, took)| m == model && took >= SLOW_FIRST_TOKEN);
        waiting_long || measured_slow
    }
}

impl Flight {
    /// The first text of the answer came. Idempotent: only the first call counts.
    pub fn first_token(&self, now: Instant) {
        let mut state = self.load.lock();
        let Some(flight) = state.flights.iter_mut().find(|f| f.id == self.id) else {
            return;
        };
        if flight.first_token {
            return;
        }
        flight.first_token = true;
        let (model, took) = (flight.model, now.saturating_duration_since(flight.began));
        match state.last_first_token.iter_mut().find(|(m, _)| *m == model) {
            Some(last) => last.1 = took,
            None => state.last_first_token.push((model, took)),
        }
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        self.load.lock().flights.retain(|f| f.id != self.id);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    pub model: ModelId,
    /// The model it would have gone to, had it not been saturated.
    pub skipped: Option<ModelId>,
}

/// The model for a request. `ready`: most capable first. `None` when it is empty.
/// Heavy prefers the most capable, light the fastest (the least capable); the first
/// that is not saturated wins, and with all saturated the preferred one waits its turn.
pub fn pick(
    weight: Weight,
    ready: &[ModelId],
    saturated: impl Fn(ModelId) -> bool,
) -> Option<Pick> {
    let preferred: Vec<ModelId> = match weight {
        Weight::Heavy => ready.to_vec(),
        Weight::Light => ready.iter().rev().copied().collect(),
    };
    let first = *preferred.first()?;
    Some(match preferred.iter().position(|&m| !saturated(m)) {
        Some(0) | None => Pick {
            model: first,
            skipped: None,
        },
        Some(at) => Pick {
            model: preferred[at],
            skipped: Some(first),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> Shape {
        Shape {
            chars: 40,
            messages: 1,
            ..Shape::default()
        }
    }

    #[test]
    fn a_short_question_is_light() {
        assert_eq!(weigh(&shape()), Weight::Light);
    }

    #[test]
    fn tools_code_or_a_long_context_are_heavy() {
        assert_eq!(
            weigh(&Shape {
                tools: true,
                ..shape()
            }),
            Weight::Heavy
        );
        assert_eq!(
            weigh(&Shape {
                code: true,
                ..shape()
            }),
            Weight::Heavy
        );
        assert_eq!(
            weigh(&Shape {
                chars: HEAVY_CHARS,
                ..shape()
            }),
            Weight::Heavy
        );
        assert_eq!(
            weigh(&Shape {
                chars: HEAVY_CHARS - 1,
                ..shape()
            }),
            Weight::Light
        );
        assert_eq!(
            weigh(&Shape {
                messages: HEAVY_MESSAGES + 1,
                ..shape()
            }),
            Weight::Heavy
        );
        assert_eq!(
            weigh(&Shape {
                messages: HEAVY_MESSAGES,
                ..shape()
            }),
            Weight::Light
        );
    }

    #[test]
    fn a_completion_is_light_even_with_code_but_not_with_tools() {
        let completion = Shape {
            code: true,
            chars: HEAVY_CHARS,
            max_tokens: Some(COMPLETION_TOKENS),
            ..shape()
        };
        assert_eq!(weigh(&completion), Weight::Light);
        assert_eq!(
            weigh(&Shape {
                max_tokens: Some(0),
                ..completion
            }),
            Weight::Light
        );
        assert_eq!(
            weigh(&Shape {
                max_tokens: Some(COMPLETION_TOKENS + 1),
                ..completion
            }),
            Weight::Heavy
        );
        assert_eq!(
            weigh(&Shape {
                tools: true,
                ..completion
            }),
            Weight::Heavy
        );
    }

    #[test]
    fn a_conversation_that_grows_never_goes_back_to_light() {
        // The history is sent again each turn: chars and messages only grow.
        let mut was_heavy = false;
        for turn in 1..=40 {
            let grown = Shape {
                chars: turn * 400,
                messages: turn,
                ..Shape::default()
            };
            let heavy = weigh(&grown) == Weight::Heavy;
            assert!(heavy || !was_heavy, "turn {turn} went back to light");
            was_heavy = heavy;
        }
        assert!(was_heavy);
    }

    #[test]
    fn the_weight_is_written_in_lowercase() {
        assert_eq!(serde_json::to_string(&Weight::Heavy).unwrap(), r#""heavy""#);
    }

    use ModelId::{Glm47Flash as BIG, Qwen3_4b as SMALL, Qwen3_14b as MID};
    const READY: [ModelId; 3] = [BIG, MID, SMALL];

    #[test]
    fn heavy_goes_to_the_most_capable_and_light_to_the_fastest() {
        let idle = |_| false;
        assert_eq!(
            pick(Weight::Heavy, &READY, idle),
            Some(Pick {
                model: BIG,
                skipped: None
            })
        );
        assert_eq!(
            pick(Weight::Light, &READY, idle),
            Some(Pick {
                model: SMALL,
                skipped: None
            })
        );
    }

    #[test]
    fn a_saturated_model_leaves_it_to_the_next_ready_one() {
        assert_eq!(
            pick(Weight::Heavy, &READY, |m| m == BIG),
            Some(Pick {
                model: MID,
                skipped: Some(BIG)
            })
        );
        assert_eq!(
            pick(Weight::Light, &READY, |m| m == SMALL),
            Some(Pick {
                model: MID,
                skipped: Some(SMALL)
            })
        );
        assert_eq!(
            pick(Weight::Light, &READY, |m| m != BIG),
            Some(Pick {
                model: BIG,
                skipped: Some(SMALL)
            })
        );
    }

    #[test]
    fn with_every_model_saturated_it_waits_for_the_preferred_one() {
        assert_eq!(
            pick(Weight::Heavy, &READY, |_| true),
            Some(Pick {
                model: BIG,
                skipped: None
            })
        );
    }

    #[test]
    fn one_ready_model_takes_everything_and_none_is_none() {
        for weight in [Weight::Light, Weight::Heavy] {
            assert_eq!(
                pick(weight, &[SMALL], |_| true),
                Some(Pick {
                    model: SMALL,
                    skipped: None
                })
            );
            assert_eq!(pick(weight, &[], |_| false), None);
        }
    }

    #[test]
    fn two_answers_in_flight_saturate_a_model_until_one_ends() {
        let (load, now) = (Arc::new(Load::default()), Instant::now());
        let first = load.begin(SMALL, now);
        assert!(!load.saturated(SMALL, now));
        let second = load.begin(SMALL, now);
        assert_eq!(load.in_flight(SMALL), 2);
        assert!(load.saturated(SMALL, now));
        assert!(!load.saturated(MID, now), "each model has its own count");
        drop(second);
        assert!(!load.saturated(SMALL, now));
        drop(first);
        assert_eq!(load.in_flight(SMALL), 0);
    }

    #[test]
    fn an_answer_that_waits_long_for_its_first_token_saturates_its_model() {
        let (load, now) = (Arc::new(Load::default()), Instant::now());
        let waiting = load.begin(SMALL, now);
        assert!(!load.saturated(SMALL, now + SLOW_FIRST_TOKEN - Duration::from_millis(1)));
        assert!(load.saturated(SMALL, now + SLOW_FIRST_TOKEN));
        // It came quickly after all: no queue.
        let quick = Arc::new(Load::default());
        let flight = quick.begin(SMALL, now);
        flight.first_token(now + Duration::from_secs(1));
        assert!(!quick.saturated(SMALL, now + SLOW_FIRST_TOKEN * 4));
        drop(waiting);
    }

    #[test]
    fn a_slow_first_token_counts_only_while_something_is_in_flight() {
        let (load, now) = (Arc::new(Load::default()), Instant::now());
        let slow = load.begin(SMALL, now);
        slow.first_token(now + SLOW_FIRST_TOKEN);
        slow.first_token(now + SLOW_FIRST_TOKEN * 3); // idempotent: the first call stands
        assert!(load.saturated(SMALL, now + SLOW_FIRST_TOKEN));
        drop(slow);
        assert!(
            !load.saturated(SMALL, now + SLOW_FIRST_TOKEN),
            "idle is never saturated"
        );
        let next = load.begin(SMALL, now + SLOW_FIRST_TOKEN * 5);
        assert!(
            load.saturated(SMALL, now + SLOW_FIRST_TOKEN * 5),
            "the last measure still stands"
        );
        next.first_token(now + SLOW_FIRST_TOKEN * 5 + Duration::from_secs(1));
        assert!(!load.saturated(SMALL, now + SLOW_FIRST_TOKEN * 5 + Duration::from_secs(1)));
    }
}
