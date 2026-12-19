//! Requests being answered now, for the app's agent list ("working", "queued").
//!
//! Memory only: nothing is written and nothing goes to the network. A request is
//! in flight from the moment the API takes it until its [`Guard`] is dropped, which
//! also happens when the client goes away halfway.

use std::sync::{Arc, Mutex, MutexGuard};

use serde::Serialize;

use crate::clients::ClientKind;

/// One request in flight.
struct Flight {
    id: u64,
    agent: Option<String>,
    kind: ClientKind,
    /// Unix seconds it came in.
    since: u64,
    answering: bool,
}

#[derive(Default)]
struct Flights {
    next: u64,
    list: Vec<Flight>,
}

/// Requests being answered now, by who asks.
#[derive(Default)]
pub struct Busy {
    flights: Mutex<Flights>,
}

/// One request in flight; dropping it takes it out.
pub struct Guard {
    busy: Arc<Busy>,
    id: u64,
}

/// What `/api/agents` says of someone with requests in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct State {
    /// Unix seconds the oldest request in flight came in.
    pub since: u64,
    /// `true` once any of them has written text; before that it waits its turn.
    pub answering: bool,
}

impl Busy {
    fn flights(&self) -> MutexGuard<'_, Flights> {
        self.flights
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Takes a request in; it stays until the returned guard is dropped.
    pub fn enter(self: &Arc<Self>, agent: Option<String>, kind: ClientKind, now: u64) -> Guard {
        let mut flights = self.flights();
        let id = flights.next;
        flights.next += 1;
        flights.list.push(Flight {
            id,
            agent,
            kind,
            since: now,
            answering: false,
        });
        Guard {
            busy: Arc::clone(self),
            id,
        }
    }

    /// The state of an agent id.
    pub fn of_agent(&self, id: &str) -> Option<State> {
        self.state(|f| f.agent.as_deref() == Some(id))
    }

    /// Every kind of client with requests in flight and no key, with its state.
    pub fn unknown(&self) -> Vec<(ClientKind, State)> {
        let flights = self.flights();
        let mut unknown: Vec<(ClientKind, State)> = Vec::new();
        for flight in flights.list.iter().filter(|f| f.agent.is_none()) {
            match unknown.iter_mut().find(|(kind, _)| *kind == flight.kind) {
                Some((_, state)) => {
                    state.since = state.since.min(flight.since);
                    state.answering = state.answering || flight.answering;
                }
                None => unknown.push((
                    flight.kind,
                    State {
                        since: flight.since,
                        answering: flight.answering,
                    },
                )),
            }
        }
        unknown
    }

    fn state(&self, of_them: impl Fn(&Flight) -> bool) -> Option<State> {
        let flights = self.flights();
        let mut them = flights.list.iter().filter(|f| of_them(f));
        let first = them.next()?;
        let first = State {
            since: first.since,
            answering: first.answering,
        };
        Some(them.fold(first, |state, f| State {
            since: state.since.min(f.since),
            answering: state.answering || f.answering,
        }))
    }
}

impl Guard {
    /// The answer started to be written. Idempotent.
    pub fn answering(&self) {
        let mut flights = self.busy.flights();
        if let Some(flight) = flights.list.iter_mut().find(|f| f.id == self.id) {
            flight.answering = true;
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.busy.flights().list.retain(|f| f.id != self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_in_flight_is_queued_until_it_answers() {
        let busy = Arc::new(Busy::default());
        let guard = busy.enter(Some("a".into()), ClientKind::OpenCode, 100);
        assert_eq!(
            busy.of_agent("a"),
            Some(State {
                since: 100,
                answering: false
            })
        );
        guard.answering();
        guard.answering();
        assert_eq!(
            busy.of_agent("a"),
            Some(State {
                since: 100,
                answering: true
            })
        );
        assert_eq!(busy.of_agent("b"), None);
    }

    #[test]
    fn a_dropped_guard_leaves_nothing_in_flight() {
        let busy = Arc::new(Busy::default());
        drop(busy.enter(Some("a".into()), ClientKind::OpenCode, 100));
        assert_eq!(busy.of_agent("a"), None);
    }

    #[test]
    fn several_requests_give_the_oldest_time_and_answering_if_any() {
        let busy = Arc::new(Busy::default());
        let _first = busy.enter(Some("a".into()), ClientKind::OpenCode, 100);
        let second = busy.enter(Some("a".into()), ClientKind::OpenCode, 160);
        second.answering();
        assert_eq!(
            busy.of_agent("a"),
            Some(State {
                since: 100,
                answering: true
            })
        );
    }

    #[test]
    fn requests_without_a_key_go_by_kind_and_never_as_an_agent() {
        let busy = Arc::new(Busy::default());
        let _guard = busy.enter(None, ClientKind::OpenCode, 5);
        assert_eq!(
            busy.unknown(),
            vec![(
                ClientKind::OpenCode,
                State {
                    since: 5,
                    answering: false
                }
            )]
        );
        assert_eq!(busy.of_agent("opencode"), None);
    }
}
