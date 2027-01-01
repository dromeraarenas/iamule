//! Files dragged over the window: which ones belong to one drop, and whether to highlight.

use std::path::PathBuf;
use std::time::Duration;

use slint::winit_030::winit::event::WindowEvent;

/// How long the files of one drop are waited for: winit sends one event per file.
pub const DROP_SETTLE: Duration = Duration::from_millis(50);

/// What an event changed.
#[derive(Debug, PartialEq, Eq)]
pub enum Change {
    /// Files came over the window (`true`) or left it (`false`).
    Hover(bool),
    /// The first file of a drop arrived: the highlight ends and `take` is due after `DROP_SETTLE`.
    Dropped,
}

/// The drag in progress over the window.
#[derive(Default)]
pub struct Drops {
    hovering: bool,
    dropped: Vec<PathBuf>,
}

impl Drops {
    /// Takes a window event; `None` if it changes nothing.
    pub fn on_event(&mut self, event: &WindowEvent) -> Option<Change> {
        match event {
            WindowEvent::HoveredFile(_) => {
                (!std::mem::replace(&mut self.hovering, true)).then_some(Change::Hover(true))
            }
            WindowEvent::HoveredFileCancelled => {
                std::mem::take(&mut self.hovering).then_some(Change::Hover(false))
            }
            WindowEvent::DroppedFile(path) => {
                self.hovering = false;
                self.dropped.push(path.clone());
                (self.dropped.len() == 1).then_some(Change::Dropped)
            }
            _ => None,
        }
    }

    /// The files of the drop, in the order they arrived; empties it.
    pub fn take(&mut self) -> Vec<PathBuf> {
        std::mem::take(&mut self.dropped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hovered(name: &str) -> WindowEvent {
        WindowEvent::HoveredFile(name.into())
    }
    fn dropped(name: &str) -> WindowEvent {
        WindowEvent::DroppedFile(name.into())
    }

    #[test]
    fn the_files_of_one_drop_are_joined_in_order() {
        let mut drops = Drops::default();
        assert_eq!(drops.on_event(&dropped("a.txt")), Some(Change::Dropped));
        assert_eq!(drops.on_event(&dropped("b.pdf")), None);
        assert_eq!(drops.on_event(&dropped("c.png")), None);
        let names: Vec<PathBuf> = ["a.txt", "b.pdf", "c.png"].map(PathBuf::from).into();
        assert_eq!(drops.take(), names);
        assert!(drops.take().is_empty());
        // The next drop starts over.
        assert_eq!(drops.on_event(&dropped("d.txt")), Some(Change::Dropped));
    }

    #[test]
    fn hovering_several_files_highlights_once_and_leaving_ends_it() {
        let mut drops = Drops::default();
        assert_eq!(drops.on_event(&hovered("a.txt")), Some(Change::Hover(true)));
        assert_eq!(drops.on_event(&hovered("b.txt")), None);
        let left = WindowEvent::HoveredFileCancelled;
        assert_eq!(drops.on_event(&left), Some(Change::Hover(false)));
        assert_eq!(drops.on_event(&left), None);
        assert!(drops.take().is_empty());
    }

    #[test]
    fn a_drop_ends_the_highlight() {
        let mut drops = Drops::default();
        drops.on_event(&hovered("a.txt"));
        assert_eq!(drops.on_event(&dropped("a.txt")), Some(Change::Dropped));
        // Windows sends no `HoveredFileCancelled` after a drop: the next drag highlights again.
        assert_eq!(drops.on_event(&hovered("b.txt")), Some(Change::Hover(true)));
    }

    #[test]
    fn other_window_events_change_nothing() {
        let mut drops = Drops::default();
        assert_eq!(drops.on_event(&WindowEvent::Focused(true)), None);
        assert_eq!(drops.on_event(&WindowEvent::CloseRequested), None);
    }
}
