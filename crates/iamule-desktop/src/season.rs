//! What the home screen dresses itself with: the time of the year and of the day.

use chrono::{Datelike, Local, Timelike};
use slint::ComponentHandle;

use crate::{AppWindow, Cover};

/// The cover for a date: 0 spring, 1 summer, 2 autumn, 3 winter, 4 the nativity scene,
/// from 8 December to Epiphany. The seasons are those of the northern hemisphere.
fn season(month: u32, day: u32) -> i32 {
    match (month, day) {
        (12, 8..) | (1, ..=6) => 4,
        (3, 20..) | (4 | 5, _) | (6, ..=20) => 0,
        (6, _) | (7 | 8, _) | (9, ..=22) => 1,
        (9..=12, _) => 2,
        _ => 3,
    }
}

/// The greeting for an hour: 0 morning, 1 afternoon, 2 evening.
fn moment(hour: u32) -> i32 {
    match hour {
        6..=11 => 0,
        12..=19 => 1,
        _ => 2,
    }
}

/// Dresses the home screen for right now. Setting what it already has draws nothing.
pub fn dress(window: &AppWindow) {
    let now = Local::now();
    let cover = window.global::<Cover>();
    cover.set_season(season(now.month(), now.day()));
    cover.set_moment(moment(now.hour()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_date_has_its_cover() {
        for (month, day, expected) in [
            (1, 6, 4),
            (1, 7, 3),
            (2, 29, 3),
            (3, 19, 3),
            (3, 20, 0),
            (6, 20, 0),
            (6, 21, 1),
            (9, 22, 1),
            (9, 23, 2),
            (12, 7, 2),
            (12, 8, 4),
            (12, 31, 4),
        ] {
            assert_eq!(season(month, day), expected, "{day}/{month}");
        }
    }

    #[test]
    fn the_greeting_follows_the_hour() {
        let all: Vec<i32> = [0, 5, 6, 11, 12, 19, 20, 23].map(moment).into();
        assert_eq!(all, [2, 2, 0, 0, 1, 1, 2, 2]);
    }
}
