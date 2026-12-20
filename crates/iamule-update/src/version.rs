//! Release versions: `x.y.z`, with or without a leading `v`. Pre-releases (`-rcN`) and
//! build metadata are not releases an update may install, so they do not parse.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl Version {
    /// `1.2.3` or `v1.2.3`; anything else (`1.2`, `1.2.3-rc1`, `1.2.3+x`, `+1.2.3`) is `None`.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.strip_prefix('v').unwrap_or(text);
        let mut parts = text.split('.').map(|part| {
            let digits = !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
            digits.then(|| part.parse::<u64>().ok()).flatten()
        });
        let version = Self {
            major: parts.next()??,
            minor: parts.next()??,
            patch: parts.next()??,
        };
        parts.next().is_none().then_some(version)
    }

    /// This build's version.
    pub fn current() -> Self {
        Self::parse(env!("CARGO_PKG_VERSION")).expect("the workspace version is x.y.z")
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

#[cfg(test)]
mod tests {
    use super::Version;

    #[test]
    fn releases_parse_with_or_without_v() {
        let v = Version::parse("v0.12.3").unwrap();
        assert_eq!((v.major, v.minor, v.patch), (0, 12, 3));
        assert_eq!(Version::parse("0.12.3"), Some(v));
        assert_eq!(v.to_string(), "0.12.3");
    }

    #[test]
    fn pre_releases_and_odd_shapes_are_not_versions() {
        for bad in [
            "0.13.0-rc1",
            "v0.13.0-rc2",
            "0.13.0+build",
            "0.13",
            "0.13.0.1",
            "+0.13.0",
            "0.+13.0",
            "0..0",
            "",
            "v",
            "x.y.z",
            "99999999999999999999.0.0",
        ] {
            assert_eq!(Version::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn versions_compare_by_number_not_text() {
        let parse = |t| Version::parse(t).unwrap();
        assert!(parse("0.10.0") > parse("0.9.9"));
        assert!(parse("1.0.0") > parse("0.99.99"));
        assert!(parse("0.12.1") > parse("0.12.0"));
        assert_eq!(parse("0.12.0"), parse("v0.12.0"));
    }

    #[test]
    fn the_current_version_parses() {
        assert_eq!(
            Version::current().to_string(),
            env!("CARGO_PKG_VERSION").to_string()
        );
    }
}
