//! What makes a downloaded release trusted: `SHA256SUMS.sig`, a minisign signature by the
//! key compiled into this build, validates `SHA256SUMS` and names this release in its
//! trusted comment, and the archive's SHA-256 is the one `SHA256SUMS` lists for its name.

use minisign_verify::{PublicKey, Signature};
use sha2::{Digest, Sha256};

use crate::{Error, Version};

/// The trusted comment `sign-release.ps1` signs with `SHA256SUMS` (`-t "IAMule <tag>
/// SHA256SUMS"`). It binds the list to one release: a release candidate has the same
/// archive names as the final one, but its signature names its own tag (`v0.12.0-rc1`),
/// so it is never accepted for `v0.12.0`.
pub fn trusted_comment(version: Version) -> String {
    format!("IAMule v{version} SHA256SUMS")
}

/// Checks that `signature` (the text of `SHA256SUMS.sig`) signs `sums` with the key
/// `public_key` (minisign's base64 line), for the release `version`. Only post-quantum
/// SLH-DSA keys are compiled in, and a signature by another kind or another key, or of
/// another release, is refused.
pub fn check_signature(
    public_key: &str,
    sums: &[u8],
    signature: &str,
    version: Version,
) -> Result<(), Error> {
    let key = PublicKey::from_base64(public_key).map_err(|_| Error::BadSignature)?;
    let signature = Signature::decode(signature).map_err(|_| Error::BadSignature)?;
    key.verify(sums, &signature, false)
        .map_err(|_| Error::BadSignature)?;
    // Signed along with the list (it is part of what SLH-DSA signs), so it can be trusted.
    if signature.trusted_comment() != trusted_comment(version) {
        return Err(Error::BadSignature);
    }
    Ok(())
}

/// The SHA-256 (lowercase hex) `sums` lists for `file`, as `sha256sum` writes it:
/// `<hash>  <name>` or `<hash> *<name>`, one per line. `None` if it is not listed, is
/// listed twice, or its hash is not 64 hex digits.
pub fn listed_sha256(sums: &str, file: &str) -> Option<String> {
    let mut found = sums.lines().filter_map(|line| {
        let (hash, name) = line.trim_end_matches('\r').split_once(' ')?;
        let name = name.strip_prefix(' ').or_else(|| name.strip_prefix('*'))?;
        (name == file).then_some(hash)
    });
    let hash = found.next()?;
    let valid = hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit());
    (valid && found.next().is_none()).then(|| hash.to_ascii_lowercase())
}

/// A SHA-256 as lowercase hex.
pub(crate) fn hex(hasher: Sha256) -> String {
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The hash `sums` lists for `file`, once the signature says `sums` is the maintainer's.
/// The signature is checked first, so nothing of an unsigned list is believed.
pub fn trusted_sha256(
    public_key: &str,
    sums: &[u8],
    signature: &str,
    version: Version,
    file: &str,
) -> Result<String, Error> {
    check_signature(public_key, sums, signature, version)?;
    let sums = std::str::from_utf8(sums).map_err(|_| Error::NotListed(file.into()))?;
    listed_sha256(sums, file).ok_or_else(|| Error::NotListed(file.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    // A throwaway minisign 2.0.1 key pair (SLH-DSA-SHA2-128s), made for these tests only;
    // its secret key was never kept. `fixtures/` holds what the real `minisign` binary
    // signed with it.
    const TEST_KEY: &str = include_str!("../fixtures/test-key.txt");
    const SUMS: &[u8] = include_bytes!("../fixtures/SHA256SUMS");
    const SIG: &str = include_str!("../fixtures/SHA256SUMS.sig");
    const ARCHIVE: &str = "iamule-9.9.9-windows-x64.zip";

    fn key() -> &'static str {
        TEST_KEY.trim()
    }

    fn v(text: &str) -> Version {
        Version::parse(text).unwrap()
    }

    fn release() -> Version {
        v("9.9.9")
    }

    #[test]
    fn a_signature_made_by_minisign_validates_the_sums() {
        check_signature(key(), SUMS, SIG, release()).unwrap();
        let hash = trusted_sha256(key(), SUMS, SIG, release(), ARCHIVE).unwrap();
        assert_eq!(hash.len(), 64);
    }

    #[test]
    fn the_compiled_release_key_is_a_post_quantum_minisign_key() {
        assert!(PublicKey::from_base64(crate::PUBLIC_KEY_REAL).is_ok());
        assert!(
            crate::PUBLIC_KEY_REAL.starts_with("U0"),
            "SLH-DSA keys start with U0"
        );
    }

    #[test]
    fn altered_sums_fail_the_signature() {
        let mut sums = SUMS.to_vec();
        sums[3] ^= 1;
        assert!(matches!(
            check_signature(key(), &sums, SIG, release()),
            Err(Error::BadSignature)
        ));
        let mut longer = SUMS.to_vec();
        longer.extend_from_slice(b"0000  extra.zip\n");
        assert!(matches!(
            trusted_sha256(key(), &longer, SIG, release(), ARCHIVE),
            Err(Error::BadSignature)
        ));
    }

    #[test]
    fn a_tampered_trusted_comment_fails_the_signature() {
        let tampered = SIG.replace("trusted comment: ", "trusted comment: x");
        assert_ne!(tampered, SIG);
        assert!(check_signature(key(), SUMS, &tampered, release()).is_err());
        // Renaming the release in the comment does not make it another release's list.
        let renamed = SIG.replace("IAMule v9.9.9", "IAMule v9.9.8");
        assert!(check_signature(key(), SUMS, &renamed, v("9.9.8")).is_err());
    }

    #[test]
    fn another_key_or_garbage_fails_the_signature() {
        // The real release key did not sign the test fixtures.
        assert!(check_signature(crate::PUBLIC_KEY_REAL, SUMS, SIG, release()).is_err());
        assert!(check_signature(key(), SUMS, "", release()).is_err());
        assert!(
            check_signature(key(), SUMS, "untrusted comment: x\nnot base64\n", release()).is_err()
        );
        assert!(check_signature("RWQ", SUMS, SIG, release()).is_err());
    }

    #[test]
    fn an_ed25519_signature_is_not_taken_for_the_slh_dsa_key() {
        // minisign-verify's own Ed25519 example: valid for its key, not for ours.
        let ed = "untrusted comment: signature from minisign secret key\n\
                  RUQf6LRCGA9i559r3g7V1qNyJDApGip8MfqcadIgT9CuhV3EMhHoN1mGTkUidF/z7SrlQgXdy8ofjb7bNJJylDOocrCo8KLzZwo=\n\
                  trusted comment: timestamp:1633700835\tfile:test\tprehashed\n\
                  wLMDjy9FLAuxZ3q4NlEvkgtyhrr0gtTu6KC4KBJdITbbOeAi1zBIYo0v4iTgt8jJpIidRJnp94ABQkJAgAooBQ==\n";
        assert!(check_signature(key(), b"test", ed, release()).is_err());
    }

    #[test]
    fn a_missing_archive_is_not_listed() {
        assert!(matches!(
            trusted_sha256(
                key(),
                SUMS,
                SIG,
                release(),
                "iamule-9.9.9-linux-x86_64.tar.gz"
            ),
            Err(Error::NotListed(_))
        ));
    }

    #[test]
    fn the_listed_hash_is_read_as_sha256sum_writes_it() {
        let h = "a".repeat(64);
        let sums = format!(
            "{h}  one.zip\r\n{}  two.zip\n{} *three.zip\n",
            "B".repeat(64),
            "c".repeat(64)
        );
        assert_eq!(listed_sha256(&sums, "one.zip"), Some(h.clone()));
        assert_eq!(listed_sha256(&sums, "two.zip"), Some("b".repeat(64)));
        assert_eq!(listed_sha256(&sums, "three.zip"), Some("c".repeat(64)));
        assert_eq!(listed_sha256(&sums, "one"), None);
        assert_eq!(listed_sha256(&sums, "four.zip"), None);
        let twice = format!("{h}  one.zip\n{}  one.zip\n", "b".repeat(64));
        assert_eq!(listed_sha256(&twice, "one.zip"), None);
        assert_eq!(listed_sha256("abc  one.zip\n", "one.zip"), None);
    }

    #[test]
    fn a_signature_of_another_release_is_refused() {
        // The fixture's trusted comment is "IAMule v9.9.9 SHA256SUMS".
        assert!(SIG.contains("trusted comment: IAMule v9.9.9 SHA256SUMS"));
        for other in ["9.9.8", "9.9.10", "10.0.0"] {
            assert!(matches!(
                check_signature(key(), SUMS, SIG, v(other)),
                Err(Error::BadSignature)
            ));
        }
        assert_eq!(trusted_comment(release()), "IAMule v9.9.9 SHA256SUMS");
    }
}
