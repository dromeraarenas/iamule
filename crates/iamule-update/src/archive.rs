//! Extracting a release archive (`.zip` on Windows, `.tar.gz` elsewhere) into a folder.
//! The archive is only opened once its signature and hash were checked, but every entry
//! must still land inside the folder: absolute paths, `..` and links that point out of
//! it are refused, and the total size is bounded.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path};

use crate::Error;

/// Most bytes an archive may unpack to (the Windows one is about 2 GB).
const MAX_UNPACKED: u64 = 8 << 30;

fn refuse(why: impl std::fmt::Display) -> Error {
    Error::Archive(why.to_string())
}

/// Whether `path` stays inside the folder it is joined to: only plain names.
fn plain(path: &Path) -> bool {
    path.components().all(|c| matches!(c, Component::Normal(_))) && !path.as_os_str().is_empty()
}

/// Extracts `archive` into `dest` (created if missing), by its extension.
pub fn extract(archive: &Path, dest: &Path) -> Result<(), Error> {
    fs::create_dir_all(dest).map_err(refuse)?;
    let name = archive.to_string_lossy();
    if name.ends_with(".zip") {
        extract_zip(archive, dest)
    } else if name.ends_with(".tar.gz") {
        extract_tar_gz(archive, dest)
    } else {
        Err(refuse(format!("unknown archive type: {name}")))
    }
}

fn extract_zip(archive: &Path, dest: &Path) -> Result<(), Error> {
    let mut zip = zip::ZipArchive::new(File::open(archive).map_err(refuse)?).map_err(refuse)?;
    let mut budget = MAX_UNPACKED;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(refuse)?;
        let raw = entry.name().map(|n| n.into_owned()).unwrap_or_default();
        let relative = entry
            .enclosed_name()
            .filter(|p| plain(p))
            .ok_or_else(|| refuse(format!("entry outside the folder: {raw}")))?;
        if entry.is_symlink() {
            return Err(refuse(format!("link in a zip: {raw}")));
        }
        let target = dest.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&target).map_err(refuse)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(refuse)?;
        }
        let mut out = File::create(&target).map_err(refuse)?;
        let copied = io::copy(&mut (&mut entry).take(budget + 1), &mut out).map_err(refuse)?;
        budget = budget
            .checked_sub(copied)
            .ok_or_else(|| refuse("the archive unpacks to too much"))?;
    }
    Ok(())
}

fn extract_tar_gz(archive: &Path, dest: &Path) -> Result<(), Error> {
    let gz = flate2::read::GzDecoder::new(File::open(archive).map_err(refuse)?);
    let mut tar = tar::Archive::new(gz);
    let mut budget = MAX_UNPACKED;
    for entry in tar.entries().map_err(refuse)? {
        let mut entry = entry.map_err(refuse)?;
        let kind = entry.header().entry_type();
        if kind.is_pax_global_extensions() {
            continue;
        }
        let path = entry.path().map_err(refuse)?.into_owned();
        let shown = path.display().to_string();
        // `./` prefixes are how tar writes some archives; nothing else but plain names.
        let relative: std::path::PathBuf = path
            .components()
            .filter(|c| !matches!(c, Component::CurDir))
            .collect();
        if !plain(&relative) {
            return Err(refuse(format!("entry outside the folder: {shown}")));
        }
        if kind.is_hard_link() {
            // tar resolves a hard link against the folder it unpacks into, not the entry's
            // own: release archives have none, so none is taken.
            return Err(refuse(format!("hard link: {shown}")));
        }
        if kind.is_symlink() {
            // The ggml libraries link to each other by name in the same folder.
            let link = entry.link_name().map_err(refuse)?;
            let inside = link.as_deref().is_some_and(|l| {
                l.components().all(|c| matches!(c, Component::Normal(_)))
                    && l.components().count() == 1
            });
            if !inside {
                return Err(refuse(format!("link out of its folder: {shown}")));
            }
        } else if !(kind.is_file() || kind.is_dir()) {
            return Err(refuse(format!("unexpected entry: {shown}")));
        }
        budget = budget
            .checked_sub(entry.header().size().map_err(refuse)?)
            .ok_or_else(|| refuse("the archive unpacks to too much"))?;
        if !entry.unpack_in(dest).map_err(refuse)? {
            return Err(refuse(format!("entry outside the folder: {shown}")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn zip_with(dir: &Path, entries: &[(&str, &[u8])]) -> std::path::PathBuf {
        let path = dir.join("a.zip");
        let mut zip = zip::ZipWriter::new(File::create(&path).unwrap());
        let options = zip::write::SimpleFileOptions::default();
        for (name, data) in entries {
            zip.start_file(*name, options).unwrap();
            zip.write_all(data).unwrap();
        }
        zip.finish().unwrap();
        path
    }

    #[test]
    fn a_zip_unpacks_its_folders() {
        let dir = tempfile::tempdir().unwrap();
        let zip = zip_with(dir.path(), &[("install.ps1", b"x"), ("ggml/a.dll", b"dll")]);
        let out = dir.path().join("out");
        extract(&zip, &out).unwrap();
        assert_eq!(fs::read(out.join("install.ps1")).unwrap(), b"x");
        assert_eq!(fs::read(out.join("ggml").join("a.dll")).unwrap(), b"dll");
    }

    #[test]
    fn a_zip_entry_out_of_the_folder_is_refused() {
        for bad in ["../evil.txt", "a/../../evil.txt", "a/../../../evil.txt"] {
            let dir = tempfile::tempdir().unwrap();
            let zip = zip_with(dir.path(), &[(bad, b"x")]);
            let out = dir.path().join("out");
            assert!(
                matches!(extract(&zip, &out), Err(Error::Archive(_))),
                "{bad}"
            );
            assert!(!dir.path().join("evil.txt").exists());
        }
    }

    fn tar_gz_with(
        dir: &Path,
        build: impl FnOnce(&mut tar::Builder<Vec<u8>>),
    ) -> std::path::PathBuf {
        let mut builder = tar::Builder::new(Vec::new());
        build(&mut builder);
        let tar = builder.into_inner().unwrap();
        let path = dir.join("a.tar.gz");
        let mut gz =
            flate2::write::GzEncoder::new(File::create(&path).unwrap(), Default::default());
        gz.write_all(&tar).unwrap();
        gz.finish().unwrap();
        path
    }

    fn file_header(size: u64) -> tar::Header {
        let mut header = tar::Header::new_gnu();
        header.set_size(size);
        header.set_mode(0o755);
        header.set_entry_type(tar::EntryType::Regular);
        header
    }

    #[test]
    fn a_tar_gz_unpacks_files_and_links_beside_them() {
        let dir = tempfile::tempdir().unwrap();
        let archive = tar_gz_with(dir.path(), |b| {
            let mut header = file_header(4);
            b.append_data(&mut header, "./install.sh", &b"#!sh"[..])
                .unwrap();
            let mut header = file_header(3);
            b.append_data(&mut header, "ggml/libggml.so.1", &b"lib"[..])
                .unwrap();
            // Windows needs a privilege to create links; the tar archives are for Linux and macOS.
            if cfg!(windows) {
                return;
            }
            let mut link = tar::Header::new_gnu();
            link.set_entry_type(tar::EntryType::Symlink);
            link.set_size(0);
            b.append_link(&mut link, "ggml/libggml.so", "libggml.so.1")
                .unwrap();
        });
        let out = dir.path().join("out");
        extract(&archive, &out).unwrap();
        assert_eq!(fs::read(out.join("install.sh")).unwrap(), b"#!sh");
        assert!(out.join("ggml").join("libggml.so.1").exists());
    }

    #[test]
    fn a_tar_link_out_of_its_folder_is_refused() {
        for target in ["../../etc/passwd", "/etc/passwd", "sub/lib.so"] {
            let dir = tempfile::tempdir().unwrap();
            let archive = tar_gz_with(dir.path(), |b| {
                let mut link = tar::Header::new_gnu();
                link.set_entry_type(tar::EntryType::Symlink);
                link.set_size(0);
                b.append_link(&mut link, "evil", target).unwrap();
            });
            let out = dir.path().join("out");
            assert!(
                matches!(extract(&archive, &out), Err(Error::Archive(_))),
                "{target}"
            );
        }
    }

    #[test]
    fn a_tar_hard_link_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let archive = tar_gz_with(dir.path(), |b| {
            let mut link = tar::Header::new_gnu();
            link.set_entry_type(tar::EntryType::Link);
            link.set_size(0);
            b.append_link(&mut link, "copy", "install.sh").unwrap();
        });
        let out = dir.path().join("out");
        assert!(matches!(extract(&archive, &out), Err(Error::Archive(_))));
    }

    #[test]
    fn a_tar_entry_out_of_the_folder_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let archive = tar_gz_with(dir.path(), |b| {
            // `append_data` refuses `..`; the raw header does not.
            let mut header = file_header(1);
            header.as_gnu_mut().unwrap().name[..13].copy_from_slice(b"../evil.txt\0\0");
            header.set_cksum();
            b.append(&header, &b"x"[..]).unwrap();
        });
        let out = dir.path().join("out");
        assert!(matches!(extract(&archive, &out), Err(Error::Archive(_))));
        assert!(!dir.path().join("evil.txt").exists());
    }

    #[test]
    fn an_unknown_archive_type_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.dmg");
        fs::write(&file, b"x").unwrap();
        assert!(extract(&file, &dir.path().join("out")).is_err());
    }
}
