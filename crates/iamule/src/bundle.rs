//! `iamule bundle --dir <DIR>`: lays out the GPU libraries a release archive carries.
//!
//! The release scripts run it once to fill `<DIR>\cuda` and `<DIR>\ggml` with the pinned,
//! verified libraries (the same ones the program would otherwise download on first use),
//! so that the archive needs no download afterwards.

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::Args;

use crate::backends::PACKAGE;
use crate::cuda_libs::{Archive, LIBS, ensure_libs};

#[derive(Args)]
pub struct BundleArgs {
    /// The folder that receives `cuda` and `ggml`.
    #[arg(long)]
    dir: PathBuf,
}

/// The folders of a release and the packages that fill them. The names are the ones
/// `cuda_libs::libs_dir` and `backends::libs_dir` read at run time.
const FOLDERS: [(&str, &[Archive<'static>]); 2] = [("cuda", LIBS), ("ggml", PACKAGE)];

/// Downloads and verifies each non-empty package into its folder under `dir`.
fn fill(dir: &Path, folders: &[(&str, &[Archive<'static>])]) -> Result<()> {
    for (name, libs) in folders.iter().filter(|(_, libs)| !libs.is_empty()) {
        let target = dir.join(name);
        ensure_libs(&target, libs, "release", "the bundled GPU libraries", true)?;
        let files: Vec<_> = std::fs::read_dir(&target)?.flatten().collect();
        let bytes: u64 = files
            .iter()
            .filter_map(|f| f.metadata().ok())
            .map(|m| m.len())
            .sum();
        println!("{name}: {} files, {bytes} bytes", files.len());
    }
    Ok(())
}

pub fn run(args: BundleArgs) -> Result<()> {
    fill(&args.dir, &FOLDERS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundle_folders_are_the_ones_the_runtime_reads() {
        let names: Vec<_> = FOLDERS.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["cuda", "ggml"]);
        // Same folder names as `cuda_libs::libs_dir` and `backends::libs_dir`.
        assert!(crate::cuda_libs::libs_dir().ends_with("cuda"));
        assert_eq!(
            crate::backends::libs_dir_from(None, Path::new("app")),
            Path::new("app").join("ggml")
        );
    }

    #[test]
    fn a_bundle_of_nothing_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        fill(dir.path(), &[("empty", &[])]).unwrap();
        assert!(!dir.path().join("empty").exists());
    }
}
