//! `iamule models` and `iamule download`: what is on disk, where, and how to fill or
//! empty it from the terminal, as the panel does.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use iamule_model::PieceId;

use crate::manifest::Manifest;
use crate::memory;
use crate::models::{self, ModelId, human};
use crate::models_dir::{self, ModelsDir};
use crate::store;
use crate::ui_status::{self, Availability};

#[derive(clap::Args)]
pub struct ModelsArgs {
    /// Print only the folder the models are kept in.
    #[arg(long)]
    dir: bool,
    /// Delete the models IAMule downloaded into that folder (asks first; -y accepts).
    #[arg(long, conflicts_with = "dir")]
    purge: bool,
    /// Keep using the IAMule models already in DIR, unless a folder was chosen before.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["dir", "purge"])]
    adopt: Option<PathBuf>,
    /// On a terminal, list every model, not only those on this PC.
    #[arg(long, conflicts_with_all = ["dir", "purge", "adopt"])]
    pub all: bool,
}

impl ModelsArgs {
    /// Whether the command only lists the models.
    pub fn is_listing(&self) -> bool {
        !self.dir && !self.purge && self.adopt.is_none()
    }
}

/// Free bytes on the disk that will hold `dir`, even if the folder is not created yet.
pub(crate) fn free_space(dir: &Path) -> Option<u64> {
    dir.ancestors()
        .find(|path| path.is_dir())
        .and_then(|path| memory::free_disk(path).ok())
}

/// `Models: <path>[, <more>…] (<why>, <free> free)\n`; `free` is the space of the first
/// folder and is left out if unknown.
pub fn folder_line(dir: &ModelsDir, free: Option<u64>) -> String {
    let why = dir.source.describe();
    let free = free.map_or_else(String::new, |free| format!(", {} free", human(free)));
    let folders: Vec<_> = dir
        .folders
        .iter()
        .map(|f| f.display().to_string())
        .collect();
    format!("Models: {} ({why}{free})\n", folders.join(", "))
}

/// The line `iamule status` starts with.
pub fn current_folder_line() -> String {
    let dir = models_dir::current();
    folder_line(dir, free_space(&dir.path))
}

/// The folder line, a header and one row per catalogue entry, the same rows the app
/// shows: id, name, size, memory it asks, where it runs and its state on disk.
pub fn listing(dir: &ModelsDir, free: Option<u64>) -> String {
    listing_of(&ui_status::offline_status(), dir, free)
}

/// [`listing`] with this PC as `status` read it: whether a model needs the network
/// depends on the RAM free then.
fn listing_of(status: &ui_status::Status, dir: &ModelsDir, free: Option<u64>) -> String {
    let mut out = folder_line(dir, free);
    let _ = writeln!(
        out,
        "  {:<30} {:<38} {:>10} {:>10}  {:<17}  STATE",
        "ID", "NAME", "SIZE", "MEMORY", "RUNS"
    );
    for view in ui_status::model_views_at(status, "", &dir.folders) {
        let runs = if view.needs_network {
            "needs the network"
        } else {
            "on this PC"
        };
        let state = match view.status {
            Availability::Ready => "complete",
            Availability::OnDisk => "on disk (imported when used)",
            Availability::Client => "client ready",
            Availability::Partial => "partial",
            Availability::Missing => "not downloaded",
        };
        let _ = writeln!(
            out,
            "  {:<30} {:<38} {:>10} {:>10}  {runs:<17}  {state}",
            view.id,
            view.label,
            human(view.total.bytes),
            human(view.memory.bytes),
        );
    }
    out
}

/// The file names only `model` uses: its GGUFs, MTP files and tokenizer, without
/// the ones another model names too (`tokenizer.json` of the Qwen3 family) or the
/// shared draft. Built once for every model.
fn exclusive_names(model: ModelId) -> &'static BTreeSet<&'static str> {
    static NAMES: OnceLock<Vec<BTreeSet<&'static str>>> = OnceLock::new();
    let names_of = |m: ModelId| -> BTreeSet<&'static str> {
        (m.files().iter().chain(m.mtp_files()))
            .chain([&m.tokenizer()])
            .map(|file| file.name)
            .collect()
    };
    // One set per model, in the order of `ModelId::value_variants()`.
    let all = NAMES.get_or_init(|| {
        // How many models (and the draft) name each file: only a count of 1 is exclusive.
        let mut users: BTreeMap<&str, usize> = BTreeMap::from([(models::DRAFT.name, 1)]);
        for &m in ModelId::value_variants() {
            for name in names_of(m) {
                *users.entry(name).or_default() += 1;
            }
        }
        ModelId::value_variants()
            .iter()
            .map(|&m| names_of(m).into_iter().filter(|n| users[n] == 1).collect())
            .collect()
    });
    let at = ModelId::value_variants().iter().position(|&m| m == model);
    &all[at.expect("every model is a variant")]
}

/// The names of the files (not folders) in `dir`; empty if it cannot be read.
pub fn file_names(dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| !kind.is_dir()))
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect()
}

/// What of `model` is in `dir` and no other model uses: its files with their
/// `.verified` and `.part*` siblings, and its `<stem>/pieces` folder. Only reads.
pub fn removable(dir: &Path, model: ModelId) -> Vec<PathBuf> {
    removable_among(dir, &file_names(dir), model)
}

/// Like [`removable`], over the file names of `dir` already read (see [`file_names`]):
/// the library lists every model and reads the folder once.
pub fn removable_among(dir: &Path, names: &[String], model: ModelId) -> Vec<PathBuf> {
    let mine = exclusive_names(model);
    let mut found: Vec<PathBuf> = names
        .iter()
        .filter(|name| belongs_to(name, mine))
        .map(|name| dir.join(name))
        .collect();
    // The node creates the folder before it has a piece: an empty one is nothing to delete.
    let pieces = store::pieces_dir_in(dir, model);
    if fs::read_dir(&pieces).is_ok_and(|mut entries| entries.next().is_some()) {
        found.push(pieces);
    }
    found
}

/// How a deletion ended: the bytes it freed, and why it stopped short if it did.
#[derive(Debug)]
pub struct Deleted {
    pub freed: u64,
    pub error: Option<anyhow::Error>,
}

/// Deletes what [`removable`] lists in every folder of `dirs` and the `<stem>` folder
/// if that leaves it empty; never a folder of `dirs`. `None` if there was nothing to delete. A file that cannot be removed
/// (one the OS keeps open) does not stop the rest: the error comes with what was freed.
pub fn delete(dirs: &[PathBuf], model: ModelId) -> Option<Deleted> {
    let paths: Vec<PathBuf> = dirs.iter().flat_map(|dir| removable(dir, model)).collect();
    if paths.is_empty() {
        return None;
    }
    let before: u64 = paths.iter().map(|path| tree_bytes(path)).sum();
    let error = remove_all(&paths).err();
    let left: u64 = paths.iter().map(|path| tree_bytes(path)).sum();
    Some(Deleted {
        freed: before - left,
        error,
    })
}

/// Writes `models-dir.txt` pointing at `dir` when it holds IAMule models and no pointer
/// exists yet (the installer's way of keeping models that were next to it).
fn adopt(dir: &Path) -> Result<()> {
    let pointer = models_dir::config_dir()?.join(models_dir::POINTER_FILE);
    if pointer.exists() || !models_dir::looks_like_ours(dir) {
        return Ok(());
    }
    let dir = std::path::absolute(dir)?;
    fs::create_dir_all(pointer.parent().unwrap_or(Path::new(".")))?;
    fs::write(&pointer, dir.to_string_lossy().as_bytes())
        .with_context(|| format!("writing {}", pointer.display()))?;
    println!(
        "Existing models found in {}: IAMule will keep using them.",
        dir.display()
    );
    Ok(())
}

pub fn run(args: ModelsArgs, assume_yes: bool) -> Result<()> {
    if let Some(dir) = &args.adopt {
        return adopt(dir);
    }
    let dir = models_dir::current();
    if args.dir {
        for folder in &dir.folders {
            println!("{}", folder.display());
        }
    } else if args.purge {
        purge_asking(dir, assume_yes)?;
    } else {
        print!("{}", listing(dir, free_space(&dir.path)));
    }
    Ok(())
}

/// The folders of the pieces of every model: what IAMule may keep as directories directly
/// in the models folder. Pieces live only under the stem of the model's first GGUF.
fn piece_folders() -> BTreeSet<String> {
    ModelId::value_variants()
        .iter()
        .map(|model| store::file_stem(model.file().name))
        .collect()
}

/// What a purge would delete (`ours`, `bytes`) and what it would leave (`left`).
struct Plan {
    ours: Vec<PathBuf>,
    left: Vec<PathBuf>,
    bytes: u64,
}

fn tree_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    fs::read_dir(path).map_or(0, |entries| {
        entries.flatten().map(|e| tree_bytes(&e.path())).sum()
    })
}

/// Whether `name` is a catalogue file or one of its siblings: `.verified`, `.part`,
/// `.part-i7.err`. Any other suffix (`.bak`, `.mine`) is the user's.
fn belongs_to(name: &str, known: &BTreeSet<&str>) -> bool {
    known.iter().any(|base| {
        name.strip_prefix(base).is_some_and(|rest| {
            matches!(rest, "" | ".verified" | ".part") || rest.starts_with(".part-")
        })
    })
}

/// Sorts a `<stem>` folder: only its `pieces` are ours; anything else in it is the user's
/// and keeps the folder in `left`. A folder with nothing in it is ours.
fn split_stem_folder(
    folder: PathBuf,
    ours: &mut Vec<PathBuf>,
    left: &mut Vec<PathBuf>,
) -> Result<()> {
    let pieces = folder.join("pieces");
    let mut others = false;
    for entry in fs::read_dir(&folder).with_context(|| format!("reading {}", folder.display()))? {
        others |= entry?.file_name() != "pieces";
    }
    if pieces.is_dir() {
        ours.push(pieces);
    } else if !others {
        ours.push(folder.clone());
    }
    if others {
        left.push(folder);
    }
    Ok(())
}

/// What IAMule keeps in `dir` (the `pieces` of every model and the files the catalogue
/// names: GGUFs, tokenizer, draft, MTP, with their `.verified` and `.part*` siblings), its
/// size, and what it does not know. A missing `dir` gives an empty plan.
fn plan(dir: &Path) -> Result<Plan> {
    let mut plan = Plan {
        ours: Vec::new(),
        left: Vec::new(),
        bytes: 0,
    };
    if !dir.is_dir() {
        return Ok(plan);
    }
    let files = models::catalogue_file_names();
    let folders = piece_folders();
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !entry.file_type()?.is_dir() {
            if belongs_to(&name, &files) {
                &mut plan.ours
            } else {
                &mut plan.left
            }
            .push(entry.path());
        } else if folders.contains(&name) {
            split_stem_folder(entry.path(), &mut plan.ours, &mut plan.left)?;
        } else {
            plan.left.push(entry.path());
        }
    }
    plan.bytes = plan.ours.iter().map(|path| tree_bytes(path)).sum();
    Ok(plan)
}

/// Removes each path (a folder with its contents); after a `pieces` folder, its `<stem>`
/// if nothing else is in it (`remove_dir` fails on a folder that is not empty: it is never
/// forced). A path that fails does not stop the others; the first error is returned.
fn remove_all(paths: &[PathBuf]) -> Result<()> {
    let mut first = None;
    for path in paths {
        let removed = if path.is_dir() {
            fs::remove_dir_all(path)
        } else {
            fs::remove_file(path)
        }
        .with_context(|| format!("deleting {}", path.display()));
        match removed {
            Ok(()) => {
                if path.file_name().is_some_and(|name| name == "pieces")
                    && let Some(stem) = path.parent()
                {
                    let _ = fs::remove_dir(stem);
                }
            }
            Err(e) => {
                first.get_or_insert(e);
            }
        }
    }
    first.map_or(Ok(()), Err)
}

/// Deletes what `plan` says is ours, and `dir` itself only if nothing else is in it.
fn purge(dir: &Path, plan: &Plan) -> Result<()> {
    remove_all(&plan.ours)?;
    if plan.left.is_empty() {
        let _ = fs::remove_dir(dir);
    }
    Ok(())
}

/// Asks `question`; only an explicit yes counts (end of input is a no).
fn confirm_yes(question: &str) -> Result<bool> {
    eprint!("{question}");
    let mut answer = String::new();
    std::io::stdin().lock().read_line(&mut answer)?;
    Ok(matches!(
        answer.trim().to_lowercase().as_str(),
        "y" | "yes" | "s" | "si" | "sí"
    ))
}

fn purge_asking(dir: &ModelsDir, assume_yes: bool) -> Result<()> {
    for folder in &dir.folders {
        purge_folder_asking(folder, assume_yes)?;
    }
    Ok(())
}

fn purge_folder_asking(folder: &Path, assume_yes: bool) -> Result<()> {
    println!("Models: {}", folder.display());
    if !folder.is_dir() {
        println!("Nothing to delete: the folder does not exist.");
        return Ok(());
    }
    let plan = plan(folder)?;
    println!("IAMule models in it: {}", human(plan.bytes));
    if !assume_yes && !confirm_yes("Delete them? [y/N] ")? {
        println!("Nothing deleted.");
        return Ok(());
    }
    purge(folder, &plan)?;
    println!("Deleted {}.", human(plan.bytes));
    for path in &plan.left {
        println!("Left in place (not an IAMule file): {}", path.display());
    }
    Ok(())
}

/// Fetches into the models folder what this PC needs to serve and ask `model`.
pub fn download(model: Option<ModelId>, assume_yes: bool) -> Result<()> {
    let model = model.context("download needs --model-id: the model to download")?;
    let dir = models::default_dir();
    let mut small = vec![model.tokenizer()];
    small.extend(model.draft());
    if !models::ensure(&dir, &small, assume_yes)? {
        println!("Nothing downloaded.");
        return Ok(());
    }
    let store = crate::client::default_store(model)?;
    // Exact copies already on this PC come first: no network for them.
    let _ = store.import_local(None);
    let manifest = Manifest::builtin(model);
    let mut ids: Vec<PieceId> = manifest.node_pieces().map(|(id, _)| id).collect();
    ids.extend(crate::client::embedding_pieces(manifest));
    if model.mtp().is_some() {
        ids.push(PieceId::Mtp);
    }
    let need: u64 = ids
        .iter()
        .filter(|id| !store.has(id))
        .filter_map(|id| manifest.piece(id))
        .map(|entry| entry.bytes())
        .sum();
    if need > 0 {
        if let Some(free) = free_space(&dir)
            && free < need
        {
            bail!(
                "not enough disk space in {}: {} needed, {} free",
                dir.display(),
                human(need),
                human(free)
            );
        }
        let question = format!(
            "Download {} of {model} into {}? [Y/n] ",
            human(need),
            dir.display()
        );
        if !assume_yes && !models::confirm(&question)? {
            println!("Nothing downloaded.");
            return Ok(());
        }
        fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        store.fetch_all(&ids, &Arc::new(AtomicBool::new(false)), None)?;
    }
    println!("{model} is ready in {}", dir.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models_dir::DirSource;

    fn here(path: &str) -> ModelsDir {
        ModelsDir::new(vec![PathBuf::from(path)], DirSource::Default)
    }

    #[test]
    fn the_folder_line_names_the_path_its_source_and_the_free_space() {
        let line = folder_line(&here("/m"), Some(5 << 30));
        assert!(line.contains("/m") && line.contains("default"), "{line}");
        assert!(line.contains(&human(5 << 30)), "{line}");
        assert!(line.ends_with('\n'));
    }

    #[test]
    fn the_folder_line_leaves_out_an_unknown_free_space() {
        assert!(!folder_line(&here("/m"), None).contains("free"));
    }

    #[test]
    fn the_listing_has_a_row_for_every_model() {
        let text = listing(&here("/m"), None);
        for model in ModelId::value_variants() {
            let rows = text
                .lines()
                .filter(|l| l.trim_start().starts_with(&format!("{model} ")))
                .count();
            assert_eq!(rows, 1, "{model}\n{text}");
        }
    }

    #[test]
    fn the_listing_shows_the_catalogue_columns_of_every_row() {
        let root = tempfile::tempdir().unwrap();
        let dir = ModelsDir::new(vec![root.path().to_path_buf()], DirSource::Default);
        let status = ui_status::offline_status();
        let text = listing_of(&status, &dir, None);
        let views = ui_status::model_views_at(&status, "", &[root.path().to_path_buf()]);
        assert_eq!(text.lines().count(), views.len() + 2); // folder line + header
        for view in &views {
            let row = text
                .lines()
                .find(|l| l.trim_start().starts_with(&format!("{} ", view.id)))
                .unwrap();
            assert!(row.contains(&view.label), "{row}");
            assert!(row.ends_with("not downloaded"), "{row}");
            let runs = if view.needs_network {
                "needs the network"
            } else {
                "on this PC"
            };
            assert!(row.contains(runs), "{row}");
        }
    }

    #[test]
    fn the_listing_says_when_a_model_is_on_disk() {
        let root = tempfile::tempdir().unwrap();
        for file in models::model_files(Some(ModelId::Qwen35_0_8b)) {
            fs::File::create(root.path().join(file.name))
                .unwrap()
                .set_len(file.size)
                .unwrap();
        }
        let dir = ModelsDir::new(vec![root.path().to_path_buf()], DirSource::Default);
        let text = listing(&dir, None);
        let row = text
            .lines()
            .find(|l| l.trim_start().starts_with("qwen3.5-0.8b "))
            .unwrap();
        assert!(!row.ends_with("not downloaded"), "{row}");
    }

    fn write(path: &Path, bytes: usize) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, vec![0u8; bytes]).unwrap();
    }

    /// Plans and purges `dir` as `iamule models --purge -y` does.
    fn purged(dir: &Path) -> Plan {
        let plan = plan(dir).unwrap();
        purge(dir, &plan).unwrap();
        plan
    }

    #[test]
    fn delete_and_purge_cover_every_folder() {
        let root = tempfile::tempdir().unwrap();
        let (one, two) = (root.path().join("one"), root.path().join("two"));
        let gguf = ModelId::Qwen3_4b.file().name;
        write(&one.join(gguf), 10);
        write(&two.join("Qwen3-4B-Q4_K_M").join("pieces").join("t0"), 100);
        write(&two.join("photo.jpg"), 3);
        let dirs = [one.clone(), two.clone()];
        assert_eq!(delete(&dirs, ModelId::Qwen3_4b).unwrap().freed, 110);
        assert!(!one.join(gguf).exists());
        assert!(!two.join("Qwen3-4B-Q4_K_M").join("pieces").exists());
        assert!(delete(&dirs, ModelId::Qwen3_4b).is_none());

        write(&one.join("tokenizer.json"), 5);
        write(&two.join(models::DRAFT.name), 7);
        purge_asking(&ModelsDir::new(dirs.to_vec(), DirSource::Config), true).unwrap();
        assert!(!one.join("tokenizer.json").exists() && !two.join(models::DRAFT.name).exists());
        assert!(two.join("photo.jpg").exists(), "what is not IAMule's stays");
    }

    #[test]
    fn purge_removes_only_what_iamule_keeps() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("IAMule tést ñ");
        write(&dir.join("Qwen3-4B-Q4_K_M").join("pieces").join("t0"), 100);
        write(&dir.join("Qwen3-0.6B-Q8_0.gguf"), 10);
        write(&dir.join("Qwen3-0.6B-Q8_0.gguf.verified"), 1);
        write(&dir.join("tokenizer.json"), 5);
        write(&dir.join("GLM-4.7-Flash-Q4_K_M.gguf.part-i7.err"), 2);
        write(&dir.join("photo.jpg"), 7);
        write(&dir.join("tokenizer.json.bak"), 3);
        write(&dir.join("other").join("keep.txt"), 7);
        let purged = purged(&dir);
        assert_eq!(purged.bytes, 118);
        assert!(dir.join("tokenizer.json.bak").exists());
        assert!(dir.join("photo.jpg").exists() && dir.join("other").join("keep.txt").exists());
        assert!(!dir.join("Qwen3-4B-Q4_K_M").exists() && !dir.join("tokenizer.json").exists());
        assert!(!dir.join("Qwen3-0.6B-Q8_0.gguf.verified").exists());
        assert!(!dir.join("GLM-4.7-Flash-Q4_K_M.gguf.part-i7.err").exists());
        let mut left = purged.left;
        left.sort();
        assert_eq!(
            left,
            vec![
                dir.join("other"),
                dir.join("photo.jpg"),
                dir.join("tokenizer.json.bak")
            ]
        );
    }

    #[test]
    fn purge_keeps_what_the_user_put_in_a_model_folder() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("models");
        let stem = dir.join("Qwen3-4B-Q4_K_M");
        write(&stem.join("pieces").join("t0"), 100);
        write(&stem.join("notes.txt"), 4);
        let purged = purged(&dir);
        assert_eq!(purged.bytes, 100);
        assert!(!stem.join("pieces").exists() && stem.join("notes.txt").exists());
        assert_eq!(purged.left, vec![stem]);
        assert!(dir.exists());
    }

    #[test]
    fn purge_ignores_the_stem_of_a_second_gguf() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("models");
        let second = ModelId::Glm45Air.files()[1].name;
        let stem = dir.join(store::file_stem(second));
        write(&stem.join("pieces").join("x"), 9);
        let purged = purged(&dir);
        assert_eq!(purged.bytes, 0);
        assert_eq!(purged.left, vec![stem.clone()]);
        assert!(stem.join("pieces").join("x").exists());
    }

    #[test]
    fn purge_removes_the_folder_when_nothing_else_is_in_it() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("models");
        write(&dir.join("tokenizer.json"), 5);
        let purged = purged(&dir);
        assert!(purged.left.is_empty() && purged.bytes == 5);
        assert!(!dir.exists());
    }

    #[test]
    fn purge_of_a_missing_folder_is_not_an_error() {
        let root = tempfile::tempdir().unwrap();
        let purged = purged(&root.path().join("nope"));
        assert!(purged.bytes == 0 && purged.left.is_empty());
    }

    #[test]
    fn removable_lists_only_what_no_other_model_uses() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let gguf = ModelId::Qwen3_4b.file().name;
        write(&dir.join(gguf), 10);
        write(&dir.join(format!("{gguf}.verified")), 1);
        write(&dir.join(format!("{gguf}.part-i7.err")), 1);
        write(&dir.join("Qwen3-4B-Q4_K_M").join("pieces").join("t0"), 100);
        write(&dir.join("tokenizer.json"), 5); // shared by the Qwen3 family
        write(&dir.join(models::DRAFT.name), 7); // shared draft
        write(&dir.join(ModelId::Qwen3_14b.file().name), 9);
        write(&dir.join("photo.jpg"), 3);
        let mut found = removable(dir, ModelId::Qwen3_4b);
        found.sort();
        let mut expected = vec![
            dir.join(gguf),
            dir.join(format!("{gguf}.verified")),
            dir.join(format!("{gguf}.part-i7.err")),
            dir.join("Qwen3-4B-Q4_K_M").join("pieces"),
        ];
        expected.sort();
        assert_eq!(found, expected);
    }

    #[test]
    fn removable_ignores_an_empty_pieces_folder() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir_all(store::pieces_dir_in(root.path(), ModelId::Qwen3_4b)).unwrap();
        assert!(removable(root.path(), ModelId::Qwen3_4b).is_empty());
    }

    #[test]
    fn removable_of_a_missing_folder_is_empty() {
        let root = tempfile::tempdir().unwrap();
        assert!(removable(&root.path().join("nope"), ModelId::Qwen3_4b).is_empty());
    }

    #[test]
    fn delete_keeps_the_files_other_models_use() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        let gguf = ModelId::Qwen3_4b.file().name;
        write(&dir.join(gguf), 10);
        write(&dir.join("Qwen3-4B-Q4_K_M").join("pieces").join("t0"), 100);
        write(&dir.join("Qwen3-4B-Q4_K_M").join("notes.txt"), 4); // the person's
        write(&dir.join("tokenizer.json"), 5);
        write(&dir.join(models::DRAFT.name), 7);
        write(&dir.join(ModelId::Qwen3_14b.file().name), 9);
        let dirs = [dir.to_path_buf()];
        assert_eq!(delete(&dirs, ModelId::Qwen3_4b).unwrap().freed, 110);
        assert!(!dir.join(gguf).exists());
        assert!(!dir.join("Qwen3-4B-Q4_K_M").join("pieces").exists());
        assert!(dir.join("Qwen3-4B-Q4_K_M").join("notes.txt").exists());
        assert!(dir.join("tokenizer.json").exists() && dir.join(models::DRAFT.name).exists());
        assert!(dir.join(ModelId::Qwen3_14b.file().name).exists());
        assert!(delete(&dirs, ModelId::Qwen3_4b).is_none()); // twice is not an error
        assert!(dir.exists());
    }

    #[test]
    fn a_path_that_cannot_be_removed_does_not_stop_the_rest() {
        let root = tempfile::tempdir().unwrap();
        let (gone, kept) = (root.path().join("gone"), root.path().join("kept"));
        write(&kept, 3);
        // A missing path fails like a file the OS keeps open does.
        let paths = [gone, kept.clone()];
        let err = remove_all(&paths).unwrap_err();
        assert!(format!("{err:#}").contains("gone"), "{err:#}");
        assert!(
            !kept.exists(),
            "the path after the failure was still removed"
        );
    }

    #[test]
    fn download_needs_a_model() {
        let err = download(None, true).unwrap_err();
        assert!(format!("{err:#}").contains("--model-id"), "{err:#}");
    }
}
