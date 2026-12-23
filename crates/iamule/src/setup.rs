//! `iamule setup`: the wizard `install.sh` opens when a person is at the terminal. It
//! asks where the program and the models go and then runs `install.sh` with the answers;
//! installing stays the script's job. Its texts are in Spanish or English, after the locale.

use std::ffi::OsString;
use std::io::IsTerminal;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::Args;

use crate::models::human;
use crate::{library, models_dir};

#[derive(Args, Debug)]
pub struct SetupArgs {
    /// The `install.sh` to run with the answers.
    #[arg(long, value_name = "FILE")]
    installer: PathBuf,
    /// The program folder offered first: the usual one, or where IAMule already is.
    #[arg(long, value_name = "DIR")]
    program_dir: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    Es,
    En,
}

/// Where everything goes. No `models` means the folder in use is kept, so `install.sh`
/// is not told about one.
#[derive(Debug, PartialEq, Eq)]
struct Choice {
    program: PathBuf,
    models: Option<PathBuf>,
}

/// Spanish when the locale in force (`LC_ALL`, `LC_MESSAGES`, `LANG`) is Spanish.
fn language(var: &dyn Fn(&str) -> Option<String>) -> Lang {
    let locale = ["LC_ALL", "LC_MESSAGES", "LANG"]
        .into_iter()
        .find_map(|name| var(name).filter(|value| !value.is_empty()));
    match locale {
        Some(locale) if locale.starts_with("es") => Lang::Es,
        _ => Lang::En,
    }
}

/// What the user typed as a folder: `~` is their home, a relative path starts in `cwd`.
/// An answer that names no folder is refused with a code like the installer's.
fn typed_folder(input: &str, home: Option<&Path>, cwd: &Path) -> Result<PathBuf, String> {
    let input = input.trim();
    if input.is_empty() {
        return Err("empty".into());
    }
    if let Some(bad) = input.chars().find(|c| c.is_control()) {
        return Err(format!("character {}", bad.escape_default()));
    }
    let under_home = input.strip_prefix('~').and_then(|rest| {
        (rest.is_empty() || rest.starts_with('/')).then(|| rest.trim_start_matches('/'))
    });
    let path = match (under_home, home) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => cwd.join(input),
    };
    // Drops a trailing separator and `.` parts, and resolves `..` as written.
    let mut folder = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                folder.pop();
            }
            Component::CurDir => {}
            other => folder.push(other),
        }
    }
    Ok(folder)
}

/// Asks `install.sh --check`, where the rules are, whether these folders can be used:
/// `None` if they can, else its code. Told while the answer can still be changed.
fn refusal(installer: &Path, program: &Path, models: Option<&Path>) -> Option<String> {
    let mut check = Command::new("sh");
    check.arg(installer).arg("--check");
    check.arg("--install-dir").arg(program);
    if let Some(models) = models {
        check.arg("--models-dir").arg(models);
    }
    match check.output() {
        Ok(out) if out.status.success() => None,
        Ok(out) => Some(String::from_utf8_lossy(&out.stdout).trim().to_string()),
        Err(error) => Some(error.to_string()),
    }
}

/// The arguments of `sh` for that choice. An option is always passed, so `install.sh`
/// does not open the wizard again.
fn installer_args(installer: &Path, choice: &Choice) -> Vec<OsString> {
    let mut args = vec![
        installer.into(),
        "--install-dir".into(),
        choice.program.clone().into(),
    ];
    if let Some(models) = &choice.models {
        args.push("--models-dir".into());
        args.push(models.into());
    }
    args
}

/// The texts of the wizard in one language.
struct Texts {
    title: &'static str,
    program: &'static str,
    models: &'static str,
    free: &'static str,
    other: &'static str,
    path: &'static str,
    summary: &'static str,
    previous: &'static str,
    install: &'static str,
    yes: &'static str,
    installing: &'static str,
    done: &'static str,
    failed: &'static str,
    cancelled: &'static str,
    empty: &'static str,
    character: &'static str,
    not_a_folder: &'static str,
    command_folder: &'static str,
    taken: &'static str,
    inside_program: &'static str,
}

const SPANISH: Texts = Texts {
    title: "IAMule · instalación",
    program: "Carpeta del programa",
    models: "Carpeta de los modelos",
    free: "libre",
    other: "Otra carpeta…",
    path: "Ruta de la carpeta",
    summary: "Resumen",
    previous: "La copia anterior del programa se queda en",
    install: "¿Instalar?",
    yes: "Sí",
    installing: "Instalando…",
    done: "IAMule está instalado",
    failed: "No se ha podido instalar (mira el mensaje de arriba)",
    cancelled: "No se ha instalado nada",
    empty: "Escribe una carpeta",
    character: "La ruta no puede llevar el carácter",
    not_a_folder: "Eso es un archivo, no una carpeta",
    command_folder: "Ahí va el enlace de la orden iamule: elige otra carpeta",
    taken: "La instalación sustituiría lo que ya hay en esa carpeta:",
    inside_program: "Los modelos no pueden ir dentro de la carpeta del programa",
};

const ENGLISH: Texts = Texts {
    title: "IAMule · setup",
    program: "Program folder",
    models: "Models folder",
    free: "free",
    other: "Another folder…",
    path: "Path of the folder",
    summary: "Summary",
    previous: "The previous copy of the program stays in",
    install: "Install?",
    yes: "Yes",
    installing: "Installing…",
    done: "IAMule is installed",
    failed: "It could not be installed (see the message above)",
    cancelled: "Nothing was installed",
    empty: "Write a folder",
    character: "The path cannot hold the character",
    not_a_folder: "That is a file, not a folder",
    command_folder: "The iamule command is linked there: choose another folder",
    taken: "Installing would replace what is already in that folder:",
    inside_program: "The models cannot go inside the program folder",
};

impl Texts {
    /// The words for a code of `install.sh --check`; one it does not know is shown as is.
    fn explain(&self, code: &str) -> String {
        let (code_name, what) = code.split_once(' ').unwrap_or((code, ""));
        match code_name {
            "empty" => self.empty.into(),
            "character" => format!("{} '{what}'", self.character),
            "not-a-folder" => self.not_a_folder.into(),
            "command-folder" => self.command_folder.into(),
            "taken" => format!("{} {what}", self.taken),
            "inside-program" => self.inside_program.into(),
            _ => code.into(),
        }
    }

    /// `<folder> (free: 212 GB)`, or the folder alone when the space is unknown.
    fn with_space(&self, what: &str, folder: &Path) -> String {
        match library::free_space(folder) {
            Some(free) => format!("{what}  ({}: {})", self.free, human(free)),
            None => what.into(),
        }
    }

    /// The folder offered, or another one typed and accepted by `problem`, which gives
    /// the code of why not.
    fn pick(
        &'static self,
        title: String,
        offered: &Path,
        problem: impl Fn(&Path) -> Option<String> + 'static,
    ) -> Result<PathBuf> {
        let other: bool = cliclack::select(title)
            .item(false, offered.display(), "")
            .item(true, self.other, "")
            .interact()?;
        if !other {
            return Ok(offered.to_path_buf());
        }
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let cwd = std::env::current_dir()?;
        let parse = move |input: &str| typed_folder(input, home.as_deref(), &cwd);
        let check = parse.clone();
        let typed: String = cliclack::input(self.path)
            .validate(
                move |input: &String| match check(input).map(|dir| problem(&dir)) {
                    Ok(None) => Ok(()),
                    Ok(Some(found)) | Err(found) => Err(self.explain(&found)),
                },
            )
            .interact()?;
        parse(&typed).map_err(|found| anyhow!(self.explain(&found)))
    }
}

/// The questions; `None` if the user says no at the end.
fn ask(texts: &'static Texts, installer: &Path, offered: &Path) -> Result<Option<Choice>> {
    let script = installer.to_path_buf();
    let program = texts.pick(texts.program.into(), offered, move |dir| {
        refusal(&script, dir, None)
    })?;
    let current = models_dir::current().path.clone();
    let (script, inside) = (installer.to_path_buf(), program.clone());
    let models = texts.pick(
        texts.with_space(texts.models, &current),
        &current,
        move |dir| refusal(&script, &inside, Some(dir)),
    )?;
    // The folder in use may sit inside the program folder just chosen.
    if let Some(found) = refusal(installer, &program, Some(&models)) {
        bail!(texts.explain(&found));
    }

    let mut summary = format!(
        "{}\n  {}\n{}\n  {}",
        texts.program,
        program.display(),
        texts.with_space(texts.models, &models),
        models.display()
    );
    if program != offered && offered.join("iamule").is_file() {
        summary.push_str(&format!("\n{}\n  {}", texts.previous, offered.display()));
    }
    cliclack::note(texts.summary, summary)?;
    // A list, not `cliclack::confirm`: its buttons are always in English.
    let install: bool = cliclack::select(texts.install)
        .item(true, texts.yes, "")
        .item(false, "No", "")
        .interact()?;
    if !install {
        return Ok(None);
    }
    Ok(Some(Choice {
        program,
        models: (models != current).then_some(models),
    }))
}

/// A user who gives up is not an error to report, only an unfinished installation.
fn cancel(texts: &Texts) -> ! {
    let _ = cliclack::outro_cancel(texts.cancelled);
    std::process::exit(1)
}

pub fn run(args: SetupArgs) -> Result<()> {
    ensure!(
        std::io::stdin().is_terminal() && std::io::stdout().is_terminal(),
        "setup asks questions and needs a terminal; run install.sh with options instead"
    );
    // Ctrl+C is left to the prompts, which restore the terminal before they fail.
    tokio::runtime::Handle::current()
        .spawn(async { while tokio::signal::ctrl_c().await.is_ok() {} });
    let texts = match language(&|name| std::env::var(name).ok()) {
        Lang::Es => &SPANISH,
        Lang::En => &ENGLISH,
    };
    cliclack::intro(texts.title)?;
    let choice = match ask(texts, &args.installer, &args.program_dir) {
        Ok(Some(choice)) => choice,
        Ok(None) => cancel(texts),
        // Esc or Ctrl+C.
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == std::io::ErrorKind::Interrupted) =>
        {
            cancel(texts)
        }
        Err(error) => return Err(error),
    };
    cliclack::log::step(texts.installing)?;
    let status = Command::new("sh")
        .args(installer_args(&args.installer, &choice))
        .status()
        .context("running the installer")?;
    if status.success() {
        cliclack::outro(texts.done)?;
        Ok(())
    } else {
        cliclack::outro_cancel(texts.failed)?;
        bail!("the installer failed ({status})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn locale(pairs: &[(&str, &str)]) -> Lang {
        language(&|name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        })
    }

    #[test]
    fn the_locale_in_force_picks_the_language() {
        assert_eq!(locale(&[("LANG", "es_ES.UTF-8")]), Lang::Es);
        assert_eq!(locale(&[("LANG", "en_US.UTF-8")]), Lang::En);
        assert_eq!(locale(&[]), Lang::En);
        assert_eq!(
            locale(&[("LC_ALL", "C"), ("LANG", "es_ES.UTF-8")]),
            Lang::En
        );
        assert_eq!(
            locale(&[("LC_ALL", ""), ("LC_MESSAGES", "es_MX"), ("LANG", "en_US")]),
            Lang::Es
        );
    }

    #[test]
    fn a_typed_folder_is_made_absolute() {
        let home = std::env::temp_dir().join("home");
        let cwd = std::env::temp_dir().join("cwd");
        let typed = |input| typed_folder(input, Some(&home), &cwd);
        assert_eq!(typed("  ~  "), Ok(home.clone()));
        assert_eq!(typed("~/my models"), Ok(home.join("my models")));
        assert_eq!(typed("here/"), Ok(cwd.join("here")));
        assert_eq!(typed("a/../b/./c"), Ok(cwd.join("b").join("c")));
        assert_eq!(typed("~/.."), Ok(std::env::temp_dir()));
        let absolute = std::env::temp_dir().join("x");
        assert_eq!(typed(absolute.to_str().unwrap()), Ok(absolute.clone()));
        assert_eq!(typed("   "), Err("empty".into()));
        assert_eq!(typed("a\nb"), Err("character \\n".into()));
    }

    #[test]
    fn every_code_of_the_installer_is_put_into_words() {
        for texts in [&SPANISH, &ENGLISH] {
            assert_eq!(texts.explain("command-folder"), texts.command_folder);
            assert_eq!(texts.explain("not-a-folder"), texts.not_a_folder);
            assert_eq!(texts.explain("inside-program"), texts.inside_program);
            assert_eq!(texts.explain("empty"), texts.empty);
            assert_eq!(
                texts.explain("taken ggml.old"),
                format!("{} ggml.old", texts.taken)
            );
            assert_eq!(
                texts.explain("character $"),
                format!("{} '$'", texts.character)
            );
            assert_eq!(texts.explain("something new"), "something new");
        }
    }

    #[test]
    fn the_installer_is_told_the_choice_and_never_opens_the_wizard_again() {
        let mut choice = Choice {
            program: PathBuf::from("/opt/a b"),
            models: None,
        };
        let script = Path::new("/z/install.sh");
        let want = |parts: &[&str]| parts.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(
            installer_args(script, &choice),
            want(&["/z/install.sh", "--install-dir", "/opt/a b"])
        );
        choice.models = Some(PathBuf::from("/data/models"));
        assert_eq!(
            installer_args(script, &choice),
            want(&[
                "/z/install.sh",
                "--install-dir",
                "/opt/a b",
                "--models-dir",
                "/data/models"
            ])
        );
    }
}
