//! `iamule setup`: the wizard the installers open when a person is at the terminal and
//! said no option, `install.sh` on Linux and macOS and `install.ps1` on Windows. It asks
//! where the program and the models go (on Windows, whether other nodes may connect) and
//! whether the app starts on login, and then runs that same script with the answers;
//! installing stays the script's job. An IAMule already installed is updated where it is.
//! Its texts are in Spanish or English.

use std::env::consts::EXE_SUFFIX;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, ensure};
use clap::Args;

use crate::term::{self, AMBER, BLUE, CYAN, GREEN, GREY, Lang, RED, Term};
use crate::{library, models_dir};

#[derive(Args, Debug)]
pub struct SetupArgs {
    /// The `install.sh` or `install.ps1` to run with the answers.
    #[arg(long, value_name = "FILE")]
    installer: PathBuf,
    /// The program folder offered first: the usual one, or where IAMule already is.
    #[arg(long, value_name = "DIR")]
    program_dir: PathBuf,
}

/// The exit code when the person gives up, which `install.cmd` tells from a failure.
const CANCELLED: i32 = 2;

/// Left in the program folder once the firewall rules exist (`firewall.ps1`).
const FIREWALL_MARKER: &str = "firewall.txt";

/// Where everything goes. No `models` means the folder in use is kept, so the installer
/// is not told about one.
#[derive(Debug, PartialEq, Eq)]
struct Choice {
    program: PathBuf,
    models: Option<PathBuf>,
    /// Add the firewall rules, which asks for an administrator. Only on a yes.
    firewall: bool,
    /// The app starts on login, as the installer does unless told not to.
    start: bool,
}

/// Whether the firewall rules of the IAMule in `program` exist.
fn has_rules(program: &Path) -> bool {
    program.join(FIREWALL_MARKER).exists()
}

/// Whether to ask about starting on login: there is an app to start, and no installation
/// has settled it yet (the installers leave the marker in `config`).
fn asks_start(installer: &Path, config: &Path) -> bool {
    let app = format!("iamule-app{EXE_SUFFIX}");
    installer.with_file_name(app).is_file() && !config.join("autostart-set").exists()
}

impl Choice {
    /// The rules were asked for and are not there: the administrator prompt was refused.
    fn rules_refused(&self) -> bool {
        self.firewall && !has_rules(&self.program)
    }
}

/// What the user typed as a folder: `~` is their home, a relative path starts in `cwd`,
/// quotes around it (Explorer copies paths that way) are dropped. An answer that names no
/// folder is refused with a code like the installer's.
fn typed_folder(input: &str, home: Option<&Path>, cwd: &Path) -> Result<PathBuf, String> {
    let input = input.trim();
    let input = input
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .unwrap_or(input);
    if input.is_empty() {
        return Err("empty".into());
    }
    if let Some(bad) = input.chars().find(|c| c.is_control()) {
        return Err(format!("character {}", bad.escape_default()));
    }
    let under_home = input.strip_prefix('~').and_then(|rest| {
        (rest.is_empty() || rest.starts_with(std::path::is_separator))
            .then(|| rest.trim_start_matches(std::path::is_separator))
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

fn is_powershell(installer: &Path) -> bool {
    installer
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ps1"))
}

/// The shell that runs `installer`, with the script as its first arguments.
fn installer_command(installer: &Path) -> Command {
    if !is_powershell(installer) {
        let mut sh = Command::new("sh");
        sh.arg(installer);
        return sh;
    }
    // Windows' own, never one planted beside the downloaded files.
    #[cfg(windows)]
    let program = iamule_update::powershell();
    #[cfg(not(windows))]
    let program = "powershell";
    let mut powershell = Command::new(program);
    powershell
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(installer);
    powershell
}

/// The options of `installer` for those folders, in the words of its shell.
fn folder_args(installer: &Path, program: &Path, models: Option<&Path>) -> Vec<OsString> {
    let (program_option, models_option) = if is_powershell(installer) {
        ("-InstallDir", "-ModelsDir")
    } else {
        ("--install-dir", "--models-dir")
    };
    let mut args = vec![program_option.into(), program.into()];
    if let Some(models) = models {
        args.push(models_option.into());
        args.push(models.into());
    }
    args
}

/// The arguments that install `choice`. A folder is always passed, so the installer does
/// not open the wizard again.
fn install_args(installer: &Path, choice: &Choice) -> Vec<OsString> {
    let mut args = folder_args(installer, &choice.program, choice.models.as_deref());
    let windows = is_powershell(installer);
    if !choice.start {
        let option = if windows {
            "-NoAutostart"
        } else {
            "--no-autostart"
        };
        args.push(option.into());
    }
    if windows {
        if choice.firewall {
            args.push("-Firewall".into());
        }
        args.push("-Steps".into());
    }
    args
}

/// Asks the installer, where the rules are, whether these folders can be used: `None` if
/// they can, else its code. Told while the answer can still be changed.
fn refusal(installer: &Path, program: &Path, models: Option<&Path>) -> Option<String> {
    let check = if is_powershell(installer) {
        "-Check"
    } else {
        "--check"
    };
    let output = installer_command(installer)
        .arg(check)
        .args(folder_args(installer, program, models))
        .stdin(Stdio::null())
        .output();
    match output {
        Ok(out) if out.status.success() => None,
        Ok(out) => {
            let code = String::from_utf8_lossy(&out.stdout).trim().to_string();
            Some(if code.is_empty() {
                out.status.to_string()
            } else {
                code
            })
        }
        Err(error) => Some(error.to_string()),
    }
}

/// The texts of the wizard in one language.
struct Texts {
    hello: &'static str,
    will_install: &'static str,
    will_update: &'static str,
    quick: &'static str,
    press_enter: &'static str,
    or_type: &'static str,
    ask_program: &'static str,
    ask_models: &'static str,
    models_take: &'static str,
    free: &'static str,
    enter: &'static str,
    ask_firewall: &'static str,
    firewall_note: &'static str,
    ask_start: &'static str,
    start_note: &'static str,
    yes: &'static str,
    yes_or_no: &'static str,
    no_rule_percent: &'static str,
    stop: &'static str,
    copy: &'static str,
    shortcuts: &'static str,
    firewall: &'static str,
    installed: &'static str,
    updated: &'static str,
    program: &'static str,
    models: &'static str,
    open_start: &'static str,
    open_mac: &'static str,
    open_menu: &'static str,
    opening: &'static str,
    no_firewall: &'static str,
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
    hello: "Hola, soy la mula de IAMule",
    will_install: "Voy a instalar en tu equipo IAMule",
    will_update: "Voy a actualizar tu IAMule a la versión",
    quick: "Tardo poco y no toco tus modelos.",
    press_enter: "Pulsa Intro para aceptar lo que te propongo,",
    or_type: "o escribe otra cosa.",
    ask_program: "¿Dónde instalo IAMule?",
    ask_models: "¿Dónde se guardan los modelos?",
    models_take: "Cada uno ocupa varios GB.",
    free: "Espacio libre:",
    enter: "Intro",
    ask_firewall: "¿Dejas que otros equipos se conecten?",
    firewall_note: "Crea una regla en el cortafuegos; pide administrador.",
    ask_start: "¿Arranco IAMule al iniciar sesión?",
    start_note: "En segundo plano, con su icono en la bandeja.",
    yes: "Sí",
    yes_or_no: "Responde sí o no.",
    no_rule_percent: "La carpeta lleva un %, así que no se crea la regla del cortafuegos.",
    stop: "Cerrando IAMule",
    copy: "Copiando archivos",
    shortcuts: "Creando los accesos directos",
    firewall: "Dando paso en el cortafuegos",
    installed: "¡Listo! IAMule ya está instalado.",
    updated: "¡Listo! IAMule ya está actualizado.",
    program: "Programa",
    models: "Modelos",
    open_start: "Ábrelo desde el menú Inicio, o en una terminal nueva:",
    open_mac: "Ábrelo con IAMule, en tu carpeta Aplicaciones, o en una terminal nueva:",
    open_menu: "Ábrelo desde el menú de aplicaciones, o en una terminal nueva:",
    opening: "La aplicación se abre ahora.",
    no_firewall: "Sin regla en el cortafuegos: puede que otros equipos no lleguen a ti.",
    failed: "No se ha podido instalar.",
    cancelled: "No se ha instalado nada.",
    empty: "Escribe una carpeta",
    character: "La ruta no puede llevar el carácter",
    not_a_folder: "Eso es un archivo, no una carpeta",
    command_folder: "Ahí va el enlace de la orden iamule: elige otra carpeta",
    taken: "La instalación sustituiría lo que ya hay en esa carpeta:",
    inside_program: "Los modelos no pueden ir dentro de la carpeta del programa",
};

const ENGLISH: Texts = Texts {
    hello: "Hello, I am the IAMule mule",
    will_install: "I will install on your computer IAMule",
    will_update: "I will update your IAMule to version",
    quick: "It is quick and your models are left alone.",
    press_enter: "Press Enter to accept what I propose,",
    or_type: "or type something else.",
    ask_program: "Where do I install IAMule?",
    ask_models: "Where are the models kept?",
    models_take: "Each takes several GB.",
    free: "Free space:",
    enter: "Enter",
    ask_firewall: "Do you let other computers connect?",
    firewall_note: "Adds a firewall rule; asks for an administrator.",
    ask_start: "Do I start IAMule when you log in?",
    start_note: "In the background, with its icon in the tray.",
    yes: "Yes",
    yes_or_no: "Answer yes or no.",
    no_rule_percent: "The folder holds a %, so no firewall rule is added.",
    stop: "Closing IAMule",
    copy: "Copying files",
    shortcuts: "Creating the shortcuts",
    firewall: "Allowing it in the firewall",
    installed: "Done! IAMule is installed.",
    updated: "Done! IAMule is updated.",
    program: "Program",
    models: "Models",
    open_start: "Open it from the Start menu, or in a new terminal:",
    open_mac: "Open it with IAMule, in your Applications folder, or in a new terminal:",
    open_menu: "Open it from your applications menu, or in a new terminal:",
    opening: "The app opens now.",
    no_firewall: "No firewall rule: other computers may not reach you.",
    failed: "It could not be installed.",
    cancelled: "Nothing was installed.",
    empty: "Write a folder",
    character: "The path cannot hold the character",
    not_a_folder: "That is a file, not a folder",
    command_folder: "The iamule command is linked there: choose another folder",
    taken: "Installing would replace what is already in that folder:",
    inside_program: "The models cannot go inside the program folder",
};

impl Texts {
    fn of(lang: Lang) -> &'static Self {
        match lang {
            Lang::Es => &SPANISH,
            Lang::En => &ENGLISH,
        }
    }

    /// The words for a code of the installer's check; one it does not know is shown as is.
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

    /// The words for a `##step` of `install.ps1`.
    fn step(&self, name: &str) -> Option<&'static str> {
        match name {
            "stop" => Some(self.stop),
            "copy" => Some(self.copy),
            "shortcuts" => Some(self.shortcuts),
            "firewall" => Some(self.firewall),
            _ => None,
        }
    }
}

/// The questions, one line each: Enter takes what is proposed. Every one gives `None`
/// when the input ends: nothing is taken as said.
struct Prompt<R, W> {
    input: R,
    out: W,
    term: Term,
    texts: &'static Texts,
}

impl<R: BufRead, W: Write> Prompt<R, W> {
    fn question(&mut self, question: &str, note: &str) -> Result<()> {
        writeln!(
            self.out,
            "  {} {}  {}",
            self.term.paint(BLUE, "?"),
            self.term.strong(question),
            self.term.paint(GREY, note)
        )?;
        Ok(())
    }

    fn answer(&mut self, proposed: &str) -> Result<Option<String>> {
        writeln!(
            self.out,
            "    {}",
            self.term
                .paint(CYAN, &format!("{}: {proposed}", self.texts.enter))
        )?;
        write!(self.out, "    > ")?;
        self.out.flush()?;
        let mut line = String::new();
        if self.input.read_line(&mut line)? == 0 {
            return Ok(None);
        }
        Ok(Some(line.trim().to_string()))
    }

    fn complain(&mut self, why: &str) -> Result<()> {
        writeln!(self.out, "    {}", self.term.paint(AMBER, why))?;
        Ok(())
    }

    /// `offered`, or another folder typed, once `problem` finds nothing against it.
    fn folder(
        &mut self,
        question: &str,
        note: &str,
        offered: &Path,
        problem: impl Fn(&Path) -> Option<String>,
    ) -> Result<Option<PathBuf>> {
        let home = std::env::home_dir();
        let cwd = std::env::current_dir()?;
        self.question(question, note)?;
        loop {
            let Some(typed) = self.answer(&offered.display().to_string())? else {
                return Ok(None);
            };
            let folder = if typed.is_empty() {
                Ok(offered.to_path_buf())
            } else {
                typed_folder(&typed, home.as_deref(), &cwd)
            };
            let found = match folder {
                Ok(folder) => match problem(&folder) {
                    None => return Ok(Some(folder)),
                    Some(found) => found,
                },
                Err(found) => found,
            };
            let why = self.texts.explain(&found);
            self.complain(&why)?;
        }
    }

    fn yes(&mut self, question: &str, note: &str) -> Result<Option<bool>> {
        self.question(question, note)?;
        loop {
            let Some(typed) = self.answer(self.texts.yes)? else {
                return Ok(None);
            };
            match typed.to_lowercase().as_str() {
                "" | "s" | "si" | "sí" | "y" | "yes" => return Ok(Some(true)),
                "n" | "no" => return Ok(Some(false)),
                _ => self.complain(self.texts.yes_or_no)?,
            }
        }
    }

    /// The folders, unless IAMule is `installed` in `offered`; with `windows`, the
    /// firewall, until its rules exist; with `asks_start`, starting on login. `None` if the
    /// person gives up.
    fn choose(
        &mut self,
        offered: &Path,
        installed: bool,
        windows: bool,
        asks_start: bool,
        current: &Path,
        problem: impl Fn(&Path, Option<&Path>) -> Option<String>,
    ) -> Result<Option<Choice>> {
        let mut choice = Choice {
            program: offered.to_path_buf(),
            models: None,
            firewall: false,
            start: true,
        };
        if !installed {
            let texts = self.texts;
            let Some(program) =
                self.folder(texts.ask_program, "", offered, |dir| problem(dir, None))?
            else {
                return Ok(None);
            };
            let note = match library::free_space(current) {
                Some(free) => format!("{} {} {} GB", texts.models_take, texts.free, free >> 30),
                None => texts.models_take.into(),
            };
            // Checked with the program folder just chosen: the one in use may be inside.
            let Some(models) = self.folder(texts.ask_models, &note, current, |dir| {
                problem(&program, Some(dir))
            })?
            else {
                return Ok(None);
            };
            choice.models = (models != current).then_some(models);
            choice.program = program;
        }
        if windows && !has_rules(&choice.program) {
            if choice.program.to_string_lossy().contains('%') {
                self.complain(self.texts.no_rule_percent)?;
            } else {
                let Some(firewall) = self.yes(self.texts.ask_firewall, self.texts.firewall_note)?
                else {
                    return Ok(None);
                };
                choice.firewall = firewall;
            }
        }
        if asks_start {
            let Some(start) = self.yes(self.texts.ask_start, self.texts.start_note)? else {
                return Ok(None);
            };
            choice.start = start;
        }
        Ok(Some(choice))
    }
}

/// The steps of the installation, each marked once it is over. No figures: the
/// installers give none.
struct Steps<W> {
    out: W,
    term: Term,
    current: Option<&'static str>,
}

impl<W: Write> Steps<W> {
    fn start(&mut self, name: &'static str) -> Result<()> {
        self.end(true)?;
        self.current = Some(name);
        if self.term.colour.is_some() {
            // It blinks, where the terminal knows how.
            write!(self.out, "  \x1b[5m{} {name}…", self.term.paint(BLUE, "●"))?;
            self.out.flush()?;
        }
        Ok(())
    }

    fn end(&mut self, done: bool) -> Result<()> {
        let Some(name) = self.current.take() else {
            return Ok(());
        };
        // Over the line that said it was under way.
        if self.term.colour.is_some() {
            write!(self.out, "\r\x1b[K")?;
        }
        let mark = if done {
            self.term.paint(GREEN, "✓")
        } else {
            self.term.paint(RED, "✗")
        };
        writeln!(self.out, "  {mark} {name}")?;
        Ok(())
    }
}

/// Runs the installer with `choice`, showing its steps. What it says when it ends is
/// left out: the wizard says it in its own words.
fn install(term: Term, texts: &'static Texts, installer: &Path, choice: &Choice) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let result = dir.path().join("result.txt");
    let mut command = installer_command(installer);
    command.args(install_args(installer, choice));
    if is_powershell(installer) {
        command.arg("-ResultFile").arg(&result);
    }
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("running the installer")?;
    let said = child.stdout.take().context("the installer has no output")?;
    // Shown once the step under way has its mark: until then the line is not over.
    let mut complaints = child.stderr.take().context("the installer has no errors")?;
    let complaints = std::thread::spawn(move || {
        let mut text = Vec::new();
        let _ = complaints.read_to_end(&mut text);
        text
    });
    let mut steps = Steps {
        out: std::io::stdout(),
        term,
        current: None,
    };
    // `install.sh` names no steps: copying is what it does.
    if !is_powershell(installer) {
        steps.start(texts.copy)?;
    }
    for line in BufReader::new(said).split(b'\n') {
        let line = line?;
        let line = String::from_utf8_lossy(&line);
        let line = line.trim_end();
        if let Some(name) = line.strip_prefix("##step ") {
            if let Some(words) = texts.step(name) {
                steps.start(words)?;
            }
        } else if line.starts_with("IAMule will not start") {
            steps.end(true)?;
            println!("  {}", term.paint(AMBER, line));
        }
    }
    let status = child.wait().context("running the installer")?;
    // Refused, IAMule stays installed: only the step of the rules says so.
    steps.end(status.success() && !choice.rules_refused())?;
    if !status.success() {
        println!("  {}", term.paint(RED, texts.failed));
    }
    // `failed: <why>`, with a byte order mark; else what it complained of.
    match std::fs::read_to_string(&result) {
        Ok(why) if !status.success() => {
            println!("  {}", why.trim_start_matches('\u{feff}').trim());
        }
        _ => {
            let text = complaints.join().unwrap_or_default();
            let text = String::from_utf8_lossy(&text);
            if !text.trim().is_empty() {
                eprintln!("  {}", text.trim());
            }
        }
    }
    ensure!(status.success(), "the installer failed ({status})");
    Ok(())
}

/// The models folder as the installed program says it, else `fallback`.
fn models_folder(program: &Path, fallback: &Path) -> String {
    let binary = program.join(format!("iamule{EXE_SUFFIX}"));
    let said = Command::new(binary).args(["models", "--dir"]).output();
    let folders = said.ok().filter(|out| out.status.success()).map(|out| {
        let lines = String::from_utf8_lossy(&out.stdout);
        lines.lines().collect::<Vec<_>>().join(", ")
    });
    folders
        .filter(|folders| !folders.is_empty())
        .unwrap_or_else(|| fallback.display().to_string())
}

/// The greeting, before any question.
fn greeting(term: Term, texts: &Texts, installed: bool, asks: bool) -> String {
    let will = if installed {
        texts.will_update
    } else {
        texts.will_install
    };
    let mut lines = vec![
        term.paint(BLUE, texts.hello),
        term.strong(&format!("{will} {}.", env!("CARGO_PKG_VERSION"))),
        term.paint(GREY, texts.quick),
    ];
    if asks {
        lines.push(String::new());
        lines.push(term.paint(GREY, texts.press_enter));
        lines.push(term.paint(GREY, texts.or_type));
    }
    format!("\n{}\n", term.beside(term::MULE, &lines, 5))
}

/// Where everything ended up and how to open it.
fn closing(term: Term, texts: &Texts, installed: bool, choice: &Choice, models: &str) -> String {
    let windows = cfg!(windows);
    let done = if installed {
        texts.updated
    } else {
        texts.installed
    };
    let open = if windows {
        texts.open_start
    } else if cfg!(target_os = "macos") {
        texts.open_mac
    } else {
        texts.open_menu
    };
    let place =
        |what: &str, path: &str| format!("{}{path}", term.paint(GREY, &format!("{what:<10}")));
    let mut lines = vec![
        term.paint(GREEN, done),
        String::new(),
        place(texts.program, &choice.program.display().to_string()),
        place(texts.models, models),
        String::new(),
        open.to_string(),
        term.paint(CYAN, "iamule"),
    ];
    if choice.rules_refused() {
        lines.push(String::new());
        lines.push(term.paint(AMBER, texts.no_firewall));
    }
    // `install.ps1` opens the app it installs.
    if windows && choice.program.join("iamule-app.exe").is_file() {
        lines.push(String::new());
        lines.push(term.paint(GREY, texts.opening));
    }
    format!("\n{}\n", term.beside(term::HEAD, &lines, 1))
}

pub fn run(args: SetupArgs) -> Result<()> {
    let no_terminal = "setup asks questions and needs a terminal; run the installer with options";
    ensure!(std::io::stdin().is_terminal(), no_terminal);
    let term = term::stdout().context(no_terminal)?;
    let texts = Texts::of(term.lang);
    let installer = args.installer.as_path();
    let offered = args.program_dir.as_path();
    let installed = offered.join(format!("iamule{EXE_SUFFIX}")).is_file();
    let windows = is_powershell(installer);
    let asks_start = asks_start(installer, &models_dir::config_dir()?);
    // Updating asks only what is not settled yet.
    let asks = !installed || asks_start || (windows && !has_rules(offered));
    println!("{}", greeting(term, texts, installed, asks));

    let current = models_dir::current().path.clone();
    let mut prompt = Prompt {
        input: std::io::stdin().lock(),
        out: std::io::stdout(),
        term,
        texts,
    };
    let chosen = prompt.choose(
        offered,
        installed,
        windows,
        asks_start,
        &current,
        |program, models| refusal(installer, program, models),
    )?;
    let Some(choice) = chosen else {
        println!("\n  {}", texts.cancelled);
        std::process::exit(CANCELLED);
    };
    println!();
    install(term, texts, installer, &choice)?;
    let chosen_models = choice.models.as_deref().unwrap_or(&current);
    let models = models_folder(&choice.program, chosen_models);
    println!("{}", closing(term, texts, installed, &choice, &models));
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    const PLAIN: Term = Term {
        colour: None,
        width: Some(100),
        lang: Lang::Es,
    };

    /// The choice made by typing `typed`, and what was shown. Nothing is installed.
    fn choose(
        typed: &str,
        offered: &Path,
        installed: bool,
        windows: bool,
    ) -> (Option<Choice>, String) {
        choose_all(typed, offered, installed, windows, false)
    }

    /// The same, asking about starting on login too if `asks_start`.
    fn choose_all(
        typed: &str,
        offered: &Path,
        installed: bool,
        windows: bool,
        asks_start: bool,
    ) -> (Option<Choice>, String) {
        let mut prompt = Prompt {
            input: Cursor::new(typed.as_bytes().to_vec()),
            out: Vec::new(),
            term: PLAIN,
            texts: &SPANISH,
        };
        let current = std::env::temp_dir().join("modelos");
        let choice = prompt
            .choose(
                offered,
                installed,
                windows,
                asks_start,
                &current,
                |dir, _| dir.ends_with("taken").then(|| "taken ggml".into()),
            )
            .unwrap();
        (choice, String::from_utf8(prompt.out).unwrap())
    }

    #[test]
    fn enter_takes_what_is_proposed() {
        let offered = std::env::temp_dir().join("programa ñ");
        let (choice, shown) = choose("\n\n\n", &offered, false, true);
        let proposed = Choice {
            program: offered.clone(),
            models: None,
            firewall: true,
            start: true,
        };
        assert_eq!(choice, Some(proposed));
        for part in ["¿Dónde instalo IAMule?", "cortafuegos", "programa ñ"] {
            assert!(shown.contains(part), "{shown}");
        }
        assert!(!shown.contains('\x1b'), "{shown}");
    }

    #[test]
    fn a_folder_the_installer_refuses_is_asked_again() {
        let offered = std::env::temp_dir().join("programa");
        let taken = std::env::temp_dir().join("taken");
        let other = std::env::temp_dir().join("a & b's");
        let typed = format!(
            "{}\n\"{}\"\n\nquizá\nno\n",
            taken.display(),
            other.display()
        );
        let (choice, shown) = choose(&typed, &offered, false, true);
        let chosen = Choice {
            program: other,
            models: None,
            firewall: false,
            start: true,
        };
        assert_eq!(choice, Some(chosen));
        assert!(shown.contains("ggml"), "{shown}");
        assert!(shown.contains(SPANISH.yes_or_no), "{shown}");
    }

    #[test]
    fn an_installation_is_updated_where_it_is() {
        let offered = std::env::temp_dir().join("programa");
        let (choice, shown) = choose("", &offered, true, false);
        assert_eq!(choice.map(|c| c.program), Some(offered.clone()));
        assert_eq!(shown, "");
        let (choice, shown) = choose("n\n", &offered, true, true);
        assert_eq!(choice.map(|c| c.firewall), Some(false));
        assert!(!shown.contains(SPANISH.ask_program), "{shown}");
    }

    #[test]
    fn the_end_of_the_input_is_never_a_yes() {
        let offered = std::env::temp_dir().join("programa");
        assert_eq!(choose("", &offered, false, true).0, None);
        assert_eq!(choose("\n\n", &offered, false, true).0, None);
        assert_eq!(choose("", &offered, true, true).0, None);
    }

    #[test]
    fn starting_on_login_is_asked_and_enter_says_yes() {
        let offered = std::env::temp_dir().join("programa");
        let start = |typed| choose_all(typed, &offered, true, false, true);
        let (choice, shown) = start("\n");
        assert_eq!(choice.map(|c| c.start), Some(true));
        assert!(shown.contains(SPANISH.ask_start), "{shown}");
        assert_eq!(start("no\n").0.map(|c| c.start), Some(false));
        assert_eq!(start("").0, None);
    }

    #[test]
    fn starting_on_login_is_asked_once_and_only_with_an_app() {
        let zip = tempfile::tempdir().unwrap();
        let config = tempfile::tempdir().unwrap();
        let installer = zip.path().join("install.sh");
        assert!(!asks_start(&installer, config.path()));
        let app = zip.path().join(format!("iamule-app{EXE_SUFFIX}"));
        std::fs::write(app, "").unwrap();
        assert!(asks_start(&installer, config.path()));
        std::fs::write(config.path().join("autostart-set"), "").unwrap();
        assert!(!asks_start(&installer, config.path()));
    }

    #[test]
    fn a_folder_with_a_percent_sign_is_not_asked_about_the_firewall() {
        let offered = std::env::temp_dir().join("100% IAMule");
        let (choice, shown) = choose("", &offered, true, true);
        assert_eq!(choice.map(|c| c.firewall), Some(false));
        assert!(shown.contains(SPANISH.no_rule_percent), "{shown}");
    }

    #[test]
    fn a_typed_folder_is_made_absolute() {
        let home = std::env::temp_dir().join("home");
        let cwd = std::env::temp_dir().join("cwd");
        let typed = |input| typed_folder(input, Some(&home), &cwd);
        assert_eq!(typed("  ~  "), Ok(home.clone()));
        assert_eq!(typed("~/my models"), Ok(home.join("my models")));
        assert_eq!(typed("\"~/my models\""), Ok(home.join("my models")));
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
            for step in ["stop", "copy", "shortcuts", "firewall"] {
                assert!(texts.step(step).is_some(), "{step}");
            }
        }
    }

    #[test]
    fn each_installer_is_told_the_choice_in_its_own_words() {
        let mut choice = Choice {
            program: PathBuf::from("/opt/a b"),
            models: None,
            firewall: false,
            start: true,
        };
        let sh = Path::new("/z/install.sh");
        let ps1 = Path::new("/z/install.ps1");
        let want = |parts: &[&str]| parts.iter().map(OsString::from).collect::<Vec<_>>();
        assert_eq!(
            install_args(sh, &choice),
            want(&["--install-dir", "/opt/a b"])
        );
        assert_eq!(
            install_args(ps1, &choice),
            want(&["-InstallDir", "/opt/a b", "-Steps"])
        );
        choice.models = Some(PathBuf::from("/data/models"));
        choice.firewall = true;
        assert_eq!(
            install_args(sh, &choice),
            want(&["--install-dir", "/opt/a b", "--models-dir", "/data/models"])
        );
        assert_eq!(
            install_args(ps1, &choice),
            want(&[
                "-InstallDir",
                "/opt/a b",
                "-ModelsDir",
                "/data/models",
                "-Firewall",
                "-Steps"
            ])
        );
        choice.models = None;
        choice.firewall = false;
        choice.start = false;
        assert_eq!(
            install_args(sh, &choice),
            want(&["--install-dir", "/opt/a b", "--no-autostart"])
        );
        assert_eq!(
            install_args(ps1, &choice),
            want(&["-InstallDir", "/opt/a b", "-NoAutostart", "-Steps"])
        );
    }

    #[test]
    fn a_step_is_marked_when_the_next_starts() {
        let mut steps = Steps {
            out: Vec::new(),
            term: PLAIN,
            current: None,
        };
        steps.start("uno").unwrap();
        steps.start("dos").unwrap();
        steps.end(false).unwrap();
        assert_eq!(String::from_utf8(steps.out).unwrap(), "  ✓ uno\n  ✗ dos\n");
    }
}
