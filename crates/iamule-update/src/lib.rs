//! IAMule updates, shared by the desktop app and `iamule update`.
//!
//! 1. [`latest`] asks GitHub for the latest release (no token). Pre-releases do not count.
//! 2. [`prepare`] downloads `SHA256SUMS` and `SHA256SUMS.sig` from that release, checks
//!    the signature with the key compiled into this build (and that it is this release's),
//!    downloads this platform's archive, checks its SHA-256 against the signed list and
//!    extracts it into a folder only this user can write. Every URL is built here from the
//!    version: nothing a server or a peer says is ever followed.
//! 3. [`start_installer`] runs the extracted installer in update mode and waits until it
//!    says it is running: it replaces the program (never models or configuration), keeps
//!    the current version if anything fails, and reopens the app.

mod archive;
mod verify;
mod version;

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

pub use archive::extract;
pub use verify::{check_signature, listed_sha256, trusted_comment, trusted_sha256};
pub use version::Version;

/// The GitHub repository releases come from.
pub const REPO: &str = "dromeraarenas/iamule";

/// The release signing key (minisign 2, SLH-DSA-SHA2-128s, key id 2F7520A34D2E453A). Its
/// secret half lives only on the maintainer's PC. `sign-release.ps1` reads it from here.
pub(crate) const PUBLIC_KEY_REAL: &str = "U0w6RS5NoyB1L/SjXdXMAt2ti49P7QhkSYtxm5b5Tmk3y2cXYd5neitQ";

// The end-to-end test builds its own app, with the `update-test` feature, against a local
// server and a throwaway key (both fixed when compiling: nothing at run time can change
// them). Without the feature these variables are not even read, and the release scripts
// refuse to build with them set.
#[cfg(feature = "update-test")]
const TEST_ORIGIN: Option<&str> = option_env!("IAMULE_UPDATE_TEST_ORIGIN");
#[cfg(not(feature = "update-test"))]
const TEST_ORIGIN: Option<&str> = None;
#[cfg(feature = "update-test")]
const TEST_KEY: Option<&str> = option_env!("IAMULE_UPDATE_TEST_KEY");
#[cfg(not(feature = "update-test"))]
const TEST_KEY: Option<&str> = None;

/// The key that must have signed a release's `SHA256SUMS`.
pub const PUBLIC_KEY: &str = match TEST_KEY {
    Some(key) => key,
    None => PUBLIC_KEY_REAL,
};
const API_ORIGIN: &str = match TEST_ORIGIN {
    Some(origin) => origin,
    None => "https://api.github.com",
};
const DOWNLOAD_ORIGIN: &str = match TEST_ORIGIN {
    Some(origin) => origin,
    None => "https://github.com",
};

/// The list of hashes of a release's archives, and its signature.
pub const SUMS: &str = "SHA256SUMS";
pub const SUMS_SIG: &str = "SHA256SUMS.sig";

/// Most bytes read from GitHub's answer, `SHA256SUMS` or its signature.
const MAX_SMALL: u64 = 1 << 20;
/// Most bytes of an archive (the Windows one is about 1 GB).
const MAX_ARCHIVE: u64 = 4 << 30;

/// The file, in an update's folder, where its installer says how it is going: `running`
/// as soon as it starts, then `ok <version>` or `failed: <why>`.
const RESULT_FILE: &str = "result.txt";
/// How long the installer has to say `running` before it is taken for blocked (a policy
/// that forbids scripts, a parse error) and the app stays open.
const STARTED_WITHIN: Duration = Duration::from_secs(10);
/// A `running` older than this is an installer that died half way.
const STALE_RUNNING: Duration = Duration::from_secs(3600);
/// An update folder with no result older than this is a leftover of a crashed download.
const STALE_DOWNLOAD: Duration = Duration::from_secs(24 * 3600);

/// Why an update did not happen. The app says each in the person's language.
#[derive(Debug)]
pub enum Error {
    /// There is no archive of this system and processor.
    Unsupported,
    /// IAMule runs as administrator (or root): the installer would too.
    Elevated,
    /// GitHub, or the download, failed (no network, an error status, a broken answer).
    Download(String),
    /// `SHA256SUMS.sig` does not validate `SHA256SUMS` with the compiled key, or it signs
    /// another release's list.
    BadSignature,
    /// The signed `SHA256SUMS` does not list this archive.
    NotListed(String),
    /// The archive's SHA-256 is not the signed one.
    Altered(String),
    /// The archive could not be extracted, or holds something it must not.
    Archive(String),
    /// The installer could not be started, or did not start.
    Install(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("there is no release archive for this system"),
            Self::Elevated => f.write_str(
                "IAMule is running as administrator; update it from a normal session",
            ),
            Self::Download(why) => write!(f, "the download failed: {why}"),
            Self::BadSignature => f.write_str(
                "SHA256SUMS.sig is not a valid signature of this release's SHA256SUMS by the IAMule release key",
            ),
            Self::NotListed(file) => write!(f, "the signed SHA256SUMS does not list {file}"),
            Self::Altered(file) => write!(f, "{file} is not the signed one (its SHA-256 differs)"),
            Self::Archive(why) => write!(f, "the archive could not be extracted: {why}"),
            Self::Install(why) => write!(f, "the installer could not be started: {why}"),
        }
    }
}

impl std::error::Error for Error {}

fn download_error(e: impl fmt::Display) -> Error {
    Error::Download(e.to_string())
}

/// The HTTP client for GitHub: the system's certificates (as the model downloads), HTTPS
/// only, and reads that give up after 30 s of silence.
pub fn agent() -> ureq::Agent {
    client(TEST_ORIGIN.is_none())
}

fn client(https_only: bool) -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .https_only(https_only)
        .user_agent(concat!("iamule/", env!("CARGO_PKG_VERSION")))
        .timeout_resolve(Some(Duration::from_secs(15)))
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .build()
        .new_agent()
}

/// The URL of GitHub's "latest release" of [`REPO`].
pub fn latest_url() -> String {
    latest_url_at(API_ORIGIN)
}

fn latest_url_at(origin: &str) -> String {
    format!("{origin}/repos/{REPO}/releases/latest")
}

/// The URL of `file` in the release of `version`: built here, only from the version
/// and a file name of ours.
pub fn release_url(version: Version, file: &str) -> String {
    release_url_at(DOWNLOAD_ORIGIN, version, file)
}

fn release_url_at(origin: &str, version: Version, file: &str) -> String {
    format!("{origin}/{REPO}/releases/download/v{version}/{file}")
}

/// A release on GitHub: its version and its notes (the release `body`, as written).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Release {
    pub version: Version,
    pub notes: String,
}

/// The release in GitHub's answer: its `tag_name`, unless it is a draft or a pre-release
/// or the tag is not `vX.Y.Z`, and its `body` (empty if missing or not text). Anything
/// else in the answer (its links) is ignored.
pub fn release_from_json(body: &str) -> Option<Release> {
    let json: serde_json::Value = serde_json::from_str(body).ok()?;
    let flag = |name| json.get(name).and_then(serde_json::Value::as_bool);
    if flag("draft") == Some(true) || flag("prerelease") == Some(true) {
        return None;
    }
    Some(Release {
        version: Version::parse(json.get("tag_name")?.as_str()?)?,
        notes: json
            .get("body")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned(),
    })
}

/// The web page of the release of `version`, or the list of releases with `None`.
/// Always on github.com: it is a page for people, not data a test build redirects.
pub fn release_page(version: Option<Version>) -> String {
    match version {
        Some(version) => format!("https://github.com/{REPO}/releases/tag/v{version}"),
        None => format!("https://github.com/{REPO}/releases"),
    }
}

/// The latest release on GitHub. A failure (no network, an error status, an answer
/// that does not parse) is an error for the caller to ignore.
pub fn latest(agent: &ureq::Agent) -> Result<Release, Error> {
    latest_at(agent, &latest_url())
}

fn latest_at(agent: &ureq::Agent, url: &str) -> Result<Release, Error> {
    let body = get_small(agent, url, &[("Accept", "application/vnd.github+json")])?;
    let text = String::from_utf8(body).map_err(download_error)?;
    release_from_json(&text).ok_or_else(|| Error::Download("GitHub's answer has no release".into()))
}

/// The latest release if it is newer than this build.
pub fn available(agent: &ureq::Agent) -> Result<Option<Version>, Error> {
    let latest = latest(agent)?.version;
    Ok((latest > Version::current()).then_some(latest))
}

fn get_small(agent: &ureq::Agent, url: &str, headers: &[(&str, &str)]) -> Result<Vec<u8>, Error> {
    let mut request = agent.get(url);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let mut response = request.call().map_err(download_error)?;
    response
        .body_mut()
        .with_config()
        .limit(MAX_SMALL)
        .read_to_vec()
        .map_err(download_error)
}

/// Downloads `url` into `dest`, at most `limit` bytes, telling `progress` the bytes so far
/// and the total when the server says it. Returns the SHA-256 of what it wrote.
fn download(
    agent: &ureq::Agent,
    url: &str,
    dest: &Path,
    limit: u64,
    progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<String, Error> {
    let mut response = agent.get(url).call().map_err(download_error)?;
    let total = response.body().content_length();
    if total.is_some_and(|t| t > limit) {
        return Err(Error::Download(format!("{url} is too big")));
    }
    let mut reader = response.body_mut().with_config().limit(limit).reader();
    let mut out = File::create_new(dest).map_err(download_error)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf).map_err(download_error)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n]).map_err(download_error)?;
        done += n as u64;
        progress(done, total);
    }
    out.sync_all().map_err(download_error)?;
    Ok(verify::hex(hasher))
}

/// The archive of `version` for this system and processor; `None` where there is none.
pub fn archive_name(version: Version) -> Option<String> {
    archive_for(version, std::env::consts::OS, std::env::consts::ARCH)
}

fn archive_for(version: Version, os: &str, arch: &str) -> Option<String> {
    let suffix = match (os, arch) {
        ("windows", "x86_64") => "windows-x64.zip",
        ("windows", "aarch64") => "windows-arm64.zip",
        ("linux", "x86_64") => "linux-x86_64.tar.gz",
        ("linux", "aarch64") => "linux-aarch64.tar.gz",
        ("macos", "aarch64") => "macos-arm64.tar.gz",
        _ => return None,
    };
    Some(format!("iamule-{version}-{suffix}"))
}

/// The installer inside an archive of this system.
pub const INSTALLER: &str = if cfg!(windows) {
    "install.ps1"
} else {
    "install.sh"
};

/// Whether this process runs as administrator (Windows, an elevated token) or as root.
/// The installer would inherit it, so such a process does not update.
#[cfg(windows)]
pub fn elevated() -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::Security::{
        GetTokenInformation, TOKEN_ELEVATION, TOKEN_QUERY, TokenElevation,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    let mut token: HANDLE = std::ptr::null_mut();
    let mut elevation = TOKEN_ELEVATION { TokenIsElevated: 0 };
    let mut size = 0u32;
    // SAFETY: the token handle is closed once read, and the buffer is a TOKEN_ELEVATION of
    // the size given.
    unsafe {
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return false;
        }
        let ok = GetTokenInformation(
            token,
            TokenElevation,
            (&raw mut elevation).cast(),
            size_of::<TOKEN_ELEVATION>() as u32,
            &mut size,
        );
        CloseHandle(token);
        ok != 0 && elevation.TokenIsElevated != 0
    }
}

#[cfg(unix)]
pub fn elevated() -> bool {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() == 0 }
}

/// Where updates are downloaded and extracted, each in a folder of its own: a folder only
/// this user can write (on Windows the user's temp folder; elsewhere the user's cache,
/// created 0700 and checked to be theirs), so no other account can swap the installer
/// between its check and its run, or plant the result file.
pub fn work_dir() -> Result<PathBuf, Error> {
    let dir = base_dir()?.join("iamule-update");
    private_dir(&dir)
        .map_err(|why| Error::Download(format!("the folder {} {why}", dir.display())))?;
    Ok(dir)
}

#[cfg(windows)]
fn base_dir() -> Result<PathBuf, Error> {
    Ok(std::env::temp_dir())
}

#[cfg(unix)]
fn base_dir() -> Result<PathBuf, Error> {
    let absolute = |name| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let home = absolute("HOME").ok_or_else(|| Error::Download("HOME is not set".into()))?;
    let cache = if cfg!(target_os = "macos") {
        home.join("Library").join("Caches")
    } else {
        absolute("XDG_CACHE_HOME").unwrap_or_else(|| home.join(".cache"))
    };
    Ok(cache.join("iamule"))
}

/// Creates `dir` if needed and checks it is a real folder (not a link or a junction).
#[cfg(windows)]
fn private_dir(dir: &Path) -> Result<(), String> {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let meta = fs::symlink_metadata(dir).map_err(|e| e.to_string())?;
    if !meta.is_dir() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err("is a link, not a folder".into());
    }
    Ok(())
}

/// Creates `dir` (mode 0700) if needed and checks it is a real folder of this user that
/// nobody else can write or read.
#[cfg(unix)]
fn private_dir(dir: &Path) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    match fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e.to_string()),
    }
    let meta = fs::symlink_metadata(dir).map_err(|e| e.to_string())?;
    if !meta.file_type().is_dir() {
        return Err("is a link, not a folder".into());
    }
    // SAFETY: geteuid has no preconditions and cannot fail.
    if meta.uid() != unsafe { libc::geteuid() } {
        return Err("belongs to another user".into());
    }
    if meta.mode() & 0o077 != 0 {
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// A release downloaded, checked and extracted, ready for its installer.
#[derive(Debug)]
pub struct Prepared {
    pub version: Version,
    /// This update's own folder.
    dir: PathBuf,
    /// The extracted archive, with the installer at its top.
    pub files: PathBuf,
}

impl Prepared {
    /// Where the installer says how it is going.
    fn result_file(&self) -> PathBuf {
        self.dir.join(RESULT_FILE)
    }
}

/// What [`prepare`] is doing, for a progress line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// Downloading the archive: bytes so far, and the total if known.
    Downloading(u64, Option<u64>),
    Verifying,
    Extracting,
}

/// Downloads, verifies and extracts the release `version` into a new folder of
/// [`work_dir`].
pub fn prepare(
    agent: &ureq::Agent,
    version: Version,
    progress: &mut dyn FnMut(Step),
) -> Result<Prepared, Error> {
    if elevated() {
        return Err(Error::Elevated);
    }
    let archive = archive_name(version).ok_or(Error::Unsupported)?;
    let origin = Origin {
        download: DOWNLOAD_ORIGIN,
        key: PUBLIC_KEY,
    };
    prepare_at(agent, &origin, version, &archive, &work_dir()?, progress)
}

/// Where a release comes from and who must have signed it.
struct Origin<'a> {
    download: &'a str,
    key: &'a str,
}

fn prepare_at(
    agent: &ureq::Agent,
    origin: &Origin,
    version: Version,
    archive: &str,
    work: &Path,
    progress: &mut dyn FnMut(Step),
) -> Result<Prepared, Error> {
    // A folder of its own, so two updates at once (the app and `iamule update`) and the
    // cleaning of finished ones never touch each other's files.
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = work.join(format!("v{version}-{}-{nanos}", std::process::id()));
    fs::create_dir(&dir).map_err(download_error)?;
    let prepared = fetch(agent, origin, version, archive, &dir, progress);
    if prepared.is_err() {
        let _ = fs::remove_dir_all(&dir);
    }
    prepared
}

fn fetch(
    agent: &ureq::Agent,
    origin: &Origin,
    version: Version,
    archive: &str,
    dir: &Path,
    progress: &mut dyn FnMut(Step),
) -> Result<Prepared, Error> {
    let url = |file| release_url_at(origin.download, version, file);
    // The signature first: an unsigned list is not even read for its hashes, and the
    // big archive is not downloaded for nothing.
    let sums = get_small(agent, &url(SUMS), &[])?;
    let signature = get_small(agent, &url(SUMS_SIG), &[])?;
    let signature = String::from_utf8(signature).map_err(|_| Error::BadSignature)?;
    let expected = trusted_sha256(origin.key, &sums, &signature, version, archive)?;

    // Hashed as it is written: what is checked is what was downloaded, in a folder no
    // other user can write.
    let path = dir.join(archive);
    let mut on_bytes = |done, total| progress(Step::Downloading(done, total));
    let actual = download(agent, &url(archive), &path, MAX_ARCHIVE, &mut on_bytes)?;
    progress(Step::Verifying);
    if actual != expected {
        return Err(Error::Altered(archive.into()));
    }

    progress(Step::Extracting);
    let files = dir.join("files");
    extract(&path, &files)?;
    let _ = fs::remove_file(&path);
    if !files.join(INSTALLER).is_file() {
        return Err(Error::Archive(format!("the archive has no {INSTALLER}")));
    }
    Ok(Prepared {
        version,
        dir: dir.to_path_buf(),
        files,
    })
}

/// How the installer runs in update mode.
#[derive(Debug, Clone)]
pub struct InstallerOptions {
    /// The folder of the program to replace: where the running program is.
    pub install_dir: PathBuf,
    /// A process (the app, or `iamule update`) the installer waits for before it starts.
    /// It is alive until the installer says it is running, so the installer can tell it
    /// from a later process that gets the same id.
    pub wait_pid: Option<u32>,
    /// Whether to open the app again when done.
    pub reopen: bool,
    /// Whether the installer shows its own window and waits for Enter at the end (from a
    /// terminal on Windows), or shows none (from the app).
    pub visible: bool,
}

/// Starts the extracted installer in update mode and waits until it says it is running.
/// An installer that ends first or says nothing in time (a policy that forbids scripts, a
/// broken script) is an [`Error::Install`]: the caller then stays as it is.
pub fn start_installer(prepared: &Prepared, options: &InstallerOptions) -> Result<Child, Error> {
    let result = prepared.result_file();
    let mut child = spawn_installer(&prepared.files, &result, options)
        .map_err(|e| Error::Install(e.to_string()))?;
    let deadline = Instant::now() + STARTED_WITHIN;
    loop {
        if fs::metadata(&result).is_ok_and(|m| m.len() > 0) {
            return Ok(child);
        }
        if let Ok(Some(status)) = child.try_wait() {
            return Err(Error::Install(format!(
                "it ended before it started ({status})"
            )));
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::Install(format!(
                "it did not start within {} s",
                STARTED_WITHIN.as_secs()
            )));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn spawn_installer(files: &Path, result: &Path, options: &InstallerOptions) -> io::Result<Child> {
    // Out of the app's job object if there is one (a job that kills its processes when the
    // app ends would kill the installer); a job that forbids that refuses the spawn.
    if cfg!(windows)
        && let Ok(child) = installer_at(files, result, options, true).spawn()
    {
        return Ok(child);
    }
    installer_at(files, result, options, false).spawn()
}

fn installer_at(
    files: &Path,
    result: &Path,
    options: &InstallerOptions,
    breakaway: bool,
) -> Command {
    let mut command = installer_command(&files.join(INSTALLER), options);
    command.current_dir(files);
    detach(&mut command, options.visible, breakaway);
    if cfg!(windows) {
        command.arg("-ResultFile").arg(result);
    } else {
        command.arg("--result-file").arg(result);
    }
    command
}

#[cfg(windows)]
fn installer_command(script: &Path, options: &InstallerOptions) -> Command {
    let mut command = Command::new(powershell());
    command
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(script)
        .arg("-Update")
        .arg("-InstallDir")
        .arg(&options.install_dir);
    if let Some(pid) = options.wait_pid {
        command.arg("-WaitPid").arg(pid.to_string());
    }
    if !options.reopen {
        command.arg("-NoLaunch");
    }
    if options.visible {
        command.arg("-Pause");
    }
    command
}

#[cfg(unix)]
fn installer_command(script: &Path, options: &InstallerOptions) -> Command {
    let mut command = Command::new("/bin/sh");
    command
        .arg(script)
        .arg("--update")
        .arg("--install-dir")
        .arg(&options.install_dir);
    if let Some(pid) = options.wait_pid {
        command.arg("--wait-pid").arg(pid.to_string());
    }
    if !options.reopen {
        command.arg("--no-launch");
    }
    command
}

/// The system's own PowerShell, not whatever `powershell` the PATH finds first.
#[cfg(windows)]
pub fn powershell() -> PathBuf {
    system_dir().join(r"WindowsPowerShell\v1.0\powershell.exe")
}

/// The Windows system folder (System32), as the system says it.
#[cfg(windows)]
fn system_dir() -> PathBuf {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
    let mut buf = [0u16; 260];
    // SAFETY: the buffer is as long as the length given; the call writes at most that.
    let n = unsafe { GetSystemDirectoryW(buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if n == 0 || n >= buf.len() {
        return PathBuf::from(r"C:\Windows\System32");
    }
    PathBuf::from(std::ffi::OsString::from_wide(&buf[..n]))
}

/// The installer outlives the process that starts it, and gets no window from the app.
#[cfg(windows)]
fn detach(command: &mut Command, visible: bool, breakaway: bool) {
    use std::os::windows::process::CommandExt;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    let window = if visible {
        CREATE_NEW_CONSOLE
    } else {
        CREATE_NO_WINDOW
    };
    let job = if breakaway {
        CREATE_BREAKAWAY_FROM_JOB
    } else {
        0
    };
    command.creation_flags(CREATE_NEW_PROCESS_GROUP | window | job);
}

#[cfg(unix)]
fn detach(command: &mut Command, _visible: bool, _breakaway: bool) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

/// How the installer of `prepared` ended (for a caller that waited for it), its folder
/// then removed. `None` if it said nothing or is still running.
pub fn take_outcome(prepared: &Prepared) -> Option<Result<Version, String>> {
    let outcome = fs::read_to_string(prepared.result_file())
        .ok()
        .and_then(|text| parse_result(&text));
    let _ = fs::remove_dir_all(&prepared.dir);
    outcome
}

/// How the last update an installer ran ended, so the app says it once: the newest
/// finished one is read and every finished update's folder removed. Updates still
/// downloading or installing are left alone; leftovers of crashed ones are removed once
/// old. `None` if there was none.
pub fn take_result() -> Option<Result<Version, String>> {
    take_result_in(&work_dir().ok()?)
}

fn take_result_in(work: &Path) -> Option<Result<Version, String>> {
    let age = |path: &Path| {
        fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .unwrap_or_default()
    };
    let mut newest: Option<(Duration, Result<Version, String>)> = None;
    for entry in fs::read_dir(work).ok()?.flatten() {
        let dir = entry.path();
        let file = dir.join(RESULT_FILE);
        let outcome = match fs::read_to_string(&file) {
            Ok(text) => match parse_result(&text) {
                Some(outcome) => outcome,
                None if age(&file) < STALE_RUNNING => continue,
                None => Err("the installer stopped before it finished".into()),
            },
            Err(_) => {
                if age(&dir) > STALE_DOWNLOAD {
                    let _ = fs::remove_dir_all(&dir);
                }
                continue;
            }
        };
        let when = age(&file);
        let _ = fs::remove_dir_all(&dir);
        if newest.as_ref().is_none_or(|(seen, _)| when < *seen) {
            newest = Some((when, outcome));
        }
    }
    newest.map(|(_, outcome)| outcome)
}

/// The installer's words: `None` while it says `running`.
fn parse_result(text: &str) -> Option<Result<Version, String>> {
    let text = text.trim_start_matches('\u{feff}').trim();
    if text == "running" {
        return None;
    }
    Some(match text.strip_prefix("ok ").and_then(Version::parse) {
        Some(version) => Ok(version),
        None => Err(text
            .strip_prefix("failed:")
            .unwrap_or(text)
            .trim()
            .to_string()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    #[test]
    fn the_urls_are_built_from_the_version_only() {
        let v = Version::parse("0.13.0").unwrap();
        assert_eq!(
            release_url_at("https://github.com", v, "iamule-0.13.0-windows-x64.zip"),
            "https://github.com/dromeraarenas/iamule/releases/download/v0.13.0/iamule-0.13.0-windows-x64.zip"
        );
        assert_eq!(
            latest_url_at("https://api.github.com"),
            "https://api.github.com/repos/dromeraarenas/iamule/releases/latest"
        );
    }

    #[cfg(not(feature = "update-test"))]
    #[test]
    fn a_build_without_the_test_feature_trusts_only_github_and_the_real_key() {
        assert_eq!(PUBLIC_KEY, PUBLIC_KEY_REAL);
        assert_eq!(
            latest_url(),
            "https://api.github.com/repos/dromeraarenas/iamule/releases/latest"
        );
        assert_eq!(
            release_url(Version::parse("0.13.0").unwrap(), SUMS),
            "https://github.com/dromeraarenas/iamule/releases/download/v0.13.0/SHA256SUMS"
        );
        assert!(agent().config().https_only());
    }

    #[test]
    fn each_platform_has_its_archive() {
        let v = Version::parse("0.13.0").unwrap();
        let name = |os, arch| archive_for(v, os, arch);
        assert_eq!(
            name("windows", "x86_64").unwrap(),
            "iamule-0.13.0-windows-x64.zip"
        );
        assert_eq!(
            name("windows", "aarch64").unwrap(),
            "iamule-0.13.0-windows-arm64.zip"
        );
        assert_eq!(
            name("linux", "x86_64").unwrap(),
            "iamule-0.13.0-linux-x86_64.tar.gz"
        );
        assert_eq!(
            name("linux", "aarch64").unwrap(),
            "iamule-0.13.0-linux-aarch64.tar.gz"
        );
        assert_eq!(
            name("macos", "aarch64").unwrap(),
            "iamule-0.13.0-macos-arm64.tar.gz"
        );
        assert_eq!(name("macos", "x86_64"), None);
        assert_eq!(name("freebsd", "x86_64"), None);
    }

    #[test]
    fn the_latest_release_is_its_tag_and_nothing_else() {
        let body = r#"{"tag_name":"v0.13.0","draft":false,"prerelease":false,
            "assets":[{"browser_download_url":"https://evil.example/x.zip"}]}"#;
        assert_eq!(
            release_from_json(body).map(|release| release.version),
            Version::parse("0.13.0")
        );
        for broken in [
            "",
            "not json",
            "{}",
            r#"{"tag_name":"v0.13.0-rc1"}"#,
            r#"{"tag_name":"v0.13.0","prerelease":true}"#,
            r#"{"tag_name":"v0.13.0","draft":true}"#,
            r#"{"tag_name":13}"#,
            r#"{"message":"API rate limit exceeded"}"#,
        ] {
            assert_eq!(release_from_json(broken), None, "{broken}");
        }
    }

    #[test]
    fn a_good_answer_gives_the_latest_release_with_its_notes() {
        let body = r####"{"tag_name":"v0.13.0","draft":false,"prerelease":false,
            "body":"### Added\n- Faster"}"####;
        let release = release_from_json(body).unwrap();
        assert_eq!(release.version, Version::parse("0.13.0").unwrap());
        assert_eq!(release.notes, "### Added\n- Faster");
    }

    #[test]
    fn a_release_without_a_text_body_has_empty_notes() {
        for body in [
            r#"{"tag_name":"v0.13.0"}"#,
            r#"{"tag_name":"v0.13.0","body":null}"#,
            r#"{"tag_name":"v0.13.0","body":7}"#,
        ] {
            assert_eq!(release_from_json(body).unwrap().notes, "");
        }
    }

    #[test]
    fn the_release_page_is_on_github_over_https() {
        assert_eq!(
            release_page(Version::parse("0.12.1")),
            "https://github.com/dromeraarenas/iamule/releases/tag/v0.12.1"
        );
        assert_eq!(
            release_page(None),
            "https://github.com/dromeraarenas/iamule/releases"
        );
    }

    #[test]
    fn the_installer_result_is_read() {
        let ok = Some(Ok(Version::parse("0.13.0").unwrap()));
        assert_eq!(parse_result("ok 0.13.0\r\n"), ok);
        assert_eq!(parse_result("\u{feff}ok 0.13.0"), ok);
        assert_eq!(
            parse_result("failed: IAMule is running"),
            Some(Err("IAMule is running".into()))
        );
        assert_eq!(parse_result("garbage"), Some(Err("garbage".into())));
        assert_eq!(parse_result("running\n"), None);
    }

    #[test]
    fn finished_updates_are_said_once_and_running_ones_left_alone() {
        let work = tempfile::tempdir().unwrap();
        let update = |name: &str, result: Option<&str>| {
            let dir = work.path().join(name);
            fs::create_dir(&dir).unwrap();
            if let Some(result) = result {
                fs::write(dir.join(RESULT_FILE), result).unwrap();
            }
            dir
        };
        let failed = update("v1-old", Some("failed: disk full"));
        std::thread::sleep(Duration::from_millis(50));
        let done = update("v2-done", Some("ok 9.9.9"));
        let running = update("v3-running", Some("running"));
        let downloading = update("v4-downloading", None);
        assert_eq!(
            take_result_in(work.path()),
            Some(Ok(Version::parse("9.9.9").unwrap()))
        );
        assert!(!failed.exists() && !done.exists());
        assert!(running.exists() && downloading.exists());
        assert_eq!(take_result_in(work.path()), None);
    }

    #[test]
    fn the_update_folder_is_a_real_folder_of_this_user() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join("iamule-update");
        private_dir(&dir).unwrap();
        private_dir(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&dir).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
            // Opened up by someone: closed again. A link in its place: refused.
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o777)).unwrap();
            private_dir(&dir).unwrap();
            assert_eq!(
                fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
            let link = base.path().join("link");
            std::os::unix::fs::symlink(&dir, &link).unwrap();
            assert!(private_dir(&link).is_err());
        }
        #[cfg(windows)]
        {
            // A junction (no privilege needed, unlike a symbolic link) is refused.
            let link = base.path().join("junction");
            let made = Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(&link)
                .arg(&dir)
                .output()
                .unwrap();
            assert!(made.status.success(), "{made:?}");
            assert!(private_dir(&link).is_err());
        }
    }

    fn prepared_with(script: &str) -> (tempfile::TempDir, Prepared) {
        let work = tempfile::tempdir().unwrap();
        let files = work.path().join("files");
        fs::create_dir(&files).unwrap();
        fs::write(files.join(INSTALLER), script).unwrap();
        let prepared = Prepared {
            version: Version::parse("9.9.9").unwrap(),
            dir: work.path().to_path_buf(),
            files,
        };
        (work, prepared)
    }

    fn quiet() -> InstallerOptions {
        InstallerOptions {
            install_dir: PathBuf::from("install dir"),
            wait_pid: None,
            reopen: false,
            visible: false,
        }
    }

    #[test]
    fn an_installer_that_says_it_runs_is_started() {
        // The result file is the last argument.
        let script = if cfg!(windows) {
            "[IO.File]::WriteAllText($args[-1], 'running')"
        } else {
            "for a; do last=$a; done; printf running > \"$last\""
        };
        let (_work, prepared) = prepared_with(script);
        let mut child = start_installer(&prepared, &quiet()).unwrap();
        child.wait().unwrap();
        assert_eq!(take_outcome(&prepared), None);
        assert!(!prepared.dir.exists());
    }

    #[test]
    fn an_installer_that_cannot_run_is_an_error() {
        // A script the shell refuses to parse ends without a word.
        let script = if cfg!(windows) {
            "function {"
        } else {
            "if then"
        };
        let (_work, prepared) = prepared_with(script);
        let started = Instant::now();
        let result = start_installer(&prepared, &quiet());
        assert!(matches!(result, Err(Error::Install(_))), "{result:?}");
        assert!(started.elapsed() < STARTED_WITHIN);
    }

    #[test]
    fn the_installer_runs_in_update_mode_from_the_extracted_folder() {
        let options = InstallerOptions {
            install_dir: PathBuf::from("install dir"),
            wait_pid: Some(42),
            reopen: false,
            visible: false,
        };
        let command = installer_at(Path::new("files"), Path::new("result.txt"), &options, false);
        let args: Vec<String> = command
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.iter().any(|a| a.ends_with(INSTALLER)), "{args:?}");
        let update = if cfg!(windows) { "-Update" } else { "--update" };
        let no_launch = if cfg!(windows) {
            "-NoLaunch"
        } else {
            "--no-launch"
        };
        assert!(args.contains(&update.to_string()), "{args:?}");
        assert!(args.contains(&no_launch.to_string()), "{args:?}");
        assert!(args.contains(&"42".to_string()), "{args:?}");
        assert!(args.contains(&"install dir".to_string()), "{args:?}");
        assert_eq!(args.last().map(String::as_str), Some("result.txt"));
        assert_eq!(command.get_current_dir(), Some(Path::new("files")));
    }

    // A local HTTP server answering each path with a fixed body (or 404), counting the
    // requests, for the download tests.
    struct Server {
        origin: String,
        hits: Arc<Mutex<Vec<String>>>,
    }

    fn serve(files: HashMap<String, Vec<u8>>) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let hits = Arc::new(Mutex::new(Vec::new()));
        let seen = hits.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut request = Vec::new();
                let mut byte = [0u8; 1];
                while !request.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                    request.push(byte[0]);
                }
                let text = String::from_utf8_lossy(&request);
                let path = text.split_whitespace().nth(1).unwrap_or("").to_string();
                seen.lock().unwrap().push(path.clone());
                let (status, body) = match files.get(&path) {
                    Some(body) => ("200 OK", body.clone()),
                    None => ("404 Not Found", Vec::new()),
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        Server { origin, hits }
    }

    const ARCHIVE: &str = "iamule-9.9.9-windows-x64.zip";

    fn fixture_release() -> HashMap<String, Vec<u8>> {
        let dir = "/dromeraarenas/iamule/releases/download/v9.9.9";
        HashMap::from([
            (
                format!("{dir}/{SUMS}"),
                include_bytes!("../fixtures/SHA256SUMS").to_vec(),
            ),
            (
                format!("{dir}/{SUMS_SIG}"),
                include_bytes!("../fixtures/SHA256SUMS.sig").to_vec(),
            ),
            (
                format!("{dir}/{ARCHIVE}"),
                include_bytes!("../fixtures/iamule-9.9.9-windows-x64.zip").to_vec(),
            ),
        ])
    }

    fn try_prepare(
        release: HashMap<String, Vec<u8>>,
    ) -> (Result<Prepared, Error>, Vec<String>, tempfile::TempDir) {
        let server = serve(release);
        let work = tempfile::tempdir().unwrap();
        let origin = Origin {
            download: &server.origin,
            key: include_str!("../fixtures/test-key.txt").trim(),
        };
        let version = Version::parse("9.9.9").unwrap();
        let result = prepare_at(
            &client(false),
            &origin,
            version,
            ARCHIVE,
            work.path(),
            &mut |_| {},
        );
        let hits = server.hits.lock().unwrap().clone();
        (result, hits, work)
    }

    #[test]
    fn a_signed_release_is_downloaded_checked_and_extracted() {
        let (result, hits, _work) = try_prepare(fixture_release());
        let prepared = result.unwrap();
        assert!(prepared.files.join(INSTALLER).is_file());
        assert!(prepared.files.join("readme.txt").is_file());
        assert_eq!(hits.len(), 3, "{hits:?}");
    }

    fn with(
        mut release: HashMap<String, Vec<u8>>,
        file: &str,
        body: Option<&[u8]>,
    ) -> HashMap<String, Vec<u8>> {
        let key = format!("/dromeraarenas/iamule/releases/download/v9.9.9/{file}");
        match body {
            Some(body) => release.insert(key, body.to_vec()),
            None => release.remove(&key),
        };
        release
    }

    #[test]
    fn a_bad_signature_downloads_no_archive() {
        let mut sums = include_bytes!("../fixtures/SHA256SUMS").to_vec();
        sums[0] = if sums[0] == b'0' { b'1' } else { b'0' };
        let (result, hits, work) = try_prepare(with(fixture_release(), SUMS, Some(&sums)));
        assert!(matches!(result, Err(Error::BadSignature)), "{result:?}");
        assert!(!hits.iter().any(|h| h.ends_with(ARCHIVE)), "{hits:?}");
        assert_eq!(fs::read_dir(work.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_missing_signature_installs_nothing() {
        let (result, _, _work) = try_prepare(with(fixture_release(), SUMS_SIG, None));
        assert!(matches!(result, Err(Error::Download(_))), "{result:?}");
    }

    #[test]
    fn an_archive_missing_from_the_sums_installs_nothing() {
        let server = serve(fixture_release());
        let work = tempfile::tempdir().unwrap();
        let origin = Origin {
            download: &server.origin,
            key: include_str!("../fixtures/test-key.txt").trim(),
        };
        let v = Version::parse("9.9.9").unwrap();
        let result = prepare_at(
            &client(false),
            &origin,
            v,
            "iamule-9.9.9-linux-x86_64.tar.gz",
            work.path(),
            &mut |_| {},
        );
        assert!(matches!(result, Err(Error::NotListed(_))), "{result:?}");
    }

    #[test]
    fn an_altered_archive_is_not_extracted() {
        let (result, _, work) = try_prepare(with(
            fixture_release(),
            ARCHIVE,
            Some(b"PK not the signed zip"),
        ));
        assert!(matches!(result, Err(Error::Altered(_))), "{result:?}");
        // Neither the archive nor anything extracted stays.
        assert_eq!(fs::read_dir(work.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_broken_answer_or_no_server_is_an_error_and_nothing_more() {
        let server = serve(HashMap::from([(
            "/repos/dromeraarenas/iamule/releases/latest".to_string(),
            b"<html>rate limited</html>".to_vec(),
        )]));
        let agent = client(false);
        assert!(latest_at(&agent, &latest_url_at(&server.origin)).is_err());
        assert!(latest_at(&agent, &format!("{}/missing", server.origin)).is_err());
        // A port nobody listens on.
        let closed = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        assert!(latest_at(&agent, &format!("http://{closed}/x")).is_err());
    }

    #[test]
    fn a_good_answer_gives_the_latest_release() {
        let server = serve(HashMap::from([(
            "/repos/dromeraarenas/iamule/releases/latest".to_string(),
            br#"{"tag_name":"v9.9.9","prerelease":false}"#.to_vec(),
        )]));
        let latest = latest_at(&client(false), &latest_url_at(&server.origin)).unwrap();
        assert_eq!(latest.version, Version::parse("9.9.9").unwrap());
    }

    #[test]
    fn the_real_client_refuses_plain_http() {
        let server = serve(HashMap::from([(
            "/repos/dromeraarenas/iamule/releases/latest".to_string(),
            br#"{"tag_name":"v9.9.9"}"#.to_vec(),
        )]));
        assert!(latest_at(&client(true), &latest_url_at(&server.origin)).is_err());
    }
}
