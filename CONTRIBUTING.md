# Contributing to IAMule

Thank you for contributing to IAMule. For the crate and module layout, see [ARCHITECTURE.md](ARCHITECTURE.md). AI coding agents should also follow [AGENTS.md](AGENTS.md).

## Workflow

- **Trunk-based development:** `main` is protected and always releasable.
- Create short-lived branches from `main` named `feat/<topic>` or `fix/<topic>` and merge them back via pull request.
- There are no long-lived `develop` or `release` branches.

## Pull requests

- Every pull request requires **maintainer approval** and **green CI** before merging.
- Direct pushes to `main` are not allowed.

## Before opening a PR

Run these three checks locally:

```bash
cargo fmt --check
cargo clippy --all-targets --release
cargo test --release -- --skip models::tests
```

Tests that load real model files are marked `#[ignore]` and are optional locally. Run them sequentially so only one model is loaded in memory at a time:

```bash
IAMULE_TEST_MODEL=/path/to/Qwen3-4B-Q4_K_M.gguf \
IAMULE_TEST_MOE=/path/to/Qwen3-30B-A3B-first4.gguf \
  cargo test --release -p iamule -- --ignored --test-threads=1
```

## Add a language

The desktop app's texts are gettext catalogues in `crates/iamule-desktop/lang/`: the source language is English (the `msgid`), and each language is one file, `lang/<code>/LC_MESSAGES/iamule-desktop.po`. Slint bundles them (`with_bundled_translations`) and the Rust code reads the same files (`src/i18n.rs`), so nothing else needs registering.

1. Copy `lang/iamule-desktop.pot` to `lang/<code>/LC_MESSAGES/iamule-desktop.po` (`<code>` is the two-letter language code, e.g. `fr`).
2. Fill in the header (`Language:` and `Plural-Forms:`; `n > 1` for French is understood, every other language uses `n != 1`) and translate every `msgstr`. Keep the `{}` / `{n}` placeholders. Set `language-name` (the language in its own words, the one the selector shows) and `decimal-separator`. Entries with `msgctxt "rust"` are the texts the Rust code shows; the others are Slint's.
3. Run `cargo test --release -p iamule-desktop --test catalogues`: it fails on an empty translation, a placeholder that does not match, or an entry that no text uses.

After changing a text in a `.slint` file or in a `tr("…")` call, update the `.pot` and every `.po`: `slint-tr-extractor --no-default-translation-context -o lang/iamule-desktop.pot ui/*.slint` rebuilds the Slint part of the template (version 1.17.1, the one of the `slint` crate).

## Building

- **Rust:** minimum supported version is **1.96** (highest requirement among workspace dependencies; edition `2024` and `resolver = "3"` require at least `1.85`). CI and releases pin **1.100.0**.
- **Windows:** MSVC Build Tools (x64).
- **Linux:** Slint build dependencies:
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    libfontconfig1-dev libxkbcommon-dev libwayland-dev libxcb1-dev \
    libx11-dev libxkbcommon-x11-dev libgl1-mesa-dev
  ```
- **Optional CUDA support:** CUDA Toolkit 12.8 (`nvcc`) is only needed when building with `--features cuda` (`build-cuda.bat` / `build-cuda.sh`).

## Versions and releases

- Releases use semver tags `vX.Y.Z`: the workspace version in `Cargo.toml`, which the app, `iamule --version` and the archives show. The tag must be `v` + that version.
- The **network version** is separate: `NETWORK_VERSION` in `crates/iamule-net/src/lib.rs`. Nodes only take nodes of the same network version for peers, so raise it (to the version of the release that brings the change) only when a wire protocol, a message or manifest format, the DHT key or the way pieces are split changes so that nodes of the previous release could not follow, or when a release computes differently enough that its nodes must not be mixed with the previous ones. A release that changes none of that keeps it, and its nodes keep talking to the previous release's. Say which in the release's `CHANGELOG.md` section.
- A tag `vX.Y.Z-rcN` publishes the same archives as a pre-release, to try the workflow before the real tag.
- Before tagging, add the version's section to `CHANGELOG.md`: it becomes the release notes.
- Pushing the tag triggers `.github/workflows/release.yml`: it builds the Linux x86-64 archive (CPU and Vulkan) and the experimental Linux aarch64, macOS arm64 and Windows arm64 archives (a failing one does not stop the release), and publishes the GitHub Release with the notes from `CHANGELOG.md`.
- **Windows** is built on a Windows machine with the MSVC build tools and the CUDA Toolkit 12.8, because its GPU build (`iamule-cuda12.exe`) needs `nvcc`, which the CI runners lack:
  ```bat
  release.bat
  gh release upload vX.Y.Z dist\iamule-X.Y.Z-windows-x64.zip dist\iamule-X.Y.Z-windows-x64-setup.exe
  ```
  then add the two lines from `dist\SHA256SUMS` to the release's `SHA256SUMS` (`gh release download vX.Y.Z -p SHA256SUMS`, append, `gh release upload vX.Y.Z SHA256SUMS --clobber`). The archive carries `iamule.exe` (CPU, relays to the GPU build), `iamule-cuda12.exe`, `iamule-app.exe`, the `cuda\` and `ggml\` libraries and the installer.
- **setup.exe** (the "Next, Next" installer) is built by `release.bat` and `release-arm64.bat` through `packaging\windows\build-setup.ps1`, from the same files as the zip; it needs [Inno Setup](https://jrsoftware.org/isinfo.php) 6.7 or later (`winget install JRSoftware.InnoSetup`), and without it only the zip is built, with a warning. To rebuild it alone once `dist` is there: `powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-setup.ps1 -Version X.Y.Z -Require`. It only asks questions and runs `install.ps1`, so updates keep using the zip. It is not code-signed: Windows warns of an unknown publisher.
- **Installer tests** use throwaway folders and registry keys and only record the firewall commands: `packaging\windows\test-install.ps1 -Binary <iamule.exe>` and `sh packaging/unix/test-install.sh <iamule>`.
- **Sign the release** last, once `SHA256SUMS` lists every archive: the app and `iamule update` install nothing whose `SHA256SUMS.sig` does not validate with the release key compiled into them (`PUBLIC_KEY_REAL` in `crates/iamule-update/src/lib.rs`). The secret key lives only on the maintainer's PC, never in the repository, Gitea or GitHub secrets. With [minisign](https://jedisct1.github.io/minisign/) 2 installed (`winget install jedisct1.minisign`) and `gh` logged in:
  ```bat
  powershell -NoProfile -ExecutionPolicy Bypass -File sign-release.ps1 -Tag vX.Y.Z -SecretKey <path to the secret key>
  ```
  It downloads the release's final `SHA256SUMS` and checks that it lists every archive of the release; downloads every listed file and checks its SHA-256; checks that the Windows zip's line is the hash of the `dist\iamule-X.Y.Z-windows-x64.zip` that `release.bat` built on this PC (`-LocalDir` if it is elsewhere); shows the list and signs it only once you type `yes` (minisign then asks for the key's password in that console); verifies the signature with the public key read from `PUBLIC_KEY_REAL`; and uploads `SHA256SUMS.sig`. The trusted comment is `IAMule vX.Y.Z SHA256SUMS`, and the app accepts the signature only for that tag. Release candidates are not signed (the app never installs one) unless `-AllowRc`, and their signature names their own tag. If `SHA256SUMS` changes afterwards, sign it again. 0.12.0 is the first signed release.

  What the signature does not cover: the Linux, macOS and Windows ARM64 archives are built by GitHub Actions, and the script checks only that GitHub serves the files `SHA256SUMS` lists. Signing them trusts that the workflow (`.github/workflows/release.yml`), its runners and the actions it uses built them from the tagged code.
- The release scripts refuse to build with `IAMULE_UPDATE_TEST_ORIGIN` or `IAMULE_UPDATE_TEST_KEY` set. Those are read only with the `update-test` feature, which only `packaging/windows/test-update.ps1` enables to build an app that trusts a local server and a throwaway key; a test checks that a build without it trusts only GitHub over HTTPS and the real key.

## License and CLA

Contributions are accepted under **AGPL-3.0-only** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)) and require a signed Individual Contributor License Agreement (see [CLA.md](CLA.md)). A CLA bot requests signing on each pull request; PRs cannot be merged until the CLA is signed.
