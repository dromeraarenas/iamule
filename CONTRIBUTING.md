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

- Releases use semver tags `vX.Y.Z`. The version is `NETWORK_VERSION` in `crates/iamule-net/src/lib.rs`; the workspace version in `Cargo.toml` must match it (a test checks it), and the tag must be `v` + that version.
- A tag `vX.Y.Z-rcN` publishes the same archives as a pre-release, to try the workflow before the real tag.
- Before tagging, add the version's section to `CHANGELOG.md`: it becomes the release notes.
- Pushing the tag triggers `.github/workflows/release.yml`: it builds the Linux x86-64 archive (CPU and Vulkan) and the experimental Linux aarch64, macOS arm64 and Windows arm64 archives (a failing one does not stop the release), and publishes the GitHub Release with the notes from `CHANGELOG.md`.
- **Windows** is built on a Windows machine with the MSVC build tools and the CUDA Toolkit 12.8, because its GPU build (`iamule-cuda12.exe`) needs `nvcc`, which the CI runners lack:
  ```bat
  release.bat
  gh release upload vX.Y.Z dist\iamule-X.Y.Z-windows-x64.zip
  ```
  then add the zip's line from `dist\SHA256SUMS` to the release's `SHA256SUMS` (`gh release download vX.Y.Z -p SHA256SUMS`, append, `gh release upload vX.Y.Z SHA256SUMS --clobber`). The archive carries `iamule.exe` (CPU, relays to the GPU build), `iamule-cuda12.exe`, `iamule-app.exe`, the `cuda\` and `ggml\` libraries and the installer.

## License and CLA

Contributions are accepted under **AGPL-3.0-only** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)) and require a signed Individual Contributor License Agreement (see [CLA.md](CLA.md)). A CLA bot requests signing on each pull request; PRs cannot be merged until the CLA is signed.
