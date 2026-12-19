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

- Releases use semver tags `vX.Y.Z`.
- Pushing a `v*` tag triggers `.github/workflows/release.yml`, which builds CPU release archives and publishes a GitHub Release.
- The single source of truth for the release version is `NETWORK_VERSION` in `crates/iamule-net/src/lib.rs` (also read by `release.bat` and `release.sh`). The tag must match `v` + `NETWORK_VERSION` exactly.

### GPU variant

The GPU variant is not built by CI yet. Building and shipping it in `.github/workflows/release.yml` requires:

- `iamule-cuda12` (`iamule` compiled with `--features cuda` via `build-cuda.bat` / `build-cuda.sh`), which needs CUDA Toolkit 12.8 (`nvcc`). Three NVIDIA redistributable archives are sufficient to compile it without a full toolkit installer: `cuda_nvcc`, `cuda_cudart` and `cuda_cccl` (12.8.1).
- The `cuda/` (cuBLAS/cuRAND) and `ggml/` (Vulkan backend and CPU variants) folders laid out by `iamule bundle --dir <folder>`.
- On Windows, `packaging/windows/install.ps1` already guards `iamule-cuda12.exe`, `cuda/` and `ggml/` with `Test-Path`, so the CPU-only zip installs cleanly.
- Without `IAMULE_CUDA12_SIZE`, `IAMULE_CUDA12_SHA256` and `IAMULE_RELEASE_URL` set at compile time, `crates/iamule/src/variant.rs` disables the CUDA relay and automatic GPU download cleanly.

## License and CLA

Contributions are accepted under **AGPL-3.0-only** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)) and require a signed Individual Contributor License Agreement (see [CLA.md](CLA.md)). A CLA bot requests signing on each pull request; PRs cannot be merged until the CLA is signed.
