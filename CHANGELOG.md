# Changelog

All notable changes to IAMule are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/). The version is `NETWORK_VERSION` in
`crates/iamule-net/src/lib.rs`; the release notes of each tag are its section below.

## [0.11.0] - 2026-12-20

First public release.

### Added

- **Peer-to-peer inference over the internet.** `iamule` joins a network of nodes (libp2p over QUIC and TCP, with hole punching and relays) that serve open-weight models split across peers, layer by layer and expert by expert, with speculative decoding to hide the latency.
- **A model ladder.** The network serves the most capable model it can afford (GLM-4.7-Flash, Qwen3-14B or Qwen3-4B) and every node downloads only the pieces it holds, from Hugging Face and its ModelScope mirror, each verified by SHA-256.
- **Desktop app** (`iamule-app`): chat, network, models, downloads, credits and settings, a light/dark theme switch and a tray icon.
- **OpenAI-compatible API** for editors and agents (OpenCode, VS Code/Continue, Open WebUI…), with per-agent keys created from the app.
- **GPU back ends.** The Windows archive computes with CUDA on an NVIDIA GPU, with Vulkan on other GPUs and on the CPU otherwise, choosing by itself.
- **Installers** for Windows (per user, Start menu entry), Linux (per user, menu entry) and macOS (`.dmg`), with matching uninstallers that keep your models and settings.

### Known limitations

- The app is in Spanish only.
- The archives for **macOS Apple Silicon**, **Linux ARM64** and **Windows ARM64** are experimental: they are built automatically (CPU only, plus Vulkan on Linux) but have not been tried on real hardware yet. The macOS app is not notarized.
- The Linux archives compute on the CPU and with Vulkan; for CUDA on Linux, build with `build-cuda.sh`.
- There is no large public network yet: expect few peers.

[0.11.0]: https://github.com/dromeraarenas/iamule/releases/tag/v0.11.0
