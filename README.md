<p align="center">
  <img src="assets/icon/png/iamule-128.png" width="112" height="112" alt="IAMule">
</p>

<h1 align="center">IAMule</h1>

<p align="center">
  <b>Run large open-weight LLMs together, peer to peer, over the internet.</b><br>
  Your computer joins a network that serves models no single machine can hold.
</p>

<p align="center">
  <a href="https://github.com/dromeraarenas/iamule/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/dromeraarenas/iamule?include_prereleases&sort=semver"></a>
  <a href="https://github.com/dromeraarenas/iamule/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/dromeraarenas/iamule/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: AGPL-3.0-only" src="https://img.shields.io/badge/license-AGPL--3.0--only-blue"></a>
  <img alt="Platforms" src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-informational">
</p>

<p align="center">
  <b>English</b> · <a href="README.es.md">Español</a>
</p>

<p align="center">
  <a href="#download-and-install">Download</a> ·
  <a href="#first-steps">First steps</a> ·
  <a href="#use-it-from-your-editor-or-agent">Editors &amp; agents</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="docs/design.md">Technical guide</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/app-light.png">
    <img src="docs/img/app-dark.png" width="760" alt="The IAMule desktop app">
  </picture>
</p>

## Why IAMule

- 🌍 **Models bigger than your PC.** A model's layers and experts are split across many computers; each one downloads and holds only its share.
- ⚡ **Built for internet latency.** Speculative decoding and latency-aware chains hide the round trips between peers.
- 🪜 **The best model the network can afford.** Nodes choose together the most capable model they can run (GLM-4.7-Flash, Qwen3-14B or Qwen3-4B) and move up as more peers join.
- 🖥️ **Any hardware.** NVIDIA GPUs with CUDA, other GPUs with Vulkan, or the CPU — chosen automatically.
- 🔌 **OpenAI-compatible API.** Plug in OpenCode, VS Code/Continue, Open WebUI or your own agents.
- 🔒 **Your chats stay on your computer**, and nothing is downloaded without asking.

> **Status: early.** Nodes connect, split models and generate across peers, but there is no large public network yet: expect few peers. Feedback and issues are welcome.

## Download and install

Get the latest release from **[GitHub Releases](https://github.com/dromeraarenas/iamule/releases/latest)**. Each archive carries the command-line node (`iamule`), the desktop app (`iamule-app`) and an installer. Installing is per user, needs no administrator rights and downloads nothing else: models are fetched later, and only after you agree.

| System | Download | Install |
|---|---|---|
| **Windows** x64 | `iamule-<version>-windows-x64.zip` | Extract the zip, then double-click `install.cmd` in the **extracted** folder (it cannot run from inside the zip). The app opens when it finishes and is in the Start menu as *IAMule*. |
| **Linux** x86-64 | `iamule-<version>-linux-x86_64.tar.gz` | `mkdir iamule && tar xzf iamule-*-linux-x86_64.tar.gz -C iamule && cd iamule && sh install.sh`, then open a new terminal. The app is in your menu as *IAMule*. |
| **macOS** Apple Silicon *(experimental)* | `IAMule-<version>-macos-arm64.dmg` | Open the `.dmg` and drag *IAMule* to Applications. The app is not notarized: if macOS refuses to open it, right-click it and choose *Open*. |
| **Linux** ARM64 *(experimental)* | `iamule-<version>-linux-aarch64.tar.gz` | As for Linux x86-64. |
| **Windows** ARM64 *(experimental)* | `iamule-<version>-windows-arm64.zip` | As for Windows x64 (CPU only). |

*Experimental* archives are built automatically but have not been tried on real hardware yet: reports are welcome. Check each download against `SHA256SUMS` in the same release. On Windows the release can use an NVIDIA GPU (CUDA) or another GPU (Vulkan) when it finds one, and the CPU otherwise; nothing needs configuring.

**Uninstall:** Windows, *Settings → Apps → Installed apps → IAMule*; Linux, `sh uninstall.sh` in the install folder. Your models and settings are kept unless you add `-PurgeModels` / `--purge-models`.

## First steps

1. **Open the app** (*IAMule* in your menu, or `iamule-app`). It starts a node on this machine, joins the network and shows the chat, the network, the models and the downloads. The app is in Spanish for now (the labels below are its own); the theme switch and the ⚙ *Ajustes* (Settings) button are at the bottom of the sidebar.
2. **Chat.** Write in the chat box. The answer is computed by the network; the conversation stays on this computer.
3. **Share or not.** In *Ajustes*, *Compartir mi GPU y memoria* (share my GPU and memory) decides whether this computer serves models to others; *Conectar a internet* (connect to the internet) decides whether it joins the public network or only nodes on your local network.
4. **Models.** The first time it serves a model, IAMule says how much it would download and asks once. Models are kept in one folder you can see and change in *Ajustes → Carpeta de modelos*.

From a terminal the same node is `iamule`:

```bash
iamule                      # start a node (asks before downloading anything)
iamule status               # the network's model, your peers and what each one serves
iamule ask "Why is the sky blue?"
iamule --help               # every command and option
```

### Use it from your editor or agent

IAMule speaks the OpenAI API. In the app, open *Inicio → + Agente* to get a ready configuration (with its own key) for OpenCode, VS Code/Continue and other clients. From a terminal, `iamule api` serves the same API at `http://127.0.0.1:4665/v1`: use any API key and the model `auto`.

## Build from source

You need **Rust 1.96 or newer** (CI and releases use 1.100.0) from [rustup.rs](https://rustup.rs), plus:

- **Windows:** the Visual Studio Build Tools with the *Desktop development with C++* workload (MSVC x64).
- **Linux:** the libraries of the user interface:
  ```bash
  sudo apt-get install -y libfontconfig1-dev libxkbcommon-dev libwayland-dev libxcb1-dev \
    libx11-dev libxkbcommon-x11-dev libgl1-mesa-dev
  ```
- **macOS:** the Xcode Command Line Tools (`xcode-select --install`).

```bash
git clone https://github.com/dromeraarenas/iamule.git
cd iamule
cargo build --release
./target/release/iamule-app      # the desktop app
./target/release/iamule          # the node, from a terminal
```

This build computes on the CPU. For an **NVIDIA GPU** add the CUDA Toolkit 12.8 and run `build-cuda.bat` (Windows) or `build-cuda.sh` (Linux); to build the same archives as a release, with the CUDA and Vulkan back ends, run `release.bat` or `release.sh`. Details in the [technical guide](docs/design.md#nvidia-gpu).

## Learn more

- [Technical guide](docs/design.md): the model ladder, how a model is split across nodes, the local panel and API, platforms and GPUs, tests, the planner, the design ideas and the roadmap.
- [ARCHITECTURE.md](ARCHITECTURE.md): the crates and modules.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute, run the tests and cut a release.
- [CHANGELOG.md](CHANGELOG.md): what changed in each version.

## License

AGPL-3.0-only. © 2026 David Romera Arenas. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [CONTRIBUTING.md](CONTRIBUTING.md) (contributions are accepted under the [CLA](CLA.md)).
