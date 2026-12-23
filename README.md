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
- 🪜 **The best model the network can afford.** Nodes choose together the most capable model they can run (from Qwen3.6-35B-A3B down to Qwen3-4B, all of them with a tool format for agents) and move up as more peers join.
- 🖥️ **Any hardware.** NVIDIA GPUs with CUDA, other GPUs with Vulkan, or the CPU — chosen automatically.
- 🔌 **OpenAI-compatible API.** Plug in OpenCode, VS Code/Continue, Open WebUI or your own agents.
- 🔒 **Your chats stay on your computer**, and nothing is downloaded without asking. The optional web search of the chat (off by default) sends only its queries to the search engine you choose.

> **Status: early.** Nodes connect, split models and generate across peers, but there is no large public network yet: expect few peers. Feedback and issues are welcome.

## Download and install

Get the latest release from **[GitHub Releases](https://github.com/dromeraarenas/iamule/releases/latest)**. Each archive carries the command-line node (`iamule`), the desktop app (`iamule-app`) and an installer. Installing is per user, needs no administrator rights and downloads nothing else: models are fetched later, and only after you agree.

| System | Download | Install |
|---|---|---|
| **Windows** x64 | `iamule-<version>-windows-x64-setup.exe` | Double-click it: *Next, Next*, choosing the program and models folders. The app is in the Start menu as *IAMule*. Or take `iamule-<version>-windows-x64.zip`, extract it and double-click `install.cmd` in the **extracted** folder (it cannot run from inside the zip). |
| **Linux** x86-64 | `iamule-<version>-linux-x86_64.tar.gz` | `mkdir iamule && tar xzf iamule-*-linux-x86_64.tar.gz -C iamule && cd iamule && sh install.sh`. A wizard in the terminal asks for the folders; then open a new terminal. The app is in your menu as *IAMule*. |
| **macOS** Apple Silicon *(experimental)* | `IAMule-<version>-macos-arm64.dmg` | Open the `.dmg` and drag *IAMule* to Applications. The app is not notarized: if macOS refuses to open it, right-click it and choose *Open*. |
| **Linux** ARM64 *(experimental)* | `iamule-<version>-linux-aarch64.tar.gz` | As for Linux x86-64. |
| **Windows** ARM64 *(experimental)* | `iamule-<version>-windows-arm64.zip` | As for Windows x64 (CPU only; `…-windows-arm64-setup.exe` or the zip). |

*Experimental* archives are built automatically but have not been tried on real hardware yet: reports are welcome. Check each download against `SHA256SUMS` in the same release. On Windows the release can use an NVIDIA GPU (CUDA) or another GPU (Vulkan) when it finds one, and the CPU otherwise; nothing needs configuring.

**The installers.** `setup.exe` installs for your user without an administrator; the one thing that asks for one is its ticked box *Allow other nodes to connect*, which adds a Windows firewall rule for IAMule (refuse it and IAMule is installed anyway). It is not code-signed, so Windows warns of an unknown publisher. Run again over an installation, it updates it where it is, and only offers the firewall box if the rule is not there yet. Uninstalling removes only what IAMule put in its folders. On Linux the wizard only appears when you run `sh install.sh` yourself in a terminal with no options; from a script, or with `--models-dir DIR` / `--install-dir DIR`, it asks nothing.

**Uninstall:** Windows, *Settings → Apps → Installed apps → IAMule*; Linux, `sh uninstall.sh` in the install folder. Your models and settings are kept unless you add `-PurgeModels` / `--purge-models`.

## First steps

1. **Open the app** (*IAMule* in your menu, or `iamule-app`). It starts a node on this machine, joins the network and shows the chat, the network, the models and the downloads. The app speaks English and Spanish: it starts in your system language, and *Settings → Appearance → Language* changes it at once (and remembers it). The theme switch and the ⚙ *Settings* button are at the bottom of the sidebar. The labels below are the Spanish ones; in English they read *Settings*, *Search the internet from the chat*, *Share my GPU and memory*, *Connect to the internet* and *Models folder*.

   The first time, it asks how to connect before starting anything: **Internet** (nodes all over the world; they see your IP address and the app tries to open a router port) or **Local only** (your network). A checkbox, on by default, lets the node download the model it chooses and share it (up to about 20 GB, depending on the PC and the network).
2. **Chat.** Write in the chat box. The answer is computed by the network; the conversation stays on this computer. Optionally, *Ajustes → Buscar en internet desde el chat* (search the web from the chat, **off by default**) lets the model look something up: the app searches DuckDuckGo (or your own SearXNG instance, set in the same page), gives the model a few trimmed results and the answer cites its sources under a foldable *Buscado: …* row. Only the search queries leave your computer, and only to that search engine; the rest of the chat stays local. Measured with Qwen3-4B (the base of the ladder): it asked for the search in 4 of 4 current-events questions and cited the sources each time, and did not search for a plain one; Qwen3-14B and GLM-4.7-Flash are not measured yet. Small models can still misquote a source, so check the link.
3. **Share or not.** In *Ajustes*, *Compartir mi GPU y memoria* (share my GPU and memory) decides whether this computer serves models to others; *Conectar a internet* (connect to the internet) decides whether it joins the public network or only nodes on your local network.
4. **Bigger models.** The first time, the node takes whatever model the network can afford. Later, when the network could run a more capable one, the app asks first (*La red puede con …: Cambiar y descargar* / *Ahora no*; in English *Switch and download* / *Not now*) and keeps serving the current one until you answer. After *Not now* it asks again in 7 days, or sooner for a different model. Moving down stays automatic, and so does moving to a model whose pieces are already on disk. The command line and the web panel do not ask. Nodes answer on their own, so some may move up while others stay on the previous model.
5. **Memory.** *Ajustes → Memoria* sets how much the node may take: *RAM para IAMule* (RAM for IAMule, 30–90 %, default 70 %) and *Memoria de la GPU para IAMule* (GPU memory for IAMule, 50–95 %, default 90 %), each a share of the free memory plus what IAMule already uses. Saving restarts the node. From a terminal: `iamule serve --ram-share 60 --gpu-share 85`, or the variables `IAMULE_RAM_SHARE` / `IAMULE_GPU_SHARE`; both win over the app's setting, which is kept in `memory-share.txt` in the config folder (if the app itself starts with one of those variables, the setting it fixes says so).
6. **Models.** The first time it serves a model, IAMule says how much it would download and asks once. Models are kept in one folder you can see and change in *Ajustes → Carpeta de modelos*.

From a terminal the same node is `iamule`:

```bash
iamule                      # start a node (asks before downloading anything)
iamule status               # the network's model, your peers and what each one serves
iamule ask "Why is the sky blue?"
iamule --help               # every command and option
```

### Use it from your editor or agent

IAMule speaks the OpenAI API. In the app, open *Inicio → + Agente* to get a ready configuration (with its own key) for OpenCode, VS Code/Continue and other clients. From a terminal, `iamule api` serves the same API at `http://127.0.0.1:4665/v1`: use any API key and the model `auto`.

Every client needs the same three values:

| | The app | `iamule api` |
|---|---|---|
| Base URL | `http://127.0.0.1:4667/v1` | `http://127.0.0.1:4665/v1` |
| API key | the agent's key (`iam-<name>-…`) | any text |
| Model | `auto` (or `iamule/auto`), or a model id from `/v1/models` such as `qwen3-4b` | the same |

`auto` lets the network choose the best model it can run; a fixed id asks for that one. An agent created in the app can also be given a fixed model (*Modelo* in its page), which wins over what the client asks for.

**What *+ Agente* does.** It creates an agent with a key of its own: its requests are listed in its page, *Quitar acceso* (remove access) revokes the key (the agent stays in the list as «Sin acceso»), *Renombrar* (rename) changes its name (the key stays) and *Borrar* (delete) removes the agent and its key from the list, with confirmation, so its name can be used again (its past requests stay in the totals). The agent's page shows the address, the key and the model, and *Copiar configuración* (copy configuration) copies them in three formats: *OpenCode* (the JSON below), *Continue* (the YAML below) and *Genérico* (generic: the three values as text). *Configurar OpenCode por mí* (set up OpenCode for me) writes the OpenCode JSON into OpenCode's global configuration (`$XDG_CONFIG_HOME/opencode/opencode.json`, else `~/.config/opencode/opencode.json`): it adds the `iamule` provider and keeps everything else, makes IAMule the default model only if there was none, keeps a copy of the original file as `opencode.json.iamule.bak` and writes nothing if the file is not plain JSON (comments, or an `opencode.jsonc` beside it).

#### Clients

| Client | Status | Notes |
|---|---|---|
| `curl` / any OpenAI SDK | ✅ tested | Chat, streaming and `tools` |
| [OpenCode](https://opencode.ai) 2.6.6 | ✅ tested | Wrote `hola.py` and a working `todo.html` with Qwen3-4B |
| VS Code + [Continue](https://continue.dev) | ✅ tested | Chat answered with `auto` |
| [Orca](https://github.com/stablyai/orca) 1.4.0 | ✅ tested | Its built-in OpenCode reads the project's `opencode.json`; wrote `todo2.html` |
| [Cline](https://cline.bot) / [Roo Code](https://roocode.com) | ⬜ untested | Recipe from their docs |
| VS Code Copilot Chat | ⬜ untested | Recipe from VS Code's docs |
| [Aider](https://aider.chat) | ⬜ untested | Recipe from its docs |
| [Open WebUI](https://openwebui.com) | ⬜ untested | Recipe below |
| Google Antigravity (`agy`) | ❌ not possible | Its app, IDE and CLI accept only Google's Gemini models, not an OpenAI-compatible endpoint |

**OpenCode.** Put this in `opencode.json` at the root of the project (it affects only that project) or let the app write it into the global file. It is what *Copiar configuración → OpenCode* gives:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "iamule": {
      "name": "IAMule",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:4667/v1", "apiKey": "iam-opencode-…" },
      "models": {
        "auto": { "name": "IAMule Auto", "limit": { "context": 32768, "output": 1024 } }
      }
    }
  },
  "model": "iamule/auto",
  "small_model": "iamule/auto"
}
```

Then `opencode` (or `opencode run "…"`) in that folder. Two keys matter: `small_model` is the model OpenCode titles the chats with, and without it OpenCode asks the small model of its other providers (a cloud one, which may fail with "quota exceeded"); `limit` stops OpenCode from asking for 32k answer tokens, whose cache (about 6 GB for Qwen3-4B) does not fit in an 8 GB GPU. Another model is one more entry under `models` (for example `"qwen3-4b": { "name": "Qwen3 4B", "limit": { … } }`) and `iamule/qwen3-4b` in OpenCode's model picker. If `opencode run` waits forever without reaching the API, its background service is stuck: close it (or end the `opencode serve` process) and try again.

<p align="center"><img src="docs/img/clients/opencode-todo.png" width="640" alt="OpenCode writing todo.html with IAMule Auto"></p>

**VS Code + Continue.** In Continue's `config.yaml` (gear icon → *Open configuration*), add the model under `models:`; a new file also needs `name: …`, `version: 1.0.0` and `schema: v1` at the top. It is what *Copiar configuración → Continue* gives:

```yaml
models:
  - name: IAMule Auto
    provider: openai
    model: iamule/auto
    apiBase: http://127.0.0.1:4667/v1
    apiKey: iam-continue-…
    roles: [chat, edit, apply]
    capabilities: [tool_use]
    defaultCompletionOptions:
      contextLength: 32768
      maxTokens: 1024
```

`capabilities: [tool_use]` lets Continue's *Agent* mode offer its tools to a model it does not know; `maxTokens` stops Continue from asking for 4096 answer tokens by default, whose cache, added to *Agent* mode's long prompt, does not fit in an 8 GB GPU (the node answers `no-room-memory`).

<p align="center"><img src="docs/img/clients/continue.png" width="640" alt="Continue in VS Code answering with IAMule Auto"></p>

**Orca.** [Orca](https://github.com/stablyai/orca) runs OpenCode inside (*OpenCode 2 Chat*): open the project folder with the `opencode.json` above and pick *IAMule / IAMule Auto* in the model list.

<p align="center"><img src="docs/img/clients/orca-models.png" width="640" alt="Orca's model list with the IAMule models"> <img src="docs/img/clients/orca-todo.png" width="640" alt="Orca writing todo2.html with Qwen3 4B through IAMule"></p>

**Cline / Roo Code.** Settings → *API Provider*: **OpenAI Compatible**. *Base URL* `http://127.0.0.1:4667/v1`, *API Key* the agent's key, *Model* `auto`; under *Model Configuration*, *Context Window* 32768 and *Max Output Tokens* 1024. Roo Code needs native tool calling, which the API has.

**VS Code Copilot Chat.** Model picker → *Manage Language Models* → *Add Models* → *Custom Endpoint*, API type *Chat Completions*. In the `chatLanguageModels.json` it opens, give the model `"id": "auto"`, `"url": "http://127.0.0.1:4667/v1/chat/completions"`, `"toolCalling": true` (agent mode hides models without it), `"maxInputTokens": 32768` and `"maxOutputTokens": 1024`, and the agent's key as `apiKey`. Business and Enterprise plans need an administrator to allow models with your own key; completions in the editor still use GitHub's.

**Aider.** `OPENAI_API_BASE=http://127.0.0.1:4667/v1`, `OPENAI_API_KEY=<the key>`, then `aider --model openai/auto`.

**Open WebUI.** *Admin Panel → Settings → Connections → OpenAI API*: URL `http://127.0.0.1:4667/v1` and the key (or the variables `OPENAI_API_BASE_URL` and `OPENAI_API_KEY`). In Docker, `127.0.0.1` is the container itself: use `http://host.docker.internal:4667/v1`, or `--network=host` on Linux.

**Google Antigravity.** Not possible today: the Antigravity app accepts only a Gemini API key against Google's own endpoint, and the `agy` CLI only Gemini or a Gemini-compatible endpoint (`GOOGLE_GEMINI_BASE_URL`), not the OpenAI API.

#### Tools and limits

Agents that call tools (OpenCode and other coding agents) work too: the API takes OpenAI's `tools` and `tool_choice`, writes the tools in each model's own chat format and returns the model's calls as `tool_calls` (streamed or not). `tool_choice: "none"` leaves the tools out; `"required"` forces a call: the answer starts inside the model's own call format, so it comes back as `tool_calls`; a named function (`{"type": "function", "function": {"name": "…"}}`) also fixes which one. Either one without `tools`, or naming a function that is not offered, is a 400 error. A forced answer cut by `max_tokens` before the call ends comes back as text. Agents such as OpenCode send `auto` by default. Tool calling works with the Qwen3, Qwen3.5/3.6/3.8, Qwen4, GLM (4.5, 4.7, 5.3), Nemotron (3.5 Lightning, Cascade 3), SenseNova, Maxwell, Raon and Muse Glimmer models (with Muse Glimmer, `tool_choice: "required"` cannot force a call: its format names the tool before the call, so only a named function is forced); `auto` sends a request with tools only to one of those. Gemma 4, Nemotron Bolt, gpt-oss, Hy3, Flint, Inkling, MiniCPM5 and Nanbeige do not support tools yet: a request that names one of them with `tools` gets a 400 error.

- **Small models and tools.** A coding agent's system prompt is long (OpenCode's is about 6000 tokens). With it, Qwen3-4B follows short, concrete requests ("create todo.html with a to-do list in under 30 lines") and calls `write`, but for open requests ("create an app") it sometimes writes the code as text in the chat instead of creating the file; `tool_choice: "required"` removes that (10 of 10 short "create an app" requests came back as a `write` call, against 0 of 10 with `auto`). Larger models (Qwen3.5/3.6, GLM) should follow tools better; they have not been measured with OpenCode yet.
- **Context and answer length.** The API does not advertise a context length: tell the client 32768 tokens. Keep the answer limit at about 1024 tokens on an 8 GB GPU, since the node reserves cache for the whole answer; a conversation that no longer fits gets OpenAI's `context_length_exceeded` error, which agents use to shorten it.
- **Speed.** Measured with OpenCode on an RTX 3060 Ti with Qwen3-4B: 16.5 tokens/s, with 97 % of the prompt reused from the cache across turns.

## Updates

The app looks for new versions by itself: when it starts, and at most once a day, it asks GitHub for the latest release (`api.github.com`, with no account or token). **When it asks, GitHub sees your IP address.** Turn it off in Settings → Updates → "Check for updates" and the app makes no request by itself; "Check now", next to it, still asks when you press it. When it finds a new version the app asks whether to update (only once per version on its own; if you say no, the icon stays). A node of the network that announces a newer version only makes the app ask GitHub sooner (at most once every six hours): nothing is ever downloaded from another node.

When there is a new version, Settings → Updates shows **Update to X.Y.Z**. Once you confirm, the app downloads your system's archive with `SHA256SUMS` and `SHA256SUMS.sig`, only from this project's GitHub releases, and checks that `SHA256SUMS.sig` is a valid [minisign](https://jedisct1.github.io/minisign/) signature (post-quantum SLH-DSA) by the release key built into the app, made for that very version, and that the archive's SHA-256 is the one listed. If anything does not match, it installs nothing and says why. Otherwise it stops the node, closes, runs the installer in update mode (it replaces the program only: your models and settings stay) and opens again; if the installation fails, the current version stays. On macOS the update installs as `install.sh` does, not into an `IAMule.app` copied from the `.dmg`.

From a terminal, `iamule update` does the same, and `iamule update --check` only says whether there is a new version. Releases are signed from 0.12.0 on. To check a download by hand:

```bash
minisign -Vm SHA256SUMS -x SHA256SUMS.sig -P U0w6RS5NoyB1L/SjXdXMAt2ti49P7QhkSYtxm5b5Tmk3y2cXYd5neitQ
sha256sum -c SHA256SUMS --ignore-missing
```

## Privacy and security

- **What other nodes see.** When you ask, the conversation (with the web results and, if you turned it on, your PC's hardware line) goes to one *coordinator* node of the network, which reads the text to write the answer. The nodes that run the model's layers only see intermediate numbers (activations), not the text, but those can be partly reversed: do not send passwords or secrets. To keep the text on your PC, run `iamule api --local`: your machine reads and writes the words and the network only runs the layers.
- **Web search** in the chat is off by default. When on, your searches go to DuckDuckGo (or your own SearXNG); the results are passed to the model as untrusted text, and the app never opens links or runs anything by itself.
- **The local API** answers only on this machine by default. If you serve it on another address (`--http`), other machines get only the OpenAI routes (`/v1/…`); managing models, downloads and agent keys stays on this PC.
- **"Only agents with a key"** protects the API from clients (editors, agents, web pages) and from other machines, not from programs running as your user. The app and the panel talk to the local API with a per-installation token kept in your config folder (`local.token`, beside `identity.key`); any program running as you can read that file.
- **Found a vulnerability?** Please report it privately, as [SECURITY.md](SECURITY.md) explains.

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
