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
- 🔒 **You know who can read your chats.** They are saved on your computer, but the computers that answer can read them: do not write passwords or private data. Models are downloaded only if you allow it: the app has it ticked from the start when you connect over the Internet, and you can turn it off. The web search of the chat (on from the start with Internet, and you can turn it off) sends only its searches to the search engine you choose.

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

**Start with the system.** After installing, IAMule starts when you log in, in the background (its icon in the tray), unless you say no in the installer (`-NoAutostart` in `install.ps1`, `--no-autostart` in `install.sh`). To stop that: Windows, *Task Manager → Startup apps → IAMule → Disable*; Linux, delete `~/.config/autostart/iamule.desktop`; macOS, delete `~/Library/LaunchAgents/org.iamule.app.plist`. Updates do not turn it back on.

**The installers.** `setup.exe` installs for your user without an administrator; the one thing that asks for one is its ticked box *Allow other nodes to connect*, which adds a Windows firewall rule for IAMule (refuse it and IAMule is installed anyway). It is not code-signed, so Windows warns of an unknown publisher. Run again over an installation, it updates it where it is, and only offers the boxes (firewall, start with Windows) that are not settled yet. Uninstalling removes only what IAMule put in its folders. The terminal wizard (`install.cmd` from the zip, `sh install.sh`) asks the same and only appears when you run it yourself in a terminal with no options; from a script, or on Linux with `--models-dir DIR` / `--install-dir DIR`, it asks nothing.

**Uninstall:** Windows, *Settings → Apps → Installed apps → IAMule*; Linux, `sh uninstall.sh` in the install folder. Your models and settings are kept unless you add `-PurgeModels` / `--purge-models`.

## First steps

1. **Open the app** (*IAMule* in your menu, or `iamule-app`). It starts a node on this machine, joins the network and shows the chat, the network, the models and the downloads. The app speaks English and Spanish: it starts in your system language, and *Settings → General → Language* changes it at once (and remembers it). The ⚙ *Settings* button is at the bottom of the sidebar; the theme and the language are chosen there. The labels below are the Spanish ones; in English they read *Settings*, *Search the internet from the chat*, *Share my GPU and memory*, *Connect to the internet* and *Models folder*.

   The first time, it asks how to connect before starting anything: **Internet** (nodes all over the world; they see your IP address and the app tries to open a router port) or **Local only** (your network). A checkbox lets the node download by itself the model the network recommends and share it (up to about 20 GB, depending on the PC and the network, never past 70 % of the free disk space). Before moving up to a bigger model later, the app asks. It is ticked from the start for **Internet**; with **Local only** nothing is downloaded unless you set the box yourself. Turn it off any time in *Settings → Models → Download model pieces*.
2. **Chat.** Write in the chat box. The answer is computed by the network: the conversation is saved on this computer, and whoever answers can read it (see [Privacy and security](#privacy-and-security)). *Ajustes → Privacidad → Buscar en internet desde el chat* (search the web from the chat; **on from the start with Internet**, and with Local only just if you turn it on) lets the model look something up: the app searches DuckDuckGo (or your own SearXNG instance, set in the same page), gives the model a few trimmed results and the answer cites its sources under a foldable *Buscado: …* row. The search engine gets only the searches, not the rest of the chat. Whoever answers gets the whole chat, with the search results. Measured with Qwen3-4B (the base of the ladder): it asked for the search in 4 of 4 current-events questions and cited the sources each time, and did not search for a plain one; Qwen3-14B and GLM-4.7-Flash are not measured yet. Small models can still misquote a source, so check the link.

   **Files.** The paperclip under the chat box attaches text and code files (UTF-8, up to 4 MB each) and PDF files (up to 32 MB, with up to 4 MB of text; of a PDF with text only the text is read, photos inside it included in none; pages without text of their own, as in a scan, are read on your PC with a text recognizer (PP-OCRv6; about 6 MB downloaded the first time) and go as text, which may have mistakes, so they also serve a model that does not understand images; if the model does, a page with little text, or mostly a photo or a chart, goes as a picture too, as many as fit among the 8 images of a question, and if the recognizer cannot be loaded the pages go as pictures only; one that needs a password is refused); they go with your question and travel with the conversation, and their text is saved with the chat on your disk. You can also drag files from your file manager and drop them on the window while the chat is on screen: they are attached to the open chat with the same limits, and a folder is refused with a notice. On Linux this works under X11 only; in a Wayland session dropping files does nothing, so use the paperclip. It also attaches pictures (PNG, JPEG, WebP), audio (WAV, MP3, M4A, OGG, Opus) and video (MP4, MOV). Audio, and the sound of a video, is turned into text on your PC (the first time it downloads what that takes, about 1 GB); the sound itself never leaves your PC, only its text. Pictures and video frames are experimental, for now only on Windows x64 and only with a model that understands images, and the computer that coordinates the answer receives them; with a model that does not, a video goes with its sound alone. Each block of code of an answer can be saved to a file and the whole answer as Markdown or as a PDF (written with the fonts of your PC; bold and links go as plain text, and characters your fonts lack, such as emoji, do not show); HTML and SVG blocks can also be opened in the browser, inside a closed frame that loads nothing from the internet and does not run the page's scripts. A saved file is exactly what the model wrote, without that protection: check it before opening it. An answer in which the model starts repeating the same thing over and over is stopped there, with a note saying so.
3. **Share or not.** In *Ajustes*, *Compartir mi GPU y memoria* (share my GPU and memory) decides whether this computer serves models to others; *Conectar a internet* (connect to the internet) decides whether it joins the public network or only nodes on your local network.
4. **Bigger models.** The first time, the node takes whatever model the network can afford. Later, when the network could run a more capable one and downloads are allowed (see above), the app asks first (*La red puede usar …*: *Descargar* / *Ahora no*; in English *The network can use …*: *Download* / *Not now*) and keeps serving the current one until you answer. After *Not now* it asks again once the app is restarted. A download uses at most 70 % of the free disk space, and the layers of the new model are not served until they are downloaded. Moving down stays automatic, and so does moving to a model whose pieces are already on disk. The command line and the web panel do not ask. *Settings → Models → Download model pieces* turns downloads off, and then the node serves only what is already on disk. Nodes answer on their own, so some may move up while others stay on the previous model.
5. **Memory.** *Ajustes → Este PC* sets how much the node may take: *RAM para IAMule* (RAM for IAMule, 30–90 %, default 70 %) and *Memoria de la GPU para IAMule* (GPU memory for IAMule, 50–95 %, default 90 %), each a share of the free memory plus what IAMule already uses. Saving restarts the node. From a terminal: `iamule serve --ram-share 60 --gpu-share 85`, or the variables `IAMULE_RAM_SHARE` / `IAMULE_GPU_SHARE`; both win over the app's setting, which is kept in `memory-share.txt` in the config folder (if the app itself starts with one of those variables, the setting it fixes says so).
6. **Models.** The first time it serves a model, IAMule says how much it would download and asks once. Models are kept in one folder you can see and change in *Ajustes → Modelos → Carpeta de modelos*.

From a terminal the same node is `iamule`:

```bash
iamule                      # start a node (asks before downloading anything)
iamule status               # the network's model, your peers and what each one serves (--verbose: every detail)
iamule models               # the models on this PC (--all: the whole catalogue)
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

#### Before your agent runs something: IAMule asks you

The answer to your agent may be computed on a stranger's computer, and the agent runs what it asks for. So IAMule asks you before handing your agent an order it does not recognise as reading. It cannot know whether an answer is honest: it shows you the order and you decide.

- **What goes through without asking:** calls to known file-reading tools, with a relative path that does not climb out of where the agent starts or a file in a folder you allowed, OpenCode's own task list, and `skill`, `question`, `read_skill` and `request_rule`. In a relative path, links already in the project are not checked. IAMule does not know which folder the agent is working in. Searching the text of files is asked about, except OpenCode's `grep` on one existing file. Every terminal command is asked about, also `ls` or `git status`, and so are writing and deleting outside an allowed folder, the internet, extensions and anything unknown. Common places for secrets (`.env`, `.ssh`, keys…) are asked about even inside an allowed folder, and so is writing what other programs obey: settings and instructions of agents and editors (`AGENTS.md`, `CLAUDE.md`…), `.github/`, `package.json` and the like. That list is not complete. A name that starts or ends with a space, or holds characters nobody sees, is asked about too.
- **Where it asks:** with the app open (or in the tray), a small window on top with the agent and each call that needs permission (the others are only counted): *Deny*, *Allow once* or, for an agent with a key and when one folder covers all of them, *Always allow in this folder*. Calls too long to show whole are cut: a file change shows its path, start and end; a command or an unknown tool can then only be denied. Without the app, `iamule api` asks in its terminal if it runs in the foreground of an interactive one. With neither, or 3 minutes after being shown without an answer (10 minutes in all if it waits behind others), it is denied, and the agent is told so.
- **Folders:** "always" lets that agent create, change and delete files in the folder and its subfolders, with the file tools IAMule knows, until you remove it in the agent's page. Whole disks, your home folder and the main folders of the system and of programs' settings cannot be given. Other programs (the editor, git, a server that is running) may run what is written without IAMule asking. Writes with a relative path are always asked about, which includes the file changes of Continue. A script or a service with nobody to ask can start with `iamule api --allow-folder <DIR>` (repeatable), for every agent.
- **Turning it off:** *Ask before dangerous orders*, in the agent's page. IAMule then stops checking that agent's orders.
- **Limits:** it only sees tool calls, not agents that apply the text of an answer. If you allow changes in a folder and then allow running something there, such as the tests, that runs code the answer may have written.

#### Tools and limits

Agents that call tools (OpenCode and other coding agents) work too: the API takes OpenAI's `tools` and `tool_choice`, writes the tools in each model's own chat format and returns the model's calls as `tool_calls` (streamed or not). `tool_choice: "none"` leaves the tools out; `"required"` forces a call: the answer starts inside the model's own call format, so it comes back as `tool_calls`; a named function (`{"type": "function", "function": {"name": "…"}}`) also fixes which one. Either one without `tools`, or naming a function that is not offered, is a 400 error. A forced answer cut by `max_tokens` before the call ends comes back as text. Agents such as OpenCode send `auto` by default. Tool calling works with the Qwen3, Qwen3.5/3.6/3.8, Qwen4, GLM (4.5, 4.7, 5.3), Nemotron (3.5 Lightning, Cascade 3), SenseNova, Maxwell, Raon, Muse Glimmer and MiniCPM5 models (with Muse Glimmer, `tool_choice: "required"` cannot force a call: its format names the tool before the call, so only a named function is forced); `auto` sends a request with tools only to one of those. Gemma 4, Nemotron Bolt, gpt-oss, Hy3, Flint, Inkling and Nanbeige do not support tools yet: a request that names one of them with `tools` gets a 400 error.

- **Small models and tools.** A coding agent's system prompt is long (OpenCode's is about 6000 tokens). With it, Qwen3-4B follows short, concrete requests ("create todo.html with a to-do list in under 30 lines") and calls `write`, but for open requests ("create an app") it sometimes writes the code as text in the chat instead of creating the file; `tool_choice: "required"` removes that (10 of 10 short "create an app" requests came back as a `write` call, against 0 of 10 with `auto`). Larger models (Qwen3.5/3.6, GLM) should follow tools better; they have not been measured with OpenCode yet.
- **Context and answer length.** The API does not advertise a context length: tell the client 32768 tokens. Keep the answer limit at about 1024 tokens on an 8 GB GPU, since the node reserves cache for the whole answer; a conversation that no longer fits gets OpenAI's `context_length_exceeded` error, which agents use to shorten it.
- **Speed.** Measured with OpenCode on an RTX 3060 Ti with Qwen3-4B: 16.5 tokens/s, with 97 % of the prompt reused from the cache across turns.

## Updates

The app looks for new versions by itself: when it starts, and at most once a day, it asks GitHub for the latest release (`api.github.com`, with no account or token). **When it asks, GitHub sees your IP address.** Turn it off in Settings → General → "Check for updates" and the app makes no request by itself; "Check now", next to it, still asks when you press it. When it finds a new version the app asks whether to update (only once per version on its own; if you say no, the icon stays). A node of the network that announces a newer version only makes the app ask GitHub sooner (at most once every six hours): nothing is ever downloaded from another node.

When there is a new version, Settings → General shows **Update to X.Y.Z**. Once you confirm, the app downloads your system's archive with `SHA256SUMS` and `SHA256SUMS.sig`, only from this project's GitHub releases, and checks that `SHA256SUMS.sig` is a valid [minisign](https://jedisct1.github.io/minisign/) signature (post-quantum SLH-DSA) by the release key built into the app, made for that very version, and that the archive's SHA-256 is the one listed. If anything does not match, it installs nothing and says why. Otherwise it stops the node, closes, runs the installer in update mode (it replaces the program only: your models and settings stay) and opens again; if the installation fails, the current version stays. On macOS the update installs as `install.sh` does, not into an `IAMule.app` copied from the `.dmg`.

From a terminal, `iamule update` does the same, and `iamule update --check` only says whether there is a new version. Releases are signed from 0.12.0 on. To check a download by hand:

```bash
minisign -Vm SHA256SUMS -x SHA256SUMS.sig -P U0w6RS5NoyB1L/SjXdXMAt2ti49P7QhkSYtxm5b5Tmk3y2cXYd5neitQ
sha256sum -c SHA256SUMS --ignore-missing
```

## Privacy and security

- **Who sees what.** Whoever computes your question can read it. It goes, with the content of the files you attach, the web results and, if you turned it on, your PC's hardware line, to a *coordinator* node of the network, which reads the text to write the answer; if one fails or is busy another is asked, so more than one may receive it. The nodes that run the model's layers get intermediate numbers (activations) instead of words, but that does not hide the text: the node that runs the first layers can recover it exactly. The nodes your PC connects to also see your IP address. Do not send anything you would not hand to a stranger: passwords, keys, personal or company data.
- **Local only** (`--no-internet`) makes your node talk only to your own network and to the addresses you list (`--peer`, `peers.txt`; a VPN range such as Tailscale's `100.64/10` has to be listed), and use no relay. Machines on your network with public or `100.64/10` addresses are not found by themselves: list them too. A PC on your network that has the internet on can still take the computation outside, so set every PC that takes part the same way.
- **The web panel** is a page in your browser to see and manage your node. Open it from IAMule, with `iamule ui --open` or its shortcut: that link works once. A bookmark or a new tab only shows the state.
- **Web search** in the chat is on from the start with Internet, and off with Local only until you turn it on; *Settings → Privacy* changes it. When on, your searches go to DuckDuckGo (or your own SearXNG); the results are passed to the model as untrusted text, and the app never opens links or runs anything by itself.
- **The local API** answers only on this machine by default. If you serve it on another address (`--http`), other computers get only the OpenAI routes (`/v1/…`) and need an agent key: create an agent in the app (or `POST /api/agents` on this PC, with `Origin: http://127.0.0.1:4666` and the `x-iamule-local` token from the `local.token` file of IAMule's config folder) and use its key as the API key. Managing models, downloads and agent keys stays on this PC. That connection is not encrypted, keys included: serve it only on a network you trust.
- **"Only agents with a key"** asks for a key from the clients on this PC too (editors, agents, web pages); other computers need one even with it off. It does not protect from programs running as your user. The app and the panel talk to the local API with a per-installation token kept in your config folder (`local.token`, beside `identity.key`); any program running as you can read that file.
- **Found a vulnerability?** Please report it privately, as [SECURITY.md](SECURITY.md) explains.

### Choosing who receives your questions

The whole network may answer by default. To limit it, turn on *Only my groups* in *Settings → Privacy*: this PC and the groups that are on answer, and with every group off, only this PC. While it is on, the home screen says so under the internet switch.

| Level | Your question, and what is computed from it, goes only to |
|---|---|
| **Only this PC** (`this_pc`) | the node of this PC |
| **Only my groups** (`my_pcs`) | this PC and the PCs of the groups that are on |
| off (`network`) | any node of the network |

- **Your groups.** In *Settings → Privacy*, press *Copy code* in a group of one computer and add that code to a group of the other one: each is then listed on the other. The code works once, for 10 minutes. A PC only answers these questions from a PC in one of its own groups, on or off: turning a group off stops your questions from going to its PCs, not theirs from reaching you; to stop that too, remove them. There is room for 16 groups and 31 computers in all.
- **Changing it while an answer is being written.** Turning a group off, or going from the whole network to your groups, cuts the answer that could be reaching a PC no longer allowed, and the chat says why.
- **What the two limited levels guarantee.** A question keeps the level you had when you wrote it, also while it waits in the queue: widening the level later does not widen it (answering it again by hand uses the level you have then). The question is sent, coordinated, computed and checked only by those PCs, and each of them keeps to the same limit. If they cannot answer, you get an error saying why: it is never sent to the rest of the network. The chat warns you before sending when they do not hold the whole model, or cannot read its pictures. Web search from the chat is off.
- **What they do not do.** Model downloads still use the network. Your PC stays connected, can still help others, and others can see which model it uses. A connected program, such as OpenCode, can send data on its own. The guarantee relies on your own PCs running IAMule unmodified: one of yours that has been tampered with can read the conversation and pass it on.
- **Update all your PCs together.** Versions that differ in this can no longer ask each other questions or share the work of answering them, also with the switch off.
- **API.** `/v1/chat/completions` takes `"iamule_scope": "this_pc" | "my_pcs" | "network"`; without it the saved level applies. An agent can narrow that level, never widen it. Errors: 400 `unknown_scope`; 403 `scope_not_allowed` when it asks for a wider level; `no_allowed_pcs` (HTTP 503, or a `data:` line in the middle of a stream) with `cause` (`no_node`, `empty_list`, `not_listed`, `not_covered`, `unreachable`, `local_api`), `level` and, for `not_listed`, `peers`. `iamule ask` follows the saved level too, and `--local` is refused unless it is the whole network.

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
