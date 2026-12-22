# Changelog

All notable changes to IAMule are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/). The version is the workspace version in
`Cargo.toml`; the network version (`NETWORK_VERSION` in `crates/iamule-net/src/lib.rs`)
moves only when nodes of the previous release could not follow. The release notes
of each tag are its section below.

## [Unreleased]

### Added

- Network: priority by contribution (#228). A node serves first, and gives a larger share of its cache memory to, the PCs that ran layers for it, by what it signed receipts to them for: ×2 from 100,000 layer-tokens, ×3 from 1,000,000, ×4 from 10,000,000. One stage call in four still goes in turn order, and the extra weight never takes from another PC what it holds within half of the cache memory (that is taken last, and an announced turn that would need it to pass the asker's half is refused for quota), so a PC with no history is served as before when nobody outweighs it. It is each node's own policy, with no network change. The status lists `priority_here` and `priority_there` per peer and the Credits screen explains the rule. How many questions a coordinator takes from one PC does not change: chat questions come under the client's ephemeral identity, which has no history (the stage calls its node makes for them do count its weight).
- Memory: when a long turn's cache does not fit on the GPU of an automatic node, it moves just enough of its last GPU layers to the RAM and serves the turn, instead of answering `no-room-memory` (#196).
- Model: Nemotron-Labs-Cascade-3-30B-A3B (`--model-id nemotron-cascade-3-30b-a3b`, off the ladder, OpenMDW-1.1), with tool calling (#201). Same layout as Nemotron 3.5 Lightning; reasoning is off. The GGUF is a community one (Jpluethe, Q4_0 with Q8_0 experts, 18.9 GB) and neither it nor the tokenizer has a ModelScope mirror: both come from Hugging Face only.
- Model: Muse-Glimmer-1.5-30B (`--model-id muse-glimmer-1.5-30b`, off the ladder, Apache-2.0 with Meta's usage policy), text only, with tool calling (#213). Meta's 4-bit quantization-aware GGUF (Q4_K, 15.7 GB). It reasons only when offered tools, and the reasoning is not shown; `tool_choice: "required"` cannot force a call with this model (a named function can).

## [0.12.2] - 2026-12-21

### Changed

- Network: the Auto ladder has five rungs chosen by an explicit criterion (tool format for agents, open license, steps in memory): Qwen3.6-35B-A3B, GLM-4.7-Flash, Qwen3-14B, Qwen3.5-9B and Qwen3-4B (before: GLM-4.7-Flash, Qwen3-14B and Qwen3-4B). Nodes announce the rungs they accept by position, so ladders of different releases cannot be mixed: the network version goes to 0.12.2 and a 0.12.0 or 0.12.1 node no longer finds a 0.12.2 one (#223).

### Added

- Desktop: the node the app starts may download the pieces of the network's models it chooses to serve (it starts with `-y`), so a new PC without models serves its part of the ladder instead of waiting for pieces that never come (#240). It stays within the disk budget (70 % of the free disk space) and the models folder, and `-y` also lets it download the GPU libraries it needs (CUDA, Vulkan, relay), which that budget does not count; in Local mode (`--no-internet`) the app never passes it; Settings has a «Download model pieces» switch, on by default, that says so; off, the node serves only what is already on disk.

- Agents: an agent can be deleted and renamed, not only revoked. `DELETE /api/agents/{id}` removes the agent and its key from the list (its past requests stay in the totals, and its name can be used again: the new agent gets a new id, so it does not inherit them) and `POST /api/agents/{id}/name` renames it keeping its key, both only from this machine like the other agent routes; the agent's page has «Renombrar» and «Borrar» buttons (the latter with confirmation, also for agents without access). The requests without a key («Desconocida») still cannot be hidden or deleted. (#232)

### Fixed

- Desktop: the Continue configuration that «Copiar configuración» gives (and the README) limits the answer with `defaultCompletionOptions` (`maxTokens: 1024`, `contextLength: 32768`), like OpenCode's `limit`, so Continue's Agent mode no longer fails with `no-room-memory` on an 8 GB GPU; the `no-room-memory` error now suggests asking for fewer response tokens (#231).
- Desktop: the Downloads screen shows an import from a local copy as an import, not a download (#233). It says «Importando», its cut reads «Interrumpida: IAMule se cerró mientras importaba» and its origin «Copia local en este equipo: no usa internet»; the models adopted at start (new transfer purpose `adopted`, «Ya estaba en este equipo») no longer say «Uso como cliente».
- Memory: the KV cache grows to the exact granule (no more one and a half times), an announced turn reserves exactly that, and the GPU memory pool is trimmed when a turn ends (#189).
- API and Desktop: the errors of the API reach a log and the screen (#235). The supervisor appends to `iamule-node.log` and `iamule-api.log` (up to 4 MiB, then starts over) instead of truncating them at every start, so a restart no longer wipes the warning of a failed local import; a failed import row keeps the root cause (`error`, no path), and the Downloads screen shows it and names the API's log, not the node's, for rows run by the API. (#235)
- Disk: a model with an exact local GGUF is no longer copied into its `pieces` folder, at start or when a node serves it. The store keeps a small `gguf-link.txt` and reads each piece from its ranges in the GGUF (size and modification time of the verified file must still match; a moved, deleted or changed GGUF makes the pieces absent, as a missing piece file would), so adopting a 170 GiB model writes only its header. Existing piece copies keep working and are preferred, but a damaged one no longer hides the GGUF's; a store left half done by an interrupted copy is completed at the next start. A GGUF found with other bytes under the same size and time is unlinked and loses its `.verified` mark, so its pieces are fetched again (#234).

## [0.12.1] - 2026-12-21

### Added

- Desktop: the chat picks its model from a searchable selector in the header (a button with the current model and its state; it opens a list with a search box that filters by name, Esc closes, Enter takes the first), which shows each model's real state (ready on this PC, served by N nodes, on disk and imported when used, downloading, not downloaded, does not fit). Choosing one that is not ready starts its download, shows what happens (with a «See downloads» link) and sends the question typed meanwhile by itself once it is ready; each row also says whether the network can serve the model with the memory its nodes offer (the Auto ladder's rule, counted by the node: `network_fit` in `/api/library`), and Auto names the model it picks (#206). The Network screen counts «N connected, M serve layers» from the same table as the foot and lists the connected nodes that serve no layers (`nodes.idle` in `/api/status`).
- Network and Desktop: real credits instead of the local estimate (#197, first delivery). Each node keeps, per peer, the layer-tokens (a layer over a position of a stage call) it ran for that peer and those the peer ran for it, in a ledger next to its identity file; when a turn ends the node that asked signs a cumulative receipt with its node key for each node that served it (`/iamule/receipt/0.1.0`, an optional stream: an older node refuses it and nothing else changes, same network version). A node only counts a receipt signed by the peer that sent it, made out to itself, new, and not above what it measured serving that peer. The Credits screen shows given, confirmed by receipts and received, per peer. Nothing is redeemable, and identities of the same owner or fresh ones are not told apart: see `docs/2026-12-21-issue-197-creditos.md`. Admission by credits and pieces are next.
- Desktop: the Downloads screen lists every transfer — what the Download button fetches, the pieces asked of other nodes (which node, its speed, and when Hugging Face is used instead), what the node downloads for the layers it serves, imports from a local copy and the GPU libraries — each with its purpose, origin, bytes, speed, time left and state; a stopped one says why (no connection, the server's status, retries, disk space, cancelled) and how to resume it, also after a restart. A second tab lists what this node sent. The sidebar marks Downloads while one runs. API: `GET /api/downloads` (#205).
- Desktop: an update icon in the sidebar, beside the language, when a newer release is out or nodes are running a newer network version (#191). It opens a panel with this version and the new one, a summary of the release notes, a link to the release and the "Update to X.Y.Z" button of #175 (same confirmation). It shows the download, the signature check and why an update failed; with "Check for updates" off there is no icon.
- API: `tool_choice: "required"` and a named function force a tool call (#195). The answer is prefilled with the opening of a call in the model's own format (and the function's name), and read back as `tool_calls`; small models with a long agent prompt no longer answer with the code as text. Asking for it without `tools`, or naming a function that is not offered, is a 400. A coordinator of an earlier version does not prefill: there it acts as `auto`.
- Desktop: Settings → NVIDIA acceleration offers llama.cpp's CUDA libraries when this PC's NVIDIA GPU can use them (#194). It shows the GPU and the size, downloads them with progress (size and SHA-256 checked), restarts the node so it loads them, and can remove them again (stopping the node first, which holds them open). Before, the node asked on a console that nobody saw when the app started it and went on with candle without saying so. A node with no answer on its input still declines at once; a `y` piped in still says yes. Terminal: the hidden `iamule cuda-libs check|get|remove`.
- Several models folders, in order (#208). `models-dir.txt` takes one folder per line and `IAMULE_MODELS_DIR` is split like `PATH` (a value that is an existing folder is one folder, even with the separator in its name). A file is read from the first folder that holds it at its exact size, so a fast disk can go before a slow one; a model's pieces stay next to the GGUF in use; new downloads go to the first folder. Settings lists the folders, adds, removes and moves them up, and warns when a folder with models leaves the list. One folder works as before.

### Changed

- API: a conversation whose last message is an `assistant` one is continued from that text (a prefill), instead of answered in a new turn.
- Library and `GET /api/models`: a model's state no longer misleads (#207). It is complete on this PC, on disk and imported when used (a GGUF of the exact size is there), ready as a client (its tokenizer and ends are here and the network serves the layers, by how many nodes), partial (what is missing and how much) or not downloaded. A verified GGUF on disk is never shown as not downloaded, and the percentage is of what this PC needs.
- `iamule serve --layers A..B` without `--model` fetches only the pieces of its layers (from other nodes, by ranges, or imported from a verified local GGUF), as automatic nodes do, instead of the whole GGUF; it announces the model under the same name as they do (#210).
- Importing a local GGUF: one reader at a time among the node's processes (`import.lock` in the pieces folder; the other waits and reuses what was imported), read in 4 MiB chunks, with its progress in the log every 5 s and in `GET /api/status` (`importing`); a slow disk no longer looks stuck for minutes after a model change (#209).

### Fixed

- Windows: `iamule cuda-libs` (behind Settings → NVIDIA acceleration, #194) hands over to the CUDA 12 build like a node does, so the section appears in the Windows package; the CPU build cannot see the GPU and always answered that this PC had none.
- API and Desktop: the connected nodes are counted, not only those that serve layers (#224). `GET /api/status` adds `nodes.connected` (nodes connected whether or not they serve layers, without this machine's other process); the app no longer says "No peers connected" while it is linked to nodes that hold nothing: it says "Connected to N nodes (none serves layers)", and the Peers figure shows the connected nodes and how many serve layers.
- API: every chunk of a streamed answer names the model that writes it, also when the network changed model before the first word (#195).
- A turn cut by its client, or one that ends, no longer holds its cache memory on the nodes for a minute: the client tells each node of the chain that the turn is over (a stage call with no rows, same stage protocol; an older node answers `bad activations: no rows`, which is ignored). A cut conversation is forgotten at once and one that ends gives back only its reserved room, so the next question is no longer refused with `no-room-memory … can free 0` (#193).

## [0.12.0] - 2026-12-20

### Added

- README: how to use IAMule from each editor, CLI and agent (OpenCode, VS Code + Continue, Orca, Cline/Roo Code, Copilot Chat, Aider, Open WebUI; Google Antigravity cannot), with copyable configurations, which ones were tested, what *+ Agent* does, and the limits of small models with tools (#169).
- Updates (#175). The desktop app asks GitHub for the latest release when it starts and at most once a day (Settings → Updates → "Check for updates", on by default; off, it makes no request at all, and on, GitHub sees this computer's IP address). Pre-releases (`-rcN`) do not count. A node of the network announcing a newer `iamule/<version>` only makes it ask sooner (at most once every six hours); nothing is downloaded from what a peer says. "Update to X.Y.Z" asks for confirmation, then downloads this system's archive, `SHA256SUMS` and `SHA256SUMS.sig` from the URL the app builds (`https://github.com/dromeraarenas/iamule/releases/download/vX.Y.Z/…`), checks that the signature is valid for the release key compiled into the app and that the archive's SHA-256 is the signed one, extracts it, starts the installer in update mode and, once the installer says it runs, closes itself and its node; the installer replaces only the program (never models, settings, PATH or shortcuts), keeps the current version if anything fails and opens the app again. Without a valid signature nothing is installed and the app says why. The console has the same in `iamule update` (`--check` only says whether there is a newer version). `install.ps1 -Update` and `install.sh --update` are the installers' update modes; `sign-release.ps1` signs a published release (see CONTRIBUTING.md).
- API: tool calling (OpenAI function calling) for agents such as OpenCode (#184). The request's `tools` (unless `tool_choice` is `"none"`), the assistant `tool_calls` and the `tool` results of its history are written in each model family's own chat format (Qwen3's JSON `<tool_call>`, the `<function=…>` format of Qwen3.5/3.6/3.8, Qwen4, Nemotron 3.5 Lightning, SenseNova, Maxwell and Raon, GLM's `<arg_key>`), and the calls in the answer come back as `choices[0].message.tool_calls` with `finish_reason: "tool_calls"`; streamed, the text before a call goes as it comes and the call as a `delta.tool_calls` chunk, never as raw markup. A call that does not parse stays text. Auto routes a request with tools only to a model that can call them; naming a model without a tool format (Gemma 4, Nemotron Bolt, gpt-oss, Hy3, Flint, Inkling, MiniCPM5, Nanbeige) with `tools` is a 400.
- Memory shares the person sets: how much of the free RAM (30–90 %, default 70 %) and of the GPU's free memory (50–95 %, default 90 %), each plus what the node already takes, a node may use. Desktop: Settings → Memory, two sliders; saving writes `memory-share.txt` in the config folder and restarts the node. Terminal: `iamule serve --ram-share <PERCENT> --gpu-share <PERCENT>`, or `IAMULE_RAM_SHARE` / `IAMULE_GPU_SHARE`, which win over the file. A value out of range or not a number is warned about and ignored; the node logs the shares it uses. On the GPU at least 1.5 × the valve (750 MB) stays free whatever the share.
- Windows on ARM (`aarch64-pc-windows-msvc`) and Linux ARM64 builds: the Vulkan GPU backend is gated to x86-64 targets so the rest of the code compiles on ARM.
- The local status API and desktop home now show the GPU the engine really computes on (ggml's Vulkan/CUDA device, or the CUDA device candle settled on) with its name, memory and backend, instead of "unknown"/null; nothing is reported when the node computes on the CPU.
- Desktop chat: a small copy icon in the top right corner of each message and each code block (it turns into a tick and says "Copied" for a moment), and a button to copy the whole chat; the answers are drawn as Markdown (bold, italics, lists, headings and code blocks).
- Desktop chat: a short system message tells the model it is in IAMule and which model answers; an opt-in setting (off by default) also tells it the system, CPU, RAM and GPU of this PC.
- Desktop chat: optional web search (Settings → "Buscar en internet desde el chat", off by default). When on, the model can ask for a search; the app runs it on DuckDuckGo, or on your own SearXNG instance, and the answer cites its sources, shown under a foldable "Buscado: …" row. Privacy: with the switch on, the search queries leave this computer for the chosen search engine; with it off nothing is sent. The agents' API is unchanged.
- Desktop: the app is in English and Spanish, no longer in Spanish only. It starts in the system language; Settings → Appearance → Language changes it at once and is remembered (`IAMULE_LANG=<code>` forces one at start; a choice made in Settings then wins for that session). Every text lives in a gettext catalogue, `crates/iamule-desktop/lang/<code>/LC_MESSAGES/iamule-desktop.po`, so another language is one new `.po` (see CONTRIBUTING.md). The sidebar shows the flag of the language in use and opens the same choice with each language's flag.

### Fixed

- Desktop: the OpenCode configuration of *+ Agent* (copied or written by "Set up OpenCode for me") now sets `small_model` to `iamule/auto` when IAMule is the default model, so OpenCode no longer titles the chats with a cloud model of another provider ("quota exceeded"), and gives the model `limit { context: 32768, output: 1024 }`, so OpenCode no longer asks for 32k answer tokens whose cache does not fit in an 8 GB GPU (#169). The Continue configuration adds `roles: [chat, edit, apply]` and `capabilities: [tool_use]` for Continue's agent mode.
- Desktop: the window no longer stays blank (or shows the desktop through it) when restored from the tray or uncovered; only what changed was drawn (patch to the vendored Slint winit back end).
- Automatic nodes on a Vulkan GPU (AMD, Intel, or NVIDIA without CUDA) place layers by the GPU's own memory (#182). Before, with candle computing on the CPU, the node planned everything as RAM: it held only what fit in free RAM and ran the rest from disk, while the trunk actually computed on the GPU with gigabytes of it free. Now the first layers of a dense model that fit in the GPU's share go there, the next ones run in RAM and only the rest from disk, and the caches of the layers on the GPU count against its memory. Models the Vulkan trunk cannot run keep every layer in RAM. A node of fixed layers on Vulkan also follows the GPU's memory for its caches.
- A node coordinating over its own layers on the GPU no longer refuses long turns for lack of cache memory (`no-room-memory … can free 0`, seen with OpenCode's ~11k-token prompts on an 8 GB card) (#182). Each turn kept room on the GPU for the small draft model's cache (~1.5 GB for 13k positions of Qwen3-0.6B), although a node answering over its own whole chain on the GPU never calls that model; that room now counts only when the turn really drafts with it.
- Desktop: the notices "The node is already running" and "Connecting to the internet needs confirmation", and the note that the setting applies on the next start, no longer show broken accents.
- Desktop chat: a question asked while the model is loading waits and retries by itself instead of failing with a cache-memory error.
- Desktop chat: a failed question shows why on its own row, keeps it when the chat is reopened and can be retried.
- Desktop: the scrollbars no longer cover the content of the chat and of the other lists.
- Desktop on Windows: accents typed with a dead key (`´` then `e`, also `ñ`, `ü`, `^`, `` ` ``) no longer leave the bare accent in front of the letter. Slint 1.19.1 has the fix but cannot be resolved together with libp2p 0.57 (`js-sys` pin), so `i-slint-backend-winit` 1.17.1 is patched in `vendor/` with that fix until Slint can be upgraded.

### Changed

- The macOS ARM64 release job runs on `macos-latest`.
- The desktop "connection" summary and the "Peers" row use the same count (the peers the API reports), so they no longer disagree.
- `release.bat` and `release-arm64.bat` write `SHA256SUMS` with LF line endings.

### Security

- Releases are signed from this one on: `SHA256SUMS.sig` is a [minisign](https://jedisct1.github.io/minisign/) 2 signature (SLH-DSA-SHA2-128s, post-quantum) of `SHA256SUMS` by a key kept only on the maintainer's PC; its public half is compiled into the app and published in SECURITY.md. Updates refuse an unsigned or altered release, or a signature made for another release (the trusted comment names the tag), before running anything from it; they download into a folder only the user can write, refuse archive entries or links that would land outside their folder and hard links, and do not run as administrator or root. `sign-release.ps1` checks every listed file (and the Windows zip against the one built locally) and asks for a typed confirmation before signing.
- Security audit (#162). Nodes refuse hostile peer data instead of panicking or reserving memory for it: stage and expert answers are checked (rows, width, finite values) before they are used; empty or non-finite hidden states are refused before any cache is reserved; calls nobody waits for are skipped; a call carries at most 512 positions.
- Expert helpers that fail, answer other experts or shapes, or take more than 10 s are asked last for a minute (#173): another peer holding the same experts is asked instead, and the cooled one only when nobody else holds them.
- Fair share of a node between peers (#170): each peer may have at most 8 stage calls and 128 MiB of hidden states waiting (the same for expert calls), and all peers together 512 MiB; beyond that a call is refused at once with `busy`. Waiting stage calls are served one peer at a time, and a peer queues for the expert lane one call at a time, so a peer that floods a node no longer starves the others or fills its memory.
- Stage calls are charged to the peer that sent them, not to the `asker` it declares (#171): a peer can no longer dodge its cache quota with a new `asker` per call, nor spend or drop another PC's caches. A coordinator's calls for several PCs share its quota. Before a node has measured its cache memory, one peer may open at most 16 conversations on it.
- Connection limits: at most 3 connections per peer, 64 incoming handshakes and 512 incoming connections at once; per-protocol caps on concurrent streams; piece requests limited to 512 bytes; the redial address book is bounded; session ids are random.
- Local API: `/api/*` (library, model choice, downloads, agent keys) and the panel's identity only answer to this machine, also when `--http` serves other addresses, and refuse a `Host` that is not this machine (DNS rebinding); the panel does the same. `/v1/*` is unchanged. Agent keys are compared in constant time, and an agents file that cannot be read keeps the API closed instead of open.
- Local API: speaking as the panel (chat without an agent key while "only agents with a key" is on, model choice, downloads, deletions, notices) now needs a per-installation token (`local.token` in the config folder, `x-iamule-local` header) besides the panel's `Origin`, which any local program could forge (#172). The app and the panel send it; the `Origin` check stays as CSRF defence.
- Web search results reach the model marked as untrusted text whose instructions must not be followed.
- The four Qwen3.5/3.6-35B-A3B MTP shards had uppercase SHA-256 pins that never matched; they are lowercase now and every pin is checked by a test.
- Dependencies with advisories updated (`serde_json`, `snow`, `url`, `curve25519-dalek`); CI runs `cargo audit`. New `SECURITY.md` and a privacy section in the README.

### Compatibility

- The network version is now separate from the app's: it stays at **0.11.0**, because nothing nodes exchange changed since 0.11.0, so 0.11.0 and 0.12.0 nodes work together. `iamule --version` shows both (`0.12.0 (network 0.11.0)`), the home page shows the network's in its "Red" row and says when nodes of a newer network are about, and the release scripts and workflow take the version from `Cargo.toml`.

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

[0.12.0]: https://github.com/dromeraarenas/iamule/releases/tag/v0.12.0
[0.11.0]: https://github.com/dromeraarenas/iamule/releases/tag/v0.11.0
