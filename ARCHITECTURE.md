# Architecture

IAMule is a Rust workspace (`Cargo.toml`: `members = ["crates/*"]`, `exclude = ["vendor"]`, edition `2024`, `resolver = "3"`, license `AGPL-3.0-only`).

## Crates

| Crate | Role | Depends on (workspace) |
|---|---|---|
| `crates/iamule` (binary `iamule`) | CLI, node, local OpenAI-compatible API, local web panel, model catalogue and piece store. | `iamule-control`, `iamule-model`, `iamule-net`, `iamule-plan`, `iamule-update` |
| `crates/iamule-model` | Runs a slice of a quantized transformer (`Stage`) and decodes with it (plain, speculative, prompt lookup, MTP). | `vendor/candle-core` (patched `candle-core 0.11.1`) |
| `crates/iamule-net` | P2P layer over `libp2p`: transport, discovery, RTT, NAT/relay and request-response protocols; defines `NETWORK_VERSION` (the network's version, apart from the app's in `Cargo.toml`). | — |
| `crates/iamule-plan` | Pure planner: cost model and exact search for the fastest peer chain. | — |
| `crates/iamule-control` | Shared helpers between the web panel and desktop app (state files, mode, child registry, supervisor). No async runtime or networking. | — |
| `crates/iamule-desktop` (lib `iamule_desktop`, binary `iamule-app`) | Native Slint desktop window and tray icon talking to the node's local API. | `iamule-control`, `iamule-update` |
| `crates/iamule-update` | Updates: asks GitHub for the latest release, downloads it, verifies the minisign (SLH-DSA) signature of `SHA256SUMS` with the compiled-in release key and the archive's SHA-256, extracts it into a per-user private folder and starts the installer in update mode (waiting for it to say it runs). | — |
| `vendor/candle-core` | `candle-core 0.11.1` patched via `[patch.crates-io]` to ask `cudarc` for `dynamic-loading` so CUDA builds load CUDA DLLs on first use and still start without them. | — |
| `vendor/libp2p-swarm` | `libp2p-swarm 0.48.0` patched via `[patch.crates-io]` with `Config::with_lazy_protocols`: the requests to compute layers and experts send their data along with the protocol they propose, which saves one round trip per token and node. | — |
| `vendor/libp2p-upnp` | `libp2p-upnp 0.7.0` patched via `[patch.crates-io]`: `igd-next 0.18` (PPPoE routers) and port mappings that point at the address the router is reached from, not at a virtual adapter; each local network's router is asked directly (unicast SSDP) before multicast, search and mapping failures say why, mappings are renewed every 5 minutes, the router is searched for again while there is none (or it stops accepting), and a changed public address replaces the old one. | — |
| `vendor/opus-decoder` | `opus-decoder 0.1.1` patched via `[patch.crates-io]`: its debugging code, which opened log files while decoding, is removed. | — |

## Module map

### `crates/iamule`

Subcommands (`enum Command` in `crates/iamule/src/main.rs`): `serve` (default), `ask`, `api`, `ui`, `test`, `status`, `models`, `download`, `join`, `bench`, `plan`, `update`, and five hidden commands: `manifest`, `seed`, `draft-vocab`, `bundle`, `vulkan-probe`.

Data: `crates/iamule/manifests/*.json` (32 manifests) and `crates/iamule/vocab/glm-4.7-flash.vocab`.

- **Catalogue and downloads**
  - `crates/iamule/src/models.rs`: known models and fetching them on first use.
  - `crates/iamule/src/manifest.rs`: pins every piece of a model by SHA-256 and validates/generates manifests.
  - `crates/iamule/src/catalogue.rs`: model catalogue entries derived from `ModelId`.
  - `crates/iamule/src/library.rs`: `iamule models` and `iamule download`.
  - `crates/iamule/src/models_dir.rs`: resolves which folder models live in and why.
  - `crates/iamule/src/local_gguf.rs`: discovers local copies of exact GGUF files; one reader at a time across processes, stoppable, remembering the files that turned out to be others.
  - `crates/iamule/src/store.rs`: pieces on disk and HTTP byte-range downloads.
  - `crates/iamule/src/review.rs`: reviews the local copies of the models with the node already on the network, growing the rungs it accepts and publishing how far it is.
  - `crates/iamule/src/transfers.rs`: registry of every transfer of the process (files, pieces, imports, libraries, what is sent) for the Downloads screen; the node and the API each save theirs to `iamule-downloads-{node,api}.json` beside the status file, and `GET /api/downloads` joins them.
  - `crates/iamule/src/pieces.rs`: piece exchange between nodes (`PieceLane`).
- **Selection and placement**
  - `crates/iamule/src/ladder.rs`: model ladder deciding which model the network serves. A PC that can serve a capable model alone stays on it: smaller PCs that only fit the last rung form their own group. A choice that goes to a rung and comes straight back waits twice as long before moving again, up to two hours.
  - `crates/iamule/src/choose.rs`: pure piece-selection logic.
  - `crates/iamule/src/chain.rs`: builds chains of trunks covering every layer (`choose_chain`, `ChainFinder`).
  - `crates/iamule/src/plan.rs`: `iamule plan` CLI command over `iamule-plan`.
  - `crates/iamule/src/update.rs`: `iamule update` CLI command over `iamule-update`.
  - `crates/iamule/src/memory.rs`: free RAM/disk and memory budgeting rules.
  - `crates/iamule/src/admission.rs`: KV-cache admission and eviction policy.
  - `crates/iamule/src/auto.rs`: automatic node choosing which pieces to hold.
  - `crates/iamule/src/auto/gpu.rs`: GPU placement for automatic nodes.
  - `crates/iamule/src/auto/prepare.rs`: changing to another model of the ladder without a gap. The node goes on serving the one it has while it reads the next one's headers, chooses its pieces counting the memory the old one leaves, makes room on disk beside it and fetches them with those needed to coordinate; it announces the next model (being fetched, then ready), which gets no questions yet. Without room on disk it stays and does not accept that rung (nor asks about it) until there is room, with a tenth to spare.
  - `crates/iamule/src/auto/handover.rs`: when a node with the next model ready lets go of the old one: in turns if the old one runs without it (at once if others serve the next one already), and after five minutes without questions if it does not. A node with computers of its owner, or whose owner keeps questions to them or to this PC, asks the same of those alone. It looks again while it waits for an answer to end, counts no time the PC slept, and goes back to the old model, kept on disk, if neither runs for a while. What other PCs announce is believed, so a false announcement can delay or bring forward a change of model.
- **Node and coordination**
  - `crates/iamule/src/node.rs`: node process serving stage requests across conversations.
  - `crates/iamule/src/drain.rs`: what a node still owes before it starts over with another model: the turns, questions and expert calls under way. A change the owner did not order waits for them, two minutes at most, taking no new ones. Expert calls carry no turn, so they cannot be told new from old and are never refused: a PC that keeps asking this one for experts holds the change until the limit.
  - `crates/iamule/src/backlog.rs`: what each peer may have waiting on a node (`Backlog`) and the per-peer turns of the stage work (`Fair`).
  - `crates/iamule/src/coordinate.rs`: node coordinator answering client questions.
  - `crates/iamule/src/outward.rs`: what a node says to another when something fails (no paths or internal detail).
  - `crates/iamule/src/remote.rs`: target model as seen from the client (embeddings and LM head run locally).
  - `crates/iamule/src/conversation.rs`: client-side conversation state across turns.
  - `crates/iamule/src/images.rs`: reads the images a client sends, which are not trusted: `data:` URLs, sizes and decoding within limits.
  - `crates/iamule/src/image_clean.rs`: takes the metadata (location and all) out of a JPEG, PNG or WebP before it leaves the asker's PC, without recompressing.
  - `crates/iamule/src/image_encoder.rs`: the encoder that turns an image into rows, and the rows kept for the next turn. The real encoder (`MtmdEncoder`) opens `vision.rs` at the first picture, with the header of the text model and the `mmproj`, both fetched then if the node may download; not yet checked for parity with llama.cpp.
  - `crates/iamule/src/vision.rs`: llama.cpp's `mtmd` on the CPU: an image into embedding rows and their `(t, x, y)` positions, without the text model's weights (Windows x64 only).
  - `crates/iamule/src/peers.rs`: connected peers and what each serves.
  - `crates/iamule/src/follow.rs`: follows which model the network currently serves.
  - `crates/iamule/src/whole.rs`: whole local model in llama.cpp when a coordinator answers alone.
- **Client and API**
  - `crates/iamule/src/client.rs`: network chat client (tokenizer, chat template, stops).
  - `crates/iamule/src/ask.rs`: `iamule ask` CLI command.
  - `crates/iamule/src/term.rs`: what the output to a terminal may use: colours, width, language and the mule.
  - `crates/iamule/src/screens.rs`: what the commands show a person at a terminal; to a pipe or a file they write the plain text of always.
  - `crates/iamule/src/setup.rs`: the wizard of the terminal installers (`iamule setup`).
  - `crates/iamule/src/measure.rs`: where the time of an answer went, per node (`ask --local --measure`).
  - `crates/iamule/src/asker.rs`: lightweight client asking the network (`Asker::ask`, `Asker::ask_among_at`), within the PCs the saved level allows (`Level`, in `iamule-control`).
  - `crates/iamule/src/own_peers.rs`: the list of the owner's PCs, for closed questions.
  - `crates/iamule/src/preference.rs`: which coordinator to ask first, from what this PC measured.
  - `crates/iamule/src/api.rs`: `iamule api` OpenAI-compatible HTTP server (`run`, `chat_completions`).
  - `crates/iamule/src/router.rs`: picks which ready model Auto routes a request to: the most capable not saturated (`pick`); `weigh` only labels the request for the activity.
  - `crates/iamule/src/tools.rs`: tool calling: writes tools, calls and results in each family's chat format (`written`) and reads the calls of an answer (`read`, `Watch` while streaming).
  - `crates/iamule/src/agents.rs`: per-agent API keys and access records, and whether each one's calls are asked about and in which folders it may change files.
  - `crates/iamule/src/brake.rs`: holds the tool calls of an answer that are not known to be harmless until the person allows them: judges them by name and arguments, asks through the app (`/api/questions`) or the API's terminal, and denies with nobody to ask.
  - `crates/iamule/src/busy.rs`: tracks in-flight and queued requests per agent.
  - `crates/iamule/src/activity.rs`: recent answered requests for the UI activity table.
  - `crates/iamule/src/clients.rs`: OpenAI clients seen by this machine's API.
- **Panel**
  - `crates/iamule/src/ui.rs`: `iamule ui` local web panel.
  - `crates/iamule/src/ui_status.rs`: JSON state served by `GET /api/status`.
  - `crates/iamule/src/ui_network.rs`: aggregated network view from peer announcements.
  - `crates/iamule/ui/index.html`: single-page local web panel UI.
- **Engines and GPU**
  - `crates/iamule/src/engine.rs`: chooses candle or llama.cpp `llama.dll` for a whole local model.
  - `crates/iamule/src/llama.rs`: optional llama.cpp backend for a whole model in one process.
  - `crates/iamule/src/audio.rs`: decodes audio files to mono 16 kHz samples (not wired yet).
  - `crates/iamule/src/transcribe.rs`: speech to text with Whisper small on the CPU (not wired yet).
  - `crates/iamule/src/video.rs`: frames spread over a video with their timestamps, plus its sound (not wired yet).
  - `crates/iamule/src/pdf_images.rs`: finds the scanned and illustrated pages of a PDF and draws them as images.
  - `crates/iamule/src/ocr.rs` (with `ocr/order.rs` for the reading order): the text of a drawn page with PP-OCRv6 tiny on `rten`, on the CPU.
  - `crates/iamule/src/backends.rs`: ggml backends loaded dynamically by `iamule`.
  - `crates/iamule/src/variant.rs`: chooses CPU or CUDA 12 build and relays to it.
  - `crates/iamule/src/variant/windows.rs`: Windows GPU/driver detection (DXGI) and CUDA relay.
  - `crates/iamule/src/variant/linux.rs`: Linux GPU/driver detection (sysfs PCI) and CUDA relay.
  - `crates/iamule/src/cuda_libs.rs`: fetches NVIDIA CUDA libraries on first use.
  - `crates/iamule/src/bundle.rs`: `iamule bundle --dir <DIR>` lays out GPU libraries for release archives.
- **Benchmarks and checks**
  - `crates/iamule/src/bench.rs`: `iamule bench` pipeline throughput benchmark.
  - `crates/iamule/src/selftest.rs`: `iamule test` local vs network self-test.
  - `crates/iamule/src/draft_vocab.rs`: `iamule draft-vocab` draft vocabulary calibration.
- **System and test helpers**
  - `crates/iamule/src/launch.rs`: launches the desktop app on double-click on Windows.
  - `crates/iamule/src/power.rs`: keeps Windows from throttling the process.
  - `crates/iamule/src/audit.rs`: peer verification / repeat-check audit helpers.
  - `crates/iamule/src/remembered.rs`: persists previously seen IAMule nodes.
  - `crates/iamule/src/testserver.rs`: loopback HTTP `Range` server and tiny GGUF helpers for tests.
  - `crates/iamule/build.rs`: embeds the Windows executable icon resource.
  - `crates/iamule/tests/exe_icon.rs`: checks the Windows icon resource.

### `crates/iamule-model`

- **Core stage and decoding**
  - `crates/iamule-model/src/lib.rs`: crate root exposing model execution and decoding primitives.
  - `crates/iamule-model/src/stage.rs`: quantized GGUF model loaded as a contiguous `Stage`.
  - `crates/iamule-model/src/generate.rs`: greedy plain, speculative and pipelined speculative decoding.
  - `crates/iamule-model/src/lookup.rs`: prompt lookup decoding from conversation history.
  - `crates/iamule-model/src/mtp.rs`: multi-token prediction (MTP) draft layer (GLM-4.7-Flash).
  - `crates/iamule-model/src/pace.rs`: adaptive or fixed draft length per target call.
  - `crates/iamule-model/src/vocab.rs`: calibrated draft vocabularies.
  - `crates/iamule-model/src/media.rs`: embedding rows of a picture put at the positions of its tokens (`MediaRows`).
- **Architecture blocks**
  - `crates/iamule-model/src/attention.rs`: grouped-query attention.
  - `crates/iamule-model/src/cached_attention.rs`: CPU decoding attention directly from the f16 KV cache.
  - `crates/iamule-model/src/linear_attn.rs`: gated delta net linear attention (`qwen35moe`).
  - `crates/iamule-model/src/mla.rs`: absorbed multi-head latent attention (`deepseek2`).
  - `crates/iamule-model/src/kda.rs`: Kimi Delta Attention (`glm5-next`).
  - `crates/iamule-model/src/dsa.rs`: sparse latent attention (`glm5-next`).
  - `crates/iamule-model/src/mamba2.rs`: Mamba2 blocks (`nemotron_h_moe`).
  - `crates/iamule-model/src/gemma.rs`: `gemma4` architecture (Gemma 4 and Nemotron Bolt).
  - `crates/iamule-model/src/inkling.rs`: Inkling-2 looped architecture (`inkling2_loop`).
  - `crates/iamule-model/src/hyper.rs`: multi-stream hyper-connections (`qwen4exp`).
  - `crates/iamule-model/src/mhc.rs`: hyper-connections (`glm5-next`).
  - `crates/iamule-model/src/moe.rs`: mixture-of-experts router and per-expert loading.
  - `crates/iamule-model/src/ple.rs`: per-layer embeddings (`gemma4`).
  - `crates/iamule-model/src/ngram_ple.rs`: n-gram per-layer token embeddings (`qwen4exp`).
  - `crates/iamule-model/src/rope.rs`: rotary position embeddings.
- **Loading and cache**
  - `crates/iamule-model/src/layout.rs`: describes a GGUF file as pieces (ends, layer trunks, experts).
  - `crates/iamule-model/src/source.rs`: reads tensors from a whole GGUF or piece store.
  - `crates/iamule-model/src/safetensors.rs`: safetensors header reader.
  - `crates/iamule-model/src/disk.rs`: runs layers read from disk on demand.
  - `crates/iamule-model/src/kv.rs`: per-conversation truncatable KV cache.
- **Backends, reference and benchmarks**
  - `crates/iamule-model/src/cuda.rs`: NVIDIA GPU detection for candle (`cuda` feature).
  - `crates/iamule-model/src/ggml.rs`: dynamic ggml device wrapper (Vulkan or CUDA). Its `engine_lock` is the one lock under which every ggml engine of the process (this one, llama.cpp's and the picture encoder) registers its backends.
  - `crates/iamule-model/src/ggml/sys.rs`: `libloading` C API bindings for ggml (all FFI `unsafe`).
  - `crates/iamule-model/src/ggml/graph.rs`: reusable compiled ggml trunk graph.
  - `crates/iamule-model/src/ggml/trunk.rs`: dense Qwen3 trunk run on ggml Vulkan or CUDA.
  - `crates/iamule-model/src/candle_reference.rs`: independent Qwen3-MoE reference forward pass.
  - `crates/iamule-model/src/testing.rs`: synthetic MoE test helpers (`testing` feature).
  - `crates/iamule-model/examples/cpu_kernels.rs`: CPU quantized matmul microbenchmarks.

### `crates/iamule-net`

- `crates/iamule-net/src/lib.rs`: P2P layer, discovery, latency measurement and `NETWORK_VERSION`.
- `crates/iamule-net/src/scope.rs`: the PCs a question may reach (`Scope`), written into chat and stage messages.
- `crates/iamule-net/src/protocol.rs`: `/iamule/stage/0.6.0` (`StageRequest`) layer execution protocol.
- `crates/iamule-net/src/experts.rs`: `/iamule/experts/0.1.0` remote MoE expert execution.
- `crates/iamule-net/src/holdings.rs`: `/iamule/holdings/0.13.1`, announces what each node holds and, apart, what it gets ready of the next model of the ladder (its rung, the pieces being fetched or on disk). A mark it does not know is ignored.
- `crates/iamule-net/src/pieces.rs`: `/iamule/pieces/0.1.0` piece slice transfer.
- `crates/iamule-net/src/chat.rs`: `/iamule/chat/0.3.0` streamed chat protocol, images included.
- `crates/iamule-net/src/receipt.rs`: `/iamule/receipt/0.1.0` signed receipts for the work a peer ran and for the model pieces it gave; the node on a PC signs for what it carries for that PC's clients.
- `crates/iamule-net/src/ledger.rs`: per-peer accounting (given, received, confirmed by receipts) kept next to the identity file, one ledger of layer-tokens and one of piece bytes.
- `crates/iamule-net/src/gateway.rs`: `/iamule/gateway/0.13.1` client traffic relay through a local node.
- `crates/iamule-net/src/nat.rs`: reachability and advertised address tracking.
- `crates/iamule-net/src/amino.rs`: IPFS Amino DHT bootstrap discovery.
- `crates/iamule-net/src/links.rs`: direct vs relayed connection tracking.
- `crates/iamule-net/src/lan.rs`: the router of each local network, which UPnP asks directly.
- `crates/iamule-net/src/lan_only.rs`: keeps a local-only node off addresses outside its network.
- `crates/iamule-net/src/identity.rs`: Ed25519 node identity key.
- Tests: `crates/iamule-net/tests/common/mod.rs`, `crates/iamule-net/tests/two_nodes.rs`, `crates/iamule-net/tests/lan_only.rs`, `crates/iamule-net/tests/internet.rs`.

### `crates/iamule-plan`

- `crates/iamule-plan/src/lib.rs`: cost model and exact chain search.
- `crates/iamule-plan/tests/planner.rs`: planner unit/integration tests.

### `crates/iamule-control`

- `crates/iamule-control/src/lib.rs`: shared control crate root.
- `crates/iamule-control/src/files.rs`: state and status files beside the identity.
- `crates/iamule-control/src/mode.rs`: persisted mode, sharing and model selections; the pin of this PC, the loan of it to a chat (with its expiry) and the one-time return to Auto of PCs pinned by older apps.
- `crates/iamule-control/src/registry.rs`: tracks spawned node/API child processes.
- `crates/iamule-control/src/supervisor.rs`: starts, finds and stops node and API children.
- `crates/iamule-control/src/visible.rs`: writes the hidden characters of a text as escapes, for what the person is asked to allow.

### `crates/iamule-update`

- `crates/iamule-update/src/lib.rs`: GitHub's latest release, URLs built from the version, download limits, the private work folder, `prepare` (signature first, then the archive hashed as it downloads, then extraction, each update in a folder of its own), `start_installer` (update mode, `running` handshake, out of the app's job object) and the installer's result. The `update-test` feature (end-to-end test only) reads a test server and key when compiling.
- `crates/iamule-update/src/verify.rs`: minisign signature of `SHA256SUMS`, bound to its release by the trusted comment, and the hash it lists.
- `crates/iamule-update/src/archive.rs`: `.zip` / `.tar.gz` extraction that refuses entries and links outside the folder, and hard links.
- `crates/iamule-update/src/version.rs`: `x.y.z` release versions (pre-releases do not count).
- `crates/iamule-update/fixtures/`: a throwaway test key and what the real `minisign` signed with it.

### `crates/iamule-desktop`

- Source (`crates/iamule-desktop/src/*.rs`): `lib.rs`, `main.rs`, `agent_config.rs`, `agents.rs`, `attach.rs` (files attached to a question), `bridge.rs`, `chat.rs`, `chats.rs`, `client.rs`, `connection.rs`, `control.rs`, `downloads.rs` (what `GET /api/downloads` returns), `export.rs` (saving what the model wrote), `pdf.rs` (an answer as PDF, with the system's fonts), `pdftext.rs` (the text of a PDF, read by a child process of the app with limits of time and memory), `preview.rs` (opening HTML and SVG in a sandboxed frame), `questions.rs` (the window that asks about held tool calls, and the thread that polls for them), `season.rs` (the time of the year and of the day, for the cover of an empty chat), `scope.rs` (who may receive a question: what the window shows and says about it), `i18n.rs`, `instance.rs`, `library.rs`, `session.rs`, `settings.rs`, `status.rs`, `testserver.rs`, `update.rs`, `view.rs`; `i18n.rs` reads the gettext catalogues in `lang/` that Slint bundles too.
- UI (`crates/iamule-desktop/ui/*.slint`): `about`, `agents`, `app`, `chat`, `cover`, `downloads`, `empty`, `folder_hint`, `home`, `models`, `network`, `question`, `settings`, `sidebar`, `simple`, `startup`, `theme`, `welcome`.
- Build and tests: `crates/iamule-desktop/build.rs`, `crates/iamule-desktop/tests/{catalogues,chat_real,exe_icon,icons,opencode_real,questions,theme,ui,ui_language,ui_settings}.rs`.

## Request flow

```text
Client / OpenAI API / Desktop app
  -> crates/iamule/src/api.rs (chat_completions)
  -> crates/iamule/src/router.rs (pick) & asker.rs (Asker::ask / ask_among_at)
  -> crates/iamule/src/chain.rs (choose_chain / ChainFinder) & iamule-plan
  -> crates/iamule-net/src/protocol.rs (StageRequest over libp2p)
  -> crates/iamule/src/node.rs -> iamule-model::Stage (compute slice + KV cache)
  -> activations / tokens returned back to asker -> streamed API response
  -> crates/iamule/src/brake.rs: its tool calls wait for the person when they are not known to be harmless
```

## Choosing a model in the desktop chat

Choosing a model in the chat never pins the PC. One rule (`crates/iamule-desktop/src/view.rs`, `step_by_state`) decides both what the selector offers and what sending does: ask for a download or a missing file (only with an explicit yes), lend the PC to a model nobody serves (`lend`, taken when the first question is sent, which waits and goes by itself), or refuse it with the reason. "Auto" in the chat of the lent model, and the "Use Auto" button, let the loan lapse; "Back to Auto" removes it.

## Packaging and build scripts

- `packaging/windows/`: `install.cmd`, `install.ps1` (also `-Update`, the update mode), `uninstall.ps1` and PowerShell E2E/screenshot scripts (`test-update.ps1`: the update against a signed test release on a local server).
- `packaging/unix/`: `install.sh` (also `--update`), `uninstall.sh`, `test-install.sh`.
- `packaging/macos/`: `Info.plist`, `make-app.sh`, `uninstall.command`.
- `packaging/icons/`: `make-icons.ps1` icon generator.
- `release.bat`: builds the Windows x64 release archive (`iamule`, `iamule-app`, `iamule-cuda12`, `cuda/`, `ggml/`).
- `release-arm64.bat`: builds the Windows ARM64 CPU-only archive.
- `sign-release.ps1`: checks every file a published release's `SHA256SUMS` lists (and each Windows x64 one against the local `dist`), signs the list with the maintainer's minisign key after a typed confirmation and uploads `SHA256SUMS.sig`.
- `release.sh`: builds the Linux/macOS release archive (CPU-only when `CUDA_PATH` is unset; adds CUDA on Linux x86-64 when set).
- `build-cuda.bat`: builds `iamule` with `--features cuda` into `target-cuda/` on Windows (needs CUDA Toolkit 12.8).
- `build-cuda.sh`: Linux x86-64 counterpart of `build-cuda.bat`.

## Features

- `cuda` (on `iamule` and `iamule-model`): enables candle CUDA execution via dynamic loading of CUDA 12.8 DLLs/shared libraries. Off by default; requires CUDA Toolkit 12.8 (`nvcc`) to compile.
- `testing` (on `iamule-model`): exposes synthetic tiny-MoE helpers used by dev-dependencies in `iamule`.
