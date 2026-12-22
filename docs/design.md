# IAMule: technical guide

Everything the [README](../README.md) leaves out: how the network chooses and splits models, the API, platforms, tests, the planner, the design ideas and the roadmap. Commands assume a build from source (`./target/release/iamule`); an installed `iamule` takes the same arguments.

## Running from source

```bash
cargo build --release
./target/release/iamule
```

That is all: no arguments needed. The network serves **the most capable model it can afford**, from a ladder of five: Qwen3.6-35B-A3B, GLM-4.7-Flash, Qwen3-14B, Qwen3.5-9B and Qwen3-4B (see [The model ladder](#the-model-ladder)). A node does not download a model whole. It looks at what the other nodes already hold, chooses pieces that are missing, and downloads only those from Hugging Face, each verified by SHA-256 before it is used. On first run it says how much it may download of the three models (up to ~30 GB) and asks once; `-y` accepts without asking. Decline and it serves only the models whose pieces are already on disk, or joins without serving. See [A model that splits itself](#a-model-that-splits-itself).

- **Finding peers.** Nodes on the same LAN find each other (mDNS). Beyond it, list addresses in a `peers.txt` next to the executable, one per line, or pass `--peer <address>`. Over the internet, nodes find each other on the public IPFS DHT (Amino) under a rendezvous key derived from the network version, and connect directly: through an open port (UPnP asks the router for one), or by hole punching (DCUtR) with a relay only as the go-between that sets it up. IAMule traffic never goes through a relay: a node that cannot connect directly stays out. `--no-internet` turns all of this off (no public DHT, no UPnP, no relays). The LAN keeps working alongside it: mDNS, `--peer` and `peers.txt`, and LAN, private and VPN-range (`100.64/10`) addresses are still shared. All nodes must run the same build and network version (0.12.2): older builds do not see newer ones, even on the LAN. A node with a public IP only announces an address once AutoNAT confirms it (or you give it with `--listen`), so a VPS should run with the internet on. `iamule status` says whether the node is reachable and how each peer is connected; an `ask` or `api` reaches the internet through the node running on the same PC, and asks a coordinator it can connect to directly (else that node coordinates). Only IAMule nodes of this network version with a direct connection count as peers (`peer connected`, `status`): the IPFS nodes a node talks to never show up. Nodes seen before are remembered for a week (`<identity>.nodes`) and dialed once at the next start, without the public DHT. While a node runs with the internet on, its public IP and node id are published in the public IPFS DHT; `--no-internet` avoids that.
- **A stable address.** A node listens on port 4664 (a random one if it is taken; `--port` to choose) and keeps its identity across restarts: the private key lives in `identity.key` under `%APPDATA%\iamule` on Windows or `~/.config/iamule` elsewhere. Each node prints its addresses (`/ip4/…/p2p/<peer id>`) at start.
- **Two nodes on one machine** need different keys: start the second with `--identity other.key`.

With a node running, three more commands use the network:

```bash
./target/release/iamule status                    # the network's model, the peers of the node on this machine, and what each serves and offers
./target/release/iamule ask "Why is the sky blue?"  # the answer is computed on other nodes
./target/release/iamule test                      # this machine alone vs. through each node; writes iamule-report.txt
```

- **`ask`** is a light client: it sends the conversation and waits for the text, which arrives as it is written. It loads and downloads nothing of the model. One of the nodes serving the model **coordinates** the answer: it tokenizes, computes the model's first and last step, drafts ahead and calls the chain of nodes, itself included. The client asks first a node that holds the whole model (the fastest per layer and nearest), then the nodes of the fastest chain, and among those and the rest first the ones that announce the RAM to coordinate (the network's coordinator host first), and tries the next if one is busy, has no room or fails (one that waited for the nodes to cover the model and gave up included: another may reach more nodes); while it waits for the text it says why every 15 s (its turn, pieces being fetched, layers the network still lacks), and gives up on a coordinator that says nothing; a coordinator that stops halfway is replaced and the answer starts over. The node on this PC is one more candidate. It answers with the model the network serves (it says which, and who coordinated).
  - **Privacy:** the coordinator sees the text (the other nodes see only hidden states). `--local` keeps today's private path: this machine keeps the tokenizer, the embedding and the LM head, sends only hidden states and drafts itself, fetching on first use what it needs (0.3 GB of first and last step for the Qwen 4B; a small draft model of 0.6 GB for Qwen, or the MTP piece for GLM-4.7-Flash, ~1.3 GB on disk). The same path is the fallback when no node can coordinate.
- **`test`** answers the question the project is about, for this machine: is generating through the network faster than doing it locally? It reports tokens/s locally and through the network, plain and speculative, with the machine's CPU, RAM and GPU, and the speed of asking the network (a coordinated answer), saying which node wrote it. A model too big for this machine is measured through the network only, and the report says so.
- **A node coordinates** only the model it serves, up to 4 questions at once and 2 per PC (more wait their turn; past 16, or 4 from one PC, it says it is busy). What it loads to coordinate counts as cache: it goes before the node's own caches and never pushes out a layer. An automatic node with an NVIDIA GPU puts the first and last step and what drafts (the small model, or GLM's MTP layer) on the GPU when they fit, and with a model of experts runs the attention of all its layers there with the experts that fit, the rest in RAM. Whoever generates (the coordinator, or this machine with `--local`) measures during each answer whether drafting pays: it tries proposing the most draft tokens per call, half as many and none, keeps the fastest and measures the others again every 512 tokens; the text is the same either way. On a GPU shared with other work it tries none first; a coordinator whose draft model shares the GPU with every layer of its chain never drafts. A PC can ask and serve at once: its node keeps serving others while it coordinates.
- A node announces what it serves to every peer and serves **several conversations at once**: their calls are computed one after another, so each goes slower, and none is told to wait.
- `--model-id` fixes the model on any command, and turns the ladder off (for tests, or a model off the ladder):

  | Model | `--model-id` | Size | Context |
  |---|---|---|---|
  | GLM-4.7-Flash (second of the ladder) | `glm-4.7-flash` | 18.3 GB, ~40 GB of free RAM across nodes | 202,752 tokens |
  | Qwen3-14B (third of the ladder) | `qwen3-14b` | 9.0 GB, ~18 GB of free RAM across nodes | 40,960 tokens |
  | Qwen3-30B-A3B | `qwen3-30b-a3b` | 18.6 GB | 40,960 tokens |
  | Qwen3-4B (bottom of the ladder) | `qwen3-4b` | 2.3 GB, one PC holds it | 40,960 tokens |
  | Qwen3-30B-A3B-Instruct-2507 | `qwen3-30b-a3b-2507` | 18.6 GB | 262,144 tokens |
  | Qwen3-4B-Instruct-2507 | `qwen3-4b-2507` | 2.3 GB | 262,144 tokens |
  | Qwen3.5-35B-A3B (off the ladder) | `qwen3.5-35b-a3b` | 22.0 GB | 262,144 tokens |
  | Qwen3.5-0.8B (off the ladder) | `qwen3.5-0.8b` | 0.5 GB | 262,144 tokens |
  | Qwen3.5-2B (off the ladder) | `qwen3.5-2b` | 1.3 GB | 262,144 tokens |
  | Qwen3.5-4B (off the ladder) | `qwen3.5-4b` | 2.7 GB | 262,144 tokens |
  | Qwen3.5-9B (fourth of the ladder) | `qwen3.5-9b` | 5.7 GB | 262,144 tokens |
  | Qwen3.6-35B-A3B (top of the ladder) | `qwen3.6-35b-a3b` | 23.8 GB | 262,144 tokens |
  | Qwen4-35B-A3B (off the ladder, needs the network) | `qwen4-35b-a3b` | 32.9 GB (11.5 GB of it a table read from disk) | 2,048 tokens |
  | Gemma 4 26B-A4B (off the ladder) | `gemma-4-26b-a4b` | 16.9 GB | 262,144 tokens |
  | Nemotron Bolt E4B (off the ladder) | `nemotron-bolt-e4b` | 5.1 GB, one PC holds it | 131,072 tokens |
  | Nemotron Bolt E2B (off the ladder) | `nemotron-bolt-e2b` | 4.1 GB, one PC holds it | 65,536 tokens |
  | Nemotron-Labs-Cascade-3-30B-A3B (off the ladder) | `nemotron-cascade-3-30b-a3b` | 18.9 GB | 1,048,576 tokens |
  | Muse-Glimmer-1.5-30B (off the ladder, text only) | `muse-glimmer-1.5-30b` | 15.7 GB | 1,048,576 tokens |
  | Inkling-2-Mini (off the ladder; a node must hold it whole) | `inkling-2-mini` | 16.6 GB | 1,048,576 tokens |

  The context comes from each model's GGUF. The 2507 models answer without a think block, which suits editors and agents; Qwen does not publish their GGUF files, so they come from unsloth, pinned by size and SHA-256 like every file.

**Inkling-2-Mini.** A mixture of 128 experts (8 used) whose 24 blocks revisit the middle twelve three times (a recurrent loop with short convolutions and residuals between blocks). Because of that loop its trunk cannot be split between nodes: one node holds all of it (about 19.5 GiB of free RAM, with the experts quantized in host memory) or none, and a PC that cannot says "needs the network" in the Models screen. It is off the ladder: pick it with `--model-id inkling-2-mini` or from the Models screen.

**Gemma 4 / Nemotron Bolt.** The `gemma4` architecture: Gemma 4 26B-A4B (30 layers, a dense feed-forward beside 128 experts, 8 used; Apache-2.0) and NVIDIA's Nemotron 3.5 Bolt E4B and E2B (dense, openmdw-1.1). Sliding and full-attention layers differ in head size and key/value heads, and the last 18 (E4B) or 20 (E2B) layers read the keys of earlier ones, so a node holds that tail whole. Bolt adds a per-layer embedding table: it stays on disk and is read row by row (`IAMULE_PLE=ram` loads it into memory instead; same results). They have no draft model, are off the ladder, and are picked with `--model-id`. 26B-A4B needs more than the 15 GB of one PC (see the report): it needs the network.

**Muse-Glimmer-1.5-30B.** Meta's dense model for agents and coding (`muse-glimmer` architecture: 52 blocks, 39 with a sliding window of 2048 and RoPE, 13 with full attention and no RoPE). Apache-2.0, with Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md). Text only: no image or video input, and no DFlash draft. It does not fit on one 8 GB GPU; three such nodes hold it. It is asked for the lowest reasoning strength and, without tools, answers at once; with tools it chooses whether to reason first, and that reasoning is not shown. It runs in candle (or whole in `llama.dll`), not in the ggml trunk. It is off the ladder: pick it with `--model-id muse-glimmer-1.5-30b`.

**Qwen3.5-35B-A3B.** A mixture of 256 experts (8 used, one shared with its own gate) whose 40 blocks are 30 of linear attention (a gated delta net) and 10 of full attention. A linear block keeps a fixed state of 2.1 MB instead of keys and values (62.8 MiB per conversation across the 30), so the cache grows only 20,480 bytes per position. That state cannot drop its last positions, so this model runs without prompt lookup (`IAMULE_LOOKUP` is ignored) and has no draft. It is off the ladder: pick it with `--model-id qwen3.5-35b-a3b` (Apache-2.0, unsloth's GGUF). `IAMULE_GPU_LAYERS=<n>` limits the layers the llama.cpp backend (`IAMULE_ENGINE=llama`) puts on the GPU; a model bigger than the card's memory needs it.

**GLM-4.7-Flash.** A 30B-A3B-class model with MLA attention (a latent cache of 1,152 bytes per position and layer), a sigmoid router and one shared expert. Each node uses about 70 % of its free RAM (~7 GB on a 16 GB PC). On the CPU a layer takes about 0.9 GB of RAM (0.39 GB of pieces, times the 2.4 the weights grow when loaded), so the whole model needs about 40 GB of free RAM across the nodes: five or six PCs of 16 GB, not three. On an NVIDIA GPU a layer takes about 0.47 GB (its pieces times 1.2), router and all its experts included. With fewer, the disk mode (see [A model that splits itself](#a-model-that-splits-itself)) covers the rest, slowly. It does not think in this phase (its think block is closed, like the 2507 Qwen models). Its draft is its own **MTP layer** (1.3 GB in the original safetensors, not in the GGUF; ~0.65 GB at 8 bits), run by whoever generates, on its GPU next to the ends when they fit there: no Qwen draft model is downloaded. With greedy decoding the text is identical with or without it. `IAMULE_MTP_DRAFT=<k>`, read by whoever generates (the coordinating node, or `ask`/`api` with `--local`), sets the most draft tokens per call (default 2, at most 15; fewer or none if they do not pay, as measured); `0` turns the MTP off (it is not even downloaded) and generates plainly. `bench` and `test` run GLM plain only, and say so. Drafts propose only among 65,536 tokens calibrated on the model's own answers (a smaller, cheaper output layer); the text is the same, since the model checks every token. `IAMULE_DRAFT_VOCAB=0`, read by whoever generates, drafts among them all.

**Drafts from the conversation itself.** Whoever generates (the coordinating node, or `ask`/`api` with `--local`) also looks up the conversation: when its last 3 to 5 tokens appeared before, what followed them then is proposed as a draft and checked in the same call, in runs of 4 that grow to 15 while they keep being right (an answer that copies from its prompt, such as code being edited). It runs no model, so it works with the small draft model, with GLM's MTP and with no draft at all, and the text is identical. `IAMULE_LOOKUP=<n>` sets the longest run (default 15, at most 15); `0` turns it off. `bench` measures it as a column of its own (`--lookup`).

Run `iamule --help` for every command and option, and set `RUST_LOG=debug` for more detail.

### Where the models are

IAMule guarda los modelos en una carpeta que encuentra siempre, sea cual sea el directorio de trabajo o dónde esté el ejecutable. Orden de decisión:

1. la variable `IAMULE_MODELS_DIR`;
2. el fichero `models-dir.txt` (una línea, ruta absoluta) en el directorio de configuración (`%APPDATA%\iamule`, `$XDG_CONFIG_HOME/iamule` o `~/.config/iamule`, junto a `identity.key`);
3. una carpeta `models` antigua que ya contenga modelos de IAMule, junto al ejecutable o en el directorio de trabajo (los modelos de antes se siguen encontrando; una `models` ajena o vacía no cuenta);
4. la carpeta fija: Windows `%LOCALAPPDATA%\IAMule\models`; Linux `$XDG_DATA_HOME/iamule/models` o `~/.local/share/iamule/models`; macOS `~/Library/Application Support/IAMule/models`.

Para verla: `iamule status` (primera línea `Models: <carpeta> (<por qué>, <espacio libre>)`), `iamule models` (carpeta y bytes por modelo), `iamule models --dir`, el panel (fila «Carpeta de modelos») y `GET /api/status` (campo `models_dir`).

### Everything from the terminal

Lo que hace la interfaz se puede hacer por terminal:

| Acción | Interfaz (panel) | Comando | API compartida |
|---|---|---|---|
| Ver estado y carpeta | cabecera del panel | `iamule status`, `iamule models` | `GET /api/status` |
| Elegir modelo | selector (llega con #18) | `--model-id <id>` | `POST /api/model` (llega con #18) |
| Descargar | botón de la biblioteca (llega con #18) | `iamule download --model-id <id> [-y]` | `POST /api/download` (llega con #18) |
| Arrancar el nodo | **Arrancar** | `iamule [--model-id <id>] -y` | `POST /ui/node` (panel) |
| Chatear | chat del panel | `iamule ask "…"` | `POST /v1/chat/completions` |
| Abrir el panel | acceso directo IAMule | `iamule ui --open` | — |
| Borrar modelos | — | `iamule models --purge [-y]` | — |

### The model ladder

The golden rule: **the network serves the most capable model it can afford.** The ladder goes Qwen3.6-35B-A3B → GLM-4.7-Flash → Qwen3-14B → Qwen3.5-9B → Qwen3-4B (every rung has a tool format for agents and an open license, and they step down in memory; the reasons are in `docs/2026-12-21-issue-223-escalera.md`), and every node and every client applies the same rule to the same announcements, so they agree without a coordinator.

- **Offered memory.** Each automatic node announces what it offers in **piece bytes**: how many bytes of pieces (as they are on disk) fit in what its PC lets it use today (70 % of the free RAM, counting what it already uses), less what the process takes without pieces, divided by what pieces grow once loaded (2.4 dense, 2.5 for a mixture of experts, or what the node measured). It goes in steps of 100 MB, announced again only when it moves by more than 10 %. Caches in use are not taken off, or a busy network would move down. Piece bytes are the one unit in which memories that hold pieces differently (RAM and a GPU's) add up. A node offers its memory only to the models whose pieces it may have: those it has on disk, or all three if its owner let it download.
- **The rule.** A model is chosen when the nodes that accept it offer at least what it needs **× 1.30**, and the model served is kept while they offer at least what it needs **× 1.15** (so is a less capable one the network moves down to) (the margin covers the caches; the gap between the two keeps offers near a threshold from moving the network up and straight back down, and gives a model just chosen room to be covered). What it needs is the bytes of the pieces nodes serve (all but the ends and the MTP layer, which are the clients'): about 19.7 GB for Qwen3.6-35B-A3B, 16.6 GB for GLM-4.7-Flash, 7.4 GB for Qwen3-14B, 4.0 GB for Qwen3.5-9B and 2.0 GB for Qwen3-4B. On top of the margin, a model asks for **room to answer**: the cache of 2 conversations of 8,192 tokens and a coordinator (its first and last step, its draft and the draft's cache) that fits in one PC, in the piece bytes they stand for: about 1.0, 2.4 and 2.0 GB. So it takes 22.7, 12.0 and 4.7 GB to be chosen, 20.2, 10.9 and 4.4 GB to be kept, and at least one node that offers the coordinator's RAM on its own. The network serves the first model that fits, from the top; if none does, the bottom one, with the disk bridging what the RAM lacks. The disk never counts towards choosing a model.
- **Room to answer, kept.** Each node sets aside, as it chooses its layers, the cache of the 2 reserved conversations for the layers it holds; the node that offers the most RAM (all nodes work out the same one from the announcements) also sets aside the coordinator, and keeps that role until another offers more than a tenth over it. The reserve only ever makes a node drop a duplicate: a layer no other node serves is let go only under real memory pressure on its PC, and a node lets go of what others serve only once they serve it, not when they announce they are taking it.
- **Sliding-window cache stops growing.** A sliding-window block (Spark, Flint) keeps only the last `window` keys and values in a ring with `window + 16` slots (the `16` are headroom to roll a call back), so its cache memory caps at `(window + 16) · 2 · kv_heads · head_dim · 2` bytes and does not grow with the conversation past the window. A full-attention block still grows with the conversation. So the cache of `L` layers (a fraction `s` of them sliding, window `w`) at `P` positions is `L · (1−s) · 4·kv_heads·head_dim · P + L · s · 4·kv_heads·head_dim · min(P, w+16)` bytes (the `2`s of K and V and the f16 width fold into `4·kv_heads·head_dim`). For a 4B Spark (36 blocks, half sliding, `w = 513`, 8 KV heads, head dim 128 → 4 096 B per position per block): at 512 positions the cache is ~72 MiB, at 4 096 ~325 MiB, and at 32 768 ~2.29 GiB — about half of the ~4.50 GiB the same model would take with full attention everywhere. (Computed from the formula; a measured run is pending the published Spark GGUF, which the plan's manifest points at.) The unit tests `swa_cache_stops_growing_after_the_window` and `the_mask_hides_keys_outside_the_window` fix the formula and the mask.
- **The waits.** A network does not change model on noise. A node that starts listens for **30 s** before it chooses, then joins the model most nodes serve (ties: the more capable), so a node that arrives does not split the network in two. It moves **down** once its model has not fitted (× 1.15) for **5 minutes** in a row, and **up** once a more capable one has fitted (× 1.30) for **10 minutes** in a row; a model just chosen is kept for **10 minutes**, unless what is offered falls under half of what it needs. Each node counts on its own clock, and follows the others at once when half the nodes it knows have already moved.
- **One model at a time.** A node serves a single model. When it moves, it lets go of the old model's pieces in RAM (they stay on disk) and takes the new one's as at its start: the network answers nothing for a few minutes, and `ask` and the API wait (and say so) instead of failing. The node's log says when and why: `the network no longer affords GLM-4.7-Flash-Q4_K_M.gguf: switching to Qwen3-14B-Q4_K_M.gguf`.
- **A conversation keeps its model** while some chain of nodes still covers it. Once none does, its next turn goes to the network's new model, the whole conversation sent again, and the client says so once.
- **`iamule status`** says which model the network serves, what is offered for it and what it needs to stay, what the next model up needs to be chosen, and the move pending, if any; and for each peer, what it offers:

  ```
  Network model: qwen3-14b (offered 12.40 GB of pieces, needs 10.92 GB to stay, 5.86 GB of RAM reserved for 2 conversations of 8192 tokens and a coordinator of 3.36 GB)
    up: glm-4.7-flash needs 22.62 GB to be chosen, 2.47 GB of RAM reserved for 2 conversations of 8192 tokens and a coordinator of 1.64 GB (offered 12.40 GB)
    moving down to qwen3-4b in 3 min if it stays so
  ...
    12D3KooW…  rtt    1.2 ms  Qwen3-14B-Q4_K_M.gguf: trunk layers 0..20 (95.3 ms per layer), offers 2.60 GB of pieces
  ```
- **`--model-id`** on a node (automatic or `serve`), `ask`, `api` or `test` fixes the model and turns the ladder off.
- **GPUs count.** A node with an NVIDIA GPU offers the pieces its GPU can hold besides those of its RAM, for every model of the ladder, the experts of GLM-4.7-Flash included (see [NVIDIA GPU](#nvidia-gpu)).

### A model that splits itself

- **Pieces.** A model is described as pieces: the *trunk* of each layer (attention, norms and the router that picks experts) and each *expert* of each layer. Qwen3-30B-A3B has 48 trunks of 11 MB and 48 × 128 experts of 2.9 MB. The first and last step (token table, final norm, output layer) stay on the client. Pieces are told apart by tensor name in the GGUF file, not by model, and a manifest built into the executable pins the byte ranges and the SHA-256 of every piece.
- **Two download sources.** Every model file (pieces, whole files and headers) comes from Hugging Face and from its mirror on ModelScope (`modelscope.cn`, the same files with the same SHA-256), at once: a node fetching many pieces runs one download per source from a shared queue, so the faster source fetches more; a piece that fails on one source (network or SHA-256) goes to the other, and the source that failed rests a while (5 s, doubling up to 60 s) and comes back. The nodes of the network are a third source: a node that already stores a piece can send it to another (set `IAMULE_PEER_PIECES=0` to download from the web only), and what a node sends is checked like any other download. At the end a free source also fetches the piece a slower one is still on, and the first verified copy is kept. A whole file resumes its partial download from the other source. Nothing is stored before it matches the SHA-256 the executable carries, whatever source sent it. The log says how much each source fetched and at what speed.
- **Each node chooses.** It first takes whole layers nobody holds, next to one another; if not even one layer fits, it becomes a *helper* and holds experts of layers whose trunk another node has; once everything is covered it duplicates what the network holds least. A node says what it is taking before it downloads it, so nodes that start together take different pieces; if two still pick the same, the one with the higher peer id gives way.
- **Experts on other nodes.** A node that holds the trunk of a layer but not all its experts asks helpers for the missing ones, in parallel, and adds the results in a fixed order: on one machine the answer is the same bit for bit however the pieces are spread.
- **Your PC comes first, without haste.** A node takes at most 70 % of the free RAM (counting what it already uses) and 70 % of the free disk. It samples its memory every 5 s. When it has had too little for **3 minutes** it lets go (idle conversations' caches first, then pieces, even the only copy in the network); when it has had room for more for **2 minutes** it takes more. Within a dead band (10 % of its target, and at least one layer) it does not move, so memory that wavers by a layer leaves it alone. If the PC's free memory falls under **500 MB**, it lets go at once. Pieces let go stay on disk.
- **Caches have a memory of their own.** A node keeps its conversations' KV caches within a *cache memory*. An automatic node reserves up to 25 % of its budget for caches, but only once the network covers the model: coverage comes first, so in a small network the reserve is smaller or nil, and it grows as nodes join. A node with fixed layers (`--layers`, `--experts`, `--helper`) uses the free memory minus 10 % of the PC's (or GPU's) total memory, and trims caches when that drops.
- **A turn is checked when it starts.** The client announces how far the conversation will reach (prompt plus the answer asked for). A node that cannot fit it answers `no-room-memory` (or `no-room-quota`) before computing anything, and the room of an admitted turn is held until it ends.
- **Layers lent to a long turn.** An automatic node with a GPU that has no room there for an announced turn moves the fewest of its last GPU layers to the RAM, and serves it (slower, and it announces the new speed). It refuses as before when that costs more than it gives: a turn under 8 192 positions, another turn in progress, a trunk other nodes serve whole (unless the same PC asks again within 10 minutes, so nobody else took it), or no room in RAM for the layers and their caches. Moving layers drops the node's caches, so the turn is computed again from the start. The layers go back to the GPU once the node holds no conversation. A node with fixed layers does not do this.
- **A flexible quota per PC.** The user is the PC, that is, the identity of its node: a client with a node of its own sends all its calls through it. A PC may use all the free cache memory of a node, but above its share (half of the node's cache memory today) its caches are the first to be dropped when another PC needs room. A cache within its share is never dropped so that another PC can grow past its own; the request is refused with `no-room-quota` instead. The quota is good faith: identities cost nothing to create.
- **Disk mode.** When the network does not cover the model in RAM, a node can run up to three *disk tramos*: whole layers (trunk and all their experts) whose pieces it keeps in its store and reads on every call, instead of in memory. One goes right before its RAM trunk and one right after (a node with no trunk runs one, anywhere), and a call goes through disk, trunk and disk in one stop of the chain. The third is *detached*: a gap glued only to a node that cannot run it (too little RAM to read disk layers) is taken by another node with a trunk elsewhere, 2 minutes after it first wants it and after the node glued to the gap came or last changed what it holds (that node may take it itself once its own disk wait is over), with the disk and memory its glued tramos leave; the chain then visits that node twice, the second time as a conversation of its own there, and only when no chain visits each node once. It is given up as soon as someone runs those layers glued to a trunk, without a trunk, or in RAM. The disk starts by itself, only on automatic CPU nodes, once the node has run for 2 minutes (counted from its start and from each change of model, not from each change in RAM) with the model still uncovered. When its trunk grows or shrinks, its tramos are cut or lengthened to stay glued to it; a download under way is not stopped, it goes on towards the new tramo and keeps what it already fetched. When another node takes in RAM the layers right where a disk tramo was glued, the tramo is kept whole as a temporary bridge, and a client that finds no chain otherwise uses it whole, over layers others hold in RAM, until another node runs the rest from disk. A disk layer is never loaded whole: its trunk piece is read, then the chosen experts one at a time, so it needs little RAM, but it is **slow** (about 2 s per layer per call until measured; the node announces its measured speed and `iamule status` shows it: `on disk: layers 22..23 and 26..47 (1.8 s per layer)`). It needs free disk for the pieces (about 15 GB for GLM-4.7-Flash). A client uses a disk layer only where no node holds it in RAM, and says once: `N layers run from disk on other nodes: answers will be slow`. The text is the same as from RAM, bit for bit; RAM always comes first, and a node lets its disk tramos go before shedding RAM pieces. Known limits: a disk call delays the other conversations' calls on that node, and the notice is shown once per client process.
- **When the network changes.** A client waits up to 2 minutes for the nodes to cover the model, and says what is missing (while the network switches models, it waits for the new one). If a node leaves or lets go of its layers in the middle of an answer, the client chooses the nodes again, repeats what it had sent, and goes on: the text is the same, only later.
- **By hand.** `iamule serve --layers 0..24`, `--experts 0..64` and `--helper` fix what a node holds instead (of a whole model file: `--model`, or the `--model-id` file). `iamule status` shows what each node holds and its caches: how much is held, the cache memory, the conversations kept and the PCs over their share.

Measured so far on one machine only, with small models; how fast the 30B runs across several PCs, and whether an AMD and an Intel PC give the same text, is what the next test is for.

### Local panel

```bash
./target/release/iamule --identity <tmp.key> ui   # http://127.0.0.1:4666
```

Opens a local page that shows the state of the network and the OpenAI clients of this machine. The panel listens only on `127.0.0.1:4666`; an address that is not loopback is refused before listening. It starts nothing by itself: the **Start** button opens the node and the API on `127.0.0.1:4667` with the same identity, and **Stop** closes only those two processes.

The default mode is **Local** (`--no-internet` on the node and the API: mDNS and LAN, no public DHT, UPnP or relays). Switching to **Internet** asks for explicit confirmation, saves the mode and can be undone; going back to Local needs no confirmation. If the saved mode is Internet, each session asks again before its first start.

If a live node with that identity already exists that this panel did not start (one launched by hand or by another panel), **Start** answers with an error and launches nothing: two nodes with the same identity trample each other. A node that has just been stopped still counts as alive for up to 45 s. If the panel dies without Ctrl+C (the console is closed or the process is killed), the node and the API stay open: the panel prints their PIDs when it starts them; close them by PID (`Stop-Process -Id <PID>` or Task Manager), never by name.

The page shows reachability, the public DHT, relays, the model and the caches; for each peer: id, addresses, link (`direct`, `hole-punched` or `relay-only`), RTT and what it holds; for each OpenAI client: kind (`IAMule`, OpenCode, VSCode or other), User-Agent, IP and when it last asked. Orders that change state require the exact `Origin` of the panel and the installation's local token (`x-iamule-local`), which the panel puts in the page it serves. The contract in detail (in Spanish): [`panel-estado-conexiones.md`](panel-estado-conexiones.md).

### OpenAI-compatible endpoint

```bash
./target/release/iamule api                       # http://127.0.0.1:4665/v1 (--http to change it)
```

Point any chat client or editor that speaks the OpenAI API at it (Open WebUI, Continue, OpenCode, Cursor…): base URL `http://127.0.0.1:4665/v1`, any API key (it is not checked), model `auto`. It answers like `ask`: a node of the network coordinates each answer and this machine downloads nothing of the model; the `model` field of each answer says which model answered. `--local` generates on this machine as before (draft model or MTP here, hidden states to the nodes). Without `--local` it does not ask about downloads at start: if no node can coordinate it falls back to generating here, and downloads what that needs only with `-y`.

**The model name.** `GET /v1/models` lists `auto` and the ladder's ids (`glm-4.7-flash`, `qwen3-14b`, `qwen3-4b`; with `--model-id`, `auto` and that one). A request may name `auto` (or no model), a ladder id, or its file name (`Qwen3-14B-Q4_K_M`) to fix that model; any other name (an editor configured with `gpt-4o`, say) goes as `auto`, and the console says so once.

```bash
curl.exe http://127.0.0.1:4665/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Capital of Spain?"}],"stream":true}'
```

Use `curl.exe` on Windows: in PowerShell 5.1, `curl` is an alias of `Invoke-WebRequest` and does not take these arguments.

What it does: `GET /v1/models` and `POST /v1/chat/completions`, streamed (SSE) or not, with `max_tokens` / `max_completion_tokens` and `stop` (asking the network; `--local` ignores it). Up to 4 requests are answered at once, each conversation in a session of its own. When every node is busy for a while it answers HTTP 503. A coordinator that stops halfway is replaced: a non-streamed answer starts over without the client noticing; a stream that already sent text ends with an error.

**Local state for the UI.** `GET /api/status` on the same address is a read-only snapshot for a local panel:

```bash
curl.exe http://127.0.0.1:4665/api/status
```

It returns `model` (the chosen model and the ladder, with `need_gib` / `reserve_gib`), `nodes` (local and peers, with RAM, GPU, caches and served `tramos`), `models` (pieces served and files downloaded per model), `downloads` (`queued` / `downloading` / `done` / `failed`), `contribution`, `credits` and `clients`. Every memory figure carries `bytes`, `gib` (2^30) and `gb` (10^9). It never starts a download, loads a model or waits for a node: `downloading` and `failed` can only be read from inside a running download, so here they are reported as zero; how a download started through `POST /api/download` ends is in `download` of `GET /api/models`. Clients are classified from `User-Agent` or the optional `X-IAMule-Client` header (`iamule-node`, `opencode`, `vscode`, `openai-api`) and kept in memory only as `kind`, `endpoint`, `last_seen` and `requests`: no keys, addresses or raw headers. `contribution` has `requests_local` (chat requests to this API), `turns_for_peers` and `bytes_shared` (what this node did for others, `null` until the node publishes them), served layers and stored pieces. `credits` is a local estimate, `2 × turns_for_peers + layers + pieces` (`null` without a node), not a redeemable P2P economy. A browser may read the route only from the panel origin (`--panel-origin`). OpenCode and VS Code keep using `http://127.0.0.1:4665/v1` as their base URL; the status route does not change the OpenAI endpoints.

**One API for the panel and the terminal.** Models are chosen and downloaded through `/api/*`, the same routes the panel uses (its `/ui/*` routes only forward to them): `GET /api/models` (read-only library: `listo` / `parcial` / `no disponible`, files, free space, coverage, and `download` with `running`, the last `id` and a path-free `error` if it failed), `POST /api/model` (`{"id": ...}`; 409 with the reason if the network cannot cover it, and nothing changes) and `POST /api/download` (`{"id": ..., "confirm": true}`; without confirmation, 403 and zero bytes). Both POSTs need the panel's exact `Origin` header (`http://127.0.0.1:4666` by default), so a web page cannot trigger them, and the installation's local token in `x-iamule-local` (the file `local.token` in the config folder, which the app and the panel send), so a local program that only forges the `Origin` cannot either:

```bash
curl.exe http://127.0.0.1:4665/api/models
# PowerShell 5.1 drops bare double quotes in arguments: they are escaped with a backslash.
curl.exe -X POST -H "Origin: http://127.0.0.1:4666" -H "x-iamule-local: <contents of %APPDATA%\iamule\local.token>" -H "Content-Type: application/json" -d "{\"id\":\"qwen3-4b\",\"confirm\":true}" http://127.0.0.1:4665/api/download
```

**Each turn sends only what is new.** Chat clients and agents send the whole conversation every turn; the coordinator (or, with `--local`, this machine) recognises a conversation it answered before and goes on along the same chain of nodes, which still hold the earlier turns in their caches (and so does the draft model). `usage.prompt_tokens_details.cached_tokens` says how many prompt tokens were reused, and the console prints it for every answer. A conversation stays on its nodes for 30 minutes without use, or until a node needs the memory; then its next turn is computed in full again, with the same answer.

What it does not, yet:

- **Greedy decoding only.** `temperature`, `top_p` and the like are accepted and ignored.
- **No tool calls**, no images (text parts of a message are kept).
- **Long prompts are slow on CPU.** With one CPU node (Ryzen 7 5700U, same machine) a short question answers in 1–4 s, but a new prompt is read at about 27 tokens/s: 400 tokens take ~15 s before the first word. The first turn of an editor that sends whole files as context will feel it; later turns read only what is new.
- **Contexts as long as the model takes** (table above), as far as the memory of its nodes allows: the cache takes ~144 KB per token across the 4B's chain and ~96 KB across the 30B's, in f16, and reserves up to half as much again as it grows. A long prompt goes along the chain in chunks of 512 tokens, every node working at once. A conversation that does not fit gets OpenAI's `context_length_exceeded` error (HTTP 400, also when streaming, before the stream starts). The client tells a turn that does not fit from a broken chain: `no-room-quota` is not retried; on `no-room-memory` it chooses another chain without that node. A coordinator whose own PC has no room to coordinate, or that could not get the model covered, says so (`no-room-coordinator`, `not-covered`) and the client asks another; when none can, `ask` and the API answer through the node on this PC, and with no node here the API gives HTTP 503. The console line of a turn computed in full says why (new conversation, broken chain, cache expired or dropped by a node, did not fit on a node).
- **The draft model follows a conversation up to 16,384 tokens** (its cache takes ~114 KB per token on the client). Past that, answers go one token per call, without guessing ahead: slower, within the client's memory. A client keeps at most 8 conversations, with up to 2 GiB of draft cache between them.
- **No authentication.** Keep it on `127.0.0.1` unless other machines must reach it.

### Benchmark: a model split across peers

The benchmark fetches what it needs on first use (the target model, a 0.6B draft model and the tokenizer: 2.9 GB in all, from the official Qwen repositories on Hugging Face, or their ModelScope mirror).

On one machine (stages run as separate P2P nodes on loopback, latency is injected per hop):

```bash
./target/release/iamule bench                          # 2 stages, RTT 0/20/50/100 ms, 3 runs per row
./target/release/iamule bench --stages 4 --rtt-ms 0,50 -k 6 --repeat 5
```

Across machines, start one stage per machine, then point the bench at them in layer order:

```bash
iamule serve --layers 0..18     # machine A
iamule serve --layers 18..36    # machine B
iamule bench --stage /ip4/<A>/udp/4664/quic-v1/p2p/<id A> --stage /ip4/<B>/udp/4664/quic-v1/p2p/<id B>
```

### NVIDIA GPU

```bat
release.bat                                     & rem needs the CUDA Toolkit 12.8 and the MSVC build tools
```

`build-cuda.bat` (and so `release.bat`) finds the CUDA Toolkit 12.8 by itself, even when `CUDA_PATH` points to CUDA 13: it tries, in this order, `IAMULE_CUDA_PATH`, `CUDA_PATH`, `CUDA_PATH_V12_8`, `%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.8` and `C:\tmp\cuda-12.8.1`, and takes the first whose `bin\nvcc.exe` says `release 12.8`. If none does, it says so and explains the recipe: download the Windows zips of `cuda_nvcc`, `cuda_cudart` and `cuda_cccl` listed in `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json`, unpack them into one folder and `set IAMULE_CUDA_PATH=<that folder>`.

### Platforms

Each platform picks its own device and no variable is needed: an NVIDIA GPU computes with CUDA; with another GPU (AMD, Intel, or an NVIDIA one without CUDA) and the `ggml` folder of the release next to the executable, Vulkan is tried behind a probe in a child process, and if the driver fails, hangs or the GPU is integrated or software, the CPU computes, with a warning; with no GPU, the CPU. Nothing is downloaded without asking. `IAMULE_DEVICE=cpu|cuda|vulkan` only forces the choice (`vulkan` also forces integrated GPUs and fails if it cannot be had).
`IAMULE_DISK=0` keeps a node from running any layer from disk: it announces that to the
network (which then plans around it) and keeps serving from RAM. Unset or any other
value leaves disk layers enabled.
Windows x64 and Linux x86-64 (in WSL2) have been built and tested; AMD/Intel GPUs have not been tried; the state of each target and what is
left to check is in [`docs/plataformas.md`](plataformas.md).

| Platform | Build | Output |
|---|---|---|
| Windows x64 (CPU, relays to the CUDA build; carries the `cuda\` and `ggml\` libraries) | `release.bat` | `dist\iamule-<ver>-windows-x64.zip` (≈ 695 MB) |
| Windows ARM (CPU) | `release-arm64.bat` | `dist\iamule-<ver>-windows-arm64.zip` |
| Linux x86-64 (CPU, relays to the CUDA build; carries `cuda/` and `ggml/`) | `CUDA_PATH=<CUDA 12.8> bash release.sh` | `dist/iamule-<ver>-linux-x86_64.tar.gz` |
| Linux aarch64 (CPU) | `bash release.sh` | `dist/iamule-<ver>-linux-aarch64.tar.gz` |
| macOS Apple Silicon (CPU) | `bash release.sh` | `dist/iamule-<ver>-macos-arm64.tar.gz` and `IAMule-<ver>-macos-arm64.dmg` (not run yet) |

### End-to-end tests

Windows end-to-end scripts under `packaging/windows/` each pick their own loopback ports before starting the app, set `IAMULE_ISOLATED=1` (no mDNS, no public DHT, no `peers.txt`), and pass `IAMULE_P2P_PORT` so the test node does not collide with a user node on port 4664. They can run in parallel with each other and alongside a normal IAMule install on the default ports (`IAMULE_API_ADDR` defaults to `127.0.0.1:4667`, `IAMULE_INSTANCE_ADDR` to `127.0.0.1:4668`, `IAMULE_P2P_PORT` to 4664 when unset). Environment variables:

| Variable | Role |
|---|---|
| `IAMULE_API_ADDR` | Loopback address of the HTTP API (`127.0.0.1:port`) |
| `IAMULE_INSTANCE_ADDR` | Loopback address of the desktop app’s single-instance channel |
| `IAMULE_P2P_PORT` | UDP/TCP port the node listens on for P2P |
| `IAMULE_ISOLATED` | `1` means `--no-mdns --no-internet` and ignores `peers.txt` |

Every build also writes `dist/SHA256SUMS`. On macOS the binary is not notarized: run
`xattr -d com.apple.quarantine iamule` once.

`release.bat` makes `dist\iamule-<version>-windows-x64.zip` (and `dist\SHA256SUMS`), the one file to hand out: it holds `iamule.exe` (CPU) and `iamule-cuda12.exe` (the GPU build, which `build-cuda.bat` builds into `target-cuda\release\`). Unzip both into the same folder and run `iamule.exe`: on a command that computes it looks for an NVIDIA GPU with a driver from 570 on and, if it finds one, runs `iamule-cuda12.exe` with the same arguments and relays its output and exit code (Ctrl+C stops both, and so does killing `iamule.exe`); that build computes on the GPU if it is an RTX 30 or later (compute capability 8.6) and otherwise on the CPU, saying why. Windows asks to allow `iamule-cuda12.exe` on the network the first time, even if it was already allowed for `iamule.exe`. `iamule.exe` only trusts an `iamule-cuda12.exe` of exactly its own size and SHA-256, compiled into it. Without such a GPU it computes on the CPU, itself. `IAMULE_DEVICE=cpu` skips the detection.

It warns, once and in English, when the GPU is not going to be used and says why: the NVIDIA driver is older than 570 (update it), the GPU is older than an RTX 30, an AMD or Intel GPU whose Vulkan backend cannot be used (see above), or the GPU build is missing or not this version's. If `IAMULE_RELEASE_URL` (the folder the files are published in, without a trailing slash) was set when building, a missing or outdated `iamule-cuda12.exe` is downloaded from there, checked like every model file. `cargo build --release` builds the CPU-only executable alone.

The GPU build needs three of NVIDIA's CUDA libraries (cuBLAS, cuBLASLt and cuRAND of CUDA 12.8.1, 597 MB): if they are missing it asks once and downloads them from NVIDIA's redistributable archives into a `cuda` folder next to the executable, pinned by size and SHA-256 like every model file (`-y` accepts; declining keeps it on the CPU, said once). Run on its own, `target-cuda\release\iamule.exe -y` behaves the same way.

**llama.cpp's CUDA package (Windows x64, NVIDIA).** `iamule bench` on a CUDA PC offers (first use, `-y` accepts) to download llama.cpp's `b12835` CUDA DLLs (370 MB plus NVIDIA's `cudart64_12.dll`, pinned by size and SHA-256) into a `llama-cuda` folder next to the executable. With them, a dense model that runs whole on one local stage is measured with `llama.dll` instead of candle. On the RTX 3060 Ti the accepted partial result (4 Dec) is 115.14 tok/s for `llama.dll` against 115.37 for `llama-bench` the same day (99.8 %); candle on the canonical bench stays near 61. The 121.65 tok/s bar is not lowered. Declined or failed, candle goes on. A node (`iamule` and `iamule serve`) offers the same download when it starts: with every layer of a dense model on its NVIDIA GPU and room for a second copy of the weights there, it answers the questions it coordinates itself (the API, `ask`, the app) with `llama.dll` instead of candle, with the same text; the layers it serves to others still run in candle. `IAMULE_ENGINE=candle` turns that off, and `llama` makes the node refuse to start without the package. `IAMULE_ENGINE=candle|llama|ggml` picks the engine (`ggml` is the same trunk Vulkan uses, on CUDA); `IAMULE_LLAMA_DLL` points to your own `llama.dll`, which is never overwritten.

**Vulkan (Windows x64 and Linux).** The release archive carries six DLLs from llama.cpp's official `b12835` release (39.4 MB) in a `ggml` folder next to the executable; with `IAMULE_DEVICE=vulkan` and no such folder, `iamule.exe` offers to download them (`-y` accepts). They are pinned by size and SHA-256, loaded by absolute path, and need the *Microsoft Visual C++ Redistributable* (unlike `iamule.exe` itself). Dense Qwen3 blocks then run as a ggml graph on the GPU while embedding and the head stay on the CPU; MoE and MLA models say so and stay on the CPU. Without the variable, when the process does not compute in CUDA and the `ggml` folder is complete, Vulkan is tried on its own behind a probe (`iamule vulkan-probe`, a child process with a 60 s limit): if it dies, hangs, or finds an integrated or software GPU, the CPU computes, with a warning, and nothing is ever downloaded; with the variable, any failure (declined download, missing DLL, no Vulkan driver) is an error, not a fall back to the CPU. `IAMULE_GGML_DIR` can point to an already verified folder. Nodes, `ask --local`, `api --local`, `test` and `bench` all use it. An automatic node follows the Vulkan GPU's own memory (ggml's `ggml_backend_dev_memory`) as it follows a CUDA GPU's: the first layers of a dense trunk that fit there run in ggml, the next ones in candle in RAM, the rest from disk (#182); a model the ggml trunk cannot run keeps every layer in RAM. Commands that log at `info` (the node, `serve` and `bench`) report the chosen graphics on startup; `ask --local`, `api --local` and `test` keep their `warn` filter unless `RUST_LOG=info` is set. This ran at 56.3 tok/s (with the reused graph; 45.3 before it) against 10.6 on CPU and 61.7 with candle CUDA on an RTX 3060 Ti (six-row A/B in [`docs/2026-11-29-vulkan-medidas.md`](2026-11-29-vulkan-medidas.md)); it has **not** been tried on an AMD or Intel GPU, so that acceptance criterion is still open.

- **Two memories.** An automatic node follows its GPU's memory as it follows its RAM (a share of what is free there plus what it holds, 90 % by default with at least 750 MB left free, the same waits, letting go at once under 500 MB free; a CUDA GPU or the Vulkan one ggml computes on), and offers the pieces both can hold. On the GPU a piece takes about 1.2 times its size (1.03 measured with the 4B), not 2.4 or 2.5 as on the CPU.
- **One stop, three parts.** A node puts on the GPU the first layers of its share whose trunk fits there, then the experts of as many of them as fit, and runs the rest in RAM, in the same call; it announces one time per layer, the mean of all parts. The RAM counts only what it holds and the GPU only what it holds: neither is planned big because the other has room to spare.
- **Models with experts.** The attention (and the router and shared expert) of **all** layers can run on the GPU while their experts stay in RAM, like llama.cpp's `--n-cpu-moe`: the GPU takes the experts of as many layers as fit, whole layers at a time, and asks for the rest off the GPU's turn, from its RAM or another node. `iamule status` says which layers run there with their experts and which with their experts in RAM. A fixed share (`--experts`) that lacks some of a layer's experts also runs on the GPU.
- **The coordinator** puts the first and last step and what drafts (the small model, or GLM's MTP) on its GPU when they fit; the GPU computes one thing at a time, so they take turns with the node's layers. `ask` and `api` with `--local` do the same on this PC.
- **Not bit for bit.** On the CPU a token is computed to the same bits alone or in a batch, wherever the pieces are. On a GPU it is not: with GPUs in the chain, two runs of the same question can give slightly different texts.

Measured on this PC (RTX 3060 Ti, 8 GB; Ryzen 5 5600X), the first 4 layers of Qwen3-30B-A3B with `bench --stages 1 --rtt-ms 0`, 32 tokens, three runs (plain tok/s, middle of three): 43.7 on the CPU, 106.9 with everything on the GPU (4,014 MiB of VRAM), **71.7 with the attention of all four layers on the GPU and every expert in RAM (2,494 MiB)**, and 78.7 with the experts of two layers in RAM (3,262 MiB). Splitting a layer keeps most of the gain at a third less VRAM.

Every node times itself and says how long it takes per layer (`iamule status` shows it: 0.4 ms on the RTX 3060 Ti, 2.1 ms on the Ryzen 5 5600X next to it, for the 4B). A client sends each layer through the node that makes the whole answer fastest, counting a trip to each node it uses: where a GPU and a CPU hold the same layers the GPU runs them, and the CPU only what the GPU lacks.

`bench` also takes `IAMULE_CLIENT_DEVICE=cpu` and `IAMULE_DRAFT_DEVICE=cpu` to keep the client's first and last step or the draft model off the GPU.

Qwen3-4B Q4_K_M whole on one RTX 3060 Ti (8 GB; the model takes about 2.3 GB), next to a Ryzen 5 5600X, 48 tokens, mean of 3 runs:

| Where it runs | Plain tok/s | Speculative tok/s |
|---|---|---|
| CPU | 8.4 to 9.2 | 9.8 to 11.7 |
| Layers on the GPU | 35 | 17 to 19 |
| Layers and the client's first and last step on the GPU | 56 to 57 | 19 to 21 |
| Everything on the GPU, draft model included | 58 | 37 to 39 |

With everything on the GPU and latency injected per hop:

| Round trip per hop | Plain tok/s | Speculative tok/s | Speedup |
|---|---|---|---|
| 0 ms | 58.7 | 38.9 | 0.66x |
| 20 ms | 21.3 | 28.3 | 1.33x |
| 50 ms | 12.8 | 21.8 | 1.70x |
| 100 ms | 7.2 | 15.2 | 2.10x |

A fast node makes the network the limit, which is where speculation pays: it loses with no latency and wins from 20 ms on. On the GPU a token is not guaranteed the same result alone and in a batch (one mixed CPU/GPU run strayed from plain decoding at token 7); the fixes that guarantee it on the CPU are specific to its kernels.

### Planner: which chain is fastest?

`iamule plan` takes a description of a network and predicts the fastest way to generate with it. Nothing is run or contacted.

```bash
# A 70B model (80 layers × 0.5 GB, the default) with two 24 GB GPUs 30 ms away
./target/release/iamule plan --node 2*gpu:24:0.6
# 30 laptops and 2 GPUs: which peers does it pick?
./target/release/iamule plan --node 30*laptop:16:18:1 --node 2*gpu:24:0.6
# Let the peers generate on their own (faster, but they see the prompt)
./target/release/iamule plan --node gpu48:48:0.6 --autonomous
```

A node is `[COUNT*]NAME:MEMORY_GB:MS_PER_LAYER[:BATCH_COST]`. The planner treats this machine as one more peer, so its answer is never slower than running locally. It is exact for chains of up to 16 peers and approximate beyond that. The speeds you feed it are yours to estimate: the predictions are only as good as those numbers, and they have not yet been checked against a real GPU network.

## Web search in the desktop chat

Optional and off by default (Settings → "Buscar en internet desde el chat"); it lives only in `crates/iamule-desktop`, the node's API is unchanged.

- **Tool.** The API does not write `tools` into the chat template, so the app offers `web_search` in the system message of a chat (OpenAI function format inside `<tools>`, as Qwen's Hermes template writes it). A chat keeps the system message it started with: the switch applies to new chats.
- **Call.** The model answers `<tool_call>{"name": "web_search", "arguments": {"query": "…"}}</tool_call>`. The app also accepts the JSON without the tags (the detokenizer may drop them), fenced in ```` ```json ````, or with `arguments` as a JSON string; anything else is shown as a normal answer.
- **Search.** On its own thread: DuckDuckGo's HTML page (no key, no account) or the person's SearXNG instance (`/search?format=json`). The request carries the query and a fixed User-Agent, nothing else. If the engine does not answer, refuses (DuckDuckGo may answer 202, its anti-bot page) or changes its page, the model is told there were no results and answers without them; the chat never shows an error for it.
- **Limits.** 5 results, titles of 120 and snippets of 300 characters (cut by characters), 2 searches per question, 10 s per search, 2 MiB read per page. Titles and snippets are stripped of markup and of any `<` or `>` before the model sees them, so a page cannot close the `<tool_response>` block; the model has no tool but this one.
- **Back to the model.** The search is saved as a message of role `search` (query and sources) and sent as a plain assistant turn with the call plus a user turn with `<tool_response>`, the same text for every model.
- **Privacy.** With the switch on, the queries leave this computer for the chosen engine; with it off nothing is sent, even in a chat that started with the tool.

Measured (2026-12-20, real DuckDuckGo, final `dist\iamule-app.exe`, RTX 3060 Ti; details in `docs/2026-12-20-issue-160-acta.md`):

| Model | Searches asked (of 4) | Answers linking a source (of 4) | Control (no search needed) | Seconds per answer |
|---|---|---|---|---|
| Qwen3-4B-Q4_K_M | 4 | 4 | did not search | 2–3 |
| Qwen3-14B-Q4_K_M | not measured: the node asked to download 1 GB and nobody accepted | | | |
| GLM-4.7-Flash | not measured: needs a network with ~40 GB of RAM | | | |

A small model can cite a page and still state something it does not say: the link is there to check it.

## Layout

| Crate | What it does |
|---|---|
| `crates/iamule` | The `iamule` executable: `serve` (the default), `ask`, `api`, `ui`, `test`, `status`, `models`, `download`, `join`, `bench`, `plan`; piece manifests and the piece store (download by byte ranges, verification), the choice of pieces, the model ladder, the memory budget, the node (sessions, experts from helpers) and the client (chain of nodes, rebuilding it) |
| `crates/iamule-plan` | The planner: a cost model (compute + latency + speculation) and an exact search for the fastest chain of peers |
| `crates/iamule-net` | P2P layer on [rust-libp2p](https://github.com/libp2p/rust-libp2p): QUIC + TCP (Noise, Yamux), identify, mDNS, per-peer RTT, and three request-response protocols: stages (activations through a run of layers), experts (rows through single experts) and holdings (what each node serves and is taking) |
| `crates/iamule-model` | Quantized Qwen3 on [candle](https://github.com/huggingface/candle), dense or mixture-of-experts, loadable as a stage (layer range ± experts ± embedding ± head) from a file or from pieces, with one truncatable KV cache per conversation; greedy and speculative generation |
| `crates/iamule-control` | Shared helpers between the web panel and desktop app: state files, saved mode/sharing/model choices, child registry and supervisor (no async runtime or networking) |
| `crates/iamule-desktop` | Native Slint desktop window and tray icon (`iamule-app`) talking to the node's local API |

See [ARCHITECTURE.md](../ARCHITECTURE.md) for the module map.

---

## Why another one?

Distributed inference already exists. What each project optimises for:

| Project | What it does well | What it doesn't target |
|---|---|---|
| [Petals](https://github.com/bigscience-workshop/petals) | The original "BitTorrent for LLMs": public swarm, pipeline over the internet, client keeps embeddings and LM head | Little recent activity; trusts every peer (no verification); one round trip through the chain per generated token |
| [exo](https://github.com/exo-explore/exo) | Clustering your own devices (Macs over Thunderbolt/RDMA, DGX Spark), tensor + pipeline sharding, continuous batching | Built for a trusted LAN or a desk, not strangers on the internet |
| [Parallax](https://github.com/GradientHQ/parallax) (Gradient) | Decentralised scheduler + P2P layer (Lattica), SGLang/MLX backends, current MoE models | Early (0.0.x); no verification of peer outputs; latency handled by scheduling, not by changing how decoding works |
| [llama.cpp RPC](https://github.com/ggml-org/llama.cpp) / [distributed-llama](https://github.com/b4rtaz/distributed-llama) | Simple capacity pooling on a LAN (e.g. Kimi K2.5 on 4× Ryzen AI Max) | Master-driven, "for capacity, not speed"; every decode step pays every hop |

None of them treats **WAN latency** and **untrusted peers** as the central design problems. IAMule does.

## The core problem, in numbers

Decoding is autoregressive: token *n+1* can't start until token *n* has crossed the whole pipeline.

```
671B MoE @ Q4 ≈ 380 GB  →  ~16 stages of 24 GB
16 hops × ~30 ms RTT    ≈  0.5 s per token   →  ~2 tok/s per user
```

Bandwidth is not the issue (one token's hidden state is ~16 KB in fp16). **Latency is.** Tensor or expert parallelism across the WAN is worse still: it needs a round trip *per layer*, not per stage.

## Design ideas

### 1. Speculative decoding as a first-class citizen (the main bet)

The client runs a small **draft model locally** (e.g. a 0.6–4B model, or a small MoE like Qwen3.x-A3B) and proposes *k* tokens. The network verifies all *k* in **one pass**, since *k* tokens cost about the same latency as one.

```
without:  1 network round trip  → 1 token
with:     1 network round trip  → 1 + accepted tokens (typically 2–4)
```

Expected effect: **2–4× more tokens/s per user** on the same network, with exactly the same output distribution as the big model (standard speculative sampling guarantees it). k is adapted at runtime from the observed acceptance rate and chain RTT.

### 2. Latency-aware chain building

Peers publish their RTT to other peers, not just their capacity. The scheduler builds chains that minimise **total path latency** (same region / ISP first) and keeps hot spares per stage for churn. A user in Madrid should never be routed Madrid → Virginia → Frankfurt → Singapore.

### 3. Cheap verification of untrusted peers

A malicious or broken peer can return garbage activations. IAMule **spot-checks**: a random 1–5% of stage computations are recomputed by a second replica of that stage, and the hidden states are compared within a numeric tolerance (quantisation makes bit-exact comparison impossible). Disagreements feed a reputation score; peers below a threshold are evicted from chains.

This doesn't prove correctness, but it makes cheating detectable and expensive. It's a pragmatic step up from "trust everyone".

### 4. Privacy knob: keep the edges local

Like Petals, the client can keep embeddings and the LM head, so no peer sees raw tokens or logits (`--local`; by default a coordinating node does that work and sees the text, for speed). IAMule makes it a dial: the client can also run the **first N transformer layers** locally. Deeper hidden states are harder (not impossible) to invert. This is documented as *reduced exposure*, **not** confidentiality.

### 5. Don't write kernels

Stages wrap an existing engine running a **layer range**. IAMule owns the network, scheduling, speculative loop and verification, nothing below that. Today that engine is [candle](https://github.com/huggingface/candle): it reads the same GGUF files as llama.cpp, and its model code is small enough to load a slice of layers and roll the KV cache back, which llama.cpp doesn't expose.

## First measurement (2026-11-10)

`iamule bench --repeat 3` with Qwen3-4B Q4_K_M split into 2 stages (18 + 18 layers), each a separate P2P node over QUIC on loopback, Qwen3-0.6B Q8_0 as local draft, k = 4, 48 tokens per run, greedy. CPU only: a laptop Ryzen 7 5700U, 16 GB. RTT is injected per stage call, so a call through the chain pays 2 × RTT. Tokens/s are mean ± sample standard deviation over 3 runs, after one discarded warm-up run per prompt.

| RTT/hop | Code: plain | Code: speculative | Speedup | Prose: plain | Prose: speculative | Speedup |
|---|---|---|---|---|---|---|
| 0 ms | 4.36 ± 0.56 | 5.60 ± 0.34 | 1.28× | 7.96 ± 0.19 | 7.62 ± 0.32 | 0.96× |
| 20 ms | 4.47 ± 0.29 | 5.36 ± 0.36 | 1.20× | 4.47 ± 0.11 | 5.26 ± 0.60 | 1.18× |
| 50 ms | 3.65 ± 0.04 | 5.49 ± 0.47 | 1.51× | 3.55 ± 0.19 | 4.63 ± 0.22 | 1.31× |
| 100 ms | 2.75 ± 0.03 | 5.23 ± 0.04 | 1.90× | 2.79 ± 0.06 | 4.66 ± 0.04 | 1.67× |

Draft acceptance: 75% on code, 59% on prose. Network calls per token: 1.00 → 0.27 (code), 0.31 (prose). **Output identical to plain decoding in every run.**

What it says:
- Speculation removes **~70% of the round trips**, so its advantage grows with latency: 1.7–1.9× at 100 ms per hop.
- Speculative decoding is **much less sensitive to latency**: from 0 to 100 ms per hop, plain decoding on code loses 37% of its speed, speculative 7%.
- With no latency it doesn't pay on prose (0.96×, within noise) and pays little on code. On a CPU, drafting with a 0.6B model isn't cheap next to a 4B one, and verifying 5 tokens costs much more than verifying 1. A GPU verifies k+1 tokens for about the price of one, so the gap should widen there. That's still unmeasured.
- Three runs on a laptop is a small sample: several rows have a deviation near 10%, so differences of that size between rows are not meaningful. The code row at 0 ms is the noisiest.

## Non-goals

- Running closed frontier models (their weights aren't public). IAMule targets the best **open-weight** models.
- Training (see Hivemind, Prime Intellect, Nous Psyche for that).
- Tokens, crypto incentives, blockchains. Maybe later, as a plugin; not in the core.
- Beating a single 8×H100 box. The goal is making big models *reachable*, not faster than a datacenter.

## Roadmap

**M0: nodes find each other**
- [x] `iamule` executable: QUIC + TCP, Noise, mDNS on the LAN, `--peer` to dial
- [x] Per-peer RTT measurement
- [x] Persistent identity (stable peer id across restarts) and `--port`
- [x] NAT traversal: AutoNAT, relay, hole punching (DCUtR)
- [x] Peer discovery beyond the LAN (public Amino DHT + remembered nodes)

**M1: measure before scaling**
- [x] Stage backend running a layer range of a dense model (Qwen3 GGUF on candle; llama.cpp can't run a layer range)
- [x] Activation transfer protocol between stages (request-response over libp2p streams)
- [x] Inject latency per hop and measure tok/s vs. RTT (`iamule bench`)
- [x] Local draft model + speculative verification, compared against plain decoding
- [x] Drafts looked up in the conversation (prompt lookup), with any model
- [x] Repeat across two real machines: the 4B split by itself answers at 5 to 8 tok/s over a LAN
- [x] A dense model on an NVIDIA GPU, in automatic nodes (the GPU's memory is the budget) and in the clients: about 60 tok/s for the 4B on an RTX 3060 Ti
- [x] Mixture-of-experts models on an NVIDIA GPU (GLM-4.7-Flash, Qwen3-30B-A3B): the attention of every layer, with the experts that fit on the GPU and the rest in RAM (`--n-cpu-moe`-style)
- [x] Faster decoding on an AVX2 CPU with the same bits in every batch: compact Q6_K up to 16 rows with multi-row kernels, short attention on one thread (the 4B on a Ryzen 7 5700U: 7.0 → ~8.0 tok/s; llama.cpp does 13)
- [ ] GPUs that are not NVIDIA's (Vulkan: implemented with llama.cpp's ggml backend and measured on NVIDIA's driver, chosen on its own behind a safety probe since #71, with `IAMULE_DEVICE=vulkan` to force it; not yet tried on AMD/Intel)

**M2: real network**
- [x] Planner: fastest chain from peer capacities and RTTs, on described networks (`iamule plan`)
- [x] Peers announce what they serve; `status`, `ask` and `test` work on the live network
- [x] Peers measure and announce their speed; clients pick the fastest chain on the live network
- [ ] Nodes choose their pieces by speed too (a GPU takes over layers that only slow nodes hold)
- [ ] Validate the cost model against `bench`
- [ ] Hot spares, re-routing mid-generation
- [x] OpenAI-compatible endpoint on `localhost` (`iamule api`; greedy, no tool calls)
- [x] The network chooses the most capable model it can afford (GLM-4.7-Flash, Qwen3-14B, Qwen3-4B), and its nodes follow their PC's memory without haste
- [x] Light client: a node coordinates the answer and the client only asks and waits (`/iamule/chat/0.1.0`); `--local` keeps the client generating
- [ ] A very large network: groups by latency, a per-model directory of coordinators in the DHT instead of announcing to everyone, several models at once

**M3: untrusted network**
- [ ] Spot-check verification + reputation (spot-check verification by repetition is done: one random hop per conversation checked against an eligible verifier, `relative_gap < 0.12`, `IAMULE_AUDIT=0` disables it; reputation pending)
- [x] A mixture-of-experts model (Qwen3-30B-A3B) split by layers and experts across nodes that choose their pieces themselves and follow the memory their PC can spare
- [x] GLM-4.7-Flash (MLA attention, sigmoid router, shared expert) split across nodes, with its MTP layer as the draft
- [ ] Measure it across several real PCs
- [ ] GLM-5.3 on the same machinery (what is missing is its sparse selector); then DeepSeek / Kimi

## Open questions

- What is the real acceptance rate of small draft models against 600B+ MoE targets, per domain (code vs. chat)?
- How does the KV cache move when a stage peer dies? Recompute vs. replicate.
- What tolerance separates "quantisation noise" from "tampering" in hidden-state comparison?
- Is there any MoE layout where expert parallelism over WAN wins? (cf. erasure-coded experts in [MoeMoe](https://github.com/tejasphatak/webmind-research/blob/master/papers/moemoe-preliminary-2026-04-17.md))

## Prior art and reading

- Borzunov et al., *Petals: Collaborative Inference and Fine-tuning of Large Models* ([arXiv:2209.01188](https://arxiv.org/abs/2209.01188)); *Distributed Inference and Fine-tuning of Large Language Models Over The Internet* ([arXiv:2312.08361](https://arxiv.org/abs/2312.08361))
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192))
- *Towards Distributed Inference of LLMs on a P2P Network* ([arXiv:2606.17059](https://arxiv.org/abs/2606.17059)): cache-aware routing
- *HyperCluster: Decentralized LLM Inference over P2P Wireless Networks* ([OpenReview](https://openreview.net/forum?id=NJz796yuDX))
