# Modo disco: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** cuando la RAM de la red no cubre el modelo, los nodos automáticos cogen las capas que faltan como «capas de disco» y las ejecutan leyéndolas del almacén en cada llamada, de modo que `ask` y la API contestan igual, aunque más despacio.

**Architecture:** el anuncio (`Holdings`) gana un tramo de disco y su velocidad. En `iamule-model`, `DiskLayers` ejecuta capas leyendo de un `TensorSource`: la parte común de cada capa, y luego solo los expertos que pide el enrutador, de uno en uno (un `ExpertCompute` que lee, calcula y suelta). El nodo automático coge un tramo de disco pegado a su tronco cuando lleva un rato sin crecer en RAM y la red sigue sin cubrir; el nodo atiende llamadas que recorren su tronco y su tramo de disco; el cliente usa capas de disco solo donde nadie tiene la capa en RAM.

**Tech Stack:** Rust, candle 0.11.1 (quantized), libp2p (protocolo de anuncios con versión nueva).

**Spec:** `docs/superpowers/specs/2026-11-19-modo-disco-design.md`

## Global Constraints

- Los caminos de hoy no cambian ni un bit: los tests actuales siguen en verde **sin tocarlos**, salvo los que fijan la versión de red o el texto del anuncio.
- Una capa ejecutada desde disco da **los mismos bits** que la misma capa cargada en RAM en esa máquina, sola y en lote (≤ 16 filas fila a fila, `ROWWISE_MAX`). Con decodificación voraz, la salida no cambia por pasar por disco.
- Versión de red `0.5.0`: `NETWORK_VERSION = "0.5.0"`, `PROTOCOL_VERSION = "/iamule/0.5.0"`, `HOLDINGS_PROTOCOL = "/iamule/holdings/0.5.0"`.
- Un solo tramo de disco por nodo, de capas enteras (tronco y todos sus expertos), **pegado a su tronco en RAM** (justo después de su fin o justo antes de su inicio); un nodo sin tronco puede cogerlo en cualquier sitio.
- Un nodo coge disco solo si lleva **2 minutos** (`DISK_AFTER`) sin cambiar lo que tiene en RAM y la red sigue sin cubrir el modelo en RAM ni en disco.
- Una capa de disco nunca se carga entera: parte común (pieza `Trunk(l)`) y después los expertos elegidos **de uno en uno**. Hueco de RAM reservado: (mayor pieza de tronco + mayor pieza de experto) × factor.
- El cliente usa una capa de disco solo si nadie la tiene en RAM. Velocidad de disco supuesta mientras no hay medida: **2 s por capa** (`UNKNOWN_DISK_LAYER`).
- Al leer piezas de disco por llamada no se recalcula el SHA-256 (se verificó al descargar).
- Solo capas enteras: los expertos sueltos que falten en una capa con tronco en RAM siguen como hoy (`Missing`).
- Capas de disco solo en CPU y solo en nodos automáticos (`serve` con capas fijas no cambia).
- Código, comentarios, identificadores y nombres de tests en inglés, al estilo del código de alrededor.
- Sin `git commit`, `git add` ni nada que cambie el estado de git: lo decide el usuario. Cada tarea termina con `cargo fmt`, `cargo clippy --all-targets --release` sin avisos y `cargo test --release -- --skip models::tests` en verde.
- Tests `--ignored` (modelos reales): solo con permiso del usuario y siempre `-- --ignored --test-threads=1`. Nunca `taskkill /IM iamule.exe`.

## Review Focus

1. **Una red que cubre en RAM no toca el disco**: ni los nodos cogen tramo de disco ni el cliente lo usa aunque esté anunciado (tests en las Tareas 3 y 6).
2. **Alguien llega con RAM** para capas que un nodo tenía en disco: el nodo las suelta de su tramo de disco y el cliente pasa a usar la RAM (Tareas 3 y 6).
3. **Varias sesiones a la vez** pasando por las capas de disco de un nodo: se ejecutan de una en una y cada sesión conserva su caché de esas capas (Tarea 5).
4. **Prompt largo** (varios trozos de 512) por un tramo de disco de un modelo MoE: lee casi todos los expertos, pero de uno en uno, y la salida es la misma que en RAM (Tareas 2 y 6).
5. **Disco lleno**: el tramo de disco nunca quita sitio a las piezas de RAM ni a las que se están cogiendo, y el desalojo no borra piezas del tramo de disco (Tarea 4).

---

### Task 1: El anuncio lleva el tramo de disco

**Files:** Modify: `crates/iamule-net/src/holdings.rs`, `crates/iamule-net/src/lib.rs` (versiones), `crates/iamule/src/peers.rs` (`network()`, `describe()`), y los usos de `Holdings { .. }` en `crates/iamule/src/*.rs`. Test: `holdings.rs`, `peers.rs`.

**Interfaces:**
- Produces:
  ```rust
  pub struct Holdings {
      pub model: String, pub tramos: Vec<Tramo>, pub taking: Vec<Tramo>, pub layer_micros: u32,
      /// Whole layers the node runs reading them from disk on every call.
      pub disk: Option<Range<u32>>,
      /// The disk tramo it is taking and does not serve yet.
      pub disk_taking: Option<Range<u32>>,
      /// Its time per disk layer and position, in microseconds, measured on real calls; 0 if not yet.
      pub disk_micros: u32,
  }
  ```
  Texto: `d25..47` (servido), `D25..47` (cogiendo), `z1800000` (velocidad de disco). `with_taking()` junta `disk_taking` con `disk` (un rango que cubre los dos; si no son contiguos, se queda `disk_taking`). `PeerTable::network()` conserva `disk`/`disk_taking`/`disk_micros` como conserva los tramos (separa lo que se coge en `rivals` igual que hoy).
- Versiones del Global Constraints.

- [ ] **Step 1: tests que fallan** (`holdings.rs`)
  ```rust
  #[test] fn a_disk_tramo_goes_round_the_text()   // "M:t14..25x0..64;d25..47;z1800000" ⇄ Holdings{disk: Some(25..47), disk_micros: 1_800_000, ..}
  #[test] fn a_disk_tramo_being_taken_is_capital() // "M:D25..47" → disk_taking Some(25..47), disk None
  #[test] fn text_without_disk_decodes_as_before() // los textos de los tests de hoy dan disk None, disk_taking None, disk_micros 0
  #[test] fn a_bad_disk_tramo_is_rejected()       // "M:d5..5", "M:d7..3", "M:dx", "M:z0" → None
  ```
  En `peers.rs`: `network_keeps_the_disk_tramo` (un peer con `disk` aparece en `settled` con su `disk`; uno que está cogiendo disco aparece como rival con `disk_taking`).
- [ ] **Step 2:** Run: `cargo test --release -p iamule-net holdings` → FAIL.
- [ ] **Step 3:** Implementar; `describe()` añade «, on disk: layers 25..47 (1.8 s per layer)».
- [ ] **Step 4:** Run: `cargo test --release -- --skip models::tests` → PASS (los tests que fijan la versión `0.4.0` se actualizan a `0.5.0`).

### Task 2: Ejecutar capas leyéndolas de disco (`iamule-model`)

**Files:** Create: `crates/iamule-model/src/disk.rs`. Modify: `lib.rs`, `moe.rs` (si hace falta exponer `Expert::load`/`forward` dentro del crate), `testing.rs`. Test: `disk.rs`.

**Interfaces:**
- Consumes: `Block::load`/`Block::forward` (`stage.rs`), `Expert`, `ExpertBank`, `ExpertCompute` (`moe.rs`), `TensorSource`, `KvCache`, `Rope`.
- Produces:
  ```rust
  pub struct DiskLayers { /* config, rope, layers */ }
  impl DiskLayers {
      pub fn new(config: ModelConfig, layers: Range<usize>, device: &Device) -> Result<Self>; // CPU
      pub fn layers(&self) -> Range<usize>;
      pub fn new_cache(&self) -> KvCache;                       // layers.len() capas
      pub fn cache_bytes_per_position(&self, layers: Range<usize>) -> u64;
      /// Runs `layers` (within `self.layers()`) reading each from `source`: its trunk
      /// piece, then only the experts the router picks, one at a time, each dropped
      /// before the next is read. `cache` is this tramo's cache of the conversation.
      pub fn forward(&self, source: &mut dyn TensorSource, hidden: &Tensor, offset: usize,
                     cache: &mut KvCache, layers: Range<usize>) -> Result<Tensor>;
  }
  ```
  La mezcla de expertos ocurre dentro de `MoeFfn::forward` igual que hoy: el bloque se ejecuta con un `ExpertBank` vacío como local y, como remoto, un `ExpertCompute` que para cada `(expert, rows)` lee el experto de `source`, calcula y lo suelta.

- [ ] **Step 1: tests que fallan** (`disk.rs`, con los GGUF diminutos de `testing.rs`: denso y MLA MoE)
  ```rust
  #[test] fn a_disk_layer_gives_the_bits_of_the_layer_in_memory()
      // capas k..n por DiskLayers == Stage{layers: k..n, todos los expertos}.forward_layers, bit a bit
      // (testing::bits), con prompt de 5, luego 1 fila a la vez y lotes de 1..=ROWWISE_MAX, offsets seguidos
  #[test] fn a_long_prompt_through_disk_layers_matches_memory()   // 40 filas (> ROWWISE_MAX), mismos bits
  #[test] fn only_the_routed_experts_are_read()
      // TensorSource que cuenta lecturas: en un paso de 1 fila se leen exactamente los expertos que elige
      // el enrutador (top_k distintos) de cada capa MoE, y ninguno dos veces en esa capa
  #[test] fn experts_are_read_one_at_a_time()
      // el TensorSource contador registra cuántos tensores de expertos hay vivos a la vez
      // (o el orden lectura→cálculo): nunca más de un experto cargado a la vez
  ```
- [ ] **Step 2:** Run: `cargo test --release -p iamule-model disk` → FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run: `cargo test --release -p iamule-model` → PASS.

### Task 3: La regla de disco (`choose.rs`, pura)

**Files:** Modify: `crates/iamule/src/choose.rs`. Test: `choose.rs`.

**Interfaces:**
- Consumes: `Holdings.disk`/`disk_taking` (Tarea 1), `Layout`, `PieceId`, `Coverage`.
- Produces:
  ```rust
  /// The disk tramo `mine` should run: layers nobody holds in RAM nor on disk (the
  /// rivals' disk tramos count when their PeerId is lower, as in `choose`), next to
  /// `mine`'s trunk (right after its end or right before its start; anywhere if it has
  /// no trunk), whole layers whose piece bytes (trunk + every expert) fit in `disk_room`.
  /// Keeps what `mine` already has on disk where still needed; drops what someone
  /// now holds in RAM. `None` when nothing is missing or nothing fits.
  pub fn disk_tramo(layout: &Layout, mine: &Holdings, others: &[Holdings], rivals: &[Holdings],
                    disk_room: u64) -> Option<Range<u32>>;
  /// Piece bytes of whole layers `layers` (trunk + every expert that exists).
  pub fn layer_bytes(layout: &Layout, layers: Range<u32>) -> u64;
  /// The RAM a disk tramo needs while it runs: largest trunk piece + largest expert piece of `layers`.
  pub fn disk_work_bytes(layout: &Layout, layers: Range<u32>) -> u64;
  ```
  Las reglas de RAM (1–3) no cambian ni miran el disco.

- [ ] **Step 1: tests que fallan**
  ```rust
  #[test] fn a_node_takes_the_missing_layers_after_its_trunk()   // red 0..1, 1..14, mine 14..25 de 47 → Some(25..47) si cabe
  #[test] fn the_disk_tramo_stops_where_the_disk_does()          // disk_room para 5 capas → Some(25..30)
  #[test] fn a_gap_before_the_trunk_is_taken_before_it()         // mine 10..20, falta 0..10 → Some(0..10)
  #[test] fn a_node_whose_trunk_touches_no_gap_takes_nothing()   // mine 1..14, falta 25..47 → None
  #[test] fn a_node_without_a_trunk_takes_a_gap_anywhere()
  #[test] fn a_covered_network_takes_no_disk()                   // todas las capas con tronco en RAM → None
  #[test] fn layers_someone_holds_in_ram_leave_the_disk_tramo()  // mine disk 25..47, otro coge 40..47 en RAM → Some(25..40)
  #[test] fn a_lower_rival_taking_the_gap_on_disk_wins()         // mismo hueco, rival con PeerId menor cogiendo D25..47 → None
  #[test] fn glm_disk_bytes_skip_the_dense_layer()               // layer_bytes de la capa 0 del GLM diminuto = solo su tronco
  ```
- [ ] **Step 2:** Run: `cargo test --release -p iamule choose` → FAIL. **Step 3:** Implementar. **Step 4:** PASS.

### Task 4: El nodo automático coge y suelta su tramo de disco (`auto.rs`)

**Files:** Modify: `crates/iamule/src/auto.rs`, `crates/iamule/src/memory.rs` (si hace falta para la reserva). Test: `auto.rs`.

**Interfaces:**
- Consumes: `choose::{disk_tramo, layer_bytes, disk_work_bytes}` (Tarea 3), `DiskLayers` (Tarea 2), `Holdings.disk*` (Tarea 1), `Held.disk` (Tarea 5: el bucle del nodo recibe el tramo con el `Job::Swap` de hoy; esta tarea define el campo y la Tarea 5 lo usa al atender).
- Produces: `pub const DISK_AFTER: Duration = Duration::from_secs(120);` y en `Held`: `pub disk: Option<DiskLayers>` (construido con la configuración del modelo, sin leer pesos).
- Comportamiento:
  - Tras cada `tick`, si lo que tiene en RAM no ha cambiado en `DISK_AFTER` y `choose::disk_tramo(..)` da un tramo distinto del actual: anuncia `disk_taking`, baja las piezas que falten del tramo (como `fetch_missing`), hace `Swap` con el `Held` de hoy más `disk`, anuncia `disk` y borra `disk_taking`.
  - `disk_room` = presupuesto de disco de hoy − bytes de las piezas de RAM que tiene o está cogiendo.
  - Mientras tenga (o coja) tramo de disco, el presupuesto de RAM de las reglas 1–3 se reduce en `disk_work_bytes × factor`; si ni eso cabe, no coge disco.
  - Si `disk_tramo` da un tramo menor o `None` (alguien cogió capas en RAM), se re-anuncia y se hace `Swap` sin esas capas, sin esperar `DISK_AFTER`.
  - `evict()` guarda también las piezas del tramo de disco (y de `disk_taking`).
  - Cualquier cambio en RAM (crecer o encoger) reinicia la cuenta de `DISK_AFTER`.

- [ ] **Step 1: tests que fallan** (con el reloj y el medidor falsos que ya usan los tests de `auto.rs`, y el MLA diminuto de la corrección final)
  ```rust
  #[test] fn a_full_node_takes_a_disk_tramo_after_a_while()      // red sin cubrir, nodo que ya no crece: tras DISK_AFTER anuncia D.., luego d..; antes, no
  #[test] fn a_node_that_still_grows_takes_no_disk()
  #[test] fn a_covered_network_gives_no_disk_tramo()
  #[test] fn the_disk_tramo_shrinks_when_someone_takes_its_layers_in_ram()
  #[test] fn the_disk_tramo_never_evicts_ram_pieces()            // disco justo: el tramo de disco se recorta, las piezas de RAM se quedan
  #[test] fn eviction_keeps_the_disk_tramo_pieces()
  #[test] fn the_disk_work_room_comes_out_of_the_ram_budget()     // con tramo de disco, las reglas de RAM ven cover − disk_work_bytes × factor
  ```
- [ ] **Step 2:** Run: `cargo test --release -p iamule auto` → FAIL. **Step 3:** Implementar. **Step 4:** PASS.

### Task 5: El nodo atiende llamadas que pasan por su tramo de disco (`node.rs`)

**Files:** Modify: `crates/iamule/src/node.rs`, `crates/iamule/src/auto.rs` (anunciar `disk_micros`). Test: `node.rs`.

**Interfaces:**
- Consumes: `Held.disk: Option<DiskLayers>` (Tarea 4), `DiskLayers::forward` (Tarea 2), el `PieceStore`/`StoreSource` de hoy.
- Produces: una llamada de etapa con capas `a..b` se acepta si `a..b` está dentro del tronco, del tramo de disco, o de los dos seguidos; las capas de RAM se ejecutan con `Stage::forward_layers` y las de disco con `DiskLayers::forward` sobre un `StoreSource` del almacén, en el orden de las capas.
- Comportamiento:
  - Cada sesión guarda, además de su caché de tronco, la caché de las capas de disco (`DiskLayers::new_cache`); el control de entrada cuenta `cache_bytes_per_position` de las dos.
  - Las capas de disco se ejecutan de una llamada en una (un `Mutex` por nodo), aunque haya varias sesiones; las de RAM, como hoy.
  - Las piezas de las capas de disco se leen del almacén **sin recalcular el SHA-256** (ya se verificaron al bajarlas): `PieceStore` gana una lectura que solo comprueba el tamaño, y el `StoreSource` de las capas de disco la usa. Test: `disk_reads_skip_the_hash` en `store.rs` (una pieza con un byte cambiado pero del mismo tamaño se lee por esta vía y falla por la de siempre).
  - El nodo mide en cada llamada el tiempo de sus capas de disco por capa y posición y lo comunica al `Adjuster` (`disk_micros`, el mejor visto de las últimas llamadas); el anuncio se repite solo si cambia más de un 20 % (*elección del plan: evitar anuncios en cada llamada*).
  - Un `Swap` que cambia el tramo de disco olvida las sesiones que pasaban por capas que ya no tiene (como hoy con el tronco).

- [ ] **Step 1: tests que fallan** (bucle del nodo en loopback, como los tests de `node.rs` de hoy)
  ```rust
  #[test] fn a_call_through_trunk_and_disk_gives_the_bits_of_memory()
      // nodo con tronco 0..k en RAM y disco k..n; llamada 0..n == Stage 0..n en RAM, bit a bit, prompt y luego pasos de 1
  #[test] fn a_call_through_the_disk_tramo_alone_works()
  #[test] fn two_sessions_keep_their_own_disk_cache()            // A y B alternan pasos; cada una da lo mismo que sola
  #[test] fn a_call_beyond_trunk_and_disk_is_refused()            // con CACHE_LOST como hoy
  #[test] fn admission_counts_the_disk_layers()                   // cache_memory justa para el tronco: una vuelta que pasa por disco y no cabe → no-room-memory
  ```
- [ ] **Step 2:** Run: `cargo test --release -p iamule node` → FAIL. **Step 3:** Implementar. **Step 4:** PASS.

### Task 6: El cliente usa el disco solo para los huecos (`chain.rs`, `client.rs`)

**Files:** Modify: `crates/iamule/src/chain.rs`, `crates/iamule/src/client.rs` (aviso), `crates/iamule/src/node.rs` (test de extremo a extremo). Test: `chain.rs`, `node.rs`.

**Interfaces:**
- Consumes: `Holdings.disk`/`disk_micros` (Tarea 1); el nodo de las Tareas 4–5.
- Produces:
  - `choose_chain` (misma firma) considera también los tramos de disco: una capa sin tronco en RAM en nadie puede ir por el tramo de disco de un nodo; el tramo de disco de un nodo y su tronco **pegado** forman una sola parada (una llamada `a..b` que recorre los dos), con coste por capa distinto en cada parte (`layer_micros` en RAM, `disk_micros` o `UNKNOWN_DISK_LAYER = 2 s` en disco). Las capas de disco de un nodo solo se usan donde nadie tiene la capa en RAM.
  - `Missing.layers` = capas que nadie tiene ni en RAM ni en disco.
  - `pub fn disk_layers(chain: &Chain, peers..) -> u32` (o equivalente): cuántas capas de la cadena van por disco; `ChainFinder`/el cliente avisa una vez por conversación: «N layers run from disk on other nodes: answers will be slow».

- [ ] **Step 1: tests que fallan**
  ```rust
  #[test] fn a_layer_on_disk_fills_a_gap()                        // RAM 0..25, disco 25..47 en el mismo nodo → cadena con una parada 14..47 (tronco 14..25 + disco)
  #[test] fn ram_beats_disk_for_the_same_layer()                  // capa 30 en RAM de B y en disco de A → la cadena pasa por B en 30
  #[test] fn disk_tramos_are_ignored_when_ram_covers()            // todo cubierto en RAM + un disco anunciado → misma cadena que sin disco
  #[test] fn a_layer_nobody_holds_anywhere_is_missing()
  #[test] fn an_unmeasured_disk_layer_costs_two_seconds()
  ```
  En `node.rs`, extremo a extremo en loopback (como `a_glm_prompt_longer_than_a_chunk_reaches_the_mtp_whole`):
  ```rust
  #[test] fn a_glm_answer_through_disk_layers_is_the_answer_from_memory()
      // MLA MoE diminuto: nodo A tronco 0..1 en RAM + disco 1..n; cliente con MTP; prompt > CHUNK;
      // salida == generación simple con todo en RAM
  ```
- [ ] **Step 2:** Run: `cargo test --release -p iamule chain` → FAIL. **Step 3:** Implementar. **Step 4:** Run: `cargo test --release -- --skip models::tests` → PASS.

### Task 7: Estado, textos y prueba en la oficina

**Files:** Modify: `crates/iamule/src/main.rs` / `status` (tramo de disco aparte), `README.md`, `HANDOFF.md`, `dist/iamule-glm-win64/LEEME.md` (fuera de git).

- [ ] **Step 1:** `iamule status` y el log del nodo muestran el tramo de disco aparte: «on disk: layers 25..47 (1.8 s per layer)»; al coger: «taking layers 25..47 to run from disk».
- [ ] **Step 2:** README: modo disco (qué es, cuándo entra, que es lento, que hace falta disco), corregir «unos 3 PCs de 16 GB» (no contaba el factor 2,4: en CPU cada capa del GLM ocupa ~0,9 GB de RAM), red `0.5.0`. LEEME: unos 15 GB libres de disco; si la red no cubre el modelo en RAM contestará despacio. HANDOFF: sección nueva con estado, decisiones y la prueba en la oficina (3 PCs + este: `ask` contesta con las capas 25..47 desde disco; anotar segundos por token con y sin MTP, `disk_micros` de cada nodo y cuántas capas coge cada uno).
- [ ] **Step 3:** Run: `cargo fmt --check`, `cargo clippy --all-targets --release`, `cargo test --release -- --skip models::tests` → todo limpio.
