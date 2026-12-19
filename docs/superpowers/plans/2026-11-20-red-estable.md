# Red estable: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** con los PCs en uso normal, la red va contestando: elige sola el modelo más capaz de la escalera (GLM-4.7-Flash → Qwen3-14B → Qwen3-4B) que cabe en la memoria que ofrecen sus nodos, los nodos encogen y crecen sin prisa, y el disco tapa los huecos momentáneos sin bloquearse.

**Architecture:** en dos mitades. **Estabilidad** (Tareas 1–4): histéresis de memoria más lenta con válvula, espera de disco que solo cuenta desde el arranque o un cambio de modelo, tomas de disco que se ajustan en vez de pararse, hasta dos tramos de disco por nodo (delante y detrás del tronco) y el hueco del punto de pegado. **Escalera** (Tareas 5–9): Qwen3-14B en el catálogo, una regla pura (`ladder.rs`) que todos los nodos y clientes aplican sobre los mismos anuncios, el nodo automático que cambia de modelo, y el cliente/API que siguen el modelo de la red.

**Tech Stack:** Rust, candle 0.11.1, libp2p (anuncios con versión nueva).

**Spec:** `docs/superpowers/specs/2026-11-19-red-estable-design.md`

## Global Constraints

- Los caminos de hoy no cambian ni un bit en lo numérico: mismo modelo y misma cadena → misma salida. Los tests actuales siguen en verde; solo se tocan los que fijan versión de red, texto del anuncio, tiempos de `Timing`/`Hysteresis` o el tipo de `Holdings::disk`.
- Versión de red `0.6.0` desde la Tarea 3 (primer cambio del anuncio): `NETWORK_VERSION = "0.6.0"`, `PROTOCOL_VERSION = "/iamule/0.6.0"`, `HOLDINGS_PROTOCOL = "/iamule/holdings/0.6.0"`. Las Tareas 6 y 7 vuelven a cambiar el anuncio sin subir la versión (todo sale en el mismo build).
- Memoria: encoger si la falta dura **3 min** (`SHRINK_AFTER`); crecer si la holgura dura **2 min** (`GROW_AFTER`); **válvula**: memoria libre de Windows < **500 MB** (`VALVE_FREE`) → encoger al momento. Banda muerta = `max(MARGIN × objetivo, mayor pieza de tronco × factor)`.
- `DISK_AFTER` (2 min) cuenta solo desde el arranque del nodo y desde un cambio de modelo.
- Hasta **dos** tramos de disco por nodo: uno justo delante del tronco y otro justo detrás; un nodo sin tronco, uno. Disco + tronco + disco es una sola parada de la cadena.
- Escalera: `[Glm47Flash, Qwen3_14b, Qwen3_4b]`. Regla: suma de memoria ofrecida por los nodos que aceptan ese modelo ≥ necesaria × **1,15** (`LADDER_MARGIN`). Necesaria = bytes de piezas del manifiesto (sin `Ends` ni `Mtp`) × factor (2,4 denso, 2,5 MoE). Bajar: el actual no cabe **5 min** seguidos; subir: el superior cabe **10 min** seguidos; los primeros **10 min** de un modelo no se abandona salvo que la suma baje de la mitad de lo necesario. Arranque: escuchar **30 s**.
- Memoria ofrecida = objetivo de hoy (`memory::target`, 70 % de libre + propia), en unidades de 100 MB; se reanuncia solo si cambia más de un 10 %. Las cachés en uso no restan.
- Un nodo sirve un solo modelo a la vez. `--model-id` explícito (nodo automático, `serve`, `ask`, `api`, `test`) fija el modelo y desactiva la escalera.
- Modo escalera = solo CPU (el nodo usa `memory::System` y `Device::Cpu` en los tres modelos aunque el binario lleve `cuda`; la GPU es el siguiente proyecto). Con `--model-id` fijo, la GPU sigue como hoy. *(Elección del plan: así la memoria ofrecida es una sola cifra comparable.)*
- Código, comentarios, identificadores y nombres de tests en inglés, al estilo del código de alrededor.
- Sin `git commit`, `git add` ni nada que cambie el estado de git: lo decide el usuario. Cada tarea termina con `cargo fmt`, `cargo clippy --all-targets --release` sin avisos y `cargo test --release -- --skip models::tests` en verde.
- Tests `--ignored` (modelos reales): solo con permiso del usuario y siempre `-- --ignored --test-threads=1`. Nunca `taskkill /IM iamule.exe`. Descargas grandes (Qwen3-14B, 9 GB): solo con permiso del usuario.

## Review Focus

1. **Una red tranquila no se mueve**: memoria que oscila ±1 capa cada minuto no hace crecer ni encoger al nodo; la red no cambia de modelo por ruido (Tareas 1 y 6).
2. **El caso de la oficina**: huecos a los dos lados de un nodo, tronco que crece o encoge mientras baja un tramo de disco → la toma sigue, se ajusta y la red queda cubierta (Tareas 2–3).
3. **El punto de pegado**: un nodo nuevo coge RAM justo donde se pegaba el disco de otro → la red sigue contestando sin esperar `DISK_AFTER` (Tarea 4).
4. **Nadie parte la red en dos modelos**: un nodo o un cliente que llega adopta el modelo de la mayoría; un cambio se propaga cuando la mitad ya cambió (Tareas 6–7).
5. **Una conversación no cambia de modelo** mientras su modelo esté cubierto; si deja de estarlo, se reenvía entera al nuevo y se avisa una vez (Tarea 8).

---

### Task 1: Memoria sin prisa (`memory.rs`, `auto.rs`)

**Files:** Modify: `crates/iamule/src/memory.rs`, `crates/iamule/src/auto.rs` (`Timing`, `follow_memory`). Test: `memory.rs`, `auto.rs`.

**Interfaces:**
- Produces:
  ```rust
  pub const GROW_AFTER: Duration = Duration::from_secs(120);
  pub const SHRINK_AFTER: Duration = Duration::from_secs(180);
  /// Below this much free RAM the node shrinks at once (the PC is about to page).
  pub const VALVE_FREE: u64 = 500 << 20;
  impl Hysteresis {
      pub fn with_waits(grow: Duration, shrink: Duration) -> Self;
      /// `band`: real bytes of deviation ignored besides `MARGIN` (one layer: the
      /// largest trunk piece × factor; 0 before the layout is known).
      pub fn sample(&mut self, now: Instant, free: u64, own: u64, band: u64) -> Adjust;
  }
  ```
  `SUSTAIN` desaparece; `Timing` cambia `sustain` por `grow_after` y `shrink_after` (`retry` pasa a valer `GROW_AFTER`).
- Comportamiento: `Hold` mientras `|target − own| ≤ max(MARGIN × target, band)`; `Grow` tras `grow` seguido por debajo; `Shrink` tras `shrink` seguido por encima; con `free < VALVE_FREE` y `own > target`, `Shrink` al momento (y lo dice en el log: «free memory under 500 MB: shrinking now»).
- `auto.rs`: `band = footprint.real(largest trunk piece)` (añadir `choose::largest_trunk_bytes(layout) -> u64`).

- [ ] **Step 1: tests que fallan** (`memory.rs`)
  ```rust
  #[test] fn a_lack_of_memory_shrinks_only_after_three_minutes()
  #[test] fn room_grows_only_after_two_minutes()
  #[test] fn under_500_mb_free_the_node_shrinks_at_once()
  #[test] fn a_deviation_within_one_layer_holds()         // band > MARGIN × target: Hold aunque pase el 10 %
  #[test] fn a_deviation_that_flips_restarts_the_wait()   // por debajo 90 s, por encima 90 s, por debajo: no Grow hasta 2 min seguidos
  ```
  En `auto.rs`: los tests que usan `Timing.sustain` pasan a `grow_after`/`shrink_after` cortos (mismo comportamiento).
- [ ] **Step 2:** Run: `cargo test --release -p iamule memory` → FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run: `cargo test --release -- --skip models::tests` → PASS.

### Task 2: El disco espera una vez y se ajusta (`auto.rs`)

**Files:** Modify: `crates/iamule/src/auto.rs`. Test: `auto.rs`.

**Interfaces:**
- Consumes: `decide_disk`, `DiskSituation`, `Adjuster::{take_disk, stop_disk, disk_fetched, let_disk_go}`.
- Produces: `DiskChange::Take(layers)` también para una toma en curso cuyo tramo deseado cambió (no solo con `still`); `DiskChange::Stop` solo cuando ya no se quiere ninguno.
- Comportamiento:
  - `disk_from` se pone solo al arrancar (y en la Tarea 7, al cambiar de modelo). Se quitan los reinicios de `shrink` (línea ~1285) y `grown` (~1390). `let_disk_go` y un fallo de toma esperan `timing.retry`, no `disk_after`.
  - Una toma en curso cuyo tramo deseado cambia (el tronco creció o encogió, alguien cogió capas en RAM): se cancela la descarga y se lanza la del tramo nuevo **al momento**, sin mirar `still`; `fetch_missing` ya salta las piezas que están en el almacén, así que lo bajado se usa. Se anuncia el `disk_taking` nuevo antes de bajar.
  - Un tramo servido que debe alargarse (el tronco encogió y el hueco creció a su lado) se alarga con `Take` sin esperar `still` si lo servido sigue dentro del tramo nuevo; uno que debe recortarse, como hoy (`Shrink`).
  - `still` sigue siendo `growing.is_none() && now >= disk_from` solo para la **primera** toma.

- [ ] **Step 1: tests que fallan** (puros sobre `decide_disk`, y con el reloj/medidor falsos de `auto.rs`)
  ```rust
  #[test] fn a_take_under_way_follows_a_trunk_that_grew()          // taking D25..47, el tronco crece a 14..26 → Take(26..47), no Stop
  #[test] fn a_take_under_way_follows_a_trunk_that_shrank()        // taking D25..47, el tronco encoge a 14..24 → Take(24..47)
  #[test] fn a_served_tramo_grows_with_the_gap_without_waiting()   // disk 25..47, still = false, el tronco encoge a 14..24 → Take(24..47)
  #[test] fn a_take_stops_only_when_nothing_is_wanted()
  #[tokio::test] async fn a_change_in_ram_does_not_restart_the_wait_for_disk()  // reemplaza a a_shrink_in_ram_restarts_the_wait_for_a_disk_tramo
  #[tokio::test] async fn a_retargeted_take_keeps_what_it_fetched()             // las piezas ya bajadas no se vuelven a pedir al servidor de pruebas
  ```
- [ ] **Step 2:** Run: `cargo test --release -p iamule auto` → FAIL.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** Run: `cargo test --release -- --skip models::tests` → PASS.

### Task 3: Dos tramos de disco por nodo (anuncio, regla, nodo, cliente)

Tarea grande en cuatro pasos de código; el revisor la mira entera.

**Files:** Modify: `crates/iamule-net/src/holdings.rs`, `crates/iamule-net/src/lib.rs` (versión `0.6.0`), `crates/iamule/src/choose.rs`, `crates/iamule/src/auto.rs`, `crates/iamule/src/node.rs`, `crates/iamule/src/chain.rs`, `crates/iamule/src/peers.rs` (`describe`). Test: los mismos.

**Interfaces:**
- Produces:
  ```rust
  pub struct Holdings {
      // ...
      /// Whole layers run from disk: at most two runs, sorted, disjoint.
      pub disk: Vec<Range<u32>>,
      /// Disk runs being taken, likewise.
      pub disk_taking: Vec<Range<u32>>,
      pub disk_micros: u32,
  }
  ```
  Texto: un `d`/`D` por tramo (`M:d5..10;t10..20x0..0;d20..30`). `decode` rechaza más de dos, solapados o desordenados. `with_taking()` une cada tramo que se coge con el servido que toca o solapa.
  ```rust
  // choose.rs
  /// The disk tramos `mine` should run: at most one right before its trunk and one
  /// right after (one anywhere without a trunk), sharing `disk_room` — the side it
  /// already holds first, then after the trunk, then before.
  pub fn disk_tramos(layout, mine, others, me, rivals, disk_room) -> Vec<Range<u32>>;
  // node.rs
  pub struct Held { /* ... */ pub disk: Vec<DiskTramo> }   // ≤ 2
  /// `asked` as up to three parts in layer order: disk before, trunk, disk after.
  fn parts(&self, asked: &Range<usize>) -> Option<Vec<Part>>;
  ```
  Cada sesión guarda una caché por tramo de disco (`session.disk: Vec<Option<KvCache>>`, por índice de tramo); el control de entrada suma las tres partes.
- `auto.rs`: `DiskChange` trabaja con `Vec<Range<u32>>`; una toma puede bajar los dos tramos a la vez (una sola `TakingDisk` con la lista). `disk_work` = el mayor `disk_work_bytes` de todos los tramos (corren de uno en uno con `DiskRuns`). `run_from_disk` recibe la lista.
- `chain.rs`: `Stop` guarda `disk: Vec<Range<u32>>`; `lend` se llama una vez por extremo pegado; `cost` suma lo que pasa por cada tramo. Un nodo sin tronco presta un solo tramo, como hoy. `disk_layers` cuenta todos.

- [ ] **Step 1: tests que fallan**
  ```rust
  // holdings.rs
  #[test] fn two_disk_tramos_go_round_the_text()
  #[test] fn more_than_two_or_overlapping_disk_tramos_are_rejected()
  // choose.rs — el caso de la oficina: red 0..22, mine t23..26, falta 22..23 y 26..47
  #[test] fn gaps_on_both_sides_of_the_trunk_are_both_taken()          // → [22..23, 26..47] si cabe
  #[test] fn the_room_goes_first_to_the_side_already_held()
  #[test] fn a_node_without_a_trunk_takes_one_disk_tramo()
  // node.rs (loopback, como a_call_through_trunk_and_disk_gives_the_bits_of_memory)
  #[tokio::test] async fn a_call_through_disk_trunk_and_disk_gives_the_bits_of_memory()
  #[tokio::test] async fn each_disk_tramo_keeps_its_own_cache()
  // chain.rs
  #[test] fn a_node_lends_disk_on_both_sides_of_its_trunk()           // una parada 22..47
  #[test] fn disk_on_both_sides_costs_each_layer_once()
  // auto.rs
  #[tokio::test] async fn a_node_with_gaps_on_both_sides_covers_them()  // tras DISK_AFTER anuncia d22..23 y d26..47
  ```
- [ ] **Step 2:** Run: `cargo test --release -p iamule-net holdings` y `cargo test --release -p iamule disk` → FAIL.
- [ ] **Step 3:** Implementar en este orden: anuncio y versión → `choose::disk_tramos` → `Held`/`parts`/sesiones → `auto.rs` → `chain.rs` → `describe` («on disk: layers 22..23 and 26..47 (…)»).
- [ ] **Step 4:** Run: `cargo test --release -- --skip models::tests` → PASS.

### Task 4: El hueco del punto de pegado (`choose.rs`, `chain.rs`)

**Files:** Modify: `crates/iamule/src/choose.rs` (`missing_layers`, `disk_tramos`), `crates/iamule/src/chain.rs` (`choose_chain`). Test: los mismos y `node.rs` (extremo a extremo).

**Interfaces / comportamiento** (spec 5.4, partes a–c):
- (a) `disk_tramos`: un tramo **servido** de `mine` que la RAM de otro deja despegado de su tronco se conserva entero mientras su parte despegada no la sirva nadie más en disco (ni la esté cogiendo un rival menor).
- (b) `choose_chain`: solo cuando la elección estricta da `Missing`, una segunda pasada deja que un nodo con tronco preste su tramo de disco contiguo **entero** pegado a su tronco, aunque cruce capas que otros tienen en RAM.
- (c) `missing_layers`: las capas de disco de otro nodo cuentan como cubiertas solo donde ese nodo puede servirlas en una llamada: pegadas a su tronco (contando sus otras capas de disco contiguas) o sin tronco.

- [ ] **Step 1: tests que fallan**
  ```rust
  // choose.rs — Z: t14..25 + d25..47; W llega con RAM 25..35
  #[test] fn a_disk_tramo_cut_off_by_ram_is_kept_whole()            // disk_tramos(Z) == [25..47]
  #[test] fn a_cut_off_tramo_goes_once_someone_else_serves_the_rest_on_disk()
  #[test] fn disk_layers_another_node_cannot_reach_count_as_missing() // (c): disco de X despegado y sin servir en una llamada → W lo ve como hueco
  // chain.rs
  #[test] fn a_whole_disk_tramo_bridges_when_the_strict_chain_is_missing()  // cadena: ..Z 14..47
  #[test] fn the_bridge_is_not_used_when_the_strict_chain_exists()
  // node.rs, extremo a extremo con el MLA diminuto
  #[tokio::test] async fn a_node_taking_ram_at_the_glue_point_leaves_the_network_answering()
  ```
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** `cargo test --release -- --skip models::tests` → PASS.

### Task 5: Qwen3-14B en el catálogo (`models.rs`, `manifest.rs`)

**Files:** Modify: `crates/iamule/src/models.rs`, `crates/iamule/src/manifest.rs`, `crates/iamule/src/client.rs` (`eos_tokens`, si hace falta). Create: `crates/iamule/manifests/qwen3-14b-q4_k_m.json`.

**Interfaces:**
- Produces:
  ```rust
  /// Qwen3-14B: the middle rung of the ladder (dense, 40 layers, Qwen's tokenizer
  /// and 0.6B draft).
  pub const QWEN3_14B: ModelFile = ModelFile {
      name: "Qwen3-14B-Q4_K_M.gguf",
      url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
      size: 9_001_752_960,
      sha256: "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
  };
  // ModelId::Qwen3_14b, #[value(name = "qwen3-14b")]: no MoE, thinks, draft = DRAFT, tokenizer = TOKENIZER.
  ```
- [ ] **Step 1 (con permiso del usuario):** descargar el GGUF entero (9 GB) a `models\` con `iamule --model-id qwen3-14b` (o `models::ensure`) y generar el manifiesto: `iamule --model-id qwen3-14b manifest models\Qwen3-14B-Q4_K_M.gguf > crates\iamule\manifests\qwen3-14b-q4_k_m.json`.
- [ ] **Step 2:** Añadir `Qwen3_14b` a la tabla del test de manifiestos (`(ModelId::Qwen3_14b, 40, 0, 0)`) y a los tests de `ModelId` de `client.rs`/`manifest.rs`.
- [ ] **Step 3:** Run: `cargo test --release -- --skip models::tests` → PASS. Con permiso: `iamule --model-id qwen3-14b ask "¿Capital de España?"` contra un nodo local con el 14B (o `bench --model models\Qwen3-14B-Q4_K_M.gguf --tokens 12 --rtt-ms 0`).

### Task 6: La regla de la escalera (`ladder.rs`, pura) y el anuncio de memoria ofrecida

**Files:** Create: `crates/iamule/src/ladder.rs`. Modify: `crates/iamule-net/src/holdings.rs`, `crates/iamule/src/main.rs` (`mod ladder`). Test: `ladder.rs`, `holdings.rs`.

**Interfaces:**
- Produces (anuncio):
  ```rust
  pub struct Holdings {
      // ...
      /// Real memory the node offers, in units of 100 MB (`OFFER_UNIT`); 0 = unknown.
      pub offer: u32,
      /// Rungs of the ladder the node accepts (bit i = rung i); 0 = only `model`.
      pub accepts: u8,
  }
  ```
  Texto: `o123` y `a7`. Un nodo que no tiene nada pero ofrece memoria se anuncia igual (no `None`): `holds_any` cuenta `offer > 0`.
- Produces (regla):
  ```rust
  pub const LADDER_MARGIN: f64 = 1.15;
  pub const DOWN_AFTER: Duration = Duration::from_secs(300);
  pub const UP_AFTER: Duration = Duration::from_secs(600);
  pub const SETTLE: Duration = Duration::from_secs(600);
  pub const LISTEN: Duration = Duration::from_secs(30);

  pub struct Rung { pub id: ModelId, pub name: String /* manifest.model */, pub need: u64 /* real bytes */ }
  pub struct Ladder { pub rungs: Vec<Rung> }       // most capable first
  impl Ladder {
      pub fn builtin() -> Self;                    // GLM, 14B, 4B from their manifests
      /// need = piece bytes (no Ends, no Mtp) × DEFAULT_FACTOR_{MOE,DENSE}
      pub fn need(manifest: &Manifest, moe: bool) -> u64;
      /// The most capable rung whose acceptors offer ≥ need × LADDER_MARGIN.
      pub fn affordable(&self, offers: &[Offer]) -> Option<usize>;
      /// The rung most nodes serve now (ties: the more capable); None if none does.
      pub fn network_rung(&self, offers: &[Offer]) -> Option<usize>;
  }
  pub struct Offer { pub rung: Option<usize> /* model it announces */, pub bytes: u64, pub accepts: u8 }
  /// One node's (or client's) view over time.
  pub struct Choice { /* current, since, below_since, above_since */ }
  impl Choice {
      pub fn new(started: Instant) -> Self;
      /// The rung to serve at `now` given the offers seen (own included for a node).
      /// Adopts `network_rung` while it has none; changes only as the rule and its
      /// waits say, or at once when half the nodes it knows already changed.
      pub fn step(&mut self, ladder: &Ladder, offers: &[Offer], now: Instant) -> Option<usize>;
      pub fn current(&self) -> Option<usize>;
      /// For `status`: "moving down to qwen3-14b in 3 min if it stays so".
      pub fn pending(&self, now: Instant) -> Option<(usize, Duration)>;
  }
  ```
- [ ] **Step 1: tests que fallan** (`ladder.rs`, reloj inyectado)
  ```rust
  #[test] fn the_same_offers_give_the_same_rung()
  #[test] fn the_rung_is_the_most_capable_that_fits_with_its_margin()
  #[test] fn only_nodes_that_accept_a_rung_count_for_it()
  #[test] fn a_node_alone_listens_then_chooses_with_its_own_memory()   // nada antes de LISTEN
  #[test] fn a_newcomer_adopts_what_most_nodes_serve()                // aunque su regla diga otra cosa
  #[test] fn going_down_waits_five_minutes()
  #[test] fn going_up_waits_ten_minutes()
  #[test] fn a_fresh_rung_is_kept_ten_minutes_unless_under_half()
  #[test] fn a_node_follows_once_half_the_nodes_changed()
  #[test] fn a_flapping_offer_never_changes_the_rung()               // la suma cruza el umbral cada minuto
  // holdings.rs
  #[test] fn the_offer_goes_round_the_text()
  #[test] fn a_node_that_holds_nothing_still_announces_its_offer()
  ```
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** `cargo test --release -- --skip models::tests` → PASS.

### Task 7: El nodo automático sigue la escalera (`auto.rs`, `node.rs`, `main.rs`, `store.rs`)

**Files:** Modify: `crates/iamule/src/auto.rs`, `crates/iamule/src/node.rs`, `crates/iamule/src/main.rs` (`serve_auto`), `crates/iamule/src/store.rs`. Test: `auto.rs`.

**Interfaces:**
- Consumes: `Ladder`, `Choice`, `Offer` (Tarea 6).
- Produces:
  - `Auto` gana `ladder: Option<Ladder>` (con la lista de `(Rung, &'static Manifest, Arc<PieceStore>)`; `None` = modelo fijo, como hoy) y `accepts: u8`.
  - El modelo deja de ser fijo en el bucle del nodo: `Held` lleva `model: Arc<str>`; `work`, `ExpertLane` y `RemoteExperts` lo leen de `current(&shared)`. `serve_auto`/`run_node` reciben el modelo inicial.
  - `Adjuster` anuncia `offer` (objetivo en unidades de 100 MB, reanunciado si cambia > 10 %) y `accepts` en cada anuncio.
  - En cada `tick`, con escalera: `Choice::step` sobre las ofertas de `PeerTable` (añadir `PeerTable::offers(&Ladder)`) más la propia. Si cambia de modelo: log («the network can afford X now: switching from Y», o «…no longer affords Y»), cancela grow y toma de disco, anuncia nada del modelo viejo (solo la oferta), `Swap` a `Held::nothing()` con el modelo nuevo, cambia `manifest`/`store`/`layout`/`footprint`, `mine` vacío, `grow_due = now`, `disk_from = now + disk_after`. Las piezas viejas se quedan en su almacén.
  - Disco entre modelos: antes de bajar piezas del modelo actual, si el presupuesto no da, se desalojan piezas de los **otros** modelos de la escalera (el menos capaz primero), nunca las del actual (`store::evict_other_models`).
  - `main.rs serve_auto` sin `--model-id`: pregunta **una vez** por los tres modelos («IAMule may download up to ~30 GB of GLM-4.7-Flash, Qwen3-14B and Qwen3-4B…»; `-y` acepta). Si el dueño dice que no, `accepts` = los modelos con todas sus piezas ya en el almacén (*elección del plan*); si ninguno, `join` como hoy. Con `--model-id`, como hoy.
- [ ] **Step 1: tests que fallan** (servidor de pruebas con dos modelos diminutos como escalera de dos peldaños: el MoE/MLA diminuto arriba, el denso diminuto abajo; `need` inyectada)
  ```rust
  #[tokio::test] async fn an_auto_node_serves_the_rung_its_memory_affords()
  #[tokio::test] async fn a_network_short_of_memory_moves_down_and_comes_back_up()   // memoria falsa baja → tras DOWN_AFTER sirve el de abajo; sube → tras UP_AFTER vuelve
  #[tokio::test] async fn a_node_joining_adopts_the_network_rung()
  #[tokio::test] async fn switching_models_keeps_the_old_pieces_on_disk()
  #[tokio::test] async fn a_fixed_model_id_never_switches()
  #[test] fn other_models_are_evicted_before_the_current_one()   // store.rs
  ```
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** `cargo test --release -- --skip models::tests` → PASS.

### Task 8: El cliente y la API siguen el modelo de la red (`client.rs`, `chain.rs`, `api.rs`, `ask.rs`, `selftest.rs`)

**Files:** Modify: `crates/iamule/src/client.rs`, `crates/iamule/src/chain.rs`, `crates/iamule/src/api.rs`, `crates/iamule/src/ask.rs`, `crates/iamule/src/selftest.rs`, `crates/iamule/src/conversation.rs` (si hace falta). Test: los mismos y `node.rs` (extremo a extremo).

**Interfaces:**
- Produces:
  - `ChatClient::start(config, model: Option<ModelId>, assume_yes)`: `None` = el de la red. Guarda por modelo, cargados la primera vez que hacen falta: tokenizer, extremos, MTP o borrador (`ModelParts`). `ChatClient::model_id()` = el de la conversación en curso.
  - Antes de cada vuelta: el modelo de la red (`Ladder::network_rung` sobre `PeerTable::offers`; si nadie anuncia aún, `Choice` con `LISTEN`). Si la conversación tiene modelo y alguna cadena lo cubre (RAM o puente de disco), sigue con él. Si no, pasa al modelo de la red: conversación desde cero (se descarta lo reutilizable de `conversation.rs`) y aviso una vez: «the network moved to X: this conversation goes on with it from the start».
  - Espera durante un cambio: `ChainFinder::wait` sigue esperando más allá de `COVERAGE_WAIT` mientras los anuncios del modelo cambian (la red se está montando), hasta `SWITCH_WAIT = 15 min`; sin cambios en `COVERAGE_WAIT`, se rinde como hoy. El aviso dice «the network is switching to X: waiting».
  - API: `/v1/models` lista `auto` (primero) y los tres de la escalera; `"model": "auto"` o ausente → el de la red; el nombre de uno de la escalera → ese (fijo para esa petición); otro → 400. El campo `model` de cada respuesta (y de cada trozo en streaming) dice qué modelo contestó.
  - `ask`/`test`: sin `--model-id`, el de la red; lo dicen en su primera línea.
- [ ] **Step 1: tests que fallan**
  ```rust
  // client.rs / chain.rs (puros)
  #[test] fn a_conversation_keeps_its_model_while_it_is_covered()
  #[test] fn a_conversation_moves_when_its_model_is_gone()
  #[test] fn the_client_waits_while_the_network_is_switching()
  // api.rs
  #[tokio::test] async fn models_lists_auto_and_the_ladder()
  #[tokio::test] async fn an_unknown_model_is_a_400()
  #[tokio::test] async fn each_answer_says_which_model_wrote_it()
  // node.rs, extremo a extremo con dos modelos diminutos
  #[tokio::test] async fn a_client_follows_the_network_from_one_model_to_the_other()
  ```
- [ ] **Step 2:** FAIL. **Step 3:** Implementar. **Step 4:** `cargo test --release -- --skip models::tests` → PASS.

### Task 9: Estado, textos y prueba en la oficina

**Files:** Modify: `crates/iamule/src/peers.rs` (`render`), `crates/iamule/src/auto.rs` (estado), `README.md`, `HANDOFF.md`, `dist/…/LEEME.md` (fuera de git).

- [ ] **Step 1:** `iamule status`: «network model: Qwen3-14B (offered 31.2 GB, needs 24.8 GB)», «moving down to Qwen3-4B in 3 min if it stays so» cuando hay cambio pendiente; por peer, su oferta. El log del nodo dice cuándo y por qué cambia de modelo.
- [ ] **Step 2:** README: la escalera y la regla de oro, la memoria ofrecida, los tiempos (3 min / 2 min / válvula), dos tramos de disco, red `0.6.0`. LEEME: ~30 GB de disco para los tres modelos; que la red contesta con el modelo que se pueda permitir. HANDOFF: sección nueva con estado, decisiones y la prueba.
- [ ] **Step 3:** Run: `cargo fmt --check`, `cargo clippy --all-targets --release`, `cargo test --release -- --skip models::tests` → limpio.
- [ ] **Step 4: prueba en la oficina** (criterio de éxito del usuario): zip nuevo; PCs en uso normal durante una hora; este PC con `iamule join` lanzando `ask` (o la API) cada pocos minutos. Anotar qué modelo eligió la red, cuántas veces cambió, cuánto tardó cada respuesta y si alguna no llegó.
