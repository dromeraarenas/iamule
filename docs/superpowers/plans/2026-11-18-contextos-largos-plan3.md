# Memoria de caché, control de entrada y cupo — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** que un nodo nunca supere su memoria de caché, que una vuelta que no cabe se rechace antes de empezar con un error con tipo, y que el cupo por PC decida qué caché se va primero.

**Architecture:** la política (qué cabe, qué se tira, compromisos de vuelta, cupo) vive en un módulo puro nuevo, `crates/iamule/src/admission.rs`, probado sin red ni modelo. El nodo (`node.rs`) le pasa una foto de sus sesiones en el bucle `work`, donde las etapas ya se atienden de una en una. La memoria de caché del nodo es un valor compartido que publica el ajuste de `auto.rs` (nodos automáticos) o un vigilante nuevo (nodos de capas fijas). El cliente anuncia `until` en la primera llamada de cada vuelta a cada etapa y trata los dos errores nuevos.

**Tech Stack:** Rust, tokio, libp2p (request-response propio), candle (solo para el coste por posición).

**Spec:** `docs/superpowers/specs/2026-11-18-contextos-largos-plan3-design.md` (parte de `2026-11-16-contextos-largos-design.md`).

## Global Constraints

- **Nunca `git commit`** sin que el usuario lo pida; `git add` con ficheros concretos.
- El usuario del cupo es **la identidad que el nodo ve en la conexión** (`PeerId`); por la pasarela, la del nodo del PC del cliente.
- Valores fijados: reserva de caché **hasta 25 %** del objetivo del nodo automático, **la cobertura manda**; margen de los nodos de capas fijas **10 % de la memoria total** (RAM, o VRAM en GPU); cupo = **la mitad de la memoria de caché del nodo**; compromiso de vuelta suelto a los **60 s** sin llamadas.
- Errores en el cable como hoy (texto con prefijo): `no-room-memory`, `no-room-quota`. `NETWORK_VERSION` sigue en `0.4.0` (no publicada).
- Se cuenta la memoria **reservada** de cada caché (`KvCache::bytes`).
- La API responde a un «no cabe» con **400** y `code: "context_length_exceeded"` (lo que los agentes reconocen para acortar), con el porqué en `message`.
- Tests con el modelo real: pedir permiso y `--test-threads=1`. Comandos largos en segundo plano.
- Al terminar (CLAUDE.md): `/simplify`, revisión, y en verde `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release`, `cargo fmt --check`.

## Review Focus

1. **Sesión que vuelve tras ser tirada a media conversación**: su siguiente llamada (sin anuncio, offset > 0) debe recibir `cache-lost`, nunca `no-room-*` ni un resultado. Test en Tarea 4 (`a_dropped_session_answers_cache_lost`).
2. **Anuncio repetido de la misma sesión** (regenerar una respuesta: dos vueltas seguidas con `until` en la misma sesión): el nuevo compromiso sustituye al viejo, no se suman. Test en Tarea 3 (`a_new_announcement_replaces_the_commitment`).
3. **`until` por debajo de lo que ya tiene la caché** (vuelta más corta tras truncar): no debe pedir memoria nueva ni rechazarse. Test en Tarea 3 (`an_announcement_below_what_is_held_needs_nothing`).
4. **Memoria de caché que baja a 0 o por debajo de lo ocupado** (nodo de capas fijas, el usuario abre programas): recortar tira lo que puede pero nunca una vuelta comprometida; las llamadas nuevas se rechazan con `no-room-memory`. Test en Tarea 3 (`trimming_spares_turns_in_progress`).
5. **Rebuild tras `no-room-memory` sin alternativa**: el cliente no espera los 60 s de cobertura ni reintenta indefinidamente; devuelve «no cabe» en cuanto no hay cadena sin los nodos llenos. Test en Tarea 6 (`no_chain_without_full_nodes_is_no_room`).

---

### Task 1: protocolo — `until` y los dos errores

**Files:**
- Modify: `crates/iamule-net/src/protocol.rs` (struct `StageRequest`, `put_stage_request`, lector en ~257, doc del formato en 6-19, constantes junto a `CACHE_LOST` en 29-37)
- Modify: los constructores de `StageRequest` que no compilen: `crates/iamule-net/src/lib.rs:195`, `gateway.rs:279`, `tests/common/mod.rs:73`, `crates/iamule/src/node.rs:1245`, `crates/iamule/src/remote.rs:127` (con `until: 0` salvo donde la Tarea 6 lo cambie)

**Interfaces:**
- Produces:
  ```rust
  pub struct StageRequest { /* … */ pub offset: u32, /// Position the conversation will reach in this turn (prompt + requested answer), sent with the first call of a turn to each stage; 0 in the others.
      pub until: u32, pub hidden: Activations }
  pub const NO_ROOM_MEMORY: &str = "no-room-memory";
  pub const NO_ROOM_QUOTA: &str = "no-room-quota";
  pub fn is_no_room_memory(message: &str) -> bool;
  pub fn is_no_room_quota(message: &str) -> bool;
  ```
  En el cable, `until u32` va justo después de `offset u32`. Los tres re-exportados desde `iamule_net` como `CACHE_LOST`.

- [ ] **Step 1: tests que fallan** en `protocol.rs`: el ida-y-vuelta de `sample_request` (con `until: 4329`) conserva `until`; `is_no_room_memory("no-room-memory: …")` y `is_no_room_quota(…)` verdaderos y cruzados falsos; un mensaje truncado justo tras `offset` es error de lectura.
- [ ] **Step 2:** `cargo test -p iamule-net --release --lib protocol` → no compila.
- [ ] **Step 3:** añadir el campo, la codificación, las constantes y arreglar los constructores.
- [ ] **Step 4:** `cargo test -p iamule-net --release` → verde. `cargo build --release -p iamule` compila.

---

### Task 2: lo que cuesta una caché

**Files:**
- Modify: `crates/iamule-model/src/kv.rs` (junto a `reserved`, ~98)
- Modify: `crates/iamule-model/src/qwen3.rs` (impl `Qwen3Stage`)

**Interfaces:**
- Produces:
  ```rust
  // kv.rs
  /// Positions a layer's buffers may have reserved once it holds `needed`, having
  /// `current` reserved now: at most `needed` × 1.5 rounded up to GRANULE, never
  /// past `limit`, never below `needed` or `current`. An upper bound of what
  /// `LayerKv` reserves however the positions arrive in calls.
  pub fn capacity_bound(current: usize, needed: usize, limit: usize) -> usize;
  impl KvCache { /// Positions reserved in its layers now (the largest), 0 if empty.
      pub fn capacity(&self) -> usize; }
  // qwen3.rs
  impl Qwen3Stage { /// Bytes of cache one position takes in `layers` (K and V in f16).
      pub fn cache_bytes_per_position(&self, layers: Range<usize>) -> u64;
      /// Positions the model takes (the cache's limit).
      pub fn max_positions(&self) -> usize; }
  ```

- [ ] **Step 1: tests que fallan** en `kv.rs`: `capacity_bound(0, 4329, 40960) >= ` lo que reserva un `LayerKv` alimentado en trozos de 512, de 1 y de 4329 hasta 4329 posiciones (comparar con `capacity()` real); `capacity_bound(6144, 4000, …) == 6144`; nunca pasa de `limit`. En `qwen3.rs` (modelo de juguete `testing`): `cache_bytes_per_position(0..2)` = `2 × kv_heads × head_dim × 2 × 2` y que `KvCache::bytes()` tras N posiciones = `cache_bytes_per_position × capacity()`.
- [ ] **Step 2:** `cargo test -p iamule-model --release --lib kv:: qwen3::` → no compila.
- [ ] **Step 3:** implementar (reutilizando `reserved`).
- [ ] **Step 4:** `cargo test -p iamule-model --release --lib` → verde.

---

### Task 3: la política (módulo puro)

**Files:**
- Create: `crates/iamule/src/admission.rs` (+ `mod admission;` en `main.rs`)

**Interfaces:**
- Consumes: nada de otras tareas (tipos propios; el nodo traduce).
- Produces:
  ```rust
  /// One session as the policy sees it.
  pub struct Cached { pub key: (PeerId, u64), pub bytes: u64, pub last_use: u64, pub committed: Option<u64> /* bytes reserved for its turn at `until` */ }
  /// What a call needs.
  pub struct Ask { pub key: (PeerId, u64), pub extra: u64 /* bytes beyond what the session holds now */, pub announced: bool }
  pub enum Refused { Memory { needed: u64, room: u64 }, Quota { needed: u64, share: u64 } }  // Display: "no-room-memory: …" / "no-room-quota: …"
  /// The quota: bytes of this node's cache one PC may hold before its caches go first.
  pub fn share(pc: PeerId, cache_memory: u64) -> u64;   // cache_memory / 2 today
  /// Sessions to drop (in order) so `ask` fits in `cache_memory`, or why it cannot.
  pub fn make_room(held: &[Cached], ask: &Ask, cache_memory: u64) -> Result<Vec<(PeerId, u64)>, Refused>;
  /// Sessions to drop (in order) so what is held fits in `cache_memory` again.
  pub fn trim(held: &[Cached], cache_memory: u64) -> Vec<(PeerId, u64)>;
  pub const COMMIT_IDLE: Duration = Duration::from_secs(60);
  ```

Reglas (fijan el comportamiento; el spec 5.3–5.5):
- Ocupado = Σ `bytes` + Σ (`committed − bytes`, si es mayor) de las **otras** sesiones. Hay sitio si ocupado + `ask.extra` ≤ `cache_memory`.
- Candidatas a tirar: todas menos la propia `ask.key` y las que tienen `committed`. Orden: primero las de PCs **por encima de su cupo** (más ocioso primero, `last_use` menor), luego el resto por ociosidad; el estado «por encima» se **recalcula tras cada caché tirada**.
- `Refused::Quota` solo con `ask.announced`: si para caber habría que tirar una caché de un PC **dentro de su cupo** y el PC de `ask` **quedaría** por encima del suyo (lo suyo + `ask.extra` > `share`).
- `Refused::Memory` si ni tirando todas las candidatas cabe.
- `trim`: mismo orden y mismas excepciones, hasta que lo ocupado quepa (o no queden candidatas).

- [ ] **Step 1: tests que fallan** en `admission.rs` (helpers que construyen `Cached` con PCs A, B, C):
  - `fits_without_dropping` — sobra sitio → `Ok(vec![])`.
  - `a_lone_pc_may_use_all_the_memory` — A ocupa el 90 % de 10 GB (por encima de su cupo de 5) y pide 0,5 → cabe sin tirar nada.
  - `over_quota_caches_go_first` — A (7 GB, por encima) y B (2 GB, dentro); B pide 2 → se tiran las de A, la más ociosa primero, y solo las necesarias.
  - `a_pc_back_within_its_share_is_protected` — tras tirar una de A que la deja en su cupo, la siguiente candidata es la más ociosa de cualquiera (recalcula).
  - `growing_past_the_share_never_evicts_a_pc_within_its_own` — B (4 GB, dentro) y A pide 7 (quedaría por encima, y hay que tirar de B) → `Err(Quota)`.
  - `turns_in_progress_are_never_dropped` — la única candidata tiene `committed` → `Err(Memory)`.
  - `committed_room_counts_as_taken` — B comprometida a 6 GB con 1 GB ocupado; C pide 5 de 10 → `Err(Memory)`.
  - `a_new_announcement_replaces_the_commitment` — la propia sesión con `committed` no cuenta su compromiso viejo contra sí misma.
  - `an_announcement_below_what_is_held_needs_nothing` — `extra = 0` → `Ok(vec![])` aunque la memoria esté llena.
  - `unannounced_calls_are_never_refused_for_quota` — misma situación que el test de cupo con `announced: false` → `Memory` o `Ok`, nunca `Quota`.
  - `trimming_spares_turns_in_progress` — `cache_memory = 0`: `trim` devuelve todas menos las comprometidas.
- [ ] **Step 2:** `cargo test -p iamule --release --lib admission` → no compila.
- [ ] **Step 3:** implementar.
- [ ] **Step 4:** verde.

---

### Task 4: el nodo aplica la política

**Files:**
- Modify: `crates/iamule/src/node.rs` (`Sessions`, `Job`, `work`, `run`, `run_node`, `serve`)

**Interfaces:**
- Consumes: Tarea 1 (`until`, `NO_ROOM_*`), Tarea 2 (`capacity_bound`, `capacity`, `cache_bytes_per_position`, `max_positions`), Tarea 3 (`make_room`, `trim`, `Cached`, `Ask`, `Refused`, `COMMIT_IDLE`).
- Produces:
  ```rust
  /// The node's cache memory in bytes, published by whoever measures memory
  /// (Task 5) and read at every admission. `u64::MAX` until first measured.
  pub type CacheMemory = Arc<AtomicU64>;
  enum Job { /* … */ Trim { done: oneshot::Sender<u64> /* bytes freed */ } }
  // Sessions keeps, per session, its commitment: Option<(until: usize, bytes: u64, last call: Instant)>
  impl Sessions { pub fn status(&self, cache_memory: u64) -> CacheStatus; }
  pub struct CacheStatus { pub held: u64, pub cache_memory: u64, pub conversations: usize, pub over_share: usize }
  ```
  `run_node` recibe un `CacheMemory`; `serve` lo crea (Tarea 5 le da quien lo mida).

Comportamiento:
- En `run`, antes de `sessions.get`: compromisos caducados (`COMMIT_IDLE` sin llamadas, o caché que ya llegó a `until`) se sueltan. Con `until > 0` se calcula `extra = per_position × capacity_bound(capacity, until, max_positions) − bytes` (saturando) y se llama a `make_room` con `announced: true`; sin anuncio, `extra` = lo que crecería la caché con esta llamada (`offset + rows`), `announced: false`, y si la sesión está comprometida y la llamada no pasa de su `until`, no se comprueba nada.
- `Err(Refused)` → la llamada responde el `Display` (`no-room-…: …`) **sin calcular ni tocar** la caché de la sesión. `Ok(drops)` → se olvidan esas sesiones, se registra el compromiso (si anunció) y se sigue.
- `Job::Trim` llama a `trim` y olvida lo que devuelve. `Job::DropIdlest` deja de usarse desde `auto.rs` (Tarea 5) y se borra.
- Tras cada `Job::Stage`/`Trim`, `work` actualiza el estado de cachés en la `PeerTable` (Tarea 8 lo muestra).

- [ ] **Step 1: tests que fallan** en `node.rs` (con el modelo de juguete y `CacheMemory` forzada, como los tests de etapa que ya hay ~830-1000):
  - `a_turn_that_does_not_fit_is_refused_before_computing` — memoria de caché para ~100 posiciones; un `until` de 1.000 → error `no-room-memory`, la sesión no existe después, `Sessions::bytes()` no cambia.
  - `a_turn_in_progress_keeps_its_room` — sesión 1 anuncia y ocupa; sesión 2 (otro PC) anuncia algo que solo cabría tirando la 1 → `no-room-memory`; la 1 sigue respondiendo sus llamadas sin anuncio hasta su `until`.
  - `the_commitment_ends_at_until` — tras llegar a `until`, una sesión 2 sí puede hacer que se tire la 1.
  - `a_dropped_session_answers_cache_lost` — se tira la 1 para hacer sitio; su siguiente llamada con offset > 0 → `cache-lost`.
  - `held_cache_never_passes_the_cache_memory` — muchas sesiones de un PC, una tras otra: `Sessions::bytes()` ≤ memoria de caché en todo momento.
  - `trim_follows_the_policy` — `Job::Trim` con memoria reducida libera en el orden de `admission::trim`.
- [ ] **Step 2:** `cargo test -p iamule --release --lib node::` → fallan.
- [ ] **Step 3:** implementar.
- [ ] **Step 4:** `cargo test -p iamule --release --lib` → verde.

---

### Task 5: quién mide la memoria de caché

**Files:**
- Modify: `crates/iamule/src/auto.rs` (`decide`, `Adjuster::tick`, uso de `Job::DropIdlest`)
- Modify: `crates/iamule/src/memory.rs` (`Meter::total_ram`, `System`, `Gpu`, constante de reserva)
- Modify: `crates/iamule/src/node.rs` (`serve`: vigilante para capas fijas) y `crates/iamule/src/main.rs` (pasar el `Meter` a `serve` en `serve --layers/--experts/--helper`)

**Interfaces:**
- Consumes: Tarea 4 (`CacheMemory`, `Job::Trim`).
- Produces:
  ```rust
  // memory.rs
  pub const CACHE_RESERVE: f64 = 0.25;   // of the target, when the network is covered
  pub const FIXED_MARGIN: f64 = 0.10;    // of total memory, fixed-layer nodes
  pub trait Meter { /* … */ fn total_ram(&self) -> Result<u64>; }   // System: total physical; Gpu: total VRAM
  /// Cache memory of a fixed-layer node: free + its caches − margin.
  pub fn fixed_cache_memory(free: u64, caches: u64, total: u64) -> u64;
  // node.rs
  pub async fn serve(held, node, model, events, rtt, peers, meter: Arc<dyn Meter>);
  ```

Comportamiento:
- **Automáticos**: en cada `tick`, la memoria de caché publicada = `target − baseline − footprint.real(piezas que tiene)` (saturando). `decide` en `Grow` reparte a las piezas el presupuesto **dejando `CACHE_RESERVE × target`** para cachés (o lo que ya ocupen, si es más), **salvo** las piezas que la red necesita para cubrir el modelo (reglas 1–2 de `choose`: nadie más las tiene): esas entran aunque se coman la reserva, y nunca se sueltan para recuperarla. Sin oscilar: `decide` sobre su propio resultado da `Hold`.
- `Shrink` deja de usar «las más ociosas» propias: pide `Job::Trim` tras publicar la memoria de caché nueva (mismo orden que `admission::trim`), y solo si no basta suelta piezas como hoy.
- **Capas fijas**: `serve` arranca un vigilante cada `SAMPLE_EVERY` que publica `fixed_cache_memory(free, caches, total)` y, si lo ocupado pasa, manda `Job::Trim`.

- [ ] **Step 1: tests que fallan**:
  - `auto.rs`: `with_room_the_node_leaves_the_reserve_for_caches` (presupuesto amplio y red cubierta → las piezas dejan ≥ 25 % del objetivo); `coverage_comes_before_the_reserve` (sin el 25 % la red no cubriría el modelo → el nodo toma las capas que faltan igual); `the_reserve_never_sheds_the_only_copy` (red cubierta solo gracias a este nodo, presupuesto que no deja reserva → `Hold`, no `Shrink`); `deciding_again_holds` (aplicar `Grow` y volver a decidir → `Hold`); el test de `tick` que publica la memoria de caché.
  - `memory.rs`: `fixed_cache_memory` con margen del 10 % y saturando a 0.
  - `node.rs`: `a_fixed_node_trims_when_memory_drops` (medidor de pega que baja la RAM libre → `Job::Trim` y la memoria de caché publicada baja).
- [ ] **Step 2:** fallan.
- [ ] **Step 3:** implementar.
- [ ] **Step 4:** `cargo test -p iamule --release --lib` → verde (los tests de `auto.rs` que ya hay pueden necesitar el valor de reserva; si alguno cambia de esperado, justificarlo en el registro).

---

### Task 6: el cliente anuncia y entiende los errores

**Files:**
- Modify: `crates/iamule/src/remote.rs` (`RemoteTarget`, `Rebuild`, `Replaying`)
- Modify: `crates/iamule/src/chain.rs` (`ChainFinder`: cadena sin ciertos nodos)
- Modify: `crates/iamule/src/conversation.rs` (`Turn`, `Conversation::turn`)
- Modify: `crates/iamule/src/client.rs` (`Completion`, `complete`)
- Modify: `crates/iamule/src/api.rs` (errores, `log_turn`) y `crates/iamule/src/ask.rs` (línea de la vuelta)

**Interfaces:**
- Consumes: Tarea 1.
- Produces:
  ```rust
  // remote.rs
  pub trait Rebuild: GreedyLm { /* … */ /// The turn about to start reaches `until` positions; the first call to each stage says so.
      fn announce(&mut self, until: usize) {} }
  /// A node said the conversation does not fit: never worth a plain rebuild.
  #[derive(Debug)] pub enum NoRoom { Quota(String), Memory(String) }   // Display: el mensaje del nodo
  /// Why a turn was computed in full instead of going on from what the nodes held.
  #[derive(Debug, Clone, Copy, PartialEq)] pub enum Recomputed { NotHeld, ChainBroke, CacheLost, NoRoomOnNode }
  // chain.rs
  impl ChainFinder { pub async fn wait_without(&self, patience: Duration, settle: Duration, without: &HashSet<PeerId>, notice: impl FnMut(&Missing)) -> Result<Chain, Missing>; }
  // conversation.rs: Turn gana `pub recomputed: Option<Recomputed>`
  // client.rs: Completion gana `pub recomputed: Option<Recomputed>`
  ```

Comportamiento:
- `Conversation::turn` llama a `target.announce(prompt.len() + max_tokens)` antes de nada. `RemoteTarget` pone `until` en la primera llamada de la vuelta a cada salto (`announced` por salto, que `rebuild` vacía: la cadena nueva también recibe el anuncio en su primera llamada).
- En `RemoteTarget::argmax`, un error `no-room-quota` → `NoRoom::Quota`; `no-room-memory` → `NoRoom::Memory` y el salto se apunta en `full: HashSet<PeerId>`; los demás siguen siendo `Broken`.
- `Replaying`: `NoRoom::Quota` sale sin reintentar. `NoRoom::Memory` reconstruye con `wait_without(…, &full)` **sin esperar cobertura** (`patience` 0): si no hay cadena sin esos nodos, devuelve `NoRoom::Memory` al momento; cuenta contra `MAX_REBUILDS`. Recuerda la causa del último rebuild (`cache-lost` → `CacheLost`, `NoRoom::Memory` → `NoRoomOnNode`, otro → `ChainBroke`).
- `complete`: `recomputed` = `NotHeld` si la vuelta no reutilizó nada sin rebuilds (primera vuelta o no estaba en el `Pool`), la causa de `Replaying` si hubo rebuild, `None` si reutilizó.
- `api.rs`: `NoRoom` (en `complete`) → 400 `context_length_exceeded` con el mensaje (como `context_error`); `log_turn` añade la causa en palabras. `ask` dice la causa si la hay.

- [ ] **Step 1: tests que fallan** (en `remote.rs` con objetivos de pega como los tests que ya hay; `chain.rs` con tablas de pares; `api.rs` como `context_length_exceeded` de ~296):
  - `the_first_call_of_a_turn_to_each_stage_announces_until` (dos saltos, prefill en dos trozos: `until` solo en la primera llamada a cada salto; tras un rebuild, otra vez en la primera llamada a la cadena nueva).
  - `no_room_quota_is_not_retried` (una sola llamada, error `NoRoom::Quota`).
  - `no_room_memory_changes_chain_without_that_node` (la segunda cadena no contiene el nodo lleno y la vuelta termina).
  - `no_chain_without_full_nodes_is_no_room` (sin alternativa → `NoRoom::Memory` sin esperar `COVERAGE_WAIT`).
  - `a_turn_says_why_it_was_recomputed` (cache-lost → `CacheLost`; nodo caído → `ChainBroke`; vuelta reutilizada → `None`).
  - `wait_without_skips_those_nodes` (`chain.rs`).
  - `no_room_is_a_400_the_agent_understands` (`api.rs`).
- [ ] **Step 2:** fallan.
- [ ] **Step 3:** implementar.
- [ ] **Step 4:** `cargo test -p iamule --release --lib` → verde.

---

### Task 7: con nodo propio, todo por la pasarela

**Files:**
- Modify: `crates/iamule-net/src/lib.rs` (`on_command`, rama `Command::Forward`, ~899-911)
- Test: `crates/iamule-net/tests/` (donde estén los tests de la pasarela; si no hay uno de dos saltos, en `two_nodes.rs`)

Comportamiento: si el cliente tiene `gateway_peer` y la pasarela dice alcanzar a `peer` (`via_gateway`), la llamada va por la pasarela **aunque haya conexión directa**. Las llamadas al propio nodo de la pasarela siguen directas (es el mismo PC).

- [ ] **Step 1: test que falla**: `with_a_gateway_every_stage_call_goes_through_it` — cliente con pasarela y conexión directa a un tercer nodo: el tercer nodo ve el `PeerId` de la pasarela en `NetEvent::StageRequest`.
- [ ] **Step 2:** falla (ve el del cliente).
- [ ] **Step 3:** cambiar la condición.
- [ ] **Step 4:** `cargo test -p iamule-net --release` → verde.

---

### Task 8: `status` muestra las cachés

**Files:**
- Modify: `crates/iamule/src/peers.rs` (`PeerTable`, `render`), `crates/iamule/src/node.rs` (`work` publica, Tarea 4)

**Interfaces:**
- Consumes: `CacheStatus` (Tarea 4).
- Produces: `impl PeerTable { pub fn set_caches(&mut self, status: CacheStatus); }`; `render` añade, tras `Serving:`, la línea `Caches: <held> of <cache_memory> (<n> conversations, <m> PCs over their share)` (tamaños como los demás de `status`); sin línea si el nodo no sirve.

- [ ] **Step 1: test que falla** en `peers.rs` (como `rendered` ~760): con `set_caches`, el estado contiene la línea con los números.
- [ ] **Step 2:** falla.
- [ ] **Step 3:** implementar.
- [ ] **Step 4:** verde.

---

### Task 9: cerrar

- [ ] **Step 1:** `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release`, `cargo fmt --check` en verde.
- [ ] **Step 2:** `/simplify`, revisión final (revisor nuevo con el modelo más capaz).
- [ ] **Step 3:** prueba a mano (pedir permiso si carga el 4B): un nodo con memoria de caché forzada pequeña (`IAMULE_BUDGET_BYTES` en un automático) y la API: una conversación que cabe responde; una que no, da 400 al momento; `status` muestra las cachés. Apuntar en `HANDOFF.md`.
- [ ] **Step 4:** README: límites del cliente y del nodo (memoria de caché, cupo, errores). HANDOFF con lo hecho y lo pendiente. Sin commitear.
