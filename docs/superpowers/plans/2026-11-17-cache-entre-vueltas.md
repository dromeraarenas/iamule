# Plan de implementación: reutilizar la caché entre vueltas

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Objetivo:** en una conversación de varias vueltas (chat o agente por `iamule api`), cada vuelta manda a la red **solo lo nuevo**. La parte ya mandada sigue en la caché de los nodos de su cadena y en la del borrador local. La API atiende varias conversaciones a la vez.

**Arquitectura:**
- La generación en paralelo (`generate_pipelined_stream`) aprende a **continuar**: recibe cuántas posiciones tienen ya en caché el destino y el borrador, y empieza desde ahí (`continue_pipelined_stream`, en `iamule-model`).
- El borrador deja de tener una sola caché: `SharedLm` es una vista con caché propia sobre un `Arc<Qwen3Stage>` compartido. Cada conversación tiene la suya.
- Un módulo nuevo, `iamule/src/conversation.rs`, junta lo que el cliente recuerda de cada conversación: tokens mandados, sesión y cadena (dentro de `Replaying<RemoteTarget>`), y caché del borrador. También lleva el «almacén» que elige qué conversación reutilizar.
- `ChatClient` pasa a usar ese almacén y a atender peticiones a la vez (`complete(&self)`). La API pierde su `Mutex` global.
- Si la cadena falla en una vuelta reutilizada, el prefijo se recalcula **en una llamada**, como una primera vuelta (diseño 5.3.4), en vez de repetir una a una todas las llamadas de las vueltas anteriores.

**Stack:** Rust 2024; candle (modelo), tokio, axum (API). Sin dependencias nuevas.

**Diseño:** `docs/superpowers/specs/2026-11-16-contextos-largos-design.md`, secciones **5.3**, **5.4** y **5.7** (la parte del cliente). Quien ejecute el plan lee los dos.

**Fuera de este plan** (van en los planes 2 y 3 del mismo diseño): caché f16, atención por bloques, prefill por trozos, tope leído del GGUF y modelos Qwen3-2507 (5.1, 5.2); reserva de memoria de caché en los nodos, control de entrada, cupo por usuario y la parte de `status` del nodo (5.5, 5.6, 5.7). El tope de contexto sigue siendo `MAX_POSITIONS` (8192).

## Restricciones globales

- **No hacer `git commit` ni `git push`.** El usuario commitea cuando lo pide. Cada tarea termina en un punto de control con todo en verde, no en un commit. Nunca se añade atribución a Claude ni a una IA.
- **Antes de cerrar una tarea**, en la raíz del repositorio, todo esto tiene que pasar:
  - `cargo test --release -- --skip models::tests` (esos tests fallan solo en este PC);
  - `cargo clippy --all-targets --release`, sin avisos;
  - `cargo fmt --check`.
- **Antiobjetivo 1 del diseño:** reutilizar no puede cambiar lo que se calcula. Con llamadas de 16 filas o menos (`ROWWISE_MAX`) el resultado es idéntico bit a bit sea cual sea el troceo. Los tests de extremo a extremo usan prompts y lotes de ese tamaño, y exigen tokens idénticos.
- **Antiobjetivo 4:** el texto no sale del PC. Tokenizer, prompt, salida y borrador siguen en el cliente; los nodos solo ven activaciones.
- **Sin cambios de protocolo de cable** en este plan: `StageRequest` con `offset` y la respuesta `cache-lost` ya bastan. `NETWORK_VERSION` no se toca.
- **Valores fijados por este plan** (el diseño los deja al constructor, sección 7):
  - `MIN_REUSE = 32` tokens de prefijo común para reutilizar una conversación;
  - `MAX_CONVERSATIONS = 8` conversaciones recordadas por cliente;
  - `DRAFT_CACHE_BUDGET = 2 GiB` de caché del borrador entre todas;
  - `MAX_PARALLEL = 4` peticiones a la vez por cliente;
  - `SESSION_TTL` de los nodos pasa de 300 s a **1800 s**.
- **Trampas de este PC:** PowerShell 5.1 no admite `&&`; con un nodo abierto, Windows bloquea `target\release\iamule.exe`; nunca `taskkill /IM iamule.exe`.

## Foco de revisión

Casos que el diseño implica, que las pruebas normales no cubren y que más pueden morder a quien lo use. Cada uno tiene su test en la tarea indicada.

1. **Regenerar o editar el último mensaje.** El prompt diverge dentro de la última vuelta de una conversación. Se reutiliza hasta la divergencia y la respuesta es la de un cálculo desde cero (Tarea 4).
2. **La misma petición dos veces** (un reintento del agente). El prefijo común es el prompt entero; aun así se manda al menos su último token y la respuesta es la misma (Tarea 1).
3. **Dos ventanas con las mismas instrucciones de sistema** (dos agentes iguales). Cada una se queda con su conversación, sin robarse la caché por turnos (Tarea 4).
4. **El nodo perdió la caché entre vueltas** (caducó, se fue o soltó capas). La vuelta se recalcula entera en una cadena nueva y da los mismos tokens (Tarea 5).
5. **Dos peticiones a la vez que comparten prefijo.** Cada una usa su propia conversación y su propia sesión; ninguna pisa la caché de la otra (Tarea 4).

---

## Estructura de ficheros

| Fichero | Qué cambia |
|---|---|
| `crates/iamule-model/src/generate.rs` | `Reuse`, `Continued`, `continue_pipelined_stream`; `generate_pipelined_stream` pasa a llamarla |
| `crates/iamule-model/src/qwen3.rs` | `SharedLm`: borrador con caché propia sobre un `Arc<Qwen3Stage>` |
| `crates/iamule-model/src/lib.rs` | exporta lo nuevo |
| `crates/iamule/src/remote.rs` | `RemoteTarget.ends` pasa a `Arc<Qwen3Stage>`; `Replaying::assume` y poda de llamadas por `offset` |
| `crates/iamule/src/conversation.rs` (nuevo) | `Conversation`, `Turn`, `Live`, `Pool` |
| `crates/iamule/src/node.rs` | `SESSION_TTL` = 1800 s; tests de extremo a extremo de la reutilización |
| `crates/iamule/src/client.rs` | historial con bloque de pensamiento vacío; `ChatClient` con almacén de conversaciones, `complete(&self)` |
| `crates/iamule/src/api.rs`, `ask.rs` | sin `Mutex` global; `cached_tokens` en `usage`; log por vuelta |
| `crates/iamule/src/bench.rs`, `selftest.rs` | se adaptan a `Arc<Qwen3Stage>` |
| `README.md` | quita «no KV reuse between turns» y explica la reutilización |

---

### Tarea 1: la generación sabe continuar una conversación

**Ficheros:**
- Modificar: `crates/iamule-model/src/generate.rs` (y sus tests)
- Modificar: `crates/iamule-model/src/lib.rs` (exportar `Reuse`, `Continued`, `continue_pipelined_stream`)

**Interfaces:**
- Produce:
  - `#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)] pub struct Reuse { pub target: usize, pub draft: usize }`: posiciones del prompt que el destino y el borrador ya tienen en caché, correctas.
  - `pub struct Continued { pub tokens: Vec<u32>, pub stats: GenStats, pub draft_valid: usize }`: `tokens` son los generados; `draft_valid` son las posiciones de `prompt ++ tokens` que la caché del borrador tiene correctas al terminar (sin borradores rechazados).
  - `pub async fn continue_pipelined_stream<T: GreedyLm, D: GreedyLm>(target: &mut T, draft: &mut D, prompt: &[u32], reuse: Reuse, max_new: usize, max_ahead: usize, eos: &[u32], on_tokens: impl FnMut(&[u32])) -> Result<Continued>`
- `generate_pipelined_stream` conserva su firma y llama a `continue_pipelined_stream` con `Reuse::default()`.

- [ ] **Paso 1: tests que fallan**

Al `ToyLm` de los tests de `generate.rs` se le añade `sent: Vec<(usize, usize)>`, que apunta `(offset, tokens.len())` de cada llamada. Tests nuevos:

```rust
#[test]
fn continuing_a_conversation_gives_the_tokens_of_a_fresh_start() {
    // Vuelta 1 con target y draft (sloppy_rule); vuelta 2 = prompt1 ++ out1 ++ [42, 43],
    // con Reuse { target: (prompt1 ++ out1).len() - 1, draft: c1.draft_valid }.
    // Lo mismo desde cero, con ToyLm nuevos y generate_pipelined sobre el prompt 2.
    assert_eq!(c2.tokens, fresh_tokens);
    // Las cachés guardan la conversación hasta donde dicen.
    let all: Vec<u32> = prompt2.iter().chain(&c2.tokens).copied().collect();
    assert_eq!(&target.cache[..all.len() - 1], &all[..all.len() - 1]);
    assert_eq!(&draft.cache[..c2.draft_valid], &all[..c2.draft_valid]);
}

#[test]
fn continuing_sends_the_target_only_what_is_new() {
    // Tras la vuelta 1, la primera llamada de la vuelta 2 es (reuse.target, prompt2.len() - reuse.target).
    assert_eq!(target.sent[calls_turn1], (reuse.target, prompt2.len() - reuse.target));
}

#[test]
fn a_whole_prompt_already_cached_still_sends_its_last_token() {
    // Mismo prompt otra vez, Reuse { target: prompt.len(), draft: prompt.len() + 5 }.
    assert_eq!(target.sent[first_of_turn2], (prompt.len() - 1, 1));
    assert_eq!(c2.tokens, c1.tokens);
}
```

- [ ] **Paso 2: comprobar que fallan**

Ejecuta `cargo test --release -p iamule-model continu`
Esperado: no compila, porque `continue_pipelined_stream` y `Reuse` no existen.

- [ ] **Paso 3: implementar `continue_pipelined_stream`**

Es el cuerpo de hoy de `generate_pipelined_stream` con tres cambios:
- `t = reuse.target.min(prompt.len() - 1)` y la primera llamada es `target.argmax(&prompt[t..], t)`;
- `draft_cached` empieza en `reuse.draft.min(prompt.len())`;
- al terminar, `draft_valid = draft_cached.min(prompt.len() + out.len())`.

`generate_pipelined_stream` llama a la nueva con `Reuse::default()` y devuelve `(tokens, stats)`.

- [ ] **Paso 4: comprobar que pasan**

Ejecuta `cargo test --release -p iamule-model`
Esperado: PASS, también los tests de generación que ya había.

---

### Tarea 2: un borrador con caché propia por conversación

**Ficheros:**
- Modificar: `crates/iamule-model/src/qwen3.rs` (junto al `impl GreedyLm for Qwen3Stage`)
- Modificar: `crates/iamule-model/src/lib.rs` (exportar `SharedLm`)

**Interfaces:**
- Produce:
  - `pub struct SharedLm { stage: Arc<Qwen3Stage>, cache: KvCache }`
  - `impl SharedLm { pub fn new(stage: Arc<Qwen3Stage>) -> Self; pub fn cache_bytes(&self) -> u64 }`
  - `impl GreedyLm for SharedLm`: lo mismo que el de `Qwen3Stage` (embed → forward con `NoExperts` → predict), pero sobre `self.cache`.

- [ ] **Paso 1: test que falla**

En los tests de `qwen3.rs`, con el modelo diminuto (`testing::tiny_moe_gguf()` escrito en `temp_dir`, como `a_stage_runs_some_of_its_layers`) cargado entero con `StageSpec::full`:

```rust
#[test]
fn shared_lms_keep_their_own_caches() {
    // `alone`: Qwen3Stage como GreedyLm, generate de 8 tokens sobre [1, 2, 3] y luego sobre [4, 5].
    // `a` y `b`: dos SharedLm sobre el mismo Arc<Qwen3Stage>, llamados alternando posición a posición.
    assert_eq!(tokens_a, want_123);
    assert_eq!(tokens_b, want_45);
    assert!(a.cache_bytes() > 0);
}
```

- [ ] **Paso 2: comprobar que falla**

Ejecuta `cargo test --release -p iamule-model shared_lms`
Esperado: no compila (`SharedLm` no existe).

- [ ] **Paso 3: implementar `SharedLm`**

- [ ] **Paso 4: comprobar que pasa**

Ejecuta `cargo test --release -p iamule-model`
Esperado: PASS.

---

### Tarea 3: la cadena remota se comparte y recalcula el prefijo en una llamada

**Ficheros:**
- Modificar: `crates/iamule/src/remote.rs` (y sus tests)
- Modificar, solo para adaptarse a `Arc`: `crates/iamule/src/bench.rs:185`, `crates/iamule/src/selftest.rs:339-416`, `crates/iamule/src/node.rs:1514-1530` (helper `client`), `crates/iamule/src/client.rs:180`

**Interfaces:**
- Produce:
  - `RemoteTarget.ends: Arc<Qwen3Stage>` (embedding y cabeza compartidos por todas las conversaciones de un cliente).
  - `impl<T> Replaying<T> { pub fn assume(&mut self, prefix: &[u32]) }`: da por hecho que los nodos ya tienen `prefix` en las posiciones `0..prefix.len()`. Si la cadena se rompe, el replay manda primero `(0, prefix)` en **una** llamada y luego las llamadas de esta vuelta. Con `prefix` vacío deja el registro vacío.
  - El registro de llamadas se poda por posición: al guardar una llamada en `offset`, se quitan las que empezaban en `offset` o más allá (`calls.retain(|(at, _)| *at < offset)`), en vez de vaciarlo solo con `offset == 0`.

- [ ] **Paso 1: tests que fallan** (en `remote.rs`, con `Flaky`)

```rust
#[test]
fn a_break_after_assume_recomputes_the_prefix_in_one_call() {
    // assume(&[1..=10]) sobre un Flaky que ya tiene esas 10 posiciones;
    // luego argmax(&[11, 12], 10) rompe en esa llamada.
    assert_eq!(target.inner.batches, vec![(0, 10), (10, 2)]);
    assert_eq!(target.rebuilds, 1);
}

#[test]
fn calls_beyond_a_new_offset_are_not_replayed() {
    // Llamadas en 0 (5 tokens), 5 (3), 8 (2) y luego una en 6 que rompe:
    // el replay manda (0, 5) y (5, 3), y después la de 6.
    assert_eq!(target.inner.batches, vec![(0, 5), (5, 3), (6, n)]);
}
```

- [ ] **Paso 2: comprobar que fallan**

Ejecuta `cargo test --release -p iamule --bin iamule remote::`
Esperado: no compila (`assume` no existe).

- [ ] **Paso 3: implementar `assume` y la poda; pasar `ends` a `Arc<Qwen3Stage>`**

`selftest` devuelve hoy `target.inner.ends` por valor. Que pase a recibir y devolver el `Arc`, sin clonar el modelo.

- [ ] **Paso 4: comprobar que pasan**

Ejecuta `cargo test --release -- --skip models::tests`
Esperado: PASS, también `replaying_the_calls_rebuilds_the_same_tokens` y los demás de `remote.rs`.

---

### Tarea 4: conversaciones y el almacén que elige cuál reutilizar

**Ficheros:**
- Crear: `crates/iamule/src/conversation.rs` (declararlo en `main.rs`)

**Interfaces:**
- Consume: `continue_pipelined_stream`, `Reuse`, `Continued` (Tarea 1); `Replaying::assume`, `Rebuild` (Tarea 3).
- Produce:
  - `pub const MIN_REUSE: usize = 32; pub const MAX_CONVERSATIONS: usize = 8; pub const DRAFT_CACHE_BUDGET: u64 = 2 << 30;`
  - `pub struct Conversation<T, D> { pub target: Replaying<T>, pub draft: D, tokens: Vec<u32>, draft_valid: usize, turn_start: usize }`
    - `tokens`: todo lo mandado y generado (`prompt ++ respuesta` de la última vuelta);
    - `turn_start`: lo que se reutilizó al empezar la última vuelta (0 en la primera).
  - `impl<T: Rebuild, D: GreedyLm> Conversation<T, D>`:
    - `pub fn new(target: T, draft: D) -> Self`
    - `pub fn tokens(&self) -> &[u32]`
    - `pub fn turn_start(&self) -> usize`
    - `pub async fn turn(&mut self, prompt: &[u32], max_new: usize, max_ahead: usize, eos: &[u32], on_tokens: impl FnMut(&[u32])) -> Result<Turn>`
  - `pub struct Turn { pub tokens: Vec<u32>, pub stats: GenStats, pub reused: usize, pub rebuilds: usize }`: `reused` son las posiciones del prompt que no se mandaron; `rebuilds` son las veces que la cadena se eligió de nuevo en esta vuelta (si es mayor que 0, la vuelta se recalculó).
  - `pub fn common_prefix(a: &[u32], b: &[u32]) -> usize`
  - `pub trait Live { fn tokens(&self) -> &[u32]; fn turn_start(&self) -> usize; fn bytes(&self) -> u64; }`
  - `pub struct Pool<C>` con `impl<C: Live> Pool<C> { pub fn new() -> Self; pub fn take(&mut self, prompt: &[u32]) -> Option<C>; pub fn put(&mut self, c: C); pub fn len(&self) -> usize }`

**Reglas de `turn`:**
- `common = common_prefix(prompt, tokens)`;
- `Reuse { target: common.min(tokens.len().saturating_sub(1)), draft: common.min(draft_valid) }`;
- antes de generar, `target.assume(&prompt[..reuse.target])`;
- al terminar bien: `tokens = prompt ++ generados`, `draft_valid = continued.draft_valid`, `turn_start = reuse.target`;
- si la vuelta falla, devuelve el error. Quien llama tira la conversación: su estado ya no es fiable.

**Reglas de `take`:**
- Candidatas: las conversaciones con `common >= MIN_REUSE` que **continúan** (`common >= tokens.len() - 1`) o que **divergen dentro de su última vuelta** (`common > turn_start`: regenerar o editar el último mensaje).
- Una que diverge antes de su última vuelta no se toma: es otra conversación que comparte instrucciones de sistema, y tomarla le robaría la caché (foco 3).
- Entre las candidatas gana la de prefijo común más largo; si empatan, la usada más recientemente.
- `take` la saca del almacén: dos peticiones a la vez nunca comparten conversación (foco 5).

**Reglas de `put`:** la deja como la más reciente. Después quita las menos recientes mientras haya más de `MAX_CONVERSATIONS` o la suma de `bytes()` pase de `DRAFT_CACHE_BUDGET`, sin quitar nunca la que acaba de entrar.

- [ ] **Paso 1: tests que fallan**

Tests de `Conversation` con dos `GreedyLm` de juguete: un destino que implementa `Rebuild` y apunta `(offset, filas)` de cada llamada, y un borrador. Basta copiar `ToyLm` y `Flaky` de `generate.rs` y `remote.rs`.

```rust
#[test]
fn the_second_turn_sends_only_what_is_new() {
    // Vuelta 1: prompt1. Vuelta 2: prompt1 ++ respuesta1 ++ 5 tokens nuevos.
    assert!(turn2.reused >= prompt1.len());
    assert_eq!(rows_sent_in_turn2_first_call, prompt2.len() - turn2.reused);
}

#[test]
fn every_turn_answers_like_a_fresh_conversation() {
    // Tres vueltas reutilizando frente a tres conversaciones nuevas con los mismos prompts.
    assert_eq!(reused_answers, fresh_answers);
}

#[test]
fn regenerating_the_last_answer_reuses_up_to_it() {           // foco 1
    // Vuelta 2 con el mismo prompt que la vuelta 1 (regenerar), y otra con el último mensaje editado.
    assert_eq!(regenerated.tokens, first.tokens);
    assert!(edited.reused > 0);
}
```

Tests de `Pool`, con un `Live` de prueba (`struct Fake { tokens: Vec<u32>, turn_start: usize, bytes: u64 }`):

```rust
#[test]
fn take_picks_the_longest_common_prefix() { /* y, con empate, la más reciente */ }

#[test]
fn a_short_common_prefix_is_not_reused() { /* common < MIN_REUSE → None */ }

#[test]
fn two_windows_with_the_same_system_prompt_keep_their_own_conversations() {   // foco 3
    // A = sys(100) ++ a1 ++ ans_a con turn_start 100; prompt de B = sys ++ b1:
    assert!(pool.take(&prompt_b).is_none());
    // Y A sigue ahí para su siguiente vuelta.
    assert!(pool.take(&next_prompt_a).is_some());
}

#[test]
fn a_conversation_in_use_is_not_handed_out_twice() {           // foco 5
    let first = pool.take(&prompt);
    assert!(first.is_some() && pool.take(&prompt).is_none());
}

#[test]
fn put_forgets_the_least_recent_beyond_the_limits() {
    // MAX_CONVERSATIONS + 1 conversaciones → se va la menos reciente;
    // y una sola por encima de DRAFT_CACHE_BUDGET se queda (es la que acaba de entrar).
}
```

- [ ] **Paso 2: comprobar que fallan**

Ejecuta `cargo test --release -p iamule --bin iamule conversation::`
Esperado: no compila (el módulo no existe).

- [ ] **Paso 3: implementar `conversation.rs` con las reglas de arriba**

- [ ] **Paso 4: comprobar que pasan**

Ejecuta `cargo test --release -- --skip models::tests`
Esperado: PASS.

---

### Tarea 5: de extremo a extremo por la red (loopback) y caducidad de las sesiones

**Ficheros:**
- Modificar: `crates/iamule/src/node.rs` (`SESSION_TTL` y tests de la sección «Over the network, on loopback»)

**Interfaces:**
- Consume: `Conversation<RemoteTarget, SharedLm>` (Tareas 2–4); helpers de test `Running`, `client`, `announce`, `stage`, `tiny_file`.
- Produce: `pub const SESSION_TTL: Duration = Duration::from_secs(1800);`, con su comentario explicando que la memoria (`drop_idlest`) decide antes que la caducidad.

- [ ] **Paso 1: tests que fallan**

Con el modelo diminuto: un nodo `Running` con todas las capas, `ends` del mismo fichero y un `SharedLm` sobre el modelo entero como borrador. Prompts de 4–6 tokens y respuestas de 6 tokens con `max_ahead = 4`, para que ninguna llamada pase de 16 filas.

```rust
#[tokio::test(flavor = "multi_thread")]
async fn a_conversation_reuses_its_cache_on_the_node() {
    // Vuelta 1 y vuelta 2 (prompt1 ++ respuesta1 ++ 3 tokens) en la misma Conversation.
    assert!(turn2.reused > 0);
    assert_eq!(turn2.rebuilds, 0);
    // Lo mismo con una Conversation nueva (otra sesión) sobre el prompt 2 entero.
    assert_eq!(turn2.tokens, fresh.tokens);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_that_lost_the_conversation_recomputes_it() {   // foco 4
    // Dos nodos A y B con todas las capas. La conversación hace su vuelta 1 en A.
    // Antes de la vuelta 2 su cadena pasa a ser B (que no la tiene), con un ChainFinder
    // cuyo PeerTable anuncia solo B. B responde cache-lost y la cadena se elige de nuevo.
    assert_eq!(turn2.rebuilds, 1);
    assert_eq!(turn2.tokens, fresh.tokens);
}
```

- [ ] **Paso 2: ejecutarlos**

Ejecuta `cargo test --release -p iamule --bin iamule -- a_conversation_reuses a_node_that_lost`
Esperado: PASS. Son tests de integración de las tareas 2–4 por la red de verdad. Si alguno falla, el fallo está en esas tareas y se arregla allí, no en el test.

- [ ] **Paso 3: subir `SESSION_TTL` a 1800 s**

- [ ] **Paso 4: comprobar que pasan**

Ejecuta `cargo test --release -- --skip models::tests`
Esperado: PASS.

---

### Tarea 6: el cliente recuerda sus conversaciones y atiende varias a la vez

**Ficheros:**
- Modificar: `crates/iamule/src/client.rs`

**Interfaces:**
- Consume: `Pool`, `Conversation`, `Live`, `Turn` (Tarea 4); `SharedLm` (Tarea 2); `RemoteTarget` con `ends: Arc<Qwen3Stage>` (Tarea 3).
- Produce:
  - `type Chat = Conversation<RemoteTarget, SharedLm>;` con `impl Live for Chat` (`bytes()` = `draft.cache_bytes()`).
  - `pub const MAX_PARALLEL: usize = 4;`
  - `ChatClient` guarda `ends: Arc<Qwen3Stage>`, `draft: Arc<Qwen3Stage>`, `node: NodeHandle`, `finder: ChainFinder`, `pool: std::sync::Mutex<Pool<Chat>>` y `parallel: tokio::sync::Semaphore` (con `MAX_PARALLEL` permisos), además de lo que ya tenía.
  - `pub async fn complete(&self, messages: &[Message], max_tokens: usize, on_text: impl FnMut(&str)) -> Result<Completion>`, ahora con `&self`.
  - `Completion` gana `pub reused: usize`. `rebuilds` pasa a ser el `Turn::rebuilds` de la vuelta.

**Comportamiento de `complete`:**
1. Toma un permiso de `parallel`.
2. Tokeniza `chat_prompt(messages)` y comprueba el tope de contexto como hoy.
3. `pool.take(&prompt)`; sin conversación, crea una nueva: sesión `new_session()`, cadena de `finder.wait(...)` (la más rápida en ese momento) y `SharedLm::new(draft.clone())`.
4. `conversation.turn(...)`, con el mismo decodificado incremental del texto que hoy.
5. Si va bien, `pool.put(conversation)`; si falla, la conversación se tira.
6. Una conversación reutilizada **no** cambia de cadena aunque haya otra más rápida (diseño 5.4.2). Solo cambia si se rompe (`Rebuild`).

**Historial del chat:** `chat_prompt` escribe cada respuesta anterior del asistente igual que la generó: `<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n`. Así los tokens de la respuesta forman parte del prefijo común y se reutilizan.

- [ ] **Paso 1: test que falla**

```rust
#[test]
fn a_past_answer_is_written_as_it_was_generated() {
    let first = chat_prompt(&[user("hola")]);
    let next = chat_prompt(&[user("hola"), assistant("¡Hola!"), user("¿qué tal?")]);
    assert!(next.starts_with(&format!("{first}¡Hola!<|im_end|>\n")), "{next}");
}
```

- [ ] **Paso 2: comprobar que falla**

Ejecuta `cargo test --release -p iamule --bin iamule a_past_answer`
Esperado: FAIL (hoy el historial no lleva el bloque de pensamiento vacío).

- [ ] **Paso 3: implementar el historial, el almacén y `complete(&self)`**

`wait_for_chain` y `connected` siguen como están.

- [ ] **Paso 4: comprobar que pasa**

Ejecuta `cargo test --release -- --skip models::tests`
Esperado: PASS (incluido `chat_prompt_follows_the_qwen_format`, ajustado si comprobaba el historial).

---

### Tarea 7: la API atiende varias conversaciones, enseña la reutilización y documentación

**Ficheros:**
- Modificar: `crates/iamule/src/api.rs`, `crates/iamule/src/ask.rs`, `README.md`

**Interfaces:**
- Consume: `ChatClient::complete(&self)` y `Completion.reused` (Tarea 6).
- Produce:
  - `type Shared = (Arc<ChatClient>, Arc<str>);` sin `tokio::sync::Mutex`;
  - `fn usage(prompt_tokens: usize, completion_tokens: usize, cached: usize) -> Value`, que da `{"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details": {"cached_tokens"}}` (campo estándar de OpenAI que los agentes enseñan).

- [ ] **Paso 1: test que falla**

```rust
#[test]
fn usage_says_how_many_prompt_tokens_came_from_the_cache() {
    let u = usage(1200, 40, 1100);
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 1100);
    assert_eq!(u["total_tokens"], 1240);
}
```

- [ ] **Paso 2: comprobar que falla**

Ejecuta `cargo test --release -p iamule --bin iamule usage_says`
Esperado: no compila (`usage` no existe).

- [ ] **Paso 3: implementarlo**

- Las respuestas normales y las de streaming usan `usage(...)`. En streaming, el último trozo antes de `[DONE]` lleva `usage`, como hace OpenAI con `stream_options.include_usage`.
- Cada vuelta deja un `info!`: tokens del prompt, cuántos se reutilizaron, cuántos se procesaron, y si la cadena se eligió de nuevo (`rebuilds`), para ver desde la consola de `iamule api` si la caché funciona (diseño 5.7).
- El comentario del módulo deja de decir «One request is answered at a time»: ahora son hasta `MAX_PARALLEL`, cada conversación con su sesión.
- `ask.rs`: `let client` sin `mut`.
- `README.md`: en la sección del endpoint, quitar «no KV reuse between turns» y explicar en dos o tres frases que cada vuelta solo manda lo nuevo, mientras la conversación siga viva en sus nodos (30 min sin uso, o hasta que el nodo necesite la memoria).

- [ ] **Paso 4: comprobar que todo pasa**

Ejecuta, por orden:
1. `cargo test --release -- --skip models::tests`
2. `cargo clippy --all-targets --release`
3. `cargo fmt --check`

Esperado: todo en verde.

- [ ] **Paso 5: prueba a mano** (no la puede hacer un subagente: necesita el modelo real y una consola)

1. Arranca un nodo aislado:
   ```
   target\release\iamule.exe --identity <tmp.key> --no-mdns --no-internet --model-id qwen3-4b -y
   ```
2. En otra consola, arranca la API:
   ```
   target\release\iamule.exe --no-mdns --model-id qwen3-4b -y api
   ```
3. Manda con curl o con el SDK de `openai` una conversación de tres vueltas, cada una con el historial anterior.

Esperado: desde la segunda vuelta, `cached_tokens` es casi todo el prompt, el log de la API dice que se reutilizó, y el tiempo hasta la primera palabra baja frente a la primera vuelta. Apunta las cifras en `HANDOFF.md`.
