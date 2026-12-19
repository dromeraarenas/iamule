# Plan de implementación: modelo de expertos repartido entre nodos que se organizan solos

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Objetivo:** Qwen3-30B-A3B se reparte solo entre nodos de la oficina por capas y expertos. Cada nodo descarga y verifica únicamente sus piezas, atiende varias conversaciones a la vez y ajusta lo que sirve al 70 % de la RAM libre. Todo con una maquinaria que GLM-5.3 pueda reutilizar.

**Arquitectura:**
- Un GGUF se describe como **piezas**:
  - `ends`: todo lo que no es `blk.*`;
  - `trunk(L)`: todo `blk.L.*` salvo los tensores de expertos;
  - `expert(L, e)`: la rebanada `e` de `blk.L.ffn_{gate,up,down}_exps.weight`.

  La clasificación va **por nombre de tensor**, no por arquitectura, y vale para cualquier GGUF MoE de llama.cpp.
- Un **manifiesto** JSON incluido en el binario fija el hash de cada pieza.
- El modelo carga piezas a través de un trait `TensorSource`, y el MoE calcula los expertos que no tiene llamando a un `ExpertCompute`.
- La red añade dos protocolos: anuncio de tenencias (`holdings`) y expertos.
- El binario `iamule` añade almacén de piezas, elección automática, vigilancia de memoria y varias sesiones por nodo.

**Stack:** Rust 2024; candle 0.11.1 (`candle_core::quantized::{gguf_file, ggml_file::qtensor_from_ggml}`); rust-libp2p 0.57.1 (`request_response`); ureq 3 (peticiones `Range`); sha2; serde_json.

**Diseño:** `docs/superpowers/specs/2026-11-13-moe-repartido-design.md`. Quien ejecute el plan lee los dos.

## Restricciones globales

- **No hacer `git commit` ni `git push`.** El usuario commitea cuando lo pide. Cada tarea termina en un punto de control con todo en verde, no en un commit. Nunca se añade atribución a Claude ni a una IA.
- Cuando el usuario pida commitear: `git add` con ficheros concretos, nunca `git add -A`.
- Antes de dar una tarea por cerrada: `cargo test --release`, `cargo clippy --all-targets --release` (sin avisos) y `cargo fmt --check`, ejecutados en la raíz del repositorio.
- Los tests que cargan un modelo real llevan `#[ignore = "needs …"]`. Leen la ruta de `IAMULE_TEST_MODEL` (denso) o de `IAMULE_TEST_MOE` (30B). Ejemplo: `IAMULE_TEST_MOE=models/Qwen3-30B-A3B-Q4_K_M.gguf cargo test --release -p iamule-model -- --ignored`.
- Modelo por defecto: `Qwen3-30B-A3B-Q4_K_M.gguf`, URL `https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf`, 18 556 685 824 bytes, SHA-256 `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`.
- Presupuesto de memoria: `objetivo = 0,7 × (RAM_libre + RAM_propia)`. Se cambia solo si `|objetivo − propia| > 0,10 × objetivo` durante 30 s, con una muestra cada 5 s. Disco: como mucho `0,7 × (disco_libre + disco_propio)`.
- **Nunca se usan bytes sin verificar**: toda pieza se comprueba contra el manifiesto antes de cargarse.
- **Idéntico bit a bit en una misma máquina**, se repartan como se repartan las piezas. Entre máquinas distintas se mide y se apunta.
- **Versiones de protocolo nuevas** (sin compatibilidad con el zip actual): `PROTOCOL_VERSION = "/iamule/0.2.0"`, `/iamule/stage/0.2.0`, `/iamule/holdings/0.1.0` y `/iamule/experts/0.1.0`.
- Si al cliente le falta una pieza en toda la red, espera como mucho `COVERAGE_WAIT = 120 s` y luego falla. Una caché de sesión sin uso caduca a los `SESSION_TTL = 300 s`.
- Solo se gestiona la RAM. CPU, `power.rs` y velocidad de descarga se quedan como están.
- `PowerShell 5.1` no admite `&&`. Con un nodo abierto, Windows bloquea `target/release/iamule.exe` (ver «Trampas» en `HANDOFF.md`).

## Foco de revisión

Fallos que el diseño implica, que ninguna prueba normal cubre y que más pueden morder a quien lo use. Cada línea tiene su test en la tarea indicada.

1. **El servidor ignora `Range` y responde 200 con el fichero entero.** Nunca se bajan 18 GB por una pieza de 3 MB: se aborta si el estado no es 206 (Tarea 4).
2. **Una descarga se corta a medias o se reinicia el nodo.** No queda ninguna pieza dada por buena y el siguiente intento la completa (Tarea 4).
3. **Dos nodos arrancan a la vez con los mismos anuncios.** No eligen las mismas piezas: desempata el identificador de peer (Tarea 10).
4. **El tester abre un programa pesado y la RAM libre cae en picado.** El nodo encoge en unos 35 s aunque sea el único que tiene la pieza (Tarea 11).
5. **Un ayudante desaparece a mitad de una llamada.** El tronco devuelve un error que el cliente reconoce, y el cliente reconstruye la cadena y repite las llamadas. El texto final es idéntico (Tareas 9 y 12).

---

## Estructura de ficheros

| Fichero | Responsabilidad |
|---|---|
| `crates/iamule-model/src/layout.rs` (nuevo) | Leer cabeceras GGUF (uno o varios ficheros), clasificar tensores en piezas y calcular sus rangos de bytes |
| `crates/iamule-model/src/source.rs` (nuevo) | Trait `TensorSource` y su implementación sobre un GGUF completo en disco |
| `crates/iamule-model/src/kv.rs` (nuevo) | `KvCache` externo a la etapa (uno por sesión) y su tamaño en bytes |
| `crates/iamule-model/src/moe.rs` (nuevo) | Enrutador, expertos sueltos, `ExpertCompute` y combinación determinista |
| `crates/iamule-model/src/qwen3.rs` | La etapa carga desde `TensorSource`; cada bloque tiene una FFN densa o MoE |
| `crates/iamule-net/src/holdings.rs` (nuevo, sustituye a `info.rs`) | Tipo `Holdings`, su codificación y el protocolo de anuncio |
| `crates/iamule-net/src/experts.rs` (nuevo) | Codec del protocolo de expertos |
| `crates/iamule-net/src/protocol.rs` | Etapa 0.2.0 y error reconocible `cache-lost` |
| `crates/iamule-net/src/lib.rs` | Comportamientos nuevos, `NodeHandle::{experts, announce}` y eventos nuevos |
| `crates/iamule/src/manifest.rs` (nuevo) | Formato del manifiesto, generación (`iamule manifest`) y verificación de una pieza |
| `crates/iamule/manifests/*.json` (nuevos) | Manifiestos de Qwen3-30B-A3B y Qwen3-4B, incluidos con `include_str!` |
| `crates/iamule/src/store.rs` (nuevo) | Almacén de piezas en disco y descarga por rangos |
| `crates/iamule/src/choose.rs` (nuevo) | Qué piezas coger y cuáles soltar (funciones puras) |
| `crates/iamule/src/memory.rs` (nuevo) | Lectura de la RAM y el disco libres, y regla del presupuesto con su margen |
| `crates/iamule/src/node.rs` (nuevo, absorbe `stage.rs`) | Proceso del nodo: sesiones, cálculo de expertos remotos, ajuste en vivo y anuncios |
| `crates/iamule/src/remote.rs`, `client.rs` | Cadena por tenencias, espera de cobertura y reconstrucción con repetición de llamadas |
| `crates/iamule/src/models.rs`, `main.rs` | Registro de modelos, modelo por defecto y opciones de CLI |

---

### Tarea 1: Copia completa del 30B y comprobación del tokenizer

Es un paso operativo, sin código de producto. Todos los tests con el modelo real dependen de él.

**Files:**
- Modify: `crates/iamule/src/models.rs` (constante `QWEN3_30B_A3B: ModelFile` con los valores de las restricciones globales)

- [ ] **Paso 1:** añadir la constante y usar `models::ensure(&default_dir(), &[QWEN3_30B_A3B], true)` desde un test `#[ignore = "downloads 18.6 GB"]` llamado `fetch_the_moe_model`. Ejecutarlo en segundo plano: `cargo test --release -p iamule fetch_the_moe_model -- --ignored`. Resultado esperado: `models\Qwen3-30B-A3B-Q4_K_M.gguf` de 18 556 685 824 bytes, verificado.
- [ ] **Paso 2:** test `#[ignore]` llamado `draft_and_moe_share_the_tokenizer`: leer `tokenizer.ggml.tokens` de las cabeceras GGUF del 0.6B y del 30B y comprobar `assert_eq!` de las dos listas. Si falla, parar y avisar al usuario: el borrador no serviría.
- [ ] **Punto de control:** todo en verde y sin commit.

### Tarea 2: Cabeceras GGUF y piezas (`layout.rs`)

**Files:**
- Create: `crates/iamule-model/src/layout.rs`; exportar desde `lib.rs`
- Test: en el mismo fichero (`#[cfg(test)]`), con GGUF sintéticos escritos con `gguf_file::write`

**Interfaces que produce:**
```rust
pub enum PieceId { Ends, Trunk(u32), Expert { layer: u32, expert: u32 } }
impl PieceId { pub fn key(&self) -> String; pub fn parse(key: &str) -> Option<Self>; } // "ends", "t12", "x12.37"
pub struct ByteRange { pub file: u16, pub offset: u64, pub len: u64 }
pub struct TensorSlice { pub name: String, pub dtype: GgmlDType, pub dims: Vec<usize>, pub range: ByteRange }
pub struct Layout {
    pub files: Vec<u64>,          // tamaño de la cabecera de cada fichero (bytes antes de los datos)
    pub layers: u32,
    pub experts: u32,             // 0 en un modelo denso
    pub pieces: BTreeMap<PieceId, Vec<TensorSlice>>, // dims de una rebanada de experto = dims sin la dimensión exterior
}
impl Layout {
    pub fn from_headers(headers: &[gguf_file::Content]) -> Result<Self>;
    pub fn piece_bytes(&self, id: &PieceId) -> u64;
}
pub fn header_len(content: &gguf_file::Content) -> u64; // = content.tensor_data_offset
```

**Regla de clasificación** (la decisión central de la tarea):
- `blk.{L}.ffn_{gate,up,down}_exps.weight` → `Expert{L, e}` para cada `e` de la dimensión exterior. El tamaño de una rebanada es el del tensor dividido entre el número de expertos, y debe ser múltiplo del bloque de su tipo cuantizado; si no, error.
- `blk.{L}.*` → `Trunk(L)`.
- Todo lo demás → `Ends`.
- Un tensor de un fichero `k` lleva `file: k` y `offset = tensor_data_offset + info.offset + e × slice_bytes`.

- [ ] **Paso 1: tests que fallan.**
  - `classifies_by_tensor_name`: GGUF sintético de 2 capas con `token_embd.weight`, `output_norm.weight`, `blk.{0,1}.attn_q.weight` y `blk.{0,1}.ffn_{gate,up,down}_exps.weight` de 4 expertos en Q8_0. Asserts: `layers == 2`, `experts == 4`, 1 + 2 + 8 piezas, `Trunk(1)` contiene solo `blk.1.attn_q.weight`.
  - `an_expert_slice_holds_exactly_its_bytes`: leer los bytes de `Expert{1,2}` del fichero y comprobar que `qtensor_from_ggml(dtype, bytes, dims)` descuantiza igual que la rebanada 2 del tensor completo.
  - `a_dense_model_has_no_expert_pieces`: `experts == 0` y el `Trunk(L)` incluye `ffn_gate.weight`.
  - `split_files_keep_their_file_index`: el mismo modelo repartido en dos ficheros da el mismo conjunto de piezas, con `file` correcto.
- [ ] **Paso 2:** `cargo test --release -p iamule-model layout` → fallan porque el módulo no existe.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Paso 5:** test `#[ignore]` llamado `the_moe_model_has_48_layers_of_128_experts` contra `IAMULE_TEST_MOE`. Asserts: `layers == 48`, `experts == 128`, `piece_bytes(Expert{..})` entre 2 y 4 MB y suma de todas las piezas + cabecera == 18 556 685 824.
- [ ] **Punto de control.**

### Tarea 3: Manifiesto (`manifest.rs`, `iamule manifest`)

**Files:**
- Create: `crates/iamule/src/manifest.rs`, `crates/iamule/manifests/qwen3-30b-a3b-q4_k_m.json`, `crates/iamule/manifests/qwen3-4b-q4_k_m.json`
- Modify: `crates/iamule/src/main.rs` (subcomando oculto `Manifest`)

**Interfaces:**
- Consume: `Layout`, `PieceId` (Tarea 2).
- Produce:
```rust
#[derive(Serialize, Deserialize)]
pub struct Manifest { pub model: String, pub files: Vec<SourceFile>, pub pieces: Vec<PieceEntry> }
pub struct SourceFile { pub url: String, pub size: u64, pub sha256: String, pub header_len: u64, pub header_sha256: String }
pub struct PieceEntry { pub key: String, pub sha256: String, pub ranges: Vec<ByteRange> } // ByteRange serializable aquí
impl Manifest {
    pub fn builtin(model: ModelId) -> &'static Manifest;      // parseado una vez (OnceLock) desde include_str!
    pub fn piece(&self, id: &PieceId) -> Option<&PieceEntry>;
    pub fn verify(&self, id: &PieceId, bytes: &[u8]) -> Result<()>; // sha256 de la concatenación de rangos
    pub fn layout(&self, headers: &[Vec<u8>]) -> Result<Layout>;   // verifica header_sha256 y llama a Layout::from_headers
}
```
- `iamule manifest --model-id <id> <gguf>...`: lee los ficheros completos y escribe el JSON por stdout. Comprueba antes el SHA-256 completo de cada fichero contra `--sha256`.

- [ ] **Paso 1: tests que fallan.**
  - `verify_accepts_the_right_bytes_and_rejects_one_flipped_bit` (manifiesto de un GGUF sintético generado en el test).
  - `builtin_manifests_parse_and_cover_every_piece`: para los dos modelos, las claves de `pieces` coinciden exactamente con las de `Layout` y los rangos no se solapan.
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar `Manifest` y el subcomando.
- [ ] **Paso 4:** generar los dos JSON con el binario release a partir de `models/Qwen3-30B-A3B-Q4_K_M.gguf` y `models/Qwen3-4B-Q4_K_M.gguf`, y guardarlos en `crates/iamule/manifests/`.
- [ ] **Paso 5:** los tests pasan.
- [ ] **Punto de control.**

### Tarea 4: Almacén de piezas y descarga por rangos (`store.rs`)

**Files:**
- Create: `crates/iamule/src/store.rs`
- Modify: `crates/iamule/src/models.rs` (sacar `serve()` de los tests a un helper común que entienda `Range: bytes=a-b`)

**Interfaces:**
- Consume: `Manifest`, `PieceId`.
- Produce:
```rust
pub struct PieceStore { /* dir = models/<model>/pieces */ }
impl PieceStore {
    pub fn open(dir: PathBuf, manifest: &'static Manifest) -> Result<Self>;
    pub fn has(&self, id: &PieceId) -> bool;
    pub fn read(&self, id: &PieceId) -> Result<Vec<u8>>;          // verifica otra vez al leer
    pub fn fetch(&self, id: &PieceId) -> Result<()>;              // descarga por rangos, verifica y guarda de forma atómica
    pub fn headers(&self) -> Result<Vec<Vec<u8>>>;               // descarga y verifica las cabeceras (rango 0..header_len)
    pub fn disk_bytes(&self) -> u64;
    pub fn evict_until(&self, max_bytes: u64, keep: &BTreeSet<PieceId>) -> Result<()>; // borra primero las de acceso más antiguo
}
```
- Cada pieza es un fichero `<key>.bin`. Se escribe en `<key>.part` y se renombra solo tras verificarla. Un `.part` de un intento anterior se descarta (las piezas son pequeñas; no se reanuda dentro de una pieza).

- [ ] **Paso 1: tests que fallan.** Usan el servidor HTTP de prueba en loopback.
  - `fetches_a_piece_from_its_ranges`.
  - `a_corrupt_piece_is_discarded`: el servidor cambia un byte, y `fetch` da error sin dejar `<key>.bin`.
  - `refuses_a_server_that_ignores_range`: el servidor responde 200 con el cuerpo completo. Esperado: error **antes de leer el cuerpo**; el servidor de prueba cuenta los bytes enviados y deben ser menos de 64 KiB. *(Foco 1.)*
  - `an_interrupted_fetch_leaves_no_piece`: el servidor corta a la mitad; queda sin `<key>.bin`, y un segundo `fetch` la deja completa. *(Foco 2.)*
  - `eviction_keeps_the_pinned_pieces`.
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar con `ureq` y la cabecera `Range: bytes=a-b` (fin inclusivo), aceptando solo el estado 206.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Punto de control.**

### Tarea 5: La etapa carga desde `TensorSource` y la caché KV va por fuera

Es una refactorización **sin cambio de comportamiento** sobre el modelo denso: los tests con modelo real que ya existen son la red de seguridad.

**Files:**
- Create: `crates/iamule-model/src/source.rs`, `crates/iamule-model/src/kv.rs`
- Modify: `crates/iamule-model/src/qwen3.rs`, `lib.rs`; los llamantes en `crates/iamule/src/{stage,remote,client,bench,selftest}.rs`; `crates/iamule/src/store.rs` (implementación sobre el almacén)

**Interfaces:**
- Consume: `PieceStore`, `Manifest::layout` (Tareas 3 y 4).
- Produce:
```rust
pub trait ExpertCompute: Sync {
    /// Para la capa `layer`, la salida SwiGLU de cada experto pedido sobre sus filas, en el mismo orden.
    fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>>;
}
pub struct NoExperts;   impl ExpertCompute for NoExperts   // da error si se le llama

pub trait TensorSource {
    fn tensor(&mut self, name: &str) -> Result<QTensor>;                    // tensor completo
    fn expert(&mut self, name: &str, expert: u32) -> Result<QTensor>;       // rebanada de un *_exps
    fn metadata(&self) -> &HashMap<String, gguf_file::Value>;
}
pub struct GgufFile { /* reader + Content */ }   impl TensorSource for GgufFile
impl GgufFile { pub fn open(path: &Path) -> Result<Self>; }
// en crates/iamule/src/store.rs:
pub struct StoreSource<'a> { pub store: &'a PieceStore, pub layout: &'a Layout }   impl TensorSource for StoreSource<'_>
// busca la pieza que contiene el tensor (o la rebanada), la lee verificada y la convierte con qtensor_from_ggml

pub struct KvCache { /* Vec<Option<(Tensor, Tensor)>> por capa local */ }
impl KvCache { pub fn new(layers: usize) -> Self; pub fn len(&self) -> usize; pub fn bytes(&self) -> u64; pub fn truncate(&mut self, offset: usize) -> Result<()>; }

impl Qwen3Stage {
    pub fn load(source: &mut dyn TensorSource, spec: StageSpec, device: &Device) -> Result<Self>;
    pub fn forward(&self, hidden: &Tensor, offset: usize, cache: &mut KvCache, experts: &dyn ExpertCompute) -> Result<Tensor>;
    pub fn new_cache(&self) -> KvCache;
}
```
- `Qwen3Config` acepta `general.architecture` `qwen3` y `qwen3moe`. Con el prefijo de claves de la arquitectura lee además `expert_count` y `expert_used_count`.
- `ExpertCompute` se define aquí con una única implementación, `NoExperts`. La Tarea 6 añade los expertos.
- `impl GreedyLm for Qwen3Stage` guarda una `KvCache` interna propia (borrador y referencia local), así que su comportamiento no cambia.
- `warm_up` pasa a usar una `KvCache` temporal.

- [ ] **Paso 1:** adaptar los tests con modelo real existentes (`split_stages_match_the_whole_model`, `a_position_is_computed_the_same_however_tokens_are_batched`, `truncating_the_cache_equals_recomputing` y `warming_up_leaves_no_trace`) a la API nueva, sin tocar sus asserts.
- [ ] **Paso 2:** tests nuevos.
  - `two_caches_on_one_stage_do_not_interfere` (`#[ignore]`, 0.6B): intercalar llamadas de dos `KvCache` en la misma etapa da los mismos tokens que cada una por separado.
  - `store_source_loads_the_same_tensors_as_the_file` (`#[ignore]`, 4B): una etapa cargada desde un `PieceStore` lleno con las piezas del 4B (copiadas del fichero local, sin red) produce la misma salida bit a bit que la cargada con `GgufFile`.
- [ ] **Paso 3:** implementar y adaptar los llamantes. `stage.rs` usa de momento una sola `KvCache`; las sesiones llegan en la Tarea 8.
- [ ] **Paso 4:** `cargo test --release` y los `--ignored` con 4B (`IAMULE_TEST_MODEL=…Qwen3-4B…`) pasan. Esto tarda unos 5 minutos.
- [ ] **Punto de control.**

### Tarea 6: Bloque MoE con expertos sueltos (`moe.rs`)

**Files:**
- Create: `crates/iamule-model/src/moe.rs`
- Modify: `crates/iamule-model/src/qwen3.rs` (`enum Ffn { Dense(Mlp), Moe(MoeFfn) }` en `Block`)

**Interfaces:**
- Consume: `ExpertCompute`, `NoExperts`, `TensorSource::expert` (Tarea 5) y `Linear` (padding de Q6_K) de `qwen3.rs`, que pasa a ser `pub(crate)`.
- Produce:
```rust
pub struct Expert { gate: Linear, up: Linear, down: Linear }   impl Expert { pub fn forward(&self, rows: &Tensor) -> Result<Tensor>; }
pub struct ExpertBank { /* BTreeMap<(u32 layer, u32 expert), Expert> */ }
impl ExpertBank {
    pub fn load(source: &mut dyn TensorSource, pieces: impl IntoIterator<Item = (u32, u32)>, device: &Device) -> Result<Self>;
    pub fn has(&self, layer: u32, expert: u32) -> bool;
    pub fn compute(&self, layer: u32, work: Vec<(u32, Tensor)>) -> Result<Vec<Tensor>>;
    pub fn bytes(&self) -> u64;
}
pub struct StageSpec { pub layers: Range<usize>, pub embed: bool, pub head: bool, pub experts: Range<u32> } // `experts` de cada capa del tramo
```

**Algoritmo de `MoeFfn::forward(x, layer, local: &ExpertBank, remote: &dyn ExpertCompute)`.** Está fijado por el determinismo:
1. Logits del enrutador (`ffn_gate_inp`, descuantizado a f32) **fila a fila** cuando `rows ≤ ROWWISE_MAX`, igual que la atención. Luego softmax, top-8 y renormalización (`norm_topk_prob = true` en Qwen3-MoE).
2. Agrupar las filas por experto, conservando el orden de las filas.
3. Calcular los expertos locales con `local` y pedir los demás en **una sola** llamada a `remote.compute`.
4. Para cada fila: `y = Σ peso·salida`, sumando en **orden creciente de id de experto**.
5. `Expert::forward` usa `Linear`, que duplica una fila suelta en Q6_K. El resultado de una fila no puede depender de cuántas filas le lleguen al experto.

- [ ] **Paso 1: tests que fallan** (`#[ignore]`, `IAMULE_TEST_MOE`).
  - `moe_stage_matches_candle_reference`: 16 tokens greedy con `Qwen3Stage` completo (todos los expertos locales) == `candle_transformers::models::quantized_qwen3_moe::ModelWeights` sobre el mismo prompt.
  - `an_expert_gives_a_row_the_same_bits_alone_or_in_a_batch`: filas 1, 3 y 7 de un lote de 8 frente a cada una sola, `to_vec1::<f32>()` igual.
  - `experts_split_between_local_and_remote_give_the_same_bits`: etapa con expertos `0..64` + un `ExpertBank` `64..128` como `ExpertCompute` frente a la etapa con `0..128`; la salida de `forward` es idéntica.
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** los tests pasan, y también los de la Tarea 5 con el 4B.
- [ ] **Punto de control.**

### Tarea 7: Red: tenencias, expertos y etapa 0.2.0

**Files:**
- Create: `crates/iamule-net/src/holdings.rs`, `crates/iamule-net/src/experts.rs`
- Delete: `crates/iamule-net/src/info.rs` (con `Serving`)
- Modify: `crates/iamule-net/src/lib.rs`, `protocol.rs`

**Interfaces que produce:**
```rust
pub struct Tramo { pub layers: Range<u32>, pub trunk: bool, pub experts: Range<u32> } // experts vacío en un modelo denso
pub struct Holdings { pub model: String, pub tramos: Vec<Tramo> }
impl Holdings { pub fn encode(&self) -> String; pub fn decode(s: &str) -> Option<Self>; } // "Qwen3-30B-A3B-Q4_K_M:t0..12x0..128;h12..24x64..128"
pub struct ExpertRequest { pub model: String, pub layer: u32, pub work: Vec<(u32, Activations)> }
pub type ExpertResponse = Result<Vec<Activations>, String>;
pub const CACHE_LOST: &str = "cache-lost";   // prefijo del error de etapa cuando falta la caché de la sesión

NodeConfig { /* ... */ pub holdings: Option<Holdings> }       // sustituye a `serving`
NetEvent::PeerInfo { peer, holdings: Option<Holdings>, addrs } // llega al conectar y en cada cambio
NetEvent::ExpertRequest { peer, request: ExpertRequest, reply: oneshot::Sender<ExpertResponse> }
impl NodeHandle {
    pub async fn experts(&self, peer: PeerId, request: ExpertRequest) -> Result<Vec<Activations>>;
    pub fn announce(&self, holdings: Option<Holdings>);   // guarda y empuja a todos los peers conectados
}
```
- Las tenencias viajan por `/iamule/holdings/0.1.0` (`request_response`). Al conectarse un peer se le envían; en cada `announce`, a todos. Identify sigue sirviendo para reconocer a un nodo IAMule (`agent_version` = `iamule/<versión>`, sin tenencias).

- [ ] **Paso 1: tests que fallan.**
  - `holdings_roundtrip` (incluye denso, ayudante y varios tramos), `garbage_is_not_holdings`.
  - `expert_codec_roundtrip`.
  - `two_nodes_exchange_holdings_and_updates`: dos nodos en loopback. B ve las tenencias de A al conectar, y tras `announce` ve las nuevas.
  - `an_expert_request_reaches_the_other_node`.
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar. Ajustar `peers.rs` (`PeerEntry.holdings`) y `status` (`describe` muestra los tramos) para que el binario compile.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Punto de control.**

### Tarea 8: Nodo con varias sesiones (`node.rs`)

**Files:**
- Create: `crates/iamule/src/node.rs` (absorbe el bucle de `stage.rs`; `to_activations` y `to_tensor` se quedan donde estén accesibles)
- Modify: `crates/iamule/src/main.rs` (`serve` llama a `node::run`)

**Interfaces:**
- Consume: `Qwen3Stage::forward`, `KvCache`, `ExpertBank`, `NetEvent::{StageRequest, ExpertRequest}` y `CACHE_LOST`.
- Produce:
```rust
pub struct Sessions { /* HashMap<(PeerId, u64), (KvCache, Instant)> */ }
impl Sessions {
    pub fn get(&mut self, key: (PeerId, u64), offset: usize, fresh: impl FnOnce() -> KvCache) -> Result<&mut KvCache, String>; // offset > len → Err(CACHE_LOST…)
    pub fn expire(&mut self, now: Instant, ttl: Duration);
    pub fn drop_idlest(&mut self) -> Option<u64>;   // bytes liberados
    pub fn bytes(&self) -> u64;
}
```
- Las peticiones de etapa se atienden de una en una, en orden de llegada. Las de expertos también pasan por la misma cola.
- Desaparecen `admit`, `SESSION_IDLE`, `BUSY_RETRIES` y `BUSY_WAIT`.

- [ ] **Paso 1: tests que fallan** (unitarios con `KvCache` vacías).
  - `a_new_session_must_start_at_zero`: el error empieza por `cache-lost`.
  - `sessions_are_independent`.
  - `idle_sessions_expire_after_the_ttl`.
  - `drop_idlest_frees_the_oldest`.
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar `Sessions` y `node::run`, y en `serve` las opciones de reparto manual: `--layers a..b`, `--experts a..b` y `--helper` (solo expertos, sin tronco). Sin tenencias automáticas todavía: el nodo sirve lo que digan esas opciones, o todo el modelo si no se pasan.
- [ ] **Paso 4:** test `#[ignore]` llamado `two_clients_interleave_on_one_node` (0.6B, dos nodos en loopback): dos `RemoteTarget` con sesiones distintas generan en paralelo y cada uno obtiene los tokens que daría solo.
- [ ] **Paso 5:** todo en verde.
- [ ] **Punto de control.**

### Tarea 9: El tronco pide expertos a ayudantes

**Files:**
- Modify: `crates/iamule/src/node.rs`

**Interfaces:**
- Consume: `ExpertCompute`, `NodeHandle::experts`, la `PeerTable` con tenencias.
- Produce: `struct RemoteExperts { node: NodeHandle, peers: Arc<Mutex<PeerTable>>, rt: tokio::runtime::Handle, model: String }`, que implementa `ExpertCompute`.
  - Para cada experto elige el ayudante más cercano por RTT que lo anuncie.
  - Agrupa por ayudante y lanza las peticiones en paralelo con `rt.block_on(join_all)`. Se ejecuta dentro de `spawn_blocking`, donde está permitido.
  - Si un experto no lo tiene nadie o un ayudante falla, devuelve un error que empieza por `CACHE_LOST`. El tronco descarta entonces la caché de esa sesión y el cliente reconstruye (Tarea 12).
- El nodo atiende `ExpertRequest` con su `ExpertBank`. Si el modelo no coincide o no tiene algún experto, devuelve un error.

- [ ] **Paso 1: test que falla** (`#[ignore]`, `IAMULE_TEST_MOE`, en loopback), `trunk_with_a_helper_answers_like_one_node`:
  - nodo T: `--layers 0..48 --experts 0..64`;
  - nodo H: `--helper --layers 0..48 --experts 64..128`;
  - nodo de referencia R con todo.

  Esperado: 12 tokens greedy por T(+H) idénticos a los de R.
- [ ] **Paso 2:** test `a_vanished_helper_fails_the_call_with_cache_lost`: se para H a mitad de la generación. *(Foco 5, lado del nodo.)*
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Punto de control.**

### Tarea 10: Qué coger y qué soltar (`choose.rs`)

**Files:**
- Create: `crates/iamule/src/choose.rs`

**Interfaces:**
- Consume: `Holdings`/`Tramo`, `Layout::piece_bytes`, `PeerId`.
- Produce:
```rust
pub struct Coverage { /* veces que la red cubre cada PieceId, sin contar este nodo */ }
impl Coverage { pub fn from_network<'a>(layout: &Layout, others: impl Iterator<Item = &'a Holdings>) -> Self; }
pub fn choose(layout: &Layout, coverage: &Coverage, mine: &Holdings, budget: u64, me: PeerId, rivals: &[(PeerId, Holdings)]) -> Holdings;
pub fn shed(layout: &Layout, coverage: &Coverage, mine: &Holdings, budget: u64) -> Holdings;
```
- **`choose`**, reglas en orden (diseño 5.3):
  1. completar capas sin cubrir, enteras (tronco con todos sus expertos) y contiguas, empezando donde acaba la cobertura;
  2. si no cabe ni una capa entera, hacerse ayudante con los expertos que falten de un tramo cuyo tronco ya tenga otro, en un rango contiguo de expertos;
  3. con todo cubierto, duplicar lo menos replicado.

  El resultado sigue siendo como mucho **un tramo con tronco** más tramos de ayudante. No supera `budget`, y `ends` nunca cuenta (es del cliente).
- **Desempate:** si un rival con tenencias recién anunciadas cubre lo mismo que este nodo iba a coger, cede el de `PeerId` mayor y elige otra cosa.
- **`shed`**, orden (diseño 5.6): piezas más replicadas → piezas de ayudante → troncos de los extremos del tramo, hasta quedar en `budget`. Nunca se queda en «no soltar» por ser el único que la tiene.

- [ ] **Paso 1: tests que fallan.**
  - `covers_before_duplicating`.
  - `prefers_whole_contiguous_layers`: con presupuesto para 12 capas, un nodo solo coge `0..12`, y otro con `0..12` cubierto coge `12..24`.
  - `becomes_a_helper_when_no_layer_fits`.
  - `simultaneous_rivals_do_not_pick_the_same_pieces`. *(Foco 3.)*
  - `never_exceeds_the_budget`: propiedad sobre 200 redes aleatorias con semilla fija.
  - `shed_drops_replicated_first_and_keeps_the_tramo_contiguous`.
  - `shed_drops_even_the_only_copy`.
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Punto de control.**

### Tarea 11: Memoria en vivo (`memory.rs` + bucle del nodo)

**Files:**
- Create: `crates/iamule/src/memory.rs`
- Modify: `crates/iamule/src/node.rs`

**Interfaces que produce:**
```rust
pub fn free_ram() -> Result<u64>;   // Windows: GlobalMemoryStatusEx.ullAvailPhys (extern "system", como power.rs); otros: MemAvailable de /proc/meminfo
pub fn free_disk(dir: &Path) -> Result<u64>;
pub fn target(free: u64, own: u64) -> u64;   // 0,7 × (free + own); si existe IAMULE_BUDGET_BYTES (solo pruebas), devuelve ese valor
pub struct Hysteresis { /* desde cuándo dura la desviación */ }
pub enum Adjust { Hold, Grow(u64), Shrink(u64) }   // bytes objetivo
impl Hysteresis { pub fn new() -> Self; pub fn sample(&mut self, now: Instant, free: u64, own: u64) -> Adjust; } // 10 % durante 30 s
```
- Bucle del nodo: cada 5 s, `sample`.
  - **Shrink:** suelta primero `Sessions::drop_idlest` hasta llegar al objetivo; si no basta, aplica `choose::shed` y libera las piezas, que siguen en el disco. Después hace `announce`.
  - **Grow:** aplica `choose::choose`, y luego `fetch` y carga de lo que falte (la descarga en una tarea aparte; la carga entra por la cola del nodo). Después `announce`, y por último `evict_until` con el presupuesto de disco.
  - Arranque: espera 2–5 s, una cantidad aleatoria, y luego elige como en Grow.

- [ ] **Paso 1: tests que fallan.**
  - `target_leaves_30_percent_of_free_plus_own`.
  - `small_wobbles_do_not_trigger`.
  - `a_sustained_drop_shrinks_after_30_seconds`, con tiempos inyectados. *(Foco 4.)*
  - `a_sustained_rise_grows_after_30_seconds`.
  - En `node.rs`: `shrinking_drops_idle_caches_before_pieces`, con el ajuste del nodo separado en una función pura sobre `Sessions` y `Holdings`.
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Paso 5:** prueba manual en esta máquina. Con un nodo en marcha (`RUST_LOG=info`), abrir algo que consuma unos 4 GB, por ejemplo `python -c "x=bytearray(4<<30); input()"`. En menos de 40 s debe aparecer el log de encoger y el anuncio. Al cerrarlo, debe volver a crecer.
- [ ] **Punto de control.**

### Tarea 12: Cliente: cadena por tenencias, espera y reconstrucción

**Files:**
- Modify: `crates/iamule/src/{client,remote,models,main,ask,api,selftest,bench}.rs`

**Interfaces:**
- Consume: `Holdings`, `CACHE_LOST`, `Manifest`, `PieceStore`, `Qwen3Stage::load` con `ends`.
- Produce:
```rust
pub enum ModelId { Qwen3_30bA3b, Qwen3_4b }        // models.rs; default Qwen3_30bA3b; nombres CLI "qwen3-30b-a3b", "qwen3-4b"
pub fn choose_chain<'a>(peers: impl Iterator<Item = (&'a PeerId, &'a PeerEntry)>, model: &str, layers: u32, experts: u32) -> Result<Vec<(PeerId, Tramo)>, Missing>;
pub struct Missing { pub layers: Vec<u32>, pub experts: Vec<(u32, u32)> } // Display legible para el error al usuario
// RemoteTarget guarda `calls: Vec<(usize /*offset*/, Vec<u32> /*tokens*/)>` desde la última llamada con offset 0
```
- **Elección de cadena:** tramos con tronco que cubran `0..layers` de forma exacta, como hoy. Además, para cada capa, la unión de los expertos del tronco y de los ayudantes debe cubrir `0..experts`.
- **Espera:** si falta algo, `wait_for_chain` reintenta hasta `COVERAGE_WAIT`. Pasado ese tiempo, el error dice qué falta (`Missing`).
- **Reconstrucción:** si una llamada falla con `CACHE_LOST` o por un error de red, se vuelve a elegir la cadena (con espera), se **repiten en orden todas las `calls` registradas** con la misma división en lotes y después se repite la llamada fallida. Repetir los mismos lotes es lo que mantiene la salida idéntica bit a bit (lección del fallo del 2026-11-10). Como mucho 3 reconstrucciones por llamada.
- **`ends` cuantizados:** la tabla de tokens se queda como `QTensor`; `embed` descuantiza solo las filas pedidas. Las piezas `ends` vienen del `PieceStore` del cliente.
- **CLI:**
  - global `--model-id`;
  - las opciones manuales de `serve` de la Tarea 8 desactivan el reparto automático; sin ellas, el nodo elige solo (Tareas 10 y 11);
  - `--model` (ruta) se queda para `bench`.
- **`iamule test`:** si el modelo no cabe en el presupuesto local, se salta la medición local y lo dice en el informe; mide la red en los modos plain, speculative y pipelined, como hoy.
- **API:** si la cadena se rompe en streaming y no se recupera, se envía un evento de error y `[DONE]`, como hoy.

- [ ] **Paso 1: tests que fallan.**
  - `chain_needs_every_expert_of_every_layer` y `missing_lists_what_is_absent`.
  - `replaying_the_calls_rebuilds_the_same_tokens`: con `ToyLm` de `generate.rs` envuelto en un target que falla una vez con `cache-lost` a mitad, el resultado es igual al de una ejecución sin fallo. *(Foco 5, lado del cliente.)*
  - `gives_up_after_three_rebuilds`.
  - `ends_embed_rows_match_the_dequantized_table` (`#[ignore]`, 4B).
- [ ] **Paso 2:** comprobar que fallan.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Paso 5:** prueba de extremo a extremo en esta máquina, con nodos en loopback e identidades temporales (`--identity`, `--no-mdns`): tres nodos automáticos con `IAMULE_BUDGET_BYTES` de unos 7 GB cada uno (Tarea 11) se reparten el 30B, y `ask "¿Capital de España?"` responde.
- [ ] **Punto de control.**

### Tarea 13: Prueba en seco con GLM-5.3

**Files:**
- Test: `crates/iamule-model/src/layout.rs` (test `#[ignore = "network"]`)

- [ ] **Paso 1:** localizar con la API de Hugging Face (`/api/models/<repo>/tree/main`) un GGUF público de GLM-5.3 repartido en varios ficheros, por ejemplo de `unsloth/GLM-5.3-GGUF`, y anotar en el test las URLs de todos los trozos de una cuantización.
- [ ] **Paso 2:** test `glm_5_3_headers_describe_as_pieces`. Descarga por rangos solo la cabecera de cada trozo, ampliando de 16 MB en 16 MB hasta que `gguf_file::Content::read` la acepte, y comprueba con `Layout::from_headers`:
  - `layers == 78` (más la capa MTP si el GGUF la incluye; anotar cuál de los dos casos);
  - `experts == 256`;
  - las capas 0–2 sin piezas de experto;
  - cada `Trunk(L)` de una capa MoE contiene `ffn_gate_inp`, el sesgo del enrutador y `*_shexp`;
  - ningún tensor queda sin clasificar;
  - los rangos de un mismo fichero no se solapan.
- [ ] **Paso 3:** si algo no encaja, apuntarlo en el diseño, sección 8 nueva, «Lo que GLM pide además», y avisar al usuario. Arreglar la clasificación solo si el cambio es general y no rompe los tests de la Tarea 2.
- [ ] **Punto de control.**

### Tarea 14: Documentación, zip y validación en la oficina

**Files:**
- Modify: `README.md`, `HANDOFF.md`, `dist/iamule-test-win64/LEEME.md`, `dist/iamule-test-win64/*.bat`

- [ ] **Paso 1:** README. Describir piezas, tenencias, presupuesto y CLI nueva; en el roadmap, marcar el MoE repartido y señalar GLM como siguiente.
- [ ] **Paso 2:** LEEME. Cambiar los requisitos: ya no hace falta descargar 2,3 GB; cada nodo baja solo su parte, según la RAM libre. Avisar de que el PC tiene que estar en la misma red que los demás.
- [ ] **Paso 3:** recompilar, copiar `iamule.exe` y regenerar `dist/iamule-test-win64.zip`.
- [ ] **Paso 4:** lista para la oficina en `HANDOFF.md`, con los criterios 3 y 5 del diseño:
  - 3 o más nodos se reparten solos;
  - `ask` y `api` responden;
  - dos testers a la vez;
  - modo forzado (`--helper`/`--experts`) con el mismo texto;
  - un programa pesado hace encoger al nodo y la red se recupera;
  - comparar las respuestas entre AMD e Intel y apuntar si coinciden.
- [ ] **Punto de control:** avisar al usuario de que está listo para commitear y para la prueba en la oficina.
