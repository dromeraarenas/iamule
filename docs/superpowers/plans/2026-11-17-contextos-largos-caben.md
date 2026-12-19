# Plan de implementación: que quepan los contextos largos

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Objetivo:** una conversación puede llegar al contexto que admite el modelo, no a 8192 tokens: con Qwen3-2507, 262.144. El tope sale del GGUF y se dice antes de mandar nada. La caché ocupa la mitad (f16) y crece sin copiarse entera en cada llamada. La atención no construye la matriz N×N, y la prefill larga va por trozos encadenados por la cadena.

**Arquitectura:**
- `iamule-model`:
  - `Qwen3Config` lee `context_length` y el escalado de RoPE;
  - la rotación se calcula para las posiciones de cada llamada, sin tabla fija;
  - `KvCache` guarda f16 en búferes que crecen por duplicación;
  - la atención agrupa las cabezas (GQA) sin `repeat_kv` y, para más de 16 filas, recorre las claves por bloques con softmax en línea.
- `iamule`:
  - `RemoteTarget` parte una llamada larga en trozos y los encadena por la cadena: mientras el salto 2 procesa el trozo k, el salto 1 ya procesa el k+1;
  - el cliente conoce el tope del modelo;
  - la API responde con el error estándar de OpenAI (`context_length_exceeded`);
  - dos modelos nuevos, `qwen3-4b-2507` y `qwen3-30b-a3b-2507`, con su manifiesto y su formato de chat.

**Stack:** Rust 2024, candle (CPU y CUDA), tokio, axum. Sin dependencias nuevas.

**Diseño:** `docs/superpowers/specs/2026-11-16-contextos-largos-design.md`, secciones **5.1** (salvo el cupo y la memoria de la cadena, que son del plan 3) y **5.2**, y los modelos Qwen3-2507 de la sección 3. Quien ejecute el plan lee los dos.

**Fuera de este plan** (plan 3): reserva de memoria de caché en los nodos, control de entrada, cupo por usuario y la parte de `status` del nodo. Hasta entonces una conversación larga puede quedarse sin memoria en un nodo: el nodo encoge como hoy y la vuelta se recalcula.

## Restricciones globales

- **No hacer `git commit` ni `git push`** sin que el usuario lo pida. Sin atribución a Claude ni a una IA. Cada tarea termina en un punto de control en verde.
- **Antes de cerrar una tarea**, en la raíz del repositorio, todo esto tiene que pasar:
  - `cargo test --release -- --skip models::tests`;
  - `cargo clippy --all-targets --release`, sin avisos;
  - `cargo fmt --check`.
- **Al terminar el plan** (regla de `CLAUDE.md`): SOLID práctico, `/simplify` y revisión final.
- **Antiobjetivo 1:** con llamadas de 16 filas o menos (`ROWWISE_MAX`), una posición da los mismos bits se trocee como se trocee. Guardar la caché en f16 no lo rompe, porque la conversión es elemento a elemento; la nueva atención de filas sueltas tiene que seguir dándolo. Las llamadas de más de 16 filas no se comparan bit a bit, como hoy.
- **Protocolo de cable sin cambios** (`StageRequest` igual): `NETWORK_VERSION` no se toca. Pero los nodos con la caché en f16 dan bits distintos a los de antes, así que todos los nodos de una prueba deben usar la misma versión (como ya pasa).
- **Valores fijados por este plan** (el diseño los deja a quien lo construya, sección 7):
  - caché en **f16**; 8 bits queda fuera;
  - `KEY_BLOCK = 1024` claves por bloque de atención;
  - `CHUNK = 512` filas por trozo de prefill entre nodos.
- **Escalado de RoPE:** sin escalado, el tope es `context_length`. Con `rope.scaling.type = yarn`, este plan no estira el contexto: usa `rope.scaling.original_context_length` como tope y lo dice en el log. YaRN de verdad queda fuera (el usuario eligió añadir Qwen3-2507 en vez de estirar los modelos actuales).
- **Origen de los modelos 2507:** Qwen no publica GGUF de 2507. Se usan los de `unsloth` (Apache-2.0), fijados por tamaño y SHA-256 como todos:
  - `https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`: 2.497.281.120 bytes, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`;
  - `https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`: 18.556.686.752 bytes, SHA-256 `6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0`.
- **Trampas de este PC:** PowerShell 5.1 no admite `&&`; con un nodo abierto, Windows bloquea `target\release\iamule.exe`; nunca `taskkill /IM iamule.exe`.

## Foco de revisión

1. **Un prompt justo en el tope, o uno por encima.** Si cabe con al menos un token de respuesta, se responde. Si no, sale el error claro antes de mandar nada a la red (Tarea 6).
2. **La cadena se rompe en mitad de una prefill troceada.** La llamada entera se repite, troceada igual, y da las mismas predicciones (Tarea 5).
3. **Una posición más allá de lo que admite el borrador** (Qwen3-0.6B: 40.960). La rotación sin tabla no falla. El borrador acierta menos, pero la salida la decide el destino (Tarea 2).
4. **La caché de una conversación crece y luego se recorta** (regenerar o editar). Crecer, recortar y volver a crecer conserva lo que tenía, sin copiar la caché entera en cada token (Tarea 3).
5. **Un modelo cuyo GGUF pide YaRN.** No estira el contexto ni rompe: el tope es el original y el log lo dice (Tarea 1).

---

## Estructura de ficheros

| Fichero | Qué cambia |
|---|---|
| `crates/iamule-model/src/qwen3.rs` | `Qwen3Config::max_positions`; `Rope` en vez del `RotaryEmbedding` de candle; la atención usa `attend`; desaparece `MAX_POSITIONS` |
| `crates/iamule-model/src/rope.rs` (nuevo) | rotación calculada por llamada |
| `crates/iamule-model/src/attention.rs` (nuevo) | `attend`: GQA sin `repeat_kv`, filas sueltas y bloques con softmax en línea |
| `crates/iamule-model/src/kv.rs` | `LayerKv` f16 con capacidad que se duplica |
| `crates/iamule-model/src/testing.rs` | el modelo diminuto declara `context_length` |
| `crates/iamule/src/remote.rs` | `CHUNK`, trozos encadenados en `RemoteTarget::argmax` |
| `crates/iamule/src/client.rs` | contexto del modelo; `ContextExceeded`; formato de chat por modelo |
| `crates/iamule/src/api.rs` | error `context_length_exceeded` |
| `crates/iamule/src/models.rs`, `manifest.rs`, `manifests/*.json` | modelos `qwen3-4b-2507` y `qwen3-30b-a3b-2507` |
| `README.md`, `HANDOFF.md` | topes de contexto, modelos nuevos, cifras |

---

### Tarea 1: el tope de contexto sale del GGUF

**Ficheros:** `crates/iamule-model/src/qwen3.rs`, `crates/iamule-model/src/testing.rs`, `crates/iamule-model/src/lib.rs`, `crates/iamule/src/client.rs`

**Interfaces:**
- Produce:
  - `Qwen3Config` con campo privado `max_positions: usize` y `pub fn max_positions(&self) -> usize`;
  - se lee de `{arch}.context_length`; si `{arch}.rope.scaling.type` es `yarn`, de `{arch}.rope.scaling.original_context_length`, con un `tracing::info!` que lo dice; sin `context_length`, error;
  - desaparece `pub const MAX_POSITIONS` y su export; `ChatClient.context` pasa a ser `target_config.max_positions()`.

- [ ] **Paso 1: tests que fallan** (en `qwen3.rs`, sobre los metadatos del modelo diminuto, que pasa a declarar `context_length = 4096`)

```rust
#[test]
fn the_context_comes_from_the_gguf() {
    let config = Qwen3Config::from_metadata(&tiny_metadata()).unwrap();
    assert_eq!(config.max_positions(), 4096);
}

#[test]
fn a_yarn_model_keeps_its_original_context() {
    // tiny_metadata + rope.scaling.type = "yarn", factor 4, original_context_length 1024
    assert_eq!(config.max_positions(), 1024);
}

#[test]
fn a_model_without_a_context_length_is_refused() { /* sin la clave → Err que la nombra */ }
```

- [ ] **Paso 2: comprobar que fallan**

Ejecuta `cargo test --release -p iamule-model context`
Esperado: no compila (`max_positions` no existe).

- [ ] **Paso 3: implementar; quitar `MAX_POSITIONS`.** La tabla de RoPE de candle sigue dimensionándose con `max_positions` hasta la Tarea 2.

- [ ] **Paso 4: comprobar que pasan**

Ejecuta `cargo test --release -- --skip models::tests`
Esperado: PASS.

---

### Tarea 2: la rotación se calcula para cada llamada

**Ficheros:** crear `crates/iamule-model/src/rope.rs`; modificar `qwen3.rs`

**Interfaces:**
- Produce:
  - `pub(crate) struct Rope` con `pub(crate) fn new(head_dim: usize, theta: f64, device: &Device) -> Result<Self>`;
  - `pub(crate) fn apply(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)>`, con la misma firma de uso que `RotaryEmbedding::apply`.
- Calcula `cos` y `sin` solo para las posiciones `offset..offset + l`, con las mismas operaciones y en el mismo orden que `candle_transformers::models::quantized_qwen3::RotaryEmbedding::new`: `inv_freq` en f32, posiciones en f32, producto exterior, `cos`/`sin`. Así da los mismos bits sin tabla, y ninguna posición queda fuera.

- [ ] **Paso 1: tests que fallan** (en `rope.rs`)

```rust
#[test]
fn rope_gives_the_bits_of_candles_table() {
    // q, k aleatorios (1, 4, 7, 128); offsets 0, 1, 5000 contra RotaryEmbedding::new(F32, 128, 8192, 1e6)
    assert_eq!(bits(&ours.0), bits(&theirs.0));
    assert_eq!(bits(&ours.1), bits(&theirs.1));
}

#[test]
fn rope_goes_past_any_table() {
    let (q, k) = rope.apply(&q, &k, 300_000).unwrap();
    assert!(all_finite(&q) && all_finite(&k));
}
```

- [ ] **Paso 2: comprobar que fallan** con `cargo test --release -p iamule-model rope_`. Esperado: no compila.
- [ ] **Paso 3: implementar `Rope` y usarlo en `Attention`**, en lugar de `Arc<RotaryEmbedding>`.
- [ ] **Paso 4: comprobar que pasan** con `cargo test --release -- --skip models::tests`. Esperado: PASS, también los tests de bits que ya había, como `a_stage_runs_some_of_its_layers` y los de `node.rs`.

---

### Tarea 3: caché f16 que crece sin copiarse en cada llamada

**Ficheros:** `crates/iamule-model/src/kv.rs`; en `qwen3.rs`, la parte de la atención que guarda y lee la caché

**Interfaces:**
- Produce:
  - `pub(crate) struct LayerKv { k: Tensor, v: Tensor, len: usize }`: búferes f16 de forma `(batch, kv_heads, capacity, head_dim)`. `KvCache.layers: Vec<Option<LayerKv>>`.
  - `impl LayerKv`:
    - `fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<()>`: recibe f32, convierte a f16 y escribe con `slice_set`; si no cabe, crea búferes del doble (o lo justo, si es más) y copia una vez;
    - `fn keys_values(&self) -> Result<(Tensor, Tensor)>`: las `len` posiciones en f32;
    - `fn truncate(&mut self, offset: usize)`: solo cambia `len`.
  - `truncate_layer`, `cached_len`, `KvCache::{len, truncate, reaches}` mantienen su comportamiento. `KvCache::bytes` cuenta la **capacidad** reservada, que es la memoria que ocupa de verdad.
  - Capacidad inicial: lo que llega en la primera llamada, redondeado hacia arriba a 256 posiciones.

- [ ] **Paso 1: tests que fallan** (en `kv.rs`)

```rust
#[test]
fn a_layer_grows_by_doubling_and_keeps_what_it_held() {
    // append 300 posiciones, luego 1 a 1 hasta 600: los valores leídos (f32) son los escritos redondeados a f16,
    // y la capacidad pasa por pocas duplicaciones (cuenta de reservas ≤ 3)
}

#[test]
fn truncating_then_growing_again_overwrites_the_tail() {
    // append 10, truncate(6), append 3 → len 9, posiciones 6..9 son las nuevas
}

#[test]
fn bytes_count_the_reserved_f16_buffers() {
    // tras append de 300 en (1, 2, _, 4): bytes == 2 (k y v) * 2 heads * 512 cap * 4 * 2 bytes
}
```

El test que ya había (`a_cache_counts_and_truncates_its_positions`) se adapta a `LayerKv`, con las mismas comprobaciones de longitud y recorte.

- [ ] **Paso 2: comprobar que fallan** con `cargo test --release -p iamule-model kv::`. Esperado: no compila.
- [ ] **Paso 3: implementar y usarlo desde `Attention::forward`**, en lugar de `Tensor::cat`.
- [ ] **Paso 4: comprobar que pasan** con `cargo test --release -- --skip models::tests`. Esperado: PASS. Los tests de bits entre troceos siguen pasando porque la conversión es elemento a elemento.

---

### Tarea 4: atención sin `repeat_kv` y por bloques

**Ficheros:** crear `crates/iamule-model/src/attention.rs`; modificar `qwen3.rs` (la atención llama a `attend`)

**Interfaces:**
- Produce `pub(crate) fn attend(q: &Tensor, k: &Tensor, v: &Tensor, offset: usize, scale: f64) -> Result<Tensor>`:
  - `q`: `(b, heads, l, d)`; `k` y `v`: `(b, kv_heads, offset + l, d)`, todo f32;
  - devuelve `(b, heads, l, d)`;
  - nunca repite `k`/`v` por grupo: agrupa `q` como `(b, kv_heads, groups·filas, d)`.
- Con `l <= ROWWISE_MAX`: posición a posición contra exactamente sus `offset + i + 1` claves, como hoy, para conservar el antiobjetivo 1.
- Con `l > ROWWISE_MAX`: recorre las claves en bloques de `KEY_BLOCK = 1024` con softmax en línea (máximo, suma y acumulado por fila). La máscara causal solo se aplica en los bloques que tocan las posiciones nuevas. Ningún tensor intermedio pasa de `heads × l × KEY_BLOCK`.
- Desaparecen `causal_mask` y el uso de `repeat_kv`.

- [ ] **Paso 1: tests que fallan** (en `attention.rs`, con tensores aleatorios y una referencia ingenua escrita en el test: `repeat_kv` + matriz completa + máscara + softmax)

```rust
#[test]
fn blocks_give_what_the_whole_matrix_gives() {
    // heads 8, kv_heads 2, d 16; casos (offset, l) = (0, 40), (3000, 40), (0, 2500), (1500, 700)
    assert!(max_abs_diff(&attend(...), &naive(...)) < 1e-5);
}

#[test]
fn single_rows_give_what_the_whole_matrix_gives() {
    // l = 1 y l = 16 con offset 2000: igual que la ingenua con tolerancia 1e-5
}

#[test]
fn a_row_is_the_same_alone_or_in_a_short_batch() {
    // la fila i de attend(q[0..16]) == attend(q[i..i+1], offset + i) bit a bit
}
```

- [ ] **Paso 2: comprobar que fallan** con `cargo test --release -p iamule-model attention::`. Esperado: no compila.
- [ ] **Paso 3: implementar `attend` y usarlo en `Attention::forward`**
- [ ] **Paso 4: comprobar que pasan**

Ejecuta `cargo test --release -- --skip models::tests`
Esperado: PASS. Además, con el modelo real:
```
IAMULE_TEST_MODEL=models/Qwen3-4B-Q4_K_M.gguf cargo test --release -p iamule-model -- --ignored
```
Los tests de bits entre troceos (`a_position_is_computed_the_same_however_tokens_are_batched`, `warming_up_leaves_no_trace`) siguen pasando. Si uno de referencia contra candle (`candle_reference`) se pasa de su tolerancia por la caché f16, se ajusta la tolerancia y se deja escrito por qué.

---

### Tarea 5: la prefill larga va por trozos encadenados

**Ficheros:** `crates/iamule/src/remote.rs`; tests de extremo a extremo en `crates/iamule/src/node.rs`

**Interfaces:**
- Produce:
  - `pub const CHUNK: usize = 512;`
  - `fn waves(chunks: usize, hops: usize) -> Vec<Vec<(usize, usize)>>`: en la ola `w`, el salto `h` procesa el trozo `w - h`, si existe. Cada par es `(hop, chunk)`.
  - `RemoteTarget::argmax` con más de `CHUNK` tokens:
    - embebe todo una vez y lo parte en trozos de `CHUNK` filas;
    - recorre las olas, mandando a la vez (`join_all`) las peticiones de cada ola;
    - aplica la cabeza a cada trozo al salir del último salto;
    - devuelve las predicciones en orden.
  - Con `CHUNK` tokens o menos, igual que hoy.
- Cada trozo lleva su propio `offset` (`offset + i·CHUNK`). Un salto recibe el trozo k+1 solo después de responder el k, porque las olas lo ordenan.

- [ ] **Paso 1: tests que fallan**

```rust
#[test]
fn waves_keep_every_hop_in_order_and_busy() {
    assert_eq!(waves(3, 2), vec![vec![(0, 0)], vec![(0, 1), (1, 0)], vec![(0, 2), (1, 1)], vec![(1, 2)]]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_prompt_crosses_the_chain_in_chunks() {
    // Dos nodos Running del modelo diminuto (capas 0..1 y 1..2), prompt del tamaño máximo del modelo de prueba
    // menos uno (4095 tokens, cada uno < TINY_VOCAB): criterio de éxito 3 del diseño.
    // Referencia: un Qwen3Stage local entero alimentado con los mismos trozos de CHUNK filas.
    assert_eq!(remote_predictions, local_predictions);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chain_that_breaks_in_a_long_prompt_repeats_it_whole() {   // foco 2
    // Como a_node_that_lost_the_conversation_recomputes_it, con un prompt de 1300 tokens (3 trozos): mismas predicciones.
}
```

- [ ] **Paso 2: comprobar que fallan** con `cargo test --release -p iamule --bin iamule -- waves a_long_prompt a_chain_that_breaks`. Esperado: `waves` no compila.
- [ ] **Paso 3: implementar**
- [ ] **Paso 4: comprobar que pasan** con `cargo test --release -- --skip models::tests`. Esperado: PASS.

---

### Tarea 6: el tope se dice antes de mandar

**Ficheros:** `crates/iamule/src/client.rs`, `crates/iamule/src/api.rs`

**Interfaces:**
- Produce:
  - `#[derive(Debug, Clone, PartialEq, Eq)] pub struct ContextExceeded { pub limit: usize, pub prompt: usize, pub requested: usize }`, con `Display` en el texto de OpenAI: «This model's maximum context length is {limit} tokens. However, you requested {prompt + requested} tokens ({prompt} in the messages, {requested} in the completion). Please reduce the length of the messages or completion.» e `impl std::error::Error`;
  - `pub fn fit(prompt: usize, requested: Option<usize>, limit: usize) -> Result<usize, ContextExceeded>`:
    - sin `requested`: `min(DEFAULT_MAX_TOKENS, limit - prompt)`;
    - con él: lo pedido si `prompt + requested <= limit`;
    - si el prompt no deja sitio ni para un token, error siempre.
  - `ChatClient::complete` recibe `max_tokens: Option<usize>` y devuelve el error **antes** de buscar cadena o tocar la red. `DEFAULT_MAX_TOKENS` pasa de `api.rs` a `client.rs`. `ask` pasa `Some(args.max_tokens)`.
  - La API, si el error es `ContextExceeded` (`e.downcast_ref`), responde 400:
    `{"error": {"message": …, "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}`
    en las respuestas normales y antes de abrir el streaming.

- [ ] **Paso 1: tests que fallan**

```rust
// client.rs
#[test]
fn a_request_fits_or_says_by_how_much_it_does_not() {   // foco 1
    assert_eq!(fit(100, None, 4096), Ok(1024));
    assert_eq!(fit(4000, None, 4096), Ok(96));
    assert_eq!(fit(4095, Some(1), 4096), Ok(1));
    let e = fit(4000, Some(200), 4096).unwrap_err();
    assert_eq!((e.prompt, e.requested, e.limit), (4000, 200, 4096));
    assert!(fit(4096, None, 4096).is_err());
}

// api.rs
#[test]
fn a_context_too_long_is_the_openai_error() {
    let response = context_error(&ContextExceeded { limit: 4096, prompt: 4000, requested: 200 });
    // status 400; body error.code == "context_length_exceeded", type invalid_request_error, param messages
}
```

- [ ] **Paso 2: comprobar que fallan** con `cargo test --release -p iamule --bin iamule -- fits context_too_long`. Esperado: no compila.
- [ ] **Paso 3: implementar**
- [ ] **Paso 4: comprobar que pasan** con `cargo test --release -- --skip models::tests`. Esperado: PASS.

---

### Tarea 7: los modelos Qwen3-2507

**Ficheros:** `crates/iamule/src/models.rs`, `crates/iamule/src/manifest.rs`, `crates/iamule/manifests/qwen3-4b-2507-q4_k_m.json` y `qwen3-30b-a3b-2507-q4_k_m.json` (nuevos), `crates/iamule/src/client.rs`, `README.md`

**Interfaces:**
- Produce:
  - `ModelId::Qwen3_4b2507` (`#[value(name = "qwen3-4b-2507")]`) y `ModelId::Qwen3_30bA3b2507` (`"qwen3-30b-a3b-2507"`), con sus `ModelFile` (valores de las restricciones globales);
  - `is_moe()` es cierto para el 30B-2507;
  - `pub fn thinks(self) -> bool`: falso para los dos 2507, que son *Instruct* y no llevan bloque de pensamiento;
  - `Manifest::builtin` con los dos manifiestos nuevos;
  - `chat_prompt` y `before_last_message` reciben el formato (`thinks: bool`). Sin pensamiento, la respuesta se abre con `<|im_start|>assistant\n` y el historial no lleva el bloque vacío.
- El modelo por defecto no cambia.

- [ ] **Paso 1: tests que fallan**

```rust
// client.rs
#[test]
fn an_instruct_model_answers_without_a_think_block() {
    let text = chat_prompt(&[says("user", "hola")], false);
    assert!(text.ends_with("<|im_start|>assistant\n"), "{text}");
    // y su historial: chat_prompt(&[u, a("¡Hola!"), u2], false) empieza por chat_prompt(&[u], false) + "¡Hola!<|im_end|>\n"
}

// models.rs / manifest.rs
#[test]
fn every_model_has_a_manifest_for_its_file() {
    // para cada ModelId::value_variants(): Manifest::builtin(m) carga y su files[0] coincide en url, size y sha256 con m.file()
}
```

- [ ] **Paso 2: comprobar que fallan** con `cargo test --release -p iamule --bin iamule -- instruct_model every_model_has`. Esperado: no compila.
- [ ] **Paso 3: bajar los dos GGUF a `models/` y generar los manifiestos**
  ```
  target\release\iamule.exe --model-id qwen3-4b-2507 manifest …
  ```
  Las opciones son las de `iamule manifest --help`. El GGUF del 30B pesa 18,6 GB y hay 76 GB libres. Antes de generar nada, comprueba que el vocabulario del 2507 es el de Qwen3 (`tokenizer.ggml.tokens` igual que en `Qwen3-4B-Q4_K_M.gguf`): el cliente usa un único `tokenizer.json` y el borrador Qwen3-0.6B. Si no lo es, para y avisa: haría falta otro tokenizer y otro borrador.
- [ ] **Paso 4: implementar `ModelId`, `thinks` y el formato de chat**
- [ ] **Paso 5: comprobar que pasan** con `cargo test --release -- --skip models::tests`. Esperado: PASS.

---

### Tarea 8: prueba de verdad y documentación

**Ficheros:** `README.md`, `HANDOFF.md`

- [ ] **Paso 1: prueba a mano en este PC** (CPU), con nodo aislado y API, como en el plan 1:
  - nodo: `serve --model-id qwen3-4b-2507 --model models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --layers 0..36`;
  - una conversación de unos 4.000 tokens (texto de relleno más una pregunta sobre él) y dos vueltas;
  - apunta el tiempo de prefill, los tokens/s y la memoria del nodo.
- [ ] **Paso 2: prueba de más de 32k tokens** (criterio de éxito 3). La hace el usuario en el PC con GPU (RTX 3060 Ti, 8 GB), porque en la CPU de este PC son unos 20 minutos de prefill:
  - nodo con `build-cuda.bat` y `qwen3-4b-2507`;
  - una conversación de unos 40.000 tokens;
  - apunta el tiempo y si cabe. **No bloquea** el cierre del plan; deja escrito en `HANDOFF.md` qué medir.
- [ ] **Paso 3: documentación.**
  - README: el tope de contexto es el del modelo, leído del GGUF. Los modelos nuevos `qwen3-4b-2507` y `qwen3-30b-a3b-2507` llegan a 262.144 tokens; los Qwen3 actuales, a 40.960. Los límites del cliente son 8 conversaciones y 2 GiB de caché del borrador. Quita «Contexts up to 8192 tokens».
  - HANDOFF: las cifras de la prueba.
