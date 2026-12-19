# Vocabulario de borrador calibrado: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** que el borrador (el Qwen3-0.6B de los Qwen y la capa MTP del GLM) proponga solo tokens de una lista fija de 40.000 ids calibrada con respuestas del propio modelo grande. Así su cabeza (LM head) multiplica por 40.000 filas en vez de ~152.000–155.000 y cada token de borrador cuesta menos. Un id que no está en la lista nunca se propone: en esa posición el borrador falla y la cadena de borradores se corta ahí. El texto final no cambia, porque el modelo grande verifica cada token con su cabeza entera.

**Architecture:** `iamule-model` gana `vocab.rs` (`DraftVocab`: la lista, su formato binario y la calibración) y, en `stage.rs`, `LmHead`, una cabeza que puede recortarse a las filas de un `DraftVocab` con `index_select` sobre los bytes cuantizados y que traduce el argmax de vuelta a ids. `Stage::with_draft_vocab` recorta la cabeza del 0.6B al cargarlo. `Mtp::with_draft_vocab` guarda una copia recortada de la cabeza de los extremos del GLM; la de los extremos sigue entera, porque con ella el modelo grande predice. `iamule` gana `draft_vocab.rs`, con el corpus de 180 preguntas, el subcomando oculto `iamule draft-vocab` (pregunta a la red, guarda las respuestas en JSONL, cuenta ids con el tokenizador y escribe la lista) y las listas compiladas en el binario (`include_bytes!`), fijadas por SHA-256 en un test. `IAMULE_DRAFT_VOCAB=0` lo apaga para comparar.

**Tech Stack:** Rust 2024, candle 0.11.1 (copia en `vendor/candle-core`: `QTensor::data`, `ggml_file::qtensor_from_ggml`), tokenizers 0.23, serde_json, sha2.

## Antes de empezar: ¿tiene sentido aquí? (estimación con números)

Coste de un token de borrador = cuerpo (capas) + cabeza (`hidden × vocab`) + argmax. En CPU, con una sola fila, una matmul cuantizada va limitada por los bytes que lee, así que la proporción de bytes da una buena aproximación de la proporción de tiempo.

| Borrador | Cabeza | Bytes de la cabeza | Cuerpo por token | Cabeza / token | Cabeza con 40k |
|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 (todos los Qwen) | 151.936 × 1.024 (atada a `token_embd`) | 165 MB | 28 capas × 15,7 M pesos ≈ 468 MB | **~26 %** | 43,5 MB → token **~19 % más barato** |
| MTP de GLM-4.7-Flash (siempre en CPU) | 154.880 × 2.048, Q6_K | 260 MB (el rango de 260.198.400 bytes de la pieza `ends` del manifiesto) | `eh_proj` + MLA + 4 expertos y 1 compartido de 2048×1536×3 en Q8_0, más `attn_k_b`/`attn_v_b` en F32 ≈ 96 MB | **~73 %** | 67 MB → paso MTP **~2,2× más rápido** |

Dónde pesa y dónde no:
- **0.6B en gráfica: no compensa.** Según HANDOFF, el borrador va limitado por lanzar kernels (12,7 ms/token, casi todo CPU de candle) y la cabeza es 1 de ~400 kernels (~0,4 ms, ~3 %). Además, un coordinador en gráfica que hace toda la cadena ya va sin borrador (`DraftSource::on_gpu`). El recorte se aplica también allí porque no estorba, pero la decisión se toma con lo medido en CPU.
- **0.6B en CPU** (un coordinador sin gráfica, como el portátil, o `ask --local` en un PC sin NVIDIA): ~19 % menos por token de borrador. El borrador va en paralelo con la llamada a los nodos (`continue_pipelined_stream`), así que la ganancia de tok/s es indirecta: llegan más borradores listos por llamada, hasta `AHEAD = 8`, y tras un rechazo se recupera antes. Ganancia moderada.
- **MTP del GLM: es el caso fuerte.** `continue_hidden_stream` calcula los `k = 2` pasos MTP **antes** de cada llamada, sin solaparlos con ella, así que el tiempo de la cabeza se suma tal cual a cada llamada. Estimación: ~15–25 ms ahorrados por llamada. Límite: **en este PC no está el GLM** (`models/GLM-4.7-Flash-Q4_K_M/pieces` está vacía) y servirlo necesita ~40 GB de RAM entre nodos. Por eso la medida del GLM es sintética (una cabeza aleatoria del mismo tamaño y tipo) y la lista del GLM se calibra con las respuestas del Qwen retokenizadas con el tokenizador del GLM (Tarea 7). La validación real del GLM queda para cuando la red lo sirva.

Por eso la **Tarea 1 mide antes de construir nada**, con dos puertas numéricas (más abajo). Expectativa: la puerta del GLM pasa con holgura; la del Qwen pasa en CPU por poco (~19 % estimado frente a un umbral del 12 %).

## Global Constraints

- **Sin `git commit`, `git add` ni nada que cambie git:** eso lo decide el usuario.
- Tras **cada** tarea, en este orden y todo en verde: `cargo fmt --check`, `cargo clippy --all-targets --release` (sin avisos) y `cargo test --release -- --skip models::tests`. En PowerShell 5.1 no existe `&&`: se encadena con `;` o en llamadas separadas.
- Tests con modelos reales (`#[ignore]`): **siempre** `-- --ignored --test-threads=1` (15 GB de RAM; el 4B en CPU ocupa ~3 GB y cada 0.6B ~0,7 GB).
- **Nunca `taskkill /IM iamule.exe`:** el usuario puede tener su nodo abierto. Si un nodo abierto bloquea `target\release\iamule.exe` al compilar, se pide al usuario que lo cierre.
- Build con gráfica: `build-cuda.bat`; ejecutable: `target-cuda\release\iamule.exe`. Build de CPU: `cargo build --release`; ejecutable: `target\release\iamule.exe`.
- **Descargas grandes solo con permiso del usuario.** Aquí la única descarga prevista es el tokenizador del GLM (20 MB, ya fijado en `models::GLM_TOKENIZER`), que no se considera grande. Bajar o servir el GLM entero (18 GB) sí necesita permiso.
- Código, identificadores, comentarios y tests en inglés, al estilo del código de alrededor (doc comments en frases completas, sin abreviar). SOLID práctico: nada de traits ni capas nuevas.
- La cabeza del **modelo grande** (los extremos `ends` de `ModelParts`, del coordinador y de la reserva local) **nunca** se recorta. Solo se recortan las cabezas de borrador: el `Stage` del 0.6B y la copia que guarda `Mtp`.
- Este plan se ejecuta **después** de `2026-11-21-modo-medido.md` y `2026-11-21-borrador-del-contexto.md`. Si al llegar aquí `client.rs` ha cambiado, las funciones se buscan por nombre (`fn load_small`, `fn load_mtp`, `async fn load(` de `impl ModelParts`, `fn drafts_with`) y los números de línea son orientativos. Si esos planes añadieron otra fuente de borrador (por ejemplo, búsqueda en el contexto), no se toca: no pasa por una cabeza.

## Review Focus

1. **Texto idéntico:** con la lista, la generación voraz da los mismos tokens que sin borrador. En proceso y en CPU se comprueba con el 4B real (Tarea 6). Con nodos en gráfica la igualdad no está garantizada ni hoy (HANDOFF: otro reparto de filas en los kernels), así que en la prueba real la igualdad se exige solo en el escenario todo-CPU.
2. **La cabeza grande sigue entera:** `ends` de `ModelParts` nunca pasa por `with_draft_vocab`, y `Mtp::with_draft_vocab` copia la cabeza, no la cambia (lo comprueba un test de la Tarea 3).
3. **Traducción de ids:** la fila `i` de la cabeza recortada es el token `vocab.ids()[i]`. El embedding no se toca: el borrador lee cualquier token aunque no esté en la lista.
4. **La lista es reproducible y está fijada:** formato `IAMDV001`, SHA-256 fijado en un test, y `.gitattributes` con `*.vocab binary` para que `core.autocrlf=true` no la toque.
5. **Memoria:** el 0.6B libera ~122 MB (su cabeza entera se suelta). El GLM gasta ~67 MB más en el cliente o coordinador (la copia recortada).

---

### Task 1: Medir (puerta para seguir o abandonar)

**Files:** Modify: `crates/iamule-model/src/stage.rs` (solo `mod tests`, al final del fichero, ~línea 870 en adelante).

**Interfaces:** ninguna de producción. Se añaden dos tests `#[ignore]` que miden y se quedan en el código, como los otros de medida.

- [ ] **Step 1: añadir helpers y los dos tests de medida** dentro de `mod tests` de `stage.rs`, después de `const PROMPT` (~línea 920):

```rust
    /// The median of `runs` timings of `f`, which gets the run's number.
    fn median_time(runs: usize, mut f: impl FnMut(usize)) -> std::time::Duration {
        let mut times: Vec<_> = (0..runs)
            .map(|i| {
                let started = std::time::Instant::now();
                f(i);
                started.elapsed()
            })
            .collect();
        times.sort();
        times[runs / 2]
    }

    /// Milliseconds the head `weights` (tokens × hidden) takes on one position
    /// with its argmax, whole and cut to its first 40,000 rows: the median of
    /// 40 runs each, after a first call that packs the weights.
    fn head_ms(weights: QTensor) -> (f64, f64) {
        let (_, width) = weights.shape().dims2().unwrap();
        let dtype = weights.dtype();
        let row_bytes = width / dtype.block_size() * dtype.type_size();
        let cut = {
            let data = weights.data().unwrap();
            candle_core::quantized::ggml_file::qtensor_from_ggml(
                dtype,
                &data[..40_000 * row_bytes],
                vec![40_000, width],
                &Device::Cpu,
            )
            .unwrap()
        };
        let x = crate::testing::rows(1, width, 1).unsqueeze(0).unwrap();
        let ms = |head: &Linear| {
            head.forward(&x).unwrap();
            let time = median_time(40, |_| {
                argmax_tokens(&head.forward(&x).unwrap()).unwrap();
            });
            time.as_secs_f64() * 1e3
        };
        let cut = Linear::new(cut).unwrap();
        let whole = Linear::new(weights).unwrap();
        (ms(&whole), ms(&cut))
    }

    /// How much of a draft token of the 0.6B is its LM head on the CPU, and
    /// how much cutting the head to 40,000 rows saves: the numbers that decide
    /// whether a draft vocabulary is worth it (plan 2026-11-21, Task 1).
    #[test]
    #[ignore = "measures; needs the 0.6B draft in IAMULE_TEST_MODEL"]
    fn how_much_of_a_draft_token_is_its_head() {
        let path = model_path();
        let config = ModelConfig::read(&path).unwrap();
        let mut lm = SharedLm::new(Arc::new(load(&path, StageSpec::full(&config))));
        let prompt: Vec<u32> = (0..64).map(|i| PROMPT[i % PROMPT.len()]).collect();
        block_on(lm.argmax(&prompt, 0)).unwrap();
        let step = median_time(40, |i| {
            block_on(lm.argmax(&[PROMPT[i % PROMPT.len()]], prompt.len() + i)).unwrap();
        });
        let step = step.as_secs_f64() * 1e3;
        // The 0.6B ties its head to the token table, as `Stage::load` reads it.
        let mut file = GgufFile::open(&path).unwrap();
        let weights = match file.tensor("output.weight") {
            Ok(w) => w,
            Err(_) => file.tensor("token_embd.weight").unwrap(),
        };
        let (whole, cut) = head_ms(weights);
        eprintln!(
            "0.6B on the CPU: a draft token {step:.2} ms; its head {whole:.2} ms whole, \
             {cut:.2} ms cut to 40,000 rows: {:.1} % of a draft token saved",
            (whole - cut) / step * 100.0
        );
    }

    /// How long a head as big as GLM-4.7-Flash's takes on the CPU, whole and
    /// cut to 40,000 rows: its MTP runs it twice before each call (plan
    /// 2026-11-21, Task 1). GLM is not on this PC: random weights of the same
    /// shape and type.
    #[test]
    #[ignore = "measures; ~2 GB of memory"]
    fn how_long_a_head_as_big_as_glms_takes() {
        // `output.weight` of GLM-4.7-Flash: 154,880 tokens × 2,048, in Q6_K.
        let values = crate::testing::rows(154_880, 2048, 2);
        let weights = QTensor::quantize(&values, GgmlDType::Q6K).unwrap();
        drop(values);
        assert_eq!(weights.storage_size_in_bytes(), 260_198_400);
        let (whole, cut) = head_ms(weights);
        eprintln!(
            "A head as big as GLM's on the CPU: {whole:.2} ms whole, {cut:.2} ms cut to \
             40,000 rows: {:.2} ms saved per call of the MTP (2 proposals)",
            2.0 * (whole - cut)
        );
    }
```

(`QTensor`, `GgmlDType`, `Linear`, `argmax_tokens`, `TensorSource` y `SharedLm` ya están en el ámbito por `use super::*`.)

- [ ] **Step 2: compilar sin ejecutar:** `cargo test --release -p iamule-model --no-run`. Esperado: compila sin errores ni avisos.
- [ ] **Step 3: medir el 0.6B** (con ningún otro test ni compilación en marcha, para no falsear tiempos):
  `cargo test --release -p iamule-model -- --ignored --test-threads=1 --nocapture how_much_of_a_draft_token_is_its_head`
  Esperado: `test ... ok` y una línea `0.6B on the CPU: a draft token X ms; its head Y ms whole, Z ms cut to 40,000 rows: S % of a draft token saved`. Estimación: S ≈ 15–20.
- [ ] **Step 4: medir la cabeza del GLM:**
  `cargo test --release -p iamule-model -- --ignored --test-threads=1 --nocapture how_long_a_head_as_big_as_glms_takes`
  Esperado: `ok` y `A head as big as GLM's on the CPU: W ms whole, C ms cut ...: G ms saved per call`. Estimación: G ≈ 10–30.
- [ ] **Step 5: aplicar las puertas (criterio exacto):**
  - **Puerta Qwen:** pasa si `S ≥ 12.0`.
  - **Puerta GLM:** pasa si `G ≥ 8.0`.
  - **Ninguna pasa:** se abandona el plan. Se anota en `HANDOFF.md` (sección «Siguiente») una línea con X, Y, Z, S, W, C y G y la frase «vocabulario de borrador descartado por lo medido». Fin: no se hace ninguna tarea más.
  - **Solo pasa el GLM:** se hacen las Tareas 2, 3, 4 y 7 y la parte MTP de la 6. Se saltan la Tarea 5, el `include_bytes!` de `qwen3.vocab` de la Tarea 6 (`builtin` devuelve `None` para los Qwen) y sus tests Qwen.
  - **Solo pasa el Qwen:** se hacen todas menos la 7.
  - Se anotan los números en `HANDOFF.md` sea cual sea el resultado.
- [ ] **Step 6:** `cargo fmt --check`, `cargo clippy --all-targets --release`, `cargo test --release -- --skip models::tests`. Esperado: verde (los tests nuevos salen como `ignored`).

### Task 2: `DraftVocab`, la lista y su formato

**Files:** Create: `crates/iamule-model/src/vocab.rs`. Modify: `crates/iamule-model/src/lib.rs` (añadir `pub mod vocab;` en orden alfabético, tras `pub mod stage;`, y `pub use vocab::DraftVocab;` tras `pub use stage::{…};`).

**Interfaces:**
```rust
pub struct DraftVocab(Arc<[u32]>);               // Debug, Clone, PartialEq, Eq
impl DraftVocab {
    pub fn new(ids: Vec<u32>) -> Result<Self>;
    pub fn calibrated(counts: &HashMap<u32, u64>, always: &[u32], size: usize) -> Result<Self>;
    pub fn from_bytes(bytes: &[u8]) -> Result<Self>;
    pub fn to_bytes(&self) -> Vec<u8>;
    pub fn ids(&self) -> &[u32];
    pub fn contains(&self, id: u32) -> bool;
    pub fn coverage(&self, tokens: &[u32]) -> f64;
}
```
Formato del fichero: 8 bytes mágicos `IAMDV001`, `u32` LE con el número de ids y luego cada id como `u32` LE, en orden estrictamente creciente. 40.000 ids ocupan 160.012 bytes.

- [ ] **Step 1: escribir primero los tests** (al final de `vocab.rs`, `#[cfg(test)] mod tests { use super::*; … }`):
  - `a_draft_vocabulary_round_trips_through_its_bytes`: `DraftVocab::new((0..16).map(|i| i * 3).collect())`, `to_bytes()` tiene `12 + 4 * 16` bytes y empieza por `b"IAMDV001"`; `from_bytes(&bytes)` es igual al original.
  - `a_draft_vocabulary_is_sorted_once_and_by_eights`: `new(vec![8, 1, 1, 5, 3, 7, 2, 4, 6])` da, tras ordenar y quitar repetidos, `ids() == [1, 2, 3, 4, 5, 6, 7, 8]`. `new(vec![])`, `new((0..7).collect())` y `new((1..=9).collect())` dan `Err` (0, 7 y 9 ids: ninguno es un múltiplo de 8 válido).
  - `a_damaged_draft_vocabulary_is_refused`: `from_bytes` da `Err` con mágico cambiado (`b"IAMDV002"`), con el último byte quitado y con dos ids que bajan (escribir a mano `MAGIC`, `8u32` y los ids `[0,1,2,3,4,5,7,6]`).
  - `calibration_takes_the_always_ones_then_the_frequent_then_the_lowest`: `counts = {100: 5, 7: 9, 50: 9, 3: 1}`, `always = [200]`, `size = 8` → `ids() == [0, 1, 2, 3, 7, 50, 100, 200]`.
  - `calibration_keeps_the_most_frequent_when_too_many_are_seen`: `counts = {i: i as u64 for i in 0..20}`, `always = []`, `size = 8` → `ids() == [12, 13, 14, 15, 16, 17, 18, 19]`.
  - `too_many_always_ids_are_refused`: `calibrated(&HashMap::new(), &(0..16).collect::<Vec<_>>(), 8)` da `Err`.
  - `coverage_counts_the_tokens_it_holds`: vocab `0..8`; `coverage(&[1, 2, 9, 10]) == 0.5`; `coverage(&[]) == 1.0`; `contains(7)` y `!contains(8)`.
- [ ] **Step 2:** `cargo test --release -p iamule-model vocab::` → falla al compilar (todavía no hay `DraftVocab`).
- [ ] **Step 3: implementar** `vocab.rs`:

```rust
//! A draft vocabulary: the token ids a draft may propose, calibrated on what
//! the big model itself writes. A draft's LM head cut down to them costs a
//! fraction of the whole one; a token outside them is never proposed, and the
//! big model, which checks every draft token, writes it as always: the text
//! does not change.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use anyhow::{Result, ensure};

/// The first bytes of a draft vocabulary's file; the version is in them.
const MAGIC: &[u8; 8] = b"IAMDV001";

/// Token ids, ascending, each once; a multiple of 8 of them, so a head cut
/// to them takes the CPU's packed kernels as a whole head does (Qwen3's
/// 151,936 tokens and GLM-4.7-Flash's 154,880 are multiples of 8 too).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftVocab(Arc<[u32]>);

impl DraftVocab {
    /// `ids` in any order, repeats dropped.
    pub fn new(mut ids: Vec<u32>) -> Result<Self> {
        ids.sort_unstable();
        ids.dedup();
        ensure!(
            !ids.is_empty() && ids.len().is_multiple_of(8),
            "a draft vocabulary takes a multiple of 8 token ids, not {}",
            ids.len()
        );
        Ok(Self(ids.into()))
    }

    /// `size` ids: those of `always`, then the most frequent of `counts` (how
    /// often each token came in the big model's answers), then the lowest ids
    /// not yet in: a BPE vocabulary numbers its commonest pieces first.
    pub fn calibrated(counts: &HashMap<u32, u64>, always: &[u32], size: usize) -> Result<Self> {
        let mut ids: BTreeSet<u32> = always.iter().copied().collect();
        ensure!(
            ids.len() <= size,
            "{} ids must always be in, more than the {size} of the vocabulary",
            ids.len()
        );
        let mut seen: Vec<(u32, u64)> = counts.iter().map(|(&id, &n)| (id, n)).collect();
        seen.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (id, _) in seen {
            if ids.len() == size {
                break;
            }
            ids.insert(id);
        }
        let mut next = 0;
        while ids.len() < size {
            ids.insert(next);
            next += 1;
        }
        Self::new(ids.into_iter().collect())
    }

    /// A vocabulary as [`DraftVocab::to_bytes`] wrote it.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 12 && bytes[..8] == MAGIC[..],
            "not a draft vocabulary"
        );
        let count = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
        ensure!(
            bytes.len() == 12 + 4 * count,
            "a draft vocabulary of {count} ids takes {} bytes, not {}",
            12 + 4 * count,
            bytes.len()
        );
        let ids: Vec<u32> = (bytes[12..].chunks_exact(4))
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        ensure!(
            ids.windows(2).all(|w| w[0] < w[1]),
            "the ids of a draft vocabulary go up, each once"
        );
        Self::new(ids)
    }

    /// `IAMDV001`, the number of ids and the ids, each a little-endian u32.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend((self.0.len() as u32).to_le_bytes());
        for id in self.0.iter() {
            bytes.extend(id.to_le_bytes());
        }
        bytes
    }

    pub fn ids(&self) -> &[u32] {
        &self.0
    }

    pub fn contains(&self, id: u32) -> bool {
        self.0.binary_search(&id).is_ok()
    }

    /// The share of `tokens` it holds; 1 for none.
    pub fn coverage(&self, tokens: &[u32]) -> f64 {
        if tokens.is_empty() {
            return 1.0;
        }
        let held = tokens.iter().filter(|&&t| self.contains(t)).count();
        held as f64 / tokens.len() as f64
    }
}
```
- [ ] **Step 4:** `cargo test --release -p iamule-model vocab::` → 7 tests `ok`.
- [ ] **Step 5:** fmt, clippy y la suite (Global Constraints). Esperado: verde.

### Task 3: La cabeza recortada (`LmHead`, `Stage::with_draft_vocab`, `Mtp::with_draft_vocab`)

**Files:** Modify: `crates/iamule-model/src/stage.rs` (`Linear` ~226–253, `Stage` ~513–524, `load_reusing` ~536–623, `logits`/`predict`/`lm_head` ~754–771, `mod tests`), `crates/iamule-model/src/mtp.rs` (`Mtp` ~235–245, `Mtp::load` ~249–261, `Mtp::predict` ~311–316, test `an_mtp_step_follows_its_definition` ~625–637, `mod tests`).

**Interfaces:**
```rust
// stage.rs
impl Linear { pub(crate) fn from_arc(weights: Arc<QTensor>) -> Result<Self>; }
#[derive(Clone)]
pub(crate) struct LmHead { linear: Linear, weights: Arc<QTensor>, vocab: Option<DraftVocab> }
impl LmHead {
    fn new(weights: QTensor) -> Result<Self>;
    pub(crate) fn cut_to(&self, vocab: &DraftVocab) -> Result<Self>;
    pub(crate) fn logits(&self, normed: &Tensor) -> Result<Tensor>;
    pub(crate) fn predict(&self, normed: &Tensor) -> Result<Vec<u32>>;
    pub(crate) fn vocab(&self) -> Option<&DraftVocab>;
}
impl Stage {
    pub fn with_draft_vocab(self, vocab: &DraftVocab) -> Result<Self>;
    pub fn draft_vocab(&self) -> Option<&DraftVocab>;
    pub(crate) fn lm_head(&self) -> Option<&LmHead>;   // antes Option<&Linear>
}
// mtp.rs
impl Mtp {
    pub fn with_draft_vocab(self, ends: &Stage, vocab: &DraftVocab) -> Result<Self>;
    pub fn draft_vocab(&self) -> Option<&DraftVocab>;
}
```

- [ ] **Step 1: tests de `Stage` primero** (en `mod tests` de `stage.rs`; añadir a los `use` del módulo de tests `use crate::generate::generate_speculative;`, `use crate::testing::{TINY_HIDDEN, TINY_VOCAB, TempFile, rows, tiny_dense_gguf_of};` y `use crate::vocab::DraftVocab;`):

```rust
    /// Every other token of the tiny vocabulary: 16 ids.
    fn even_ids() -> DraftVocab {
        DraftVocab::new((0..TINY_VOCAB as u32).step_by(2).collect()).unwrap()
    }

    /// The tiny dense model's file, the model whole, and with its head cut to `vocab`.
    fn tiny_whole_and_cut(tag: &str, vocab: &DraftVocab) -> (TempFile, Stage, Stage) {
        let file = TempFile::new(tag, &tiny_dense_gguf_of(2));
        let config = ModelConfig::read(&file.0).unwrap();
        let whole = load(&file.0, StageSpec::full(&config));
        let cut = load(&file.0, StageSpec::full(&config))
            .with_draft_vocab(vocab)
            .unwrap();
        (file, whole, cut)
    }
```
  Tests (todos CPU, sin `#[ignore]`):
  - `a_cut_head_scores_its_ids_as_the_whole_head_does`: `h = rows(5, TINY_HIDDEN, 3).unsqueeze(0)`. `ids = Tensor::new(vocab.ids(), &Device::Cpu)`. `want = whole.logits(&h).index_select(&ids, 2)`. Se comprueba `assert_eq!(bits(&cut.logits(&h).unwrap()), bits(&want))`, y lo mismo con una sola fila, `h.narrow(1, 0, 1)` (el camino `pad_single` de Q6_K). Criterio si falla solo por redondeo: si la mayor diferencia absoluta es `≤ 1e-4 × max|want|`, cambiar las dos aserciones a esa tolerancia y anotar en HANDOFF que el kernel empaquetado no da los mismos bits con otro número de filas. Si es mayor, es un error de recorte y hay que arreglarlo.
  - `a_cut_head_predicts_the_best_of_its_ids`: con el mismo `h`, `cut.predict(&h)` es igual a `argmax_tokens(&want)` traducido con `vocab.ids()[i as usize]`, y todos los tokens cumplen `vocab.contains`.
  - `a_cut_draft_never_proposes_a_token_outside_its_vocabulary_but_reads_any`: `let (tokens, _) = block_on(generate(&mut cut, &[1, 3, 31], 24, &[])).unwrap();` → `tokens.len() == 24` y todos en `vocab` (el prompt lleva 3 y 31, impares, fuera de la lista, y se leen sin error).
  - `speculative_with_a_cut_draft_writes_what_plain_generation_writes`: `plain = generate(&mut whole, &[1, 2, 3], 40, &[])`; `(spec, stats) = generate_speculative(&mut whole, &mut cut, &[1, 2, 3], 40, 3, &[])`; `assert_eq!(spec, plain.0)` y `assert!(stats.drafted > 0)`.
  - `a_cut_stage_is_neither_cut_again_nor_reused`: `Stage::load_reusing(&mut GgufFile::open(&file.0).unwrap(), StageSpec::full(&config), &Device::Cpu, Some(&cut))` da `Err` y el mensaje contiene `"cannot be reused"`. Después, `cut.with_draft_vocab(&even_ids())` da `Err` con `"cut already"`.
  - `a_vocabulary_past_the_head_cannot_cut_it`: `DraftVocab::new((24..40).collect())`; `load(...).with_draft_vocab(&v)` da `Err` con `"past the head"`.
- [ ] **Step 2: test del MTP** (en `mod tests` de `mtp.rs`; añadir `use crate::vocab::DraftVocab;`):

```rust
    /// Cut to a draft vocabulary, the MTP proposes the best of its ids by the
    /// whole head's scores, and nothing outside it; the ends keep their whole head.
    #[test]
    fn an_mtp_cut_to_a_draft_vocabulary_proposes_only_its_ids() {
        let ends = tiny_ends("cut", true);
        let vocab = DraftVocab::new((0..TINY_VOCAB as u32).step_by(2).collect()).unwrap();
        let whole = tiny_mtp();
        let cut = tiny_mtp().with_draft_vocab(&ends, &vocab).unwrap();
        assert_eq!(cut.draft_vocab(), Some(&vocab));
        assert_eq!(whole.draft_vocab(), None);
        let h = rows(6, TINY_HIDDEN, 11).unsqueeze(0).unwrap();
        let normed = whole.norm.forward(&h).unwrap();
        let scores = ends.lm_head().unwrap().logits(&normed).unwrap();
        let ids = Tensor::new(vocab.ids(), &Device::Cpu).unwrap();
        let want: Vec<u32> = argmax_tokens(&scores.index_select(&ids, 2).unwrap())
            .unwrap()
            .into_iter()
            .map(|i| vocab.ids()[i as usize])
            .collect();
        let got = cut.predict(&ends, &h).unwrap();
        assert_eq!(got, want);
        assert!(got.iter().all(|&t| vocab.contains(t)));
        assert_eq!(whole.predict(&ends, &h).unwrap(), argmax_tokens(&scores).unwrap());
        assert_eq!(ends.draft_vocab(), None);
    }
```
- [ ] **Step 3:** `cargo test --release -p iamule-model cut` → falla al compilar (faltan `with_draft_vocab`, `LmHead::logits`, etc.).
- [ ] **Step 4: implementar en `stage.rs`.**
  - `use`: añadir `use candle_core::quantized::ggml_file::qtensor_from_ggml;` y `use crate::vocab::DraftVocab;`.
  - En `impl Linear` (~línea 231), `new` pasa a llamar a `from_arc`:
```rust
    pub(crate) fn new(weights: QTensor) -> Result<Self> {
        Self::from_arc(Arc::new(weights))
    }

    /// Multiplying by `weights`, shared.
    pub(crate) fn from_arc(weights: Arc<QTensor>) -> Result<Self> {
        let pad_single = weights.dtype() == GgmlDType::Q6K;
        Ok(Self {
            inner: QMatMul::from_weights(weights)?,
            pad_single,
        })
    }
```
  - Tras `impl Linear` (antes de `pub(crate) fn rms_norm`), añadir `LmHead`:
```rust
/// An LM head: the whole vocabulary, or a draft's cut down to a
/// [`DraftVocab`], whose row `i` scores token `vocab.ids()[i]`.
#[derive(Clone)]
pub(crate) struct LmHead {
    linear: Linear,
    /// What `linear` multiplies by (the same tensor, not a copy), to cut rows from.
    weights: Arc<QTensor>,
    vocab: Option<DraftVocab>,
}

impl LmHead {
    fn new(weights: QTensor) -> Result<Self> {
        let weights = Arc::new(weights);
        Ok(Self {
            linear: Linear::from_arc(weights.clone())?,
            weights,
            vocab: None,
        })
    }

    /// This whole head cut down to the rows of `vocab`, on the same device:
    /// the quantized bytes of those rows, copied as they are.
    pub(crate) fn cut_to(&self, vocab: &DraftVocab) -> Result<Self> {
        ensure!(self.vocab.is_none(), "this head is cut already");
        let (rows, width) = self.weights.shape().dims2()?;
        let dtype = self.weights.dtype();
        let row_bytes = width / dtype.block_size() * dtype.type_size();
        let data = self.weights.data()?;
        ensure!(
            data.len() == rows * row_bytes,
            "the head holds {} bytes, not {rows} rows of {row_bytes}",
            data.len()
        );
        let mut cut = Vec::with_capacity(vocab.ids().len() * row_bytes);
        for &id in vocab.ids() {
            let id = id as usize;
            ensure!(id < rows, "token {id} is past the head's {rows} rows");
            cut.extend_from_slice(&data[id * row_bytes..(id + 1) * row_bytes]);
        }
        let dims = vec![vocab.ids().len(), width];
        let weights = Arc::new(qtensor_from_ggml(dtype, &cut, dims, &self.weights.device())?);
        Ok(Self {
            linear: Linear::from_arc(weights.clone())?,
            weights,
            vocab: Some(vocab.clone()),
        })
    }

    /// Normed hidden states (1, n, hidden) → logits (1, n, rows of the head).
    pub(crate) fn logits(&self, normed: &Tensor) -> Result<Tensor> {
        self.linear.forward(normed)
    }

    /// Normed hidden states (1, n, hidden) → the token each position predicts.
    pub(crate) fn predict(&self, normed: &Tensor) -> Result<Vec<u32>> {
        let best = argmax_tokens(&self.logits(normed)?)?;
        Ok(match &self.vocab {
            None => best,
            Some(vocab) => best.into_iter().map(|i| vocab.ids()[i as usize]).collect(),
        })
    }

    pub(crate) fn vocab(&self) -> Option<&DraftVocab> {
        self.vocab.as_ref()
    }
}
```
  - `struct Stage` (~línea 520): `head: Option<(RmsNorm, Linear)>` → `head: Option<(RmsNorm, LmHead)>`.
  - `load_reusing`, dentro de `if let Some(old) = reuse { … }` (~línea 566), añadir tras el `ensure!` del dispositivo:
```rust
            ensure!(
                old.draft_vocab().is_none(),
                "a draft's stage, its head cut to a draft vocabulary, cannot be reused"
            );
```
  - `load_reusing` (~línea 594): `Some((norm, Linear::new(weights)?))` → `Some((norm, LmHead::new(weights)?))`.
  - Reemplazar `logits`, `predict` y `lm_head` (~líneas 754–771) por:
```rust
    /// Hidden states (1, tokens, hidden) → logits (1, tokens, vocabulary); in a
    /// draft cut to a [`DraftVocab`], a column per id of it, in its order.
    pub fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let Some((norm, head)) = &self.head else {
            bail!("this stage has no LM head")
        };
        head.logits(&norm.forward(hidden)?)
    }

    /// Hidden states (1, tokens, hidden) → the token predicted after each position.
    pub fn predict(&self, hidden: &Tensor) -> Result<Vec<u32>> {
        let Some((norm, head)) = &self.head else {
            bail!("this stage has no LM head")
        };
        head.predict(&norm.forward(hidden)?)
    }

    /// The LM head without the final norm, for a layer with a norm of its own
    /// (the MTP's).
    pub(crate) fn lm_head(&self) -> Option<&LmHead> {
        self.head.as_ref().map(|(_, head)| head)
    }

    /// This stage as a draft that proposes only the tokens of `vocab`: its LM
    /// head cut down to their rows (the whole one is freed). Its predictions
    /// are still token ids; reading tokens (the embedding) does not change.
    pub fn with_draft_vocab(mut self, vocab: &DraftVocab) -> Result<Self> {
        let Some((_, head)) = &mut self.head else {
            bail!("this stage has no LM head")
        };
        *head = computing_on(&self.device, || head.cut_to(vocab))?;
        Ok(self)
    }

    /// The vocabulary its head is cut to, if it is a draft's.
    pub fn draft_vocab(&self) -> Option<&DraftVocab> {
        self.lm_head().and_then(LmHead::vocab)
    }
```
  - Comprobar que no queda ningún uso de `head` con tipo `Linear`: `cargo build --release -p iamule-model` sin errores.
- [ ] **Step 5: implementar en `mtp.rs`.**
  - `use crate::stage::{…}`: añadir `LmHead`. Quitar `argmax_tokens` de ese `use` si el compilador avisa de que no se usa, y entonces añadir `use crate::stage::argmax_tokens;` en `mod tests`. Añadir `use crate::vocab::DraftVocab;` arriba.
  - `struct Mtp` (~línea 235): nuevo campo al final:
```rust
    /// The head of the model's ends cut down to a draft vocabulary, if the
    /// MTP proposes among its tokens only; else it uses the ends' whole head.
    head: Option<LmHead>,
```
  - `Mtp::load` (~línea 254): añadir `head: None,` en el `Ok(Self { … })`.
  - Sustituir `predict` (~línea 311) y añadir dos métodos:
```rust
    /// h' (1, n, hidden) → the token each position proposes: the MTP's own
    /// norm, then its cut head or else the head of `ends`.
    pub fn predict(&self, ends: &Stage, h: &Tensor) -> Result<Vec<u32>> {
        let head = match &self.head {
            Some(head) => head,
            None => ends.lm_head().context("these ends have no LM head")?,
        };
        head.predict(&self.norm.forward(h)?)
    }

    /// This MTP proposing only the tokens of `vocab`: a copy of the head of
    /// `ends` cut down to their rows. The ends keep their whole head, with
    /// which the model itself predicts.
    pub fn with_draft_vocab(mut self, ends: &Stage, vocab: &DraftVocab) -> Result<Self> {
        let head = ends.lm_head().context("these ends have no LM head")?;
        self.head = Some(head.cut_to(vocab)?);
        Ok(self)
    }

    /// The vocabulary its proposals are cut to, if any.
    pub fn draft_vocab(&self) -> Option<&DraftVocab> {
        self.head.as_ref().and_then(LmHead::vocab)
    }
```
  - Test existente `an_mtp_step_follows_its_definition` (~línea 627): `ends.lm_head().unwrap().forward(&norm(&h, &head_norm))` → `ends.lm_head().unwrap().logits(&norm(&h, &head_norm))`.
- [ ] **Step 6:** `cargo test --release -p iamule-model cut` → los 7 tests nuevos `ok`; `cargo test --release -p iamule-model mtp::` → todos `ok`.
- [ ] **Step 7:** fmt, clippy y la suite completa. Esperado: verde, sin cambiar ninguna aserción numérica de los tests existentes.

### Task 4: El subcomando `iamule draft-vocab` y el corpus

**Files:** Create: `crates/iamule/src/draft_vocab.rs`. Modify: `crates/iamule/src/main.rs` (`mod draft_vocab;` tras `mod cuda_libs;`, ~línea 15; variante de `enum Command`, ~línea 90; despacho en `match cli.command`, ~línea 481), `crates/iamule/src/client.rs` (`fn chat_prompt` ~línea 1607 → `pub(crate) fn chat_prompt`, para los tests de la Tarea 6).

**Interfaces:**
```rust
pub const DRAFT_VOCAB_SIZE: usize = 40_000;
#[derive(Args)] pub struct DraftVocabArgs { texts: PathBuf, out: PathBuf, size: usize, max_tokens: usize }
pub(crate) fn prompts() -> Vec<String>;                       // 180, en orden fijo
pub async fn run(args: DraftVocabArgs, config: NodeConfig, model: ModelId, assume_yes: bool) -> Result<()>;
fn read_answers(path: &Path) -> Result<Vec<Answer>>;
fn held_out(index: usize) -> bool;                            // index % 4 == 3
fn split_counts(tokenized: &[(usize, Vec<u32>)]) -> (HashMap<u32, u64>, Vec<u32>);
```

- [ ] **Step 1: el corpus** (constantes al principio de `draft_vocab.rs`, exactamente estas):

```rust
const ES_TEMPLATES: &[&str] = &[
    "Explica {} a un niño de diez años.",
    "Resume en cinco puntos lo más importante sobre {}.",
    "¿Qué ventajas e inconvenientes tiene {}?",
    "Escribe un correo formal a un compañero de trabajo sobre {}.",
    "Escribe un poema corto sobre {}.",
    "Prepara un plan de estudio de una semana para entender {}.",
    "Escribe una historia breve en la que {} tenga un papel importante.",
    "¿Qué errores comunes comete la gente al hablar de {}?",
];
const ES_TOPICS: &[&str] = &[
    "la fotosíntesis", "la inflación", "las redes neuronales", "la Revolución francesa",
    "el ciclo del agua", "la energía solar", "el sistema inmunitario", "los agujeros negros",
    "la contabilidad de una pequeña empresa", "el teletrabajo",
];
const EN_TEMPLATES: &[&str] = &[
    "Explain {} in simple terms.",
    "Write a short essay about {}.",
    "List ten interesting facts about {}.",
    "What are the main criticisms of {}?",
    "Write a dialogue between two friends who disagree about {}.",
    "Give practical, step-by-step advice about {}.",
];
const EN_TOPICS: &[&str] = &[
    "climate change", "the stock market", "quantum computing", "the Roman Empire", "sleep",
    "electric cars", "open source software", "the human brain", "remote work", "coffee",
];
const CODE_TEMPLATES: &[&str] = &[
    "Write a {} function that reverses a singly linked list, with comments.",
    "Write a {} program that reads a CSV file and prints the average of its second column.",
    "Explain closures with a short {} example.",
    "Write unit tests in {} for a function that tells whether a string is a palindrome.",
];
const LANGUAGES: &[&str] = &["Rust", "Python", "JavaScript", "Java", "C++", "Go"];
const FIXED: &[&str] = &[
    "Resuelve paso a paso: 3x + 7 = 22.",
    "Un tren sale a las 9:40 y llega a las 13:15. ¿Cuánto dura el viaje?",
    "¿Cuál es la derivada de x^3 · sin(x)? Explica cada paso.",
    "Calcula el interés compuesto de 1.000 € al 4 % anual durante 5 años.",
    "What is the probability of getting two sixes when rolling two dice? Explain.",
    "Prove that the square root of 2 is irrational.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.",
    "If a shirt costs 25 dollars after a 20% discount, what was the original price?",
    "Hola, ¿qué tal? Cuéntame algo curioso.",
    "Recomiéndame tres libros de ciencia ficción y di por qué.",
    "¿Cómo preparo una tortilla de patatas?",
    "Traduce al inglés: «Mañana iremos a la playa si no llueve.»",
    "Translate into Spanish: \"The meeting has been moved to Thursday afternoon.\"",
    "Write a haiku about autumn.",
    "Give me a packing list for a weekend hiking trip.",
    "Summarize the plot of Don Quixote in one paragraph.",
];

/// The questions whose answers calibrate a draft vocabulary, in a fixed
/// order: each template with each of its fillers, then the fixed ones.
pub(crate) fn prompts() -> Vec<String> {
    let mut all = Vec::new();
    for (templates, fillers) in [
        (ES_TEMPLATES, ES_TOPICS),
        (EN_TEMPLATES, EN_TOPICS),
        (CODE_TEMPLATES, LANGUAGES),
    ] {
        for template in templates {
            for filler in fillers {
                all.push(template.replacen("{}", filler, 1));
            }
        }
    }
    all.extend(FIXED.iter().map(|p| p.to_string()));
    all
}

/// Every fourth question (3, 7, 11…) is held out: its answer is not counted,
/// and measures how much of a new answer the vocabulary holds.
fn held_out(index: usize) -> bool {
    index % 4 == 3
}
```
  (`cargo fmt` reparte las listas de temas a su gusto; lo que importa es el contenido y el orden.)
- [ ] **Step 2: tests primero** (`#[cfg(test)] mod tests` en `draft_vocab.rs`):
  - `the_corpus_has_180_distinct_questions`: `prompts().len() == 180`; en un `HashSet` también 180; ninguna contiene `"{}"`.
  - `a_quarter_of_the_corpus_is_held_out`: `(0..180).filter(|&i| held_out(i)).count() == 45`; `prompts()[3] == "Explica la Revolución francesa a un niño de diez años."`; `prompts()[179] == "Summarize the plot of Don Quixote in one paragraph."`.
  - `answers_already_written_are_read_back`: en un fichero temporal (`std::env::temp_dir().join(format!("iamule-answers-{}.jsonl", std::process::id()))`) se escriben dos líneas `{"prompt":"a","text":"x"}` y `{"prompt":"b","text":"y"}` más una línea vacía. `read_answers` devuelve dos respuestas, con `prompt` `a` y `b`. Un fichero que no existe devuelve `Ok(vec![])`. Se borra el fichero al terminar.
  - `a_damaged_answers_file_says_which_line`: con las líneas `{"prompt":"a","text":"x"}` y `{oops`, `read_answers` da `Err` y `format!("{e:#}")` contiene `"line 2"`.
  - `the_held_out_answers_are_left_out_of_the_counts`: `split_counts(&[(0, vec![5, 5, 6]), (3, vec![7, 8]), (4, vec![6])])` da `counts == {5: 2, 6: 2}` y `held == [7, 8]`.
- [ ] **Step 3:** `cargo test --release -p iamule draft_vocab::` → falla al compilar.
- [ ] **Step 4: implementar el resto de `draft_vocab.rs`:**

```rust
//! Draft vocabularies (see `iamule_model::vocab`): `iamule draft-vocab`
//! calibrates one on a model's own answers to a fixed set of questions.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};
use clap::Args;
use iamule_model::DraftVocab;
use iamule_net::NodeConfig;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::asker::{Asker, Heard, Question, Restart};
use crate::client::{Downloads, Message, eos_tokens, tokenize};
use crate::models::{self, ModelId};

/// Token ids in a draft vocabulary: about a quarter of Qwen3's and GLM's.
pub const DRAFT_VOCAB_SIZE: usize = 40_000;

#[derive(Args)]
pub struct DraftVocabArgs {
    /// The answers, one JSON line each; questions already answered there are
    /// not asked again.
    #[arg(long, value_name = "FILE")]
    texts: PathBuf,
    /// Where the draft vocabulary goes.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
    /// Token ids in it: a multiple of 8.
    #[arg(long, default_value_t = DRAFT_VOCAB_SIZE)]
    size: usize,
    /// Longest answer, in tokens.
    #[arg(long, default_value_t = 512)]
    max_tokens: usize,
}

/// One question of the corpus and the model's answer.
#[derive(Serialize, Deserialize)]
struct Answer {
    prompt: String,
    text: String,
}

/// Asks the network's `model` the questions of [`prompts`] not yet answered in
/// `args.texts` (appending each answer as it comes), then counts the tokens of
/// the answers with the model's tokenizer and writes the vocabulary to `args.out`.
pub async fn run(
    args: DraftVocabArgs,
    config: NodeConfig,
    model: ModelId,
    assume_yes: bool,
) -> Result<()> {
    let prompts = prompts();
    let mut answers = read_answers(&args.texts)?;
    let todo: Vec<usize> = (0..prompts.len())
        .filter(|&i| !answers.iter().any(|a| a.prompt == prompts[i]))
        .collect();
    if !todo.is_empty() {
        eprintln!(
            "Asking {model} {} question(s); the answers go to {}.",
            todo.len(),
            args.texts.display()
        );
        let asker = Asker::start(config, Some(model), Downloads::asking(assume_yes))?;
        if let Some(dir) = args.texts.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(&args.texts)?;
        for (n, &i) in todo.iter().enumerate() {
            let messages = [Message {
                role: "user".into(),
                content: prompts[i].clone(),
            }];
            let question = Question {
                model,
                messages: &messages,
                max_tokens: Some(args.max_tokens),
                stop: &[],
            };
            let mut on = |heard: Heard<'_>| {
                if let Heard::Failed { peer, why, .. } = heard {
                    eprintln!("  {peer} failed: {why}");
                }
            };
            let answered = asker.ask(question, Restart::Always, &mut on).await?;
            let stats = &answered.completion.stats;
            eprintln!(
                "  {}/{}: {} tokens, {:.1} tok/s",
                n + 1,
                todo.len(),
                stats.tokens,
                stats.tokens_per_sec()
            );
            let answer = Answer {
                prompt: prompts[i].clone(),
                text: answered.completion.text,
            };
            writeln!(file, "{}", serde_json::to_string(&answer)?)?;
            file.flush()?;
            answers.push(answer);
        }
    }

    let dir = models::default_dir();
    ensure!(
        models::ensure(&dir, &[model.tokenizer()], assume_yes)?,
        "the tokenizer of {model} is needed to count the tokens"
    );
    let tokenizer = Tokenizer::from_file(dir.join(model.tokenizer().name))
        .map_err(|e| anyhow!("loading the tokenizer: {e}"))?;
    let mut tokenized = Vec::with_capacity(answers.len());
    for answer in &answers {
        // An answer to a question no longer in the corpus is left out.
        if let Some(i) = prompts.iter().position(|p| *p == answer.prompt) {
            tokenized.push((i, tokenize(&tokenizer, &answer.text)?));
        }
    }
    let (counts, held) = split_counts(&tokenized);
    let mut always = eos_tokens(&tokenizer, model);
    always.extend(tokenizer.get_added_tokens_decoder().keys());
    let vocab = DraftVocab::calibrated(&counts, &always, args.size)?;
    if let Some(dir) = args.out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&args.out, vocab.to_bytes())?;
    eprintln!(
        "{} answers: {} tokens counted ({} distinct), {} held out; the {} ids of the \
         vocabulary hold {:.2} % of the held-out ones.",
        tokenized.len(),
        counts.values().sum::<u64>(),
        counts.len(),
        held.len(),
        vocab.ids().len(),
        vocab.coverage(&held) * 100.0
    );
    println!("{} sha256 {}", args.out.display(), models::sha256_hex(&args.out)?);
    Ok(())
}

/// The answers in `path`, none if it does not exist.
fn read_answers(path: &Path) -> Result<Vec<Answer>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    (text.lines().enumerate())
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line)
                .with_context(|| format!("{} line {}", path.display(), n + 1))
        })
        .collect()
}

/// The tokens of the answers by question number: how often each token comes
/// in those counted, and the tokens of those held out ([`held_out`]).
fn split_counts(tokenized: &[(usize, Vec<u32>)]) -> (HashMap<u32, u64>, Vec<u32>) {
    let mut counts = HashMap::new();
    let mut held = Vec::new();
    for (i, tokens) in tokenized {
        if held_out(*i) {
            held.extend(tokens);
        } else {
            for &t in tokens {
                *counts.entry(t).or_insert(0) += 1;
            }
        }
    }
    (counts, held)
}
```
  Si `models::sha256_hex` no es `pub(crate)` desde `draft_vocab` (lo es: `pub(crate) fn sha256_hex`), no hay que cambiar nada. `eos_tokens` y `tokenize` ya son `pub` en `client.rs`.
- [ ] **Step 5: `main.rs`.** En `enum Command`, tras `Seed`:
```rust
    /// Calibrate a draft vocabulary on the answers of a model the network serves (development).
    #[command(hide = true)]
    DraftVocab(draft_vocab::DraftVocabArgs),
```
  En el `match` de despacho, tras `Some(Command::Seed(args)) => …`:
```rust
        Some(Command::DraftVocab(args)) => {
            let config = cli.net.client_config()?;
            let model = (cli.model_id)
                .context("draft-vocab needs --model-id: the model whose answers calibrate it")?;
            draft_vocab::run(args, config, model, cli.net.yes).await
        }
```
  (`computes` ya cae en `_ => false`: el subcomando no calcula, pregunta a la red.)
- [ ] **Step 6:** `client.rs`: `fn chat_prompt(` → `pub(crate) fn chat_prompt(`.
- [ ] **Step 7:** `cargo test --release -p iamule draft_vocab::` → 5 tests `ok`. `cargo run --release -p iamule -- draft-vocab --help` → muestra `--texts`, `--out`, `--size` (default 40000) y `--max-tokens` (default 512). Si `target\release\iamule.exe` está bloqueado por un nodo abierto, se salta esta comprobación y se anota.
- [ ] **Step 8:** fmt, clippy y la suite. Esperado: verde.

### Task 5: Calibrar la lista de Qwen (con el modelo real)

*(Solo si pasó la puerta Qwen.)*

**Files:** Create: `crates/iamule/vocab/qwen3.vocab` (lo escribe el subcomando), `.gitattributes`. Temporal (no se versiona): `target\draft-vocab\qwen3-4b.jsonl`.

- [ ] **Step 1:** crear `D:\apps\iamule\.gitattributes` con una sola línea, `*.vocab binary`. Con `core.autocrlf=true`, git podría tocar los bytes de un fichero binario y el SHA dejaría de cuadrar.
- [ ] **Step 2: compilar los dos ejecutables:** `cargo build --release` (CPU) y `build-cuda.bat` (gráfica). Si un nodo abierto bloquea un `.exe`, pedir al usuario que lo cierre. Nunca `taskkill`.
- [ ] **Step 3: un nodo que sirva el 4B.** Preguntar al usuario si ya tiene un nodo abierto y con qué modelo. Si no lo tiene o sirve otro, pedirle que en una consola aparte lance `.\target-cuda\release\iamule.exe --model-id qwen3-4b -y` y espere a «serving». No lanzarlo el agente en segundo plano sin avisar: es el nodo del usuario.
- [ ] **Step 4: generar las respuestas y la lista** (en segundo plano, `run_in_background`; ~30 min a ~55 tok/s, con 180 preguntas de hasta 512 tokens):
  `.\target\release\iamule.exe --model-id qwen3-4b draft-vocab --texts target\draft-vocab\qwen3-4b.jsonl --out crates\iamule\vocab\qwen3.vocab`
  Esperado: líneas `  n/180: … tokens, … tok/s`. Al final, `180 answers: N tokens counted (D distinct), H held out; the 40000 ids of the vocabulary hold P % of the held-out ones.` y `crates\iamule\vocab\qwen3.vocab sha256 <hex>`. Si se corta a medias, se relanza el mismo comando: continúa por la siguiente pregunta sin respuesta.
- [ ] **Step 5: puerta de cobertura (criterio exacto):**
  - `P ≥ 97.00`: seguir. Anotar N, D, H, P y el `<hex>`.
  - `P < 97.00`: relanzar con `--size 65536` (ya no pregunta nada: todas las respuestas están en el JSONL). Si ahora `P ≥ 97.00`, seguir con esa lista, cambiar `DRAFT_VOCAB_SIZE` a `65_536` y anotarlo. Si sigue por debajo, se abandona la parte Qwen: borrar `crates\iamule\vocab\qwen3.vocab`, anotar P en HANDOFF y seguir como «solo GLM» (Tarea 1, Step 5).
- [ ] **Step 6:** comprobar el tamaño: `(Get-Item crates\iamule\vocab\qwen3.vocab).Length` → `160012` (o `262156` con 65.536 ids).

### Task 6: Usar la lista en el cliente y el coordinador

**Files:** Modify: `crates/iamule/src/draft_vocab.rs` (listas compiladas e interruptor), `crates/iamule/src/client.rs` (`load_small` ~760, `ModelParts::load` ~818–895, `drafts_with` ~1257), `README.md` (párrafo de GLM, ~línea 47, y el de borradores de Qwen).

**Interfaces:**
```rust
// draft_vocab.rs
const QWEN3: &[u8] = include_bytes!("../vocab/qwen3.vocab");
pub(crate) fn builtin(model: ModelId) -> Option<DraftVocab>;
pub(crate) fn wanted(var: Option<&str>) -> Result<bool>;         // IAMULE_DRAFT_VOCAB
pub(crate) fn here(model: ModelId) -> Result<Option<DraftVocab>>;
// client.rs
fn load_small(file: ModelFile<'static>, device: &Device, vocab: Option<&DraftVocab>) -> Result<Stage>;
```

- [ ] **Step 1: tests primero** (en `mod tests` de `draft_vocab.rs`; `use sha2::{Digest, Sha256};`):
  - `the_built_in_vocabularies_are_the_calibrated_ones`: `assert_eq!(models::hex_of(Sha256::new_with_prefix(QWEN3)), "<hex de la Tarea 5>");`. Comentario: «a new calibration changes this on purpose».
  - `the_built_in_vocabularies_fit_their_heads`: `let qwen = builtin(ModelId::Qwen3_4b).unwrap();` → `qwen.ids().len() == DRAFT_VOCAB_SIZE`; todos los ids `< 151_936` (filas de la cabeza de todos los Qwen3 y del 0.6B); `qwen.contains(151_643)` y `qwen.contains(151_645)` (`<|endoftext|>` y `<|im_end|>`). Para `Qwen3_14b`, `Qwen3_30bA3b`, `Qwen3_4b2507` y `Qwen3_30bA3b2507`, `builtin(m) == Some(qwen.clone())`. `builtin(ModelId::Glm47Flash) == None` (lo cambia la Tarea 7).
  - `the_draft_vocabulary_is_on_unless_told_not`: `wanted(None)`, `wanted(Some("1"))` y `wanted(Some(" 1 "))` dan `true`; `wanted(Some("0"))` da `false`; `wanted(Some("yes"))` da `Err`, con un mensaje que contiene `"IAMULE_DRAFT_VOCAB"`.
  - Tests con modelos reales, `#[ignore]` (añadir `use iamule_model::{GgufFile, ModelConfig, Stage, StageSpec, generate, generate_speculative};`, `use candle_core::Device;` y `use crate::client::chat_prompt;`):

```rust
    fn models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
    }

    /// The whole model `name` of `models/`, on the CPU.
    fn load_whole(name: &str) -> Stage {
        let path = models_dir().join(name);
        let config = ModelConfig::read(&path).unwrap();
        let spec = StageSpec::full(&config);
        Stage::load(&mut GgufFile::open(&path).unwrap(), spec, &Device::Cpu).unwrap()
    }

    fn block_on<F: Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(f)
    }

    /// Four held-out questions of the corpus, in Qwen's chat format.
    fn held_out_questions(tokenizer: &Tokenizer) -> Vec<Vec<u32>> {
        let prompts = prompts();
        [3, 7, 11, 15]
            .iter()
            .map(|&i| {
                let messages = [Message {
                    role: "user".into(),
                    content: prompts[i].clone(),
                }];
                tokenize(tokenizer, &chat_prompt(&messages, ModelId::Qwen3_4b)).unwrap()
            })
            .collect()
    }

    /// Drafting among the calibrated tokens changes no token of the text and
    /// loses few drafts: Qwen3-4B on the CPU, the 0.6B whole and cut.
    #[test]
    #[ignore = "real models: Qwen3-4B and the 0.6B draft in models/, ~4 GB, ~10 min"]
    fn a_draft_cut_to_its_vocabulary_writes_what_plain_generation_writes() {
        let tokenizer = Tokenizer::from_file(models_dir().join(models::TOKENIZER.name)).unwrap();
        let eos = eos_tokens(&tokenizer, ModelId::Qwen3_4b);
        let vocab = builtin(ModelId::Qwen3_4b).unwrap();
        let mut target = load_whole(models::TARGET.name);
        let mut whole = load_whole(models::DRAFT.name);
        let mut cut = load_whole(models::DRAFT.name).with_draft_vocab(&vocab).unwrap();
        let (mut drafted, mut accepted) = ([0usize; 2], [0usize; 2]);
        for prompt in held_out_questions(&tokenizer) {
            let (plain, _) = block_on(generate(&mut target, &prompt, 128, &eos)).unwrap();
            for (i, draft) in [&mut whole, &mut cut].into_iter().enumerate() {
                let (tokens, stats) =
                    block_on(generate_speculative(&mut target, draft, &prompt, 128, 4, &eos))
                        .unwrap();
                assert_eq!(tokens, plain, "draft {i}");
                drafted[i] += stats.drafted;
                accepted[i] += stats.accepted;
            }
        }
        let rate = |i: usize| accepted[i] as f64 / drafted[i] as f64;
        eprintln!(
            "drafts accepted: {:.1} % whole, {:.1} % cut to {} ids",
            rate(0) * 100.0,
            rate(1) * 100.0,
            vocab.ids().len()
        );
        assert!(rate(1) >= rate(0) - 0.03, "the cut draft loses too many drafts");
    }

    /// The 0.6B drafting for itself among the calibrated tokens: it fails
    /// only where its own token is not among them.
    #[test]
    #[ignore = "real model: the 0.6B draft in models/, ~2 min"]
    fn the_draft_cut_to_its_vocabulary_agrees_with_itself_whole() {
        let tokenizer = Tokenizer::from_file(models_dir().join(models::TOKENIZER.name)).unwrap();
        let eos = eos_tokens(&tokenizer, ModelId::Qwen3_4b);
        let vocab = builtin(ModelId::Qwen3_4b).unwrap();
        let mut target = load_whole(models::DRAFT.name);
        let mut cut = load_whole(models::DRAFT.name).with_draft_vocab(&vocab).unwrap();
        let (mut drafted, mut accepted) = (0, 0);
        for prompt in held_out_questions(&tokenizer) {
            let (plain, _) = block_on(generate(&mut target, &prompt, 128, &eos)).unwrap();
            let (tokens, stats) =
                block_on(generate_speculative(&mut target, &mut cut, &prompt, 128, 4, &eos))
                    .unwrap();
            assert_eq!(tokens, plain);
            drafted += stats.drafted;
            accepted += stats.accepted;
        }
        let rate = accepted as f64 / drafted as f64;
        eprintln!("the 0.6B drafting for itself among {} ids: {:.1} % accepted", vocab.ids().len(), rate * 100.0);
        assert!(rate >= 0.90, "{rate}");
    }
```
  (El umbral de 0,90 sale de que, con k = 4 y una cobertura c ≈ 0,975, la aceptación esperada es (c + c² + c³ + c⁴)/4 ≈ 0,95.)
- [ ] **Step 2:** `cargo test --release -p iamule draft_vocab::` → falla al compilar.
- [ ] **Step 3: implementar en `draft_vocab.rs`:**

```rust
/// Qwen's, calibrated on Qwen3-4B's answers (`iamule draft-vocab`, plan
/// 2026-11-21): every Qwen rung drafts with the same 0.6B and tokenizer.
const QWEN3: &[u8] = include_bytes!("../vocab/qwen3.vocab");

/// The draft vocabulary of `model`, if it has one.
pub(crate) fn builtin(model: ModelId) -> Option<DraftVocab> {
    let bytes = match model {
        ModelId::Glm47Flash => return None,
        _ => QWEN3,
    };
    Some(DraftVocab::from_bytes(bytes).expect("the built-in draft vocabulary is valid"))
}

/// Whether drafts propose among the calibrated tokens only: `var` (the value
/// of `IAMULE_DRAFT_VOCAB`) is 1 or unset, the default; 0 is among them all.
pub(crate) fn wanted(var: Option<&str>) -> Result<bool> {
    match var.map(str::trim) {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => bail!(
            "IAMULE_DRAFT_VOCAB is {other:?}: expected 1 (drafts among the calibrated \
             tokens, the default) or 0 (among them all)"
        ),
    }
}

/// The draft vocabulary of `model` on this machine, as `IAMULE_DRAFT_VOCAB` says.
pub(crate) fn here(model: ModelId) -> Result<Option<DraftVocab>> {
    let on = wanted(std::env::var("IAMULE_DRAFT_VOCAB").ok().as_deref())?;
    Ok(if on { builtin(model) } else { None })
}
```
  (añadir `bail` al `use anyhow::{…}`).
- [ ] **Step 4: `client.rs`.**
  - `use`: `use crate::draft_vocab;` e `iamule_model::DraftVocab` (en el `use iamule_model::{…}` que ya hay).
  - `load_small` (~línea 760):
```rust
/// The small draft model of `file`, loaded from its GGUF onto `device`, its
/// head cut to `vocab` if given.
fn load_small(
    file: ModelFile<'static>,
    device: &Device,
    vocab: Option<&DraftVocab>,
) -> Result<Stage> {
    let path = models::default_dir().join(file.name);
    let config = ModelConfig::read(&path)?;
    let stage = Stage::load(
        &mut GgufFile::open(&path)?,
        StageSpec::full(&config),
        device,
    )?;
    match vocab {
        Some(vocab) => stage.with_draft_vocab(vocab),
        None => Ok(stage),
    }
}
```
  - `ModelParts::load`: tras `let kind = draft_kind_here(model)?;` (~línea 840) añadir `let vocab = draft_vocab::here(model)?;` (se mueve dentro de la clausura de `spawn_blocking`). Dentro: `Arc::new(load_small(file, &device)?)` → `Arc::new(load_small(file, &device, vocab.as_ref())?)`. Y justo antes de `anyhow::Ok(Some((ends, config, Loaded::Mtp(Box::new(mtp), mtp_ends))))`:
```rust
            // The MTP proposes from a copy of the head cut to the vocabulary;
            // the ends keep theirs whole.
            let mtp = match &vocab {
                Some(vocab) => mtp.with_draft_vocab(mtp_ends.as_deref().unwrap_or(&ends), vocab)?,
                None => mtp,
            };
```
  - `drafts_with` (~línea 1257):
```rust
    pub async fn drafts_with(&self, model: ModelId) -> Result<String> {
        let among = |vocab: Option<&DraftVocab>| {
            vocab.map_or(String::new(), |v| {
                format!(", among {} calibrated tokens (IAMULE_DRAFT_VOCAB)", v.ids().len())
            })
        };
        Ok(match &self.parts(model).await?.draft {
            DraftSource::None => "nothing (one token per call to the nodes)".into(),
            DraftSource::Model(stage) => match model.draft() {
                Some(file) => format!("the small model {}{}", file.name, among(stage.draft_vocab())),
                None => "a small model".into(),
            },
            DraftSource::Mtp { mtp, k, .. } => format!(
                "the model's MTP layer, {k} token(s) per call (IAMULE_MTP_DRAFT){}",
                among(mtp.draft_vocab())
            ),
        })
    }
```
  (Si el plan del borrador del contexto añadió variantes a `DraftSource`, se dejan como estén.)
- [ ] **Step 5: README.** Al final del párrafo de GLM (~línea 47, tras la frase de `IAMULE_MTP_DRAFT`), y en el párrafo que habla del borrador 0.6B de los Qwen (buscar `0.6B`), añadir la misma frase: «Drafts propose only among 40,000 tokens calibrated on the model's own answers (a smaller, cheaper output layer); the text is the same, since the model checks every token. `IAMULE_DRAFT_VOCAB=0`, read by whoever generates, drafts among them all.»
- [ ] **Step 6:** `cargo test --release -p iamule draft_vocab::` → los 3 tests no ignorados `ok`.
- [ ] **Step 7: tests reales, uno tras otro:**
  `cargo test --release -p iamule -- --ignored --test-threads=1 --nocapture the_draft_cut_to_its_vocabulary_agrees_with_itself_whole`
  Esperado: `ok` y `the 0.6B drafting for itself among 40000 ids: A % accepted`, con A ≥ 90.
  `cargo test --release -p iamule -- --ignored --test-threads=1 --nocapture a_draft_cut_to_its_vocabulary_writes_what_plain_generation_writes`
  Esperado: `ok` y `drafts accepted: X % whole, Y % cut to 40000 ids`, con Y ≥ X − 3. Si falla `assert_eq!(tokens, plain)`, es un error de traducción de ids o de recorte: se para y se arregla, no se relaja. Si falla solo la aceptación, se anotan X e Y y se vuelve a la Tarea 5 con `--size 65536`.
- [ ] **Step 8:** fmt, clippy y la suite. Esperado: verde.

### Task 7: La lista del GLM (para el MTP)

*(Solo si pasó la puerta GLM.)* El GLM no está en este PC y servirlo pide ~40 GB de RAM entre nodos. Por eso la lista se calibra con las **respuestas del Qwen de la Tarea 5 retokenizadas con el tokenizador del GLM**: mismo corpus y mismos idiomas. Si la Tarea 5 se saltó, se generan primero las respuestas con su Steps 2–4, cambiando solo `--out` por `target\draft-vocab\qwen3-discarded.vocab`. Cuando la red sirva el GLM, se recalibra con sus propias respuestas (Prueba real, paso D).

**Files:** Create: `crates/iamule/vocab/glm-4.7-flash.vocab`. Modify: `crates/iamule/src/draft_vocab.rs`.

- [ ] **Step 1:** `.\target\release\iamule.exe --model-id glm-4.7-flash draft-vocab --texts target\draft-vocab\qwen3-4b.jsonl --out crates\iamule\vocab\glm-4.7-flash.vocab -y`
  No pregunta nada a la red (las 180 respuestas ya están). Baja el tokenizador del GLM (20 MB) si falta. Esperado: la línea de resumen con P y `… sha256 <hex>`.
- [ ] **Step 2: puerta de cobertura:** la misma regla que en la Tarea 5, Step 5 (97,00 %; si no llega, se reintenta con `--size 65536`; si tampoco, se abandona la parte GLM, se borra el fichero y se anota).
- [ ] **Step 3: tests primero:** en `the_built_in_vocabularies_are_the_calibrated_ones`, añadir `assert_eq!(models::hex_of(Sha256::new_with_prefix(GLM)), "<hex>")`. En `the_built_in_vocabularies_fit_their_heads`, cambiar la aserción del GLM por: `let glm = builtin(ModelId::Glm47Flash).unwrap();`, todos sus ids `< 154_880` (filas de `output.weight` del GLM) y `glm.contains(id)` para los tres `eos_tokens` del GLM. Esos ids se sacan con `Tokenizer::from_file(models_dir().join(models::GLM_TOKENIZER.name))`, y si el tokenizador no está en `models/`, el test lo dice con `expect("the GLM tokenizer, downloaded by Task 7")`.
- [ ] **Step 4: implementar:** `const GLM: &[u8] = include_bytes!("../vocab/glm-4.7-flash.vocab");` (con el comentario «calibrated on Qwen3-4B's answers in GLM's tokens until the network serves GLM») y en `builtin`: `ModelId::Glm47Flash => GLM,`.
- [ ] **Step 5:** `cargo test --release -p iamule draft_vocab::` → `ok`. Después, fmt, clippy y la suite.

### Prueba real

Con el usuario delante (abre él los nodos). Para cada caso: tres preguntas fijas, `--max-tokens 300`. Se anotan tok/s y el porcentaje de borradores aceptados, con lista (por defecto) y sin ella (`$env:IAMULE_DRAFT_VOCAB='0'`; para volver a la lista: `Remove-Item Env:IAMULE_DRAFT_VOCAB`). Las preguntas: `"Explica la inflación a un niño de diez años."`, `"Write a Rust function that parses a date in YYYY-MM-DD format."`, `"Resume en cinco puntos la historia de Internet."`.

- [ ] **A. Borrador en CPU, todo CPU (texto idéntico obligatorio).** Consola 1: `$env:IAMULE_DEVICE='cpu'; .\target\release\iamule.exe --model-id qwen3-4b -y`. Consola 2, con cada pregunta:
  `.\target\release\iamule.exe --model-id qwen3-4b ask --local --max-tokens 300 "<pregunta>" > con.txt`, luego lo mismo con `IAMULE_DRAFT_VOCAB=0` y salida en `sin.txt`, y `fc.exe /b con.txt sin.txt`.
  Esperado: «FC: no se encontraron diferencias» (o «no differences encountered») en las tres. «Drafting with the small model Qwen3-0.6B-Q8_0.gguf, among 40000 calibrated tokens». Aceptación con lista ≥ sin lista − 3 puntos.
- [ ] **B. Borrador en CPU con las capas en la gráfica (el caso de la ganancia).** Consola 1: `.\target-cuda\release\iamule.exe --model-id qwen3-4b -y`. Consola 2: el `ask --local` de A con `target\release` (CPU), con y sin lista. Esperado: tok/s con lista ≥ sin lista en al menos 2 de las 3 preguntas; aceptación ≥ sin lista − 3 puntos. El texto puede diferir (capas en gráfica: HANDOFF); se anota si difiere.
- [ ] **C. Portátil** (`git pull`, `cargo build --release`): con el nodo de B en este PC, en el portátil `.\target\release\iamule.exe --model-id qwen3-4b ask --local …`, con y sin lista. Mismo criterio que en B.
- [ ] **D. GLM** (solo si la red sirve `glm-4.7-flash`: `iamule status` lo lista; si no, se anota «pendiente: sin GLM en la red» y se salta). `ask --local --model-id glm-4.7-flash`, con y sin lista. Esperado: «the model's MTP layer, 2 token(s) per call (IAMULE_MTP_DRAFT), among 40000 calibrated tokens», tok/s con lista ≥ sin lista y aceptación ≥ sin lista − 3 puntos. Además, recalibrar con sus propias respuestas: `.\target\release\iamule.exe --model-id glm-4.7-flash draft-vocab --texts target\draft-vocab\glm-4.7-flash.jsonl --out crates\iamule\vocab\glm-4.7-flash.vocab`. Si sube P, se actualiza el SHA del test.
- [ ] **Decisión final (criterio exacto):** si en B y en C (y en D si se hizo) los tok/s con lista quedan por debajo de los de sin lista en las 3 preguntas, o la aceptación cae más de 3 puntos, `wanted(None)` pasa a devolver `false` (la lista queda apagada por defecto y se enciende con `IAMULE_DRAFT_VOCAB=1`). Entonces se cambian el test `the_draft_vocabulary_is_on_unless_told_not` y la frase del README, y se anota. Si no, se queda encendida.

### Cierre

- [ ] `/simplify` sobre todos los cambios del plan; aplicar lo que mejore el código.
- [ ] `/code-review` sobre el diff; arreglar lo que salga, o dejarlo anotado con el motivo si es menor y se deja a propósito.
- [ ] Verificación final, todo en verde: `cargo fmt --check`, `cargo clippy --all-targets --release` (sin avisos), `cargo test --release -- --skip models::tests`, y `build-cuda.bat` compila.
- [ ] `HANDOFF.md`: una sección «Vocabulario de borrador (2026-11-21)» con los números de la Tarea 1 (X, Y, Z, S, W, C, G), la cobertura P y el SHA de cada lista, la aceptación de los tests reales, la tabla de la prueba real (A–D: tok/s y aceptación con y sin lista), la decisión final y lo pendiente (recalibrar el GLM con sus respuestas cuando la red lo sirva). Recordar que no hay nada commiteado.
