# Borrador desde el contexto (lookup drafting): plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** que cada conversación proponga como borrador, además del modelo pequeño o del MTP, lo que siguió la última vez a sus últimos tokens (*prompt lookup decoding*): si los últimos 3–5 tokens (prompt + lo generado) ya salieron antes, se propone lo que vino detrás, en bloques que crecen 4 → 8 → 15 mientras se acierta y vuelven a 4 al fallar. Se verifica en una vuelta como el especulativo de hoy, así que el texto es el de la generación greedy (en CPU, los mismos bits). Vale para Qwen (con o sin modelo pequeño, también en el coordinador en gráfica que hoy va sin borrador) y para GLM (MTP).

**Architecture:** un módulo nuevo y puro `crates/iamule-model/src/lookup.rs` (`Lookup`: busca la n-grama y lleva el tamaño de bloque). Los dos bucles de `generate.rs` (`continue_pipelined_stream` para modelo pequeño o ninguno, `continue_hidden_stream` para el MTP) reciben un `lookup: usize` (tokens máximos por llamada; 0 = apagado) y, antes de cada llamada, si la búsqueda da un bloque **más largo** que lo que el borrador tiene preparado, ese bloque va en su lugar. Las llamadas de comprobación nunca pasan de `ROWWISE_MAX = 16` filas (`CHECKED_MAX = 15` borradores + el token confirmado). El cliente (`Prepared::answer`) lo enciende siempre (máx. 15) salvo `IAMULE_LOOKUP=<n>`; `bench` lo mide como columna propia.

**Tech Stack:** Rust, candle 0.11.1 (copia en `vendor/candle-core`), tokio. Sin dependencias nuevas.

**Origen:** `HANDOFF.md`, «Ideas de HyperQwen», idea (1).

## Global Constraints

- **El texto no cambia.** En CPU, con lookup o sin él, mismos tokens que `generate` (greedy, un token por llamada). Por eso ninguna llamada de comprobación pasa de `ROWWISE_MAX` filas (`crates/iamule-model/src/stage.rs`): hasta 16 filas, la atención, el MLA y los expertos van fila a fila y los `Linear` Q4_K usan una sola rutina por debajo de 32 filas. En GPU se mantiene la tolerancia de siempre (no se exige igualdad de bits).
- Código, identificadores, comentarios y tests **en inglés**, al estilo del código de alrededor (comentarios que dicen el porqué, nombres de test que son frases). SOLID práctico: nada de traits ni capas nuevas; un `struct` y una función pura.
- **Sin `git commit`, `git add` ni nada que cambie git**: lo decide el usuario.
- **Al final de cada tarea**, los tres en verde, en este orden, desde `D:\apps\iamule`:
  1. `cargo fmt --check` → sin salida (si falla: `cargo fmt` y repetir).
  2. `cargo clippy --all-targets --release` → termina sin ningún `warning:`.
  3. `cargo test --release -- --skip models::tests` → todas las líneas `test result: ok.`, 0 failed.
- Tests con modelos reales (`#[ignore]`, `IAMULE_TEST_MODEL`): **solo** con `-- --ignored --test-threads=1` (15 GB de RAM; en paralelo cargan varios modelos y el PC se queda sin memoria).
- **Nunca `taskkill /IM iamule.exe`**: el usuario puede tener su nodo abierto. Si `cargo build --release` falla con «Acceso denegado»/«being used by another process» sobre `target\release\iamule.exe` (o `build-cuda.bat` sobre `target-cuda\release\iamule.exe`), hay un nodo abierto: parar y pedir al usuario que lo cierre.
- PowerShell 5.1: sin `&&` (usar `;` o `; if ($?) { … }`).
- Build con gráfica en este PC: `build-cuda.bat` (deja `target-cuda\release\iamule.exe`; las DLL de CUDA ya están en `target-cuda\release\cuda`).
- Números de línea: aproximados (del árbol a 2026-11-21, antes del plan del modo medido); buscar siempre por el nombre de la función.

## Dónde encaja con el plan del modo medido (`2026-11-21-modo-medido.md`)

Ese plan se ejecuta antes y decide el **modo** (normal/especulativo) por lo medido, también en el cliente; toca previsiblemente `Prepared::answer` (el cálculo de `ahead`, hoy líneas ~466–474 de `client.rs`), quizá `DraftSource::ahead` y la salida de `ask.rs`. Este plan no depende de sus detalles:

- El lookup es **independiente del modo**: se pasa `lookup` aunque el modo elegido sea «normal» (`ahead = 0`). No llama a ningún modelo; su único coste son filas de más en una llamada cuando hay coincidencia, y el bloque arranca corto (4) y vuelve a 4 al fallar.
- En la Tarea 4, `let lookup = …` va **junto a donde ese plan decida `ahead`**, sin cambiar su decisión; `chat.turn(…)` recibe `ahead` (el suyo) y `lookup` (este).
- Si el modo medido usa `GenStats::acceptance()` para juzgar el borrador, desde la Tarea 2 `drafted`/`accepted` incluyen lo propuesto por lookup: para juzgar solo el modelo/MTP, usar `(accepted - looked_up_accepted) / (drafted - looked_up)`. Si ese plan ya hace esa cuenta con otro nombre, dejar una nota en HANDOFF (no cambiarlo aquí).
- Si su código ya cambió las líneas citadas, aplicar el mismo cambio sobre el código que haya (los fragmentos de abajo dicen qué añadir, no qué borrar de lo suyo).

## Parámetros (decididos)

| Constante | Valor | Por qué |
|---|---|---|
| `LOOKUP_NGRAM_MAX` | 5 | Se prueba primero la coincidencia más larga (más fiable). |
| `LOOKUP_NGRAM_MIN` | 3 | Con 2 tokens coincide por casualidad («of the») y quitaría el sitio a un buen borrador. |
| `LOOKUP_FIRST` | 4 | Primer bloque y bloque tras un fallo: un fallo cuesta como mucho 5 filas. |
| `LOOKUP_MAX` | `CHECKED_MAX` = `ROWWISE_MAX - 1` = 15 | Con el token confirmado, 16 filas: el límite fila a fila. |
| Crecimiento | ×2 si se aceptó todo lo propuesto (4 → 8 → 15) | «Bloque largo solo mientras se copia». |
| Ocurrencia | la **más reciente** anterior de la n-grama | Lo más cercano suele ser lo que se está copiando. |
| Prioridad | lookup gana si propone **más** tokens que el borrador tiene listos (`found.len() > ahead.len()` en el bucle del modelo pequeño; `found.len() > k` en el del MTP) | Regla única, sin medidas. |
| Por defecto | encendido con 15 en `ask`/`api`/coordinador; `IAMULE_LOOKUP=0..15` lo cambia (0 = apagado) | Como `IAMULE_MTP_DRAFT`. |

## Review Focus

1. **Igualdad con greedy:** ninguna llamada de comprobación pasa de 16 filas (`sent` acotado a `CHECKED_MAX`, bloque ≤ 15); los tests de igualdad cubren con y sin modelo pequeño, con MTP, con `eos` dentro, con `max_new` pequeños y con aciertos y fallos del lookup.
2. **Invariantes de los cachés del borrador:** cuando el lookup sustituye a `ahead`, `draft_cached` baja a `tokens.len() + común` (`continue_pipelined_stream`); en el MTP se sigue llamando a `propose(…, 0)` para que su caché siga la conversación (`draft_valid` correcto en el turno siguiente).
3. **Coste cuando no hay nada que copiar:** la búsqueda es lineal en los tokens de la conversación (3 barridas por llamada); no se reserva nada ni se llama a ningún modelo.
4. **Estadísticas:** `drafted/accepted` siguen contando todo lo propuesto; `looked_up/looked_up_accepted` es la parte del lookup.

---

### Task 1: `Lookup`, la búsqueda en el contexto (`iamule-model`, puro)

**Files:** Create: `crates/iamule-model/src/lookup.rs`. Modify: `crates/iamule-model/src/generate.rs` (constante `CHECKED_MAX`, arriba, tras `CHUNK` ~línea 19), `crates/iamule-model/src/lib.rs` (módulo y exports, líneas ~3–36).

**Interfaces:**
```rust
// generate.rs
/// The most draft tokens one call checks: with the token they follow, the call
/// stays within [`ROWWISE_MAX`] rows, each computed alone, so the text is plain
/// generation's whatever was drafted.
pub const CHECKED_MAX: usize = ROWWISE_MAX - 1;

// lookup.rs
pub const LOOKUP_MAX: usize = CHECKED_MAX;
pub struct Lookup { max: usize, block: usize }
impl Lookup {
    pub fn new(max: usize) -> Self;
    pub fn propose<'a>(&self, tokens: &'a [u32], room: usize) -> &'a [u32];
    pub fn checked(&mut self, proposed: usize, accepted: usize);
}
```

- [ ] **Step 1: `CHECKED_MAX` en `generate.rs`.** Añadir `use crate::stage::ROWWISE_MAX;` a los `use` de arriba (tras `use candle_core::Tensor;`, ~línea 14) y, justo después de `pub const CHUNK: usize = 512;` (~línea 19), la constante `CHECKED_MAX` de la interfaz con su doc.

- [ ] **Step 2: escribir los tests (fallan: no existe el módulo).** Crear `crates/iamule-model/src/lookup.rs` con solo el módulo de tests de abajo y, en `lib.rs`, añadir `mod lookup;` tras `mod layout`… en orden alfabético: entre `pub mod layout;` y `mod mla;` (línea ~11–12).

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage::ROWWISE_MAX;

    #[test]
    fn what_followed_the_last_tokens_before_is_proposed() {
        // [1, 2, 3] ends the tokens and appeared at 0: what followed it then.
        assert_eq!(continuation(&[1, 2, 3, 4, 5, 1, 2, 3], 15), [4, 5, 1, 2, 3]);
    }

    #[test]
    fn at_most_max_tokens_are_proposed() {
        assert_eq!(continuation(&[1, 2, 3, 4, 5, 1, 2, 3], 2), [4, 5]);
        assert!(continuation(&[1, 2, 3, 4, 5, 1, 2, 3], 0).is_empty());
    }

    #[test]
    fn the_latest_occurrence_is_followed() {
        assert_eq!(continuation(&[1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3], 15), [8, 1, 2, 3]);
    }

    #[test]
    fn the_longest_match_wins() {
        // [9, 1, 2, 3] appeared at 0; [1, 2, 3] alone, later at 6.
        let tokens = [9, 1, 2, 3, 7, 5, 1, 2, 3, 8, 9, 1, 2, 3];
        assert_eq!(continuation(&tokens, 15), [7, 5, 1, 2, 3, 8, 9, 1, 2, 3]);
    }

    #[test]
    fn runs_shorter_than_the_minimum_are_not_looked_for() {
        // [1, 2] appeared before, [9, 1, 2] did not.
        assert!(continuation(&[1, 2, 9, 1, 2], 15).is_empty());
    }

    #[test]
    fn nothing_to_look_up_in_too_few_tokens() {
        assert!(continuation(&[], 15).is_empty());
        assert!(continuation(&[1, 2, 3], 15).is_empty());
    }

    #[test]
    fn the_run_grows_while_right_and_starts_short_after_a_miss() {
        let mut look = Lookup::new(LOOKUP_MAX);
        assert_eq!(look.block, LOOKUP_FIRST);
        look.checked(4, 4);
        assert_eq!(look.block, 8);
        look.checked(8, 8);
        assert_eq!(look.block, LOOKUP_MAX);
        look.checked(15, 15);
        assert_eq!(look.block, LOOKUP_MAX);
        look.checked(15, 3);
        assert_eq!(look.block, LOOKUP_FIRST);
        // Nothing proposed: nothing learned.
        look.checked(0, 0);
        assert_eq!(look.block, LOOKUP_FIRST);
        // A shorter run than the block, all of it right, still grows it.
        look.checked(2, 2);
        assert_eq!(look.block, 8);
    }

    #[test]
    fn a_lookup_proposes_within_its_block_and_the_room_left() {
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3];
        let look = Lookup::new(LOOKUP_MAX);
        assert_eq!(look.propose(&tokens, 15), [4, 5, 6, 7]);
        assert_eq!(look.propose(&tokens, 2), [4, 5]);
        assert!(Lookup::new(0).propose(&tokens, 15).is_empty());
        let mut small = Lookup::new(2);
        assert_eq!(small.propose(&tokens, 15), [4, 5]);
        small.checked(2, 2);
        assert_eq!(small.block, 2);
    }

    #[test]
    fn the_longest_run_keeps_a_check_row_by_row() {
        assert_eq!(LOOKUP_MAX + 1, ROWWISE_MAX);
        let mut look = Lookup::new(99);
        for _ in 0..5 {
            look.checked(look.block, look.block);
        }
        assert_eq!(look.block, LOOKUP_MAX);
    }
}
```

Ejecutar `cargo test --release -p iamule-model lookup::` → **no compila** (`continuation`, `Lookup`, `LOOKUP_*` no existen). Es lo esperado.

- [ ] **Step 3: implementar.** Encima del módulo de tests de `lookup.rs`:

```rust
//! Drafts looked up in the conversation itself (prompt lookup decoding): when
//! its last few tokens appeared before, what followed them then is proposed
//! now. It runs no model, so it drafts for any target (with a small draft
//! model, GLM's MTP layer or nothing), and checked like any draft it leaves
//! the text as it was. The run proposed grows while it keeps being right (an
//! answer copying from its prompt: code being edited, a quote) and starts
//! short again after a miss, so a wrong guess costs a few rows of one call.

use crate::generate::CHECKED_MAX;

/// The shortest run of last tokens looked for: shorter ones match by chance.
const LOOKUP_NGRAM_MIN: usize = 3;
/// The longest run of last tokens looked for; the longest match wins.
const LOOKUP_NGRAM_MAX: usize = 5;
/// Tokens proposed the first time, and again after a miss.
const LOOKUP_FIRST: usize = 4;
/// The most tokens proposed per call: a check stays row by row.
pub const LOOKUP_MAX: usize = CHECKED_MAX;

/// What followed, where it last appeared before, the longest run of
/// `LOOKUP_NGRAM_MAX` down to `LOOKUP_NGRAM_MIN` tokens that ends `tokens`: at
/// most `max` tokens, none if no such run appeared before.
fn continuation(tokens: &[u32], max: usize) -> &[u32] {
    if max == 0 {
        return &[];
    }
    for n in (LOOKUP_NGRAM_MIN..=LOOKUP_NGRAM_MAX).rev() {
        let Some(tail_start) = tokens.len().checked_sub(n) else {
            continue;
        };
        let tail = &tokens[tail_start..];
        // The latest earlier occurrence: one that starts before the tail does.
        if let Some(start) = (0..tail_start).rev().find(|&s| tokens[s..s + n] == *tail) {
            let from = start + n;
            return &tokens[from..(from + max).min(tokens.len())];
        }
    }
    &[]
}

/// The lookup of one turn: how long a run it proposes now.
#[derive(Debug, Clone)]
pub struct Lookup {
    max: usize,
    block: usize,
}

impl Lookup {
    /// Proposing at most `max` tokens per call (0: never; at most [`LOOKUP_MAX`]).
    pub fn new(max: usize) -> Self {
        let max = max.min(LOOKUP_MAX);
        Self {
            max,
            block: LOOKUP_FIRST.min(max),
        }
    }

    /// The run it proposes to follow `tokens` (the prompt and what the target
    /// confirmed), at most `room` tokens; empty if there is none.
    pub fn propose<'a>(&self, tokens: &'a [u32], room: usize) -> &'a [u32] {
        continuation(tokens, self.block.min(room))
    }

    /// The target accepted `accepted` of the `proposed` tokens it proposed
    /// last: all of them doubles the next run (up to its most), a miss starts
    /// it short again.
    pub fn checked(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        self.block = if accepted >= proposed {
            (self.block * 2).min(self.max)
        } else {
            LOOKUP_FIRST.min(self.max)
        };
    }
}
```

En `lib.rs`, tras el `pub use generate::{…};` (~línea 23–27), añadir `pub use lookup::{LOOKUP_MAX, Lookup};` y meter `CHECKED_MAX` en la lista de `pub use generate::{…}` (orden alfabético: `CHECKED_MAX, CHUNK, Continued, …`).

- [ ] **Step 4:** `cargo test --release -p iamule-model lookup::` → `test result: ok. 9 passed`.
- [ ] **Step 5:** checks globales (fmt, clippy sin avisos, suite). Si clippy avisa de `LOOKUP_MAX`/`Lookup` sin usar fuera de tests: no debería (son `pub` y exportados); si avisa de `dead_code` en `Lookup::checked`/`propose`, comprobar que están `pub`.

### Task 2: el bucle del modelo pequeño (o ninguno) usa el lookup (`continue_pipelined_stream`)

**Files:** Modify: `crates/iamule-model/src/generate.rs` (`GenStats` ~31–41; `continue_pipelined_stream` ~241–357; `generate_pipelined_stream` ~190–211; tests: `ToyLm` ~477–505, `turn` ~707–719, `without_drafting_the_draft_is_never_called` ~787–805), `crates/iamule-model/src/lib.rs` (exports), `crates/iamule/src/conversation.rs` (línea ~71, solo para que compile: pasar `0`, la Tarea 4 lo cambia).

**Interfaces:**
```rust
pub struct GenStats {
    // … los de hoy …
    /// Of `drafted` and `accepted`, those looked up in the conversation ([`crate::Lookup`]).
    pub looked_up: usize,
    pub looked_up_accepted: usize,
}

/// The draft of a conversation without one: never called, since no draft
/// tokens are asked for (`max_ahead` 0).
pub struct NoDraft;

#[allow(clippy::too_many_arguments)]
pub async fn continue_pipelined_stream<T: GreedyLm, D: GreedyLm>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    reuse: Reuse,
    max_new: usize,
    max_ahead: usize,
    lookup: usize, // NEW: most tokens per call looked up in the conversation (0: none)
    eos: &[u32],
    on_tokens: impl FnMut(&[u32]),
) -> Result<Continued>;

/// Greedy generation drafting only from the conversation itself.
pub async fn generate_lookup<T: GreedyLm>(
    target: &mut T,
    prompt: &[u32],
    max_new: usize,
    lookup: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, GenStats)>;
```

- [ ] **Step 1: `GenStats`.** Añadir los dos campos de la interfaz al final del `struct GenStats` (tras `elapsed`). Todos los literales de `GenStats` del workspace usan `..Default::default()`/`..GenStats::default()` (comprobado: `api.rs` ~868, `asker.rs` ~458, `selftest.rs` ~745 y ~981, `generate.rs::generate_stream`), así que no hay que tocarlos.

- [ ] **Step 2: tests (fallan).** En el `mod tests` de `generate.rs`:

  a) Dar a `ToyLm` un registro de filas por llamada: campo `rows: Vec<usize>` (inicializado `Vec::new()` en `ToyLm::new`) y en `argmax`, tras `self.calls += 1;`, `self.rows.push(tokens.len());`.

  b) Añadir, tras `pipelined_stops_at_eos` (final del módulo), estos ayudantes y tests (`use crate::lookup::LOOKUP_MAX;` y `use crate::stage::ROWWISE_MAX;` al principio del bloque nuevo):

```rust
    use crate::lookup::LOOKUP_MAX;
    use crate::stage::ROWWISE_MAX;

    /// s0 = 5, s(i+1) = target_rule(s(i)): 100 distinct tokens before it repeats
    /// (7 has order 100 mod 101, and 5 is not the fixed point, 50).
    fn orbit(n: usize) -> Vec<u32> {
        std::iter::successors(Some(5), |&t| Some(target_rule(t)))
            .take(n)
            .collect()
    }

    /// A prompt that holds its answer: s0..s59, then s0 s1 s2 again, so the
    /// target goes on with s3 s4 … as the prompt did.
    fn copying_prompt() -> Vec<u32> {
        let s = orbit(60);
        s.iter().chain(&s[..3]).copied().collect()
    }

    /// A prompt whose copy goes wrong: s0..s5, 100 100 100, s0 s1 s2. Looked
    /// up, s3 is followed by s4 s5 (right) and then 100 (wrong: s6 is 63).
    fn misleading_prompt() -> Vec<u32> {
        let s = orbit(6);
        s.iter().chain(&[100, 100, 100]).chain(&s[..3]).copied().collect()
    }

    fn plain_from(prompt: &[u32], max_new: usize, eos: &[u32]) -> Vec<u32> {
        block_on(generate(&mut ToyLm::new(target_rule), prompt, max_new, eos))
            .unwrap()
            .0
    }

    /// `continue_pipelined_stream` from scratch, with a draft that follows
    /// `draft`, a target that takes `delay` polls, and lookups of `lookup`:
    /// the tokens, the stats, and the rows of each call to the target.
    fn looking_up(
        prompt: &[u32],
        draft: fn(u32) -> u32,
        delay: usize,
        max_new: usize,
        max_ahead: usize,
        lookup: usize,
        eos: &[u32],
    ) -> (Vec<u32>, GenStats, Vec<usize>) {
        let mut target = SlowLm {
            inner: ToyLm::new(target_rule),
            delay,
        };
        let mut draft = ToyLm::new(draft);
        let done = block_on(continue_pipelined_stream(
            &mut target,
            &mut draft,
            prompt,
            Reuse::default(),
            max_new,
            max_ahead,
            lookup,
            eos,
            |_| {},
        ))
        .unwrap();
        assert_eq!(target.inner.calls, done.stats.target_calls);
        (done.tokens, done.stats, target.inner.rows)
    }

    #[test]
    fn lookup_copies_what_the_prompt_already_holds() {
        let prompt = copying_prompt();
        let (out, stats, rows) = looking_up(&prompt, |_| 0, 0, 30, 0, LOOKUP_MAX, &[]);
        assert_eq!(out, orbit(33)[3..]);
        assert_eq!(out, plain_from(&prompt, 30, &[]));
        // The prompt, then runs of 4, 8 and 14 (the room left), all right.
        assert_eq!(rows, [63, 5, 9, 15]);
        assert_eq!(stats.target_calls, 4);
        assert_eq!((stats.looked_up, stats.looked_up_accepted), (26, 26));
        assert_eq!((stats.drafted, stats.accepted), (26, 26));
    }

    #[test]
    fn a_wrong_run_costs_one_call_and_changes_nothing() {
        let prompt = misleading_prompt();
        let (out, stats, rows) = looking_up(&prompt, |_| 0, 0, 12, 0, LOOKUP_MAX, &[]);
        assert_eq!(out, plain_from(&prompt, 12, &[]));
        // s4 s5 right, 100 wrong; then nothing to look up: one token per call.
        assert_eq!(rows, [12, 5, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!((stats.looked_up, stats.looked_up_accepted), (4, 2));
    }

    #[test]
    fn lookup_gives_what_plain_generation_gives() {
        for prompt in [copying_prompt(), misleading_prompt(), vec![1, 2, 3]] {
            for draft in [target_rule as fn(u32) -> u32, sloppy_rule, |_| 0] {
                for delay in [0, 3, 8] {
                    for max_ahead in 0..=4 {
                        for lookup in [0, 1, 4, LOOKUP_MAX] {
                            for max_new in 0..=20 {
                                let (out, _, rows) =
                                    looking_up(&prompt, draft, delay, max_new, max_ahead, lookup, &[]);
                                let case = format!(
                                    "prompt {} delay={delay} max_ahead={max_ahead} lookup={lookup} max_new={max_new}",
                                    prompt.len()
                                );
                                assert_eq!(out, plain_from(&prompt, max_new, &[]), "{case}");
                                assert!(rows.iter().skip(1).all(|&r| r <= ROWWISE_MAX), "{case}: {rows:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lookup_stops_at_eos() {
        let prompt = copying_prompt();
        let eos = plain_from(&prompt, 30, &[])[7];
        let expected = plain_from(&prompt, 30, &[eos]);
        assert_eq!(expected.last(), Some(&eos));
        for draft in [target_rule as fn(u32) -> u32, |_| 0] {
            for (delay, max_ahead) in [(0, 0), (8, 4)] {
                let (out, _, _) = looking_up(&prompt, draft, delay, 30, max_ahead, LOOKUP_MAX, &[eos]);
                assert_eq!(out, expected, "delay={delay} max_ahead={max_ahead}");
            }
        }
    }

    #[test]
    fn generate_lookup_never_calls_a_draft() {
        let prompt = copying_prompt();
        let mut target = ToyLm::new(target_rule);
        let (out, stats) =
            block_on(generate_lookup(&mut target, &prompt, 30, LOOKUP_MAX, &[])).unwrap();
        assert_eq!(out, plain_from(&prompt, 30, &[]));
        assert_eq!(stats.target_calls, 4);
        // Without lookup it is plain generation.
        let (out, stats) = block_on(generate_lookup(&mut target, &prompt, 30, 0, &[])).unwrap();
        assert_eq!(out, plain_from(&prompt, 30, &[]));
        assert_eq!(stats.target_calls, 30);
    }
```

  (Las cuentas exactas de `lookup_copies_…` y `a_wrong_run_…` están hechas a mano con la órbita s0..s19 = 5, 38, 67, 68, 75, 23, 63, 40, 81, 65, 54, 78, 44, 8, 59, 12, 87, 6, 45, 15: en `copying_prompt`, llamada 2 = [s3]+[s4..s7], llamada 3 = [s8]+[s9..s16], llamada 4 = [s17]+[s18..s31] (14 = el sitio que queda); en `misleading_prompt`, la llamada 2 = [68]+[75, 23, 100, 100], acepta 2, y ya no hay n-gramas repetidas.)

  c) Actualizar las llamadas existentes de los tests a la firma nueva: en `turn` (~708) y en `without_drafting_the_draft_is_never_called` (~790) añadir `0,` justo después del argumento `max_ahead` (`4,` y `0,` respectivamente).

Ejecutar `cargo test --release -p iamule-model generate::` → no compila (firma y `generate_lookup`). Esperado.

- [ ] **Step 3: implementar en `continue_pipelined_stream`.**
  - Firma: añadir `lookup: usize,` tras `max_ahead: usize,`. Doc de la función: añadir al final «Runs of at most `lookup` tokens looked up in the conversation ([`Lookup`]) go instead of the draft's when longer than what it has ahead (0: none); a call never checks more than [`CHECKED_MAX`] drafts.»
  - `use crate::lookup::Lookup;` arriba del fichero.
  - Tras `let mut draft_cached = reuse.draft.min(prompt.len());` (~279): `let mut context = Lookup::new(lookup);`
  - Sustituir el principio del cuerpo del `while` (desde `let committed` hasta `let sent = …;`, ~282–285) por:

```rust
        let committed = tokens.len() - 1;
        let wanted = max_new - (tokens.len() - prompt.len());
        // A run found in the conversation longer than what the draft has ahead
        // goes instead; the draft's cache keeps what the two share.
        let found = context.propose(&tokens, wanted - 1);
        let looked_up = if found.len() > ahead.len() {
            let shared = found.iter().zip(&ahead).take_while(|(a, b)| a == b).count();
            draft_cached = draft_cached.min(tokens.len() + shared);
            ahead = found.to_vec();
            ahead.len()
        } else {
            0
        };
        // A call yields one token more than the drafts it confirms.
        let sent = ahead.len().min(wanted - 1).min(CHECKED_MAX);
```
  - Tras `stats.accepted += accepted;` (~324) añadir:

```rust
        if looked_up > 0 {
            let right = accepted.min(looked_up);
            stats.looked_up += looked_up;
            stats.looked_up_accepted += right;
            context.checked(looked_up, right);
        }
```
  - (`looked_up <= sent` siempre: `found.len() ≤ min(15, wanted - 1)`.)
  - En `generate_pipelined_stream` (~199) añadir `0,` tras `max_ahead,` en la llamada.
  - Tras `generate_pipelined_stream` añadir `NoDraft` (con `impl GreedyLm for NoDraft { async fn argmax(&mut self, _tokens: &[u32], _offset: usize) -> Result<Vec<u32>> { anyhow::bail!("this model has no draft model") } }`, el mismo mensaje que el `NoDraft` de `client.rs`) y:

```rust
/// Greedy generation drafting only from the conversation itself: runs of at
/// most `lookup` tokens looked up in `prompt` and what follows it
/// ([`Lookup`]), checked one call at a time. The output is plain generation's.
pub async fn generate_lookup<T: GreedyLm>(
    target: &mut T,
    prompt: &[u32],
    max_new: usize,
    lookup: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, GenStats)> {
    let done = continue_pipelined_stream(
        target,
        &mut NoDraft,
        prompt,
        Reuse::default(),
        max_new,
        0,
        lookup,
        eos,
        |_| {},
    )
    .await?;
    Ok((done.tokens, done.stats))
}
```
  - `lib.rs`: añadir `NoDraft` y `generate_lookup` a `pub use generate::{…}` (orden alfabético).
  - `crates/iamule/src/conversation.rs` ~71: `continue_pipelined_stream(target, self, prompt, reuse, max_new, ahead, 0, eos, on_tokens)` (provisional; la Tarea 4 pasa el `lookup` de verdad).

- [ ] **Step 4:** `cargo test --release -p iamule-model generate::` → `ok`, incluidos los 5 tests nuevos y todos los de antes sin tocar sus aserciones.
- [ ] **Step 5:** checks globales.

### Task 3: el bucle del MTP usa el lookup (`continue_hidden_stream`)

**Files:** Modify: `crates/iamule-model/src/generate.rs` (`continue_hidden_stream` ~385–469; tests: `hidden_turn` ~846–869 y sus llamadas), `crates/iamule/src/conversation.rs` (~107, provisional).

**Interfaces:**
```rust
#[allow(clippy::too_many_arguments)]
pub async fn continue_hidden_stream<T: GreedyLm, D: HiddenDraft>(
    target: &mut T,
    draft: &Mutex<D>,
    prompt: &[u32],
    reuse: usize,
    max_new: usize,
    k: usize,
    lookup: usize, // NEW
    eos: &[u32],
    on_tokens: impl FnMut(&[u32]),
) -> Result<Continued>;
```

- [ ] **Step 1: tests (fallan).**
  - `hidden_turn` (~846): añadir parámetro `lookup: usize` tras `k: usize` y pasarlo a `continue_hidden_stream` tras `k,`. En todas sus llamadas existentes (`hidden_drafting_gives_what_plain_generation_gives`, `a_good_hidden_draft_saves_target_calls` ×2, `a_long_prompt_reaches_the_draft_chunk_by_chunk`, `hidden_drafting_goes_on_from_a_reused_prefix` ×2) añadir `0,` tras el argumento `k`.
  - Tests nuevos tras `hidden_drafting_goes_on_from_a_reused_prefix`:

```rust
    /// A prompt [`SumLm`] answers first with 14, so that the conversation then
    /// ends in [1, 2, 14], which appeared at its start: a lookup proposes
    /// [10, 1, 2, 14] on the first call after the prompt.
    const LOOPING: [u32; 6] = [1, 2, 14, 10, 1, 2];

    #[test]
    fn hidden_drafting_with_lookup_gives_what_plain_generation_gives() {
        let eos_inside = sum_plain(&LOOPING, 20, &[])[5];
        for guess in GUESSES {
            for k in 0..=3 {
                for lookup in [1, 4, LOOKUP_MAX] {
                    for eos in [&[][..], &[eos_inside]] {
                        for max_new in 0..=12 {
                            let mut target = hidden_target(guess);
                            let done = hidden_turn(&mut target, &LOOPING, 0, max_new, k, lookup, eos);
                            let want = sum_plain(&LOOPING, max_new, eos);
                            let case = format!("k={k} lookup={lookup} eos={eos:?} max_new={max_new}");
                            assert_eq!(done.tokens, want, "{case}");
                            assert_eq!(done.stats.target_calls, target.inner.sent.len(), "{case}");
                            let rows = target.inner.sent.iter().skip(1);
                            assert!(rows.clone().all(|&(_, r)| r <= ROWWISE_MAX), "{case}");
                            let all: Vec<u32> = LOOPING.iter().chain(&want).copied().collect();
                            if max_new > 0 {
                                assert_eq!(done.target_valid, all.len() - 1, "{case}");
                            }
                            let draft = target.draft.lock().unwrap();
                            assert_draft_holds(&draft, &all, done.draft_valid);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hidden_drafting_looks_up_the_conversation() {
        let mut target = hidden_target(GUESSES[1]);
        let done = hidden_turn(&mut target, &LOOPING, 0, 12, 3, LOOKUP_MAX, &[]);
        assert_eq!(done.tokens, sum_plain(&LOOPING, 12, &[]));
        // The lookup's 4 tokens go instead of the MTP's 3, after the 14 at 6.
        assert_eq!(target.inner.sent[1], (6, 5));
        assert!(done.stats.looked_up >= 4, "{:?}", done.stats);
        let all: Vec<u32> = LOOPING.iter().chain(&done.tokens).copied().collect();
        assert_draft_holds(&target.draft.lock().unwrap(), &all, done.draft_valid);
    }
```

  (Comprobación de `LOOPING`: tras la prefill de 6 tokens `SumLm` predice `(30·7 + 6) % 101 = 14`; los tokens quedan `[1, 2, 14, 10, 1, 2, 14]` y la 3-grama final `[1, 2, 14]` está en 0 → bloque `[10, 1, 2, 14]`.)

Ejecutar `cargo test --release -p iamule-model generate::` → no compila. Esperado.

- [ ] **Step 2: implementar en `continue_hidden_stream`.**
  - Firma: `lookup: usize,` tras `k: usize,`. Doc: añadir «Runs of at most `lookup` tokens looked up in the conversation go instead of the draft's `k` when longer; the draft still takes in the target's choice then (proposing nothing), so it keeps following the conversation.»
  - Tras `let mut draft_held = prompt.len() - 1;` (~423): `let mut context = Lookup::new(lookup);`
  - Sustituir desde `let committed = tokens.len() - 1;` hasta `proposal.truncate(k);` (~426–435) por:

```rust
        let committed = tokens.len() - 1;
        // A call yields one token more than the drafts it confirms.
        let room = max_new - (tokens.len() - prompt.len()) - 1;
        let k = k.min(room);
        // A run found in the conversation longer than the draft's goes instead.
        let found = context.propose(&tokens, room);
        let looked_up = if found.len() > k { found.len() } else { 0 };
        // The state of the position before the last token came with the last
        // call; the draft goes on from it with the token the target chose
        // (proposing nothing when the lookup's run goes instead).
        let mut proposal = draft
            .lock()
            .map_err(|_| anyhow::anyhow!("the draft panicked"))?
            .propose(committed - 1, tokens[committed], if looked_up > 0 { 0 } else { k })?;
        if looked_up > 0 {
            proposal = found.to_vec();
        } else {
            proposal.truncate(k);
        }
```
  - Tras `stats.accepted += accepted;` (~448):

```rust
        if looked_up > 0 {
            stats.looked_up += looked_up;
            stats.looked_up_accepted += accepted;
            context.checked(looked_up, accepted);
        }
```
  - `draft_held = committed + accepted;` se queda: los estados de las posiciones propuestas los da el objetivo al absorber (`absorb`), vengan del MTP o del lookup.
  - `crates/iamule/src/conversation.rs` ~107: `continue_hidden_stream(target, &self.0, prompt, reuse, max_new, ahead, 0, eos, on_tokens)` (provisional).

- [ ] **Step 3:** `cargo test --release -p iamule-model generate::` → `ok`. `cargo test --release -p iamule-model mtp::` → `ok` (sin cambios esperados).
- [ ] **Step 4:** checks globales.

### Task 4: el cliente y el coordinador lo usan (`conversation.rs`, `client.rs`, `ask.rs`)

**Files:** Modify: `crates/iamule/src/conversation.rs` (`Draft` ~30–49, impl genérico ~53–73, `Hidden` ~80–112, `Conversation::turn` ~182–229, tests ~344–347, ~441–444 y nuevos), `crates/iamule/src/client.rs` (imports ~18–21, `MTP_DRAFT_MAX`/`mtp_draft` ~91–112, `Prepared::answer` ~439–520, `NoDraft` ~550–558, `impl Draft for Drafter` ~560–597, tests ~1997–2010 y nuevo), `crates/iamule/src/ask.rs` (~167–180), `crates/iamule/src/node.rs` (tests: llamadas a `.turn(` ~4069, ~4081, ~4108, ~4194, ~4702, y tests nuevos), `crates/iamule/src/remote.rs` (tests: ~800, ~808, ~892).

**Interfaces:**
```rust
// conversation.rs
pub trait Draft {
    fn reuse(&self, common: usize, held: Reuse, prompt: usize) -> Reuse;
    #[allow(clippy::too_many_arguments)]
    fn continue_stream<T: GreedyLm>(
        &mut self, target: &mut T, prompt: &[u32], reuse: Reuse, max_new: usize,
        ahead: usize,
        lookup: usize, // NEW
        eos: &[u32], on_tokens: impl FnMut(&[u32]),
    ) -> impl Future<Output = Result<Continued>>;
}
impl<T: Rebuild, D: Draft> Conversation<T, D> {
    #[allow(clippy::too_many_arguments)]
    pub async fn turn(&mut self, prompt: &[u32], last_message: usize, max_new: usize,
        max_ahead: usize,
        lookup: usize, // NEW
        eos: &[u32], on_tokens: impl FnMut(&[u32])) -> Result<Turn>;
}

// client.rs
/// `name` (the value `var` of that environment variable): tokens per call, 0
/// (none) to `CHECKED_MAX`; `default` without it.
fn per_call(name: &str, var: Option<&str>, default: usize) -> Result<usize>;
fn mtp_draft(var: Option<&str>) -> Result<usize>;   // = per_call("IAMULE_MTP_DRAFT", var, MTP_DRAFT)
fn lookup_max(var: Option<&str>) -> Result<usize>;  // = per_call("IAMULE_LOOKUP", var, LOOKUP_MAX)
```

- [ ] **Step 1: tests (fallan).**
  - `client.rs`, módulo de tests, tras `iamule_mtp_draft_sets_the_tokens_the_mtp_proposes` (~2010):

```rust
    #[test]
    fn iamule_lookup_sets_the_longest_run_looked_up() {
        assert_eq!(lookup_max(None).unwrap(), LOOKUP_MAX);
        assert_eq!(lookup_max(Some("0")).unwrap(), 0);
        assert_eq!(lookup_max(Some(" 7 ")).unwrap(), 7);
        assert_eq!(lookup_max(Some("15")).unwrap(), CHECKED_MAX);
        let err = lookup_max(Some("16")).unwrap_err().to_string();
        assert!(err.contains("IAMULE_LOOKUP") && err.contains("15"), "{err}");
        let err = lookup_max(Some("on")).unwrap_err().to_string();
        assert!(err.contains("IAMULE_LOOKUP"), "{err}");
    }
```
    y en `iamule_mtp_draft_sets_the_tokens_the_mtp_proposes` cambiar `ROWWISE_MAX - 1` por `CHECKED_MAX`.
  - `conversation.rs`, tests: `turn_of` (~346) → `c.turn(prompt, last, max_new, 4, 0, &[], |_| {})`; `hidden_turn` (~443) → `c.turn(prompt, last, 10, 3, 0, &[], |_| {})`. Nuevos (con `use iamule_model::LOOKUP_MAX;` en el `mod tests`):

```rust
    /// [`SumLm`] answers it first with 14: the conversation then ends in
    /// [1, 2, 14], which it began with, so a lookup proposes at once.
    const LOOPING: [u32; 6] = [1, 2, 14, 10, 1, 2];

    #[test]
    fn a_turn_looking_up_the_conversation_answers_as_one_without() {
        let mut c = conversation();
        let prompt1 = LOOPING.to_vec();
        let first = block_on(c.turn(&prompt1, 3, 10, 4, LOOKUP_MAX, &[], |_| {})).unwrap();
        assert_eq!(first.tokens, fresh(&prompt1));
        assert!(first.stats.looked_up > 0, "{:?}", first.stats);
        let prompt2 = next(&prompt1, &first.tokens, &[1, 2, 14]);
        let second = block_on(c.turn(&prompt2, prompt1.len(), 10, 4, LOOKUP_MAX, &[], |_| {})).unwrap();
        assert_eq!(second.tokens, fresh(&prompt2));
        assert!(second.reused >= prompt1.len(), "{}", second.reused);
    }

    #[test]
    fn a_glm_turn_looking_up_the_conversation_answers_as_one_without() {
        let mut c = hidden_conversation();
        let prompt1 = LOOPING.to_vec();
        let first = block_on(c.turn(&prompt1, 3, 10, 3, LOOKUP_MAX, &[], |_| {})).unwrap();
        assert_eq!(first.tokens, fresh(&prompt1));
        assert!(first.stats.looked_up > 0, "{:?}", first.stats);
        assert_draft_holds(&c);
        let prompt2 = next(&prompt1, &first.tokens, &[1, 2, 14]);
        let second = block_on(c.turn(&prompt2, prompt1.len(), 10, 3, LOOKUP_MAX, &[], |_| {})).unwrap();
        assert_eq!(second.tokens, fresh(&prompt2));
        assert_draft_holds(&c);
    }
```
  - `node.rs`, tests: en cada `c.turn(` de las líneas ~4069, ~4081, ~4108, ~4194 y ~4702 añadir `0,` tras el argumento `max_ahead` (el cuarto número: `2` o `4`). Ídem `remote.rs` ~800, ~808, ~892. Criterio para no dejarse ninguna: tras el Step 2, `cargo test --release --no-run` debe compilar; cada error «this method takes 7 arguments but 6 arguments were supplied» sobre `.turn(` se arregla insertando `0,` tras `max_ahead`.
  - `node.rs`, tests nuevos tras `a_glm_prompt_longer_than_a_chunk_reaches_the_mtp_whole` (con `use iamule_model::LOOKUP_MAX;` dentro de cada test):

```rust
    /// Prompts of the tiny models whose answers soon repeat themselves (a
    /// vocabulary of 32), so the lookup has something to propose.
    const LOOPING_PROMPTS: [&[u32]; 4] = [
        &[1, 7, 3, 9, 4, 1, 7, 3, 9, 4, 1, 7],
        &[5, 5, 5, 5, 5, 5],
        &[2, 4, 6, 8, 2, 4, 6, 8, 2, 4],
        &[11, 3, 11, 3, 11, 3, 11],
    ];

    /// A client looking up the conversation, no draft model, through a node:
    /// the answers are those without it. Checks of up to 16 rows give the
    /// bits of one row at a time.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_conversation_looking_up_the_context_answers_as_without() {
        use iamule_model::LOOKUP_MAX;
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let a = whole_tiny(&path).await;
        let mut looked_up = 0;
        for prompt in LOOPING_PROMPTS {
            let mut with = tiny_conversation(&path, &a, &[&a], None).await;
            let mut without = tiny_conversation(&path, &a, &[&a], None).await;
            let last = prompt.len() - 3;
            let got = with.turn(prompt, last, 40, 0, LOOKUP_MAX, &[], |_| {}).await.unwrap();
            let want = without.turn(prompt, last, 40, 0, 0, &[], |_| {}).await.unwrap();
            assert_eq!(got.tokens, want.tokens, "prompt {prompt:?}");
            assert_eq!(want.stats.looked_up, 0);
            looked_up += got.stats.looked_up;
        }
        assert!(looked_up > 0, "no prompt gave the lookup anything to propose");
    }

    /// GLM's client with its MTP and the lookup together: plain generation's
    /// answers, and the MTP keeps up with the conversation.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_glm_client_looking_up_the_context_answers_as_plain_generation() {
        use iamule_model::LOOKUP_MAX;
        let dir = tempfile::tempdir().unwrap();
        let (path, trunk, mut whole) = tiny_glm(&dir).await;
        let mut looked_up = 0;
        for (session, prompt) in (10..).zip(LOOPING_PROMPTS) {
            let mut c = glm_chat(&path, &trunk, session, &tiny_mtp_draft(&path)).await;
            let want = generate(&mut whole, prompt, 40, &[]).await.unwrap().0;
            let got = c.turn(prompt, 1, 40, 2, LOOKUP_MAX, &[], |_| {}).await.unwrap();
            assert_eq!(got.tokens, want, "prompt {prompt:?}");
            looked_up += got.stats.looked_up;
        }
        assert!(looked_up > 0, "no prompt gave the lookup anything to propose");
    }
```
    Si alguno de los dos falla **solo** en `looked_up > 0` (la igualdad de tokens pasa), añadir a `LOOPING_PROMPTS` (pasando a `[&[u32]; 8]`) `&[0, 0, 0, 0]`, `&[31, 30, 31, 30, 31]`, `&[9, 9, 8, 9, 9, 8, 9]`, `&[16, 17, 18, 16, 17, 18]` y repetir; si sigue en 0, parar e informar (no cambiar la implementación ni quitar la aserción). Si falla la igualdad de tokens: es un error de verdad, investigarlo (no tocar el test).

  Ejecutar `cargo test --release --no-run` → no compila. Esperado.

- [ ] **Step 2: `conversation.rs`.**
  - `Draft::continue_stream`: parámetro `lookup: usize,` tras `ahead: usize,`; doc: «…with `ahead` draft tokens per call to the target (0: none, as plain generation) and runs of up to `lookup` tokens looked up in the conversation (0: none).»
  - Impl genérico (~61–72): firma igual y `continue_pipelined_stream(target, self, prompt, reuse, max_new, ahead, lookup, eos, on_tokens)`.
  - `Hidden` (~96–111): firma igual y `continue_hidden_stream(target, &self.0, prompt, reuse, max_new, ahead, lookup, eos, on_tokens)`.
  - `Conversation::turn`: `#[allow(clippy::too_many_arguments)]` encima, parámetro `lookup: usize,` tras `max_ahead: usize,`, y pasarlo en `.continue_stream(&mut self.target, prompt, reuse, max_new, max_ahead, lookup, eos, on_tokens)`.

- [ ] **Step 3: `client.rs`.**
  - Imports (~18–21): en `iamule_model::{…}` quitar `ROWWISE_MAX` y añadir `CHECKED_MAX`, `LOOKUP_MAX`, `NoDraft`.
  - Sustituir `MTP_DRAFT_MAX` y `mtp_draft` (~91–112) por:

```rust
/// `name`, the environment variable whose value is `var`: tokens per call to
/// the nodes, 0 (none) to [`CHECKED_MAX`] (a check of them and the token
/// before them stays row by row, so the text is the same as without); `default`
/// without it.
fn per_call(name: &str, var: Option<&str>, default: usize) -> Result<usize> {
    let Some(var) = var else {
        return Ok(default);
    };
    let expected =
        || format!("{name} is {var:?}: expected tokens per call, 0 (none) to {CHECKED_MAX}");
    let n: usize = var.trim().parse().with_context(expected)?;
    if n > CHECKED_MAX {
        bail!(expected());
    }
    Ok(n)
}

/// The MTP's draft tokens per call: `IAMULE_MTP_DRAFT` (its value `var`) or
/// [`MTP_DRAFT`].
fn mtp_draft(var: Option<&str>) -> Result<usize> {
    per_call("IAMULE_MTP_DRAFT", var, MTP_DRAFT)
}

/// The most tokens per call proposed from the conversation itself:
/// `IAMULE_LOOKUP` (its value `var`) or [`LOOKUP_MAX`].
fn lookup_max(var: Option<&str>) -> Result<usize> {
    per_call("IAMULE_LOOKUP", var, LOOKUP_MAX)
}
```
    (Buscar otros usos de `MTP_DRAFT_MAX` con `Grep`; si hay alguno, cambiarlo por `CHECKED_MAX`.)
  - Borrar el `NoDraft` local (~550–558, `struct NoDraft;` y su `impl GreedyLm`): ahora viene de `iamule_model`.
  - `impl Draft for Drafter` (~569–596): parámetro `lookup: usize,` tras `ahead: usize,` (y `#[allow(clippy::too_many_arguments)]` si clippy lo pide en el impl); los tres brazos pasan `lookup` tras su `ahead` (el brazo `None` pasa `0, lookup`).
  - `Prepared::answer`: justo después del `let Prepared { … } = self;` (~455), **antes** de sacar la conversación del pool:

```rust
        // Lookups in the conversation run no model, so they go whatever drafts
        // (or nothing does: a node's coordinator on the GPU over itself).
        let lookup = lookup_max(std::env::var("IAMULE_LOOKUP").ok().as_deref())?;
```
    y en `chat.turn(` (~481) pasar `ahead, lookup,` en lugar de `ahead,`. Ver «Dónde encaja con el plan del modo medido» si `ahead` ya se calcula de otra forma.
  - Tras construir `completion` (~515), antes de `if keep {`:

```rust
        tracing::info!(
            tokens = completion.stats.tokens,
            tok_s = completion.stats.tokens_per_sec(),
            calls = completion.stats.target_calls,
            drafted = completion.stats.drafted,
            accepted = completion.stats.accepted,
            looked_up = completion.stats.looked_up,
            looked_up_accepted = completion.stats.looked_up_accepted,
            "answered a turn"
        );
```
    (En un nodo sale con el filtro por defecto, `info`; en `ask`/`api`, cuyo filtro es `warn`, no.)

- [ ] **Step 4: `ask.rs` (~172–179).** Sustituir el `format!` de los borradores por:

```rust
        if done.stats.drafted > 0 {
            let looked_up = match done.stats.looked_up {
                0 => String::new(),
                n => format!(", {} of {n} looked up in the conversation", done.stats.looked_up_accepted),
            };
            format!(
                ", {:.0}% of drafts accepted{looked_up}",
                done.stats.acceptance() * 100.0
            )
        } else {
```

- [ ] **Step 5:** `cargo test --release -p iamule conversation::` → `ok`; `cargo test --release -p iamule client::tests::iamule_` → `ok` (2 tests); `cargo test --release -p iamule node::tests::a_conversation_looking_up -- --nocapture` y `node::tests::a_glm_client_looking_up` → `ok`.
- [ ] **Step 6:** checks globales. La suite entera recorre además el camino `Prepared::answer` con lookup encendido (los tests que comparan cliente y coordinador, «mismos tokens»): deben seguir verdes sin tocarlos.

### Task 5: medirlo (`bench`) y un test con el modelo real

**Files:** Modify: `crates/iamule/src/bench.rs` (`DEFAULT_PROMPTS` ~28–31, `BenchArgs` ~33–70, `run` ~73–320, ayudante nuevo), `crates/iamule-model/src/stage.rs` (tests, tras `warming_up_leaves_no_trace` ~1592).

- [ ] **Step 1: test con modelo real (`stage.rs`, `mod tests`).** Con `use crate::generate::generate_lookup;` y `use crate::lookup::LOOKUP_MAX;` dentro del test:

```rust
    /// A real model asked to go on from a prompt that already holds its answer
    /// (the prompt, its answer, the prompt again): looking up the conversation
    /// gives plain generation's tokens, in fewer calls.
    #[test]
    #[ignore = "needs a Qwen3 GGUF model"]
    fn looking_up_the_conversation_gives_plain_generation() {
        use crate::generate::generate_lookup;
        use crate::lookup::LOOKUP_MAX;
        let path = model_path();
        let cfg = ModelConfig::read(&path).unwrap();
        let mut whole = load(&path, StageSpec::full(&cfg));
        let answer = block_on(generate(&mut whole, PROMPT, 24, &[])).unwrap().0;
        let prompt: Vec<u32> = PROMPT.iter().chain(&answer).chain(PROMPT).copied().collect();
        let (want, plain) = block_on(generate(&mut whole, &prompt, 48, &[])).unwrap();
        let (got, looked) =
            block_on(generate_lookup(&mut whole, &prompt, 48, LOOKUP_MAX, &[])).unwrap();
        eprintln!("plain {plain:?}\nlookup {looked:?}");
        assert_eq!(got, want);
        assert!(looked.looked_up > 0, "{looked:?}");
        assert!(looked.target_calls < plain.target_calls, "{looked:?}");
    }
```
  Ejecutar (0.6B por defecto): `cargo test --release -p iamule-model -- --ignored --test-threads=1 looking_up_the_conversation` → `ok`. Luego con el 4B: `$env:IAMULE_TEST_MODEL="D:\apps\iamule\models\Qwen3-4B-Q4_K_M.gguf"; cargo test --release -p iamule-model -- --ignored --test-threads=1 looking_up_the_conversation -- --nocapture; Remove-Item Env:IAMULE_TEST_MODEL` → `ok`; anotar las dos líneas `plain …`/`lookup …` (llamadas y aceptados) para HANDOFF. Si `assert_eq!(got, want)` falla: parar, es un error de verdad (filas > 16 o cachés).

- [ ] **Step 2: `bench.rs`.**
  - `use iamule_model::{GenStats, GgufFile, LOOKUP_MAX, ModelConfig, Stage, StageSpec, generate, generate_lookup, generate_speculative};`
  - `DEFAULT_PROMPTS` pasa a `[&str; 3]`, añadiendo al final:

```rust
    // An answer that copies its prompt, as when editing code: what looking up
    // the conversation is for.
    "Here is a function:\n\n```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\n\nThe same function again, unchanged:\n\n```python\ndef is_prime(n):\n",
```
    y la doc de `--prompt`: «Defaults to one code, one prose and one copying prompt.» Actualizar también el doc del módulo (líneas 1–4): «…with and without speculative decoding and with drafts looked up in the conversation, as the latency per hop grows…».
  - `BenchArgs`, tras `k`:

```rust
    /// Most tokens per call proposed from what the conversation already holds
    /// (prompt lookup, no draft model), measured as a column of its own; 0
    /// makes that column plain generation again.
    #[arg(long, default_value_t = LOOKUP_MAX)]
    lookup: usize,
```
    y al principio de `run`: `ensure!(args.lookup <= LOOKUP_MAX, "--lookup is at most {LOOKUP_MAX}");`
  - Ayudante junto a `mean_sd`: `fn calls_per_token(stats: &GenStats) -> f64 { stats.target_calls as f64 / stats.tokens.max(1) as f64 }`; sustituir las dos cuentas `x.target_calls as f64 / x.tokens as f64` existentes por él.
  - Cabecera (~233): añadir `· lookup up to {}` con `args.lookup` tras `{drafting}`.
  - Rama sin modelo pequeño (`let Some(draft) = &mut draft else { … }`, ~252–273): sustituir su cuerpo por:

```rust
            println!(
                "  {:>9} | {:>13} | {:>13} | {:>9} | {:>14} | same output",
                "RTT/hop", "plain tok/s", "lookup tok/s", "looked up", "calls/token"
            );
            for &ms in &rtts {
                if let Some(ms) = ms {
                    rtt.store(ms, Ordering::Relaxed);
                }
                let (mut plain_rates, mut lookup_rates) = (Vec::new(), Vec::new());
                let mut same = "yes".to_string();
                let mut last = None;
                for _ in 0..args.repeat {
                    let (plain_out, plain) = generate(&mut target, &ids, args.tokens, &eos).await?;
                    let (lookup_out, lookup) =
                        generate_lookup(&mut target, &ids, args.tokens, args.lookup, &eos).await?;
                    plain_rates.push(plain.tokens_per_sec());
                    lookup_rates.push(lookup.tokens_per_sec());
                    if same == "yes" {
                        same = same_output(&plain_out, &lookup_out);
                    }
                    last = Some((plain, lookup));
                }
                let (plain, lookup) = last.expect("repeat is at least 1");
                let (plain_mean, plain_sd) = mean_sd(&plain_rates);
                let (lookup_mean, lookup_sd) = mean_sd(&lookup_rates);
                println!(
                    "  {:>9} | {:>6.2} ± {:<4.2} | {:>6.2} ± {:<4.2} | {:>8.0}% | {:>5.2} → {:>5.2} | {}",
                    ms.map_or("real".into(), |ms| format!("{ms} ms")),
                    plain_mean,
                    plain_sd,
                    lookup_mean,
                    lookup_sd,
                    lookup.acceptance() * 100.0,
                    calls_per_token(&plain),
                    calls_per_token(&lookup),
                    same,
                );
            }
            println!();
            continue;
```
  - Rama con modelo pequeño (~274–316): en el bucle de repeticiones, tras la llamada a `generate_speculative`, añadir `let (lookup_out, lookup) = generate_lookup(&mut target, &ids, args.tokens, args.lookup, &eos).await?;`, `lookup_rates.push(lookup.tokens_per_sec());` (declarar `let mut lookup_rates = Vec::new();` y `let mut same_lookup = "yes".to_string();` junto a los demás), `if same_lookup == "yes" { same_lookup = same_output(&plain_out, &lookup_out); }`, y `last = Some((plain, spec, lookup));`. Cabecera:

```rust
        println!(
            "  {:>9} | {:>13} | {:>13} | {:>7} | {:>8} | {:>13} | {:>9} | {:>22} | same output (spec, lookup)",
            "RTT/hop", "plain tok/s", "spec tok/s", "speedup", "accepted", "lookup tok/s", "looked up", "calls/token"
        );
```
    Fila: tras `spec.acceptance() * 100.0,` añadir `lookup_mean, lookup_sd, lookup.acceptance() * 100.0,` con el formato `| {:>6.2} ± {:<4.2} | {:>8.0}% |`; la columna de llamadas pasa a `{:>5.2} → {:>5.2} → {:>5.2}` con `calls_per_token(&plain), calls_per_token(&spec), calls_per_token(&lookup)`, y la última a `{}, {}` con `same, same_lookup`.
  - Tests de `bench.rs`: los tres de hoy siguen igual. Añadir:

```rust
    #[test]
    fn calls_per_token_of_nothing_generated_is_not_a_nan() {
        let stats = GenStats { target_calls: 3, tokens: 0, ..GenStats::default() };
        assert_eq!(calls_per_token(&stats), 3.0);
    }
```
- [ ] **Step 3:** checks globales.
- [ ] **Step 4: medir en CPU.** `cargo build --release` y luego (ejecutar en segundo plano: tarda unos 10–15 min; no lanzar nada más pesado a la vez):
  `.\target\release\iamule.exe bench --tokens 64 --rtt-ms 0,20 --repeat 2`
  (Qwen3-4B en 2 etapas locales + extremos + 0.6B; ~7 GB). Criterios, **en este orden**:
  1. Columna `same output (spec, lookup)` = `yes, yes` en todas las filas de los tres prompts. Si alguna dice `no`: parar e informar (es un error).
  2. Prompt de copia, fila `20 ms`: `lookup tok/s` ≥ 1,5 × `plain tok/s` y la última cifra de `calls/token` ≤ 0,5.
  3. Prompt de prosa («The printing press…»), filas `0 ms` y `20 ms`: `lookup tok/s` ≥ 0,9 × `plain tok/s`.
  Si falla 2 o 3: **no tocar parámetros**; anotar la tabla en HANDOFF y decírselo al usuario. Guardar la tabla entera para HANDOFF.
- [ ] **Step 5: medir en GPU.** `build-cuda.bat` y luego:
  `target-cuda\release\iamule.exe bench --tokens 64 --rtt-ms 0 --repeat 3` y
  `target-cuda\release\iamule.exe bench --tokens 64 --rtt-ms 0 --repeat 3 --lookup 7`.
  En la gráfica, de 9 a 16 filas candle usa otro kernel (MMQ, `vendor/candle-core/src/quantized/fast_mmq.rs`) que de 1 a 8 (MMVQ). Anotar en HANDOFF `lookup tok/s` del prompt de copia con 15 y con 7. **No cambiar nada por esto**: si con 7 sale > 5 % más rápido, se anota como propuesta para el usuario. En GPU `same output` puede decir `no` (tolerancia de la gráfica): anotarlo, no es un fallo.

### Task 6: textos, prueba real y cierre

**Files:** Modify: `README.md` (párrafo del GLM ~línea 47, roadmap ~línea 293), `HANDOFF.md`.

- [ ] **Step 1: README.** Tras el párrafo del GLM (el que termina en «…`bench` and `test` run GLM plain only, and say so.», ~línea 47), un párrafo nuevo:
  «**Drafts from the conversation itself.** Whoever generates (the coordinating node, or `ask`/`api` with `--local`) also looks up the conversation: when its last 3 to 5 tokens appeared before, what followed them then is proposed as a draft and checked in the same call, in runs of 4 that grow to 15 while they keep being right (an answer that copies from its prompt, such as code being edited). It runs no model, so it works with the small draft model, with GLM's MTP and with no draft at all, and the text is identical. `IAMULE_LOOKUP=<n>` sets the longest run (default 15, at most 15); `0` turns it off. `bench` measures it as a column of its own (`--lookup`).»
  Roadmap (~293): tras «- [x] Local draft model + speculative verification, compared against plain decoding», añadir «- [x] Drafts looked up in the conversation (prompt lookup), with any model».
- [ ] **Step 2: Prueba real** (abajo). Anotar resultados.
- [ ] **Step 3:** pasar `/simplify` sobre los cambios y aplicar lo que mejore el código; luego `/code-review` y arreglar lo que salga (lo que se deje sin tocar, con su motivo, a HANDOFF).
- [ ] **Step 4:** checks globales finales (fmt, clippy sin avisos, suite) y los dos tests reales de la Tarea 5, Step 1, otra vez con `-- --ignored --test-threads=1`.
- [ ] **Step 5: HANDOFF.md.** Sección nueva al final, «Borrador desde el contexto (2026-11-21) — sin commitear», con: qué se hizo (módulo `lookup.rs`, parámetros, regla de prioridad, `IAMULE_LOOKUP`, columna de `bench`, log «answered a turn» en el nodo), tablas de `bench` CPU y GPU (15 frente a 7), resultados de la prueba real, lo que quedó del `/code-review` y las dudas abiertas de abajo. Recordar que no hay commit (lo pide el usuario).

### Prueba real (al final)

En este PC, sin el portátil. Si al compilar el `.exe` está bloqueado, el usuario tiene un nodo abierto: pedirle que lo cierre (nunca `taskkill`).

1. `build-cuda.bat`.
2. Consola A: `target-cuda\release\iamule.exe -y` (nodo automático; el 4B entero en la 3060 Ti). Consola B: `target-cuda\release\iamule.exe status` hasta que diga que sirve Qwen3-4B.
3. Consola B, la pregunta de copia (dos veces; la primera carga lo de coordinar):
   ```powershell
   $q = @'
   Copy this Python function exactly, without changing anything:

   ```python
   def merge_sorted(a, b):
       out = []
       i = j = 0
       while i < len(a) and j < len(b):
           if a[i] <= b[j]:
               out.append(a[i])
               i += 1
           else:
               out.append(b[j])
               j += 1
       out.extend(a[i:])
       out.extend(b[j:])
       return out
   ```
   '@
   target-cuda\release\iamule.exe ask $q
   ```
   Anotar los tok/s que imprime `ask` y, en la consola A, la línea `answered a turn` (`looked_up`, `looked_up_accepted`, `calls`, `tok_s`).
4. Consola B, prosa (dos veces): `target-cuda\release\iamule.exe ask "Explain in three short paragraphs why the printing press changed Europe."` → anotar igual.
5. Ctrl+C en la consola A. Rearrancar sin lookup: `$env:IAMULE_LOOKUP="0"; target-cuda\release\iamule.exe -y`; esperar a `status`; repetir 3 y 4. Ctrl+C, `Remove-Item Env:IAMULE_LOOKUP` en esa consola, y rearrancar `target-cuda\release\iamule.exe -y`.
6. Consola B, el camino de cliente con borrador pequeño y lookup juntos: `target-cuda\release\iamule.exe ask --local $q` → anotar la línea final («…% of drafts accepted, X of Y looked up in the conversation»).
7. Criterios: pregunta de copia coordinada con lookup ≥ 1,3 × los tok/s sin lookup y `looked_up_accepted / looked_up` ≥ 60 %; prosa con lookup entre 0,9 × y 1,1 × la de sin lookup; el texto de la copia, igual con y sin lookup (en gráfica puede diferir por la tolerancia: anotarlo si pasa). Si algo no se cumple, anotarlo con los números; no ajustar parámetros sin el usuario.
8. Ctrl+C en el nodo al acabar (no dejar nodos en marcha). GLM no se prueba en real (no cabe en este PC solo): lo cubren los tests del modelo diminuto con MTP; queda anotado.

### Dudas abiertas para el usuario (copiar a HANDOFF)

1. Parámetros fijados sin medir antes (n-grama 3–5, bloque 4 → 8 → 15): ¿se ajustan con lo que diga `bench` o se dejan?
2. En gráfica, de 9 a 16 filas cambia el kernel (MMQ en vez de MMVQ): si `--lookup 7` sale mejor en la 3060 Ti, ¿límite distinto en gráfica (p. ej. 7) o el mismo 15 para todos?
3. El lookup queda encendido también cuando el modo medido elige «normal»: ¿de acuerdo?
4. La línea `answered a turn` en el log del nodo (una por respuesta): ¿se queda en `info` o pasa a `debug` tras la prueba?
5. GLM real con lookup: pendiente hasta tener la red del GLM.
