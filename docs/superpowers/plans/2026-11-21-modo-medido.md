# Modo de generación medido (normal o con borrador, y cuántos tokens adelanta): plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** quien genera (el cliente con `ask --local`/`api --local`, la reserva local y el coordinador de un nodo) elige **durante cada respuesta**, por lo que mide, si el borrador adelanta `k` tokens por llamada, `k/2` o ninguno (normal). Hoy `ask --local` en este PC especula siempre y va a 31 tok/s cuando en normal va a ~56. El texto no cambia nunca (decodificación greedy): solo cambia cuántos tokens de borrador se verifican por llamada.

**Architecture:** un tipo nuevo y pequeño en `iamule-model`, `Pace` (`Fixed(k)` = lo de hoy, `Measured(k)` = medido), y un `Pacer` interno que, llamada a llamada, mide segundos por token confirmado de cada opción (`k`, `k/2`, `0`) y elige la más rápida, volviendo a medir las otras cada 512 tokens. Los dos bucles de generación que ya reciben `ahead`/`k` (`continue_pipelined_stream`, `continue_hidden_stream`) reciben un `Pace` en su lugar y consultan al `Pacer` en cada llamada. `Conversation::turn` y el trait `Draft` pasan el `Pace` sin mirarlo. `Prepared::answer` (el bucle que comparten cliente y coordinador) pasa `Pace::Measured(lo de hoy)`, salvo el caso que ya hoy no especula (`alone`: borrador en la gráfica y cadena entera del propio nodo), que sigue `Pace::Fixed(0)`.

**Por qué dentro de la respuesta y no entre respuestas:** `iamule ask` es de una sola pregunta por proceso (`crates/iamule/src/ask.rs::run`), así que una medida guardada entre turnos nunca le serviría. Medir dentro del turno vale para `ask`, para la API y para el coordinador, sin ficheros ni estado compartido.

**Tech Stack:** Rust 2024, candle, tokio. Sin dependencias nuevas.

**Lo que NO se toca (comprobado):** `crates/iamule-plan` (`Speculation` es el estimador fuera de línea de `iamule plan`, no decide nada en marcha); `auto.rs` no tiene ningún «modo» de generación (el `Mode::Normal` de `auto.rs`/`store.rs` es el del servidor HTTP de pruebas, `testserver.rs`); `generate_pipelined`/`generate_pipelined_stream`/`generate_speculative` (los usan `selftest` y `bench`, siguen con `k` fijo); `coordinate.rs` en código de producción (usa `Prepared::answer`, que es donde entra el cambio); `draft_cache_bytes` (la propuesta 4 del HANDOFF queda fuera).

## Global Constraints

- **Sin `git commit`, `git add` ni nada que cambie git.** Lo decide el usuario.
- Código, identificadores, comentarios y tests **en inglés**, al estilo del código de alrededor (doc comments en frases completas que dicen qué es y para qué; nombres de test como frases: `a_draft_that_slows_the_answer_is_left_off`).
- SOLID práctico: nada de traits, capas ni módulos que no pida este plan.
- La salida de texto **no cambia ni un bit** en ningún camino: todos los tests existentes siguen en verde **sin tocar sus aserciones**; solo cambian, donde el plan lo dice, los argumentos `4`/`2`/`3`… → `Pace::Fixed(4)`/… en llamadas.
- Al final de **cada** tarea (en este orden), y todo debe salir limpio:
  1. `cargo fmt` y después `cargo fmt --check` (sin salida, código 0).
  2. `cargo clippy --all-targets --release` → termina en `Finished` sin ninguna línea `warning:`.
  3. `cargo test --release -- --skip models::tests` → todas las líneas `test result: ok.` con `0 failed`.
  (Excepciones explícitas: al final de la Tarea 1 solo `cargo fmt --check` y los tests de `pace::`, porque `Pacer` aún no se usa fuera de sus tests y clippy avisaría de código muerto; al final de la Tarea 2 el crate `iamule` aún no compila, y se usan las variantes `-p iamule-model` que da la propia tarea. Desde la Tarea 3, siempre el workspace entero.)
- Tests con modelos reales o con la gráfica: **solo** con `-- --ignored --test-threads=1` (15 GB de RAM; cada uno carga ~6 GB).
- **Nunca `taskkill /IM iamule.exe`** (el usuario puede tener su nodo abierto). Si hace falta parar un nodo que lanzaste tú, `Stop-Process -Id <su PID>` de ese proceso concreto, o parar la tarea en segundo plano que lo lanzó.
- Build con gráfica en este PC: `build-cuda.bat` (deja `target-cuda\release\iamule.exe`). Con un nodo abierto desde `target-cuda\release\iamule.exe`, Windows bloquea ese exe: compilar antes de arrancar el nodo.
- PowerShell 5.1: sin `&&`; encadenar con `;` o `; if ($?) { … }`.

## Review Focus

1. **Texto idéntico**: con `Pace::Measured` la salida es la de la decodificación normal para cualquier temporización, cambie o no de opción a mitad de turno (tests de la Tarea 2 y de la Tarea 3).
2. **El `Pacer` no se deja engañar por la llamada de después de cambiar** (el borrador se pone al día de lo que no vio: no es coste por token) y **vuelve a medir** las opciones descartadas (cada 512 tokens), para seguir a la red si cambia (Tarea 1).
3. **El coordinador no empeora**: `alone` sigue sin borrador (`Pace::Fixed(0)`), sin sondear (Tarea 3).
4. **Caminos fijos intactos**: `selftest`, `bench` y los tests que pasan `k` fijo se comportan igual (Tarea 2).

---

### Task 0: Línea base

**Files:** ninguno.

- [ ] **Step 1:** comprobar que el árbol compila y la suite está en verde antes de tocar nada:
  - `cargo test --release -- --skip models::tests` → esperado: todas `test result: ok.`, `0 failed`.
  - Si algo ya falla aquí, **parar** y avisar (no es de este plan). Excepción conocida: `auto::tests::a_retargeted_take_keeps_what_it_fetched` es intermitente por tiempo (HANDOFF); si falla, repetir solo ese test con `cargo test --release -p iamule a_retargeted_take_keeps_what_it_fetched`: si pasa, seguir.

---

### Task 1: `Pace` y `Pacer` (`iamule-model/src/pace.rs`)

**Files:** Create: `crates/iamule-model/src/pace.rs`. Modify: `crates/iamule-model/src/lib.rs` (líneas 1–36: declarar el módulo y reexportar `Pace`).

**Interfaces:**
```rust
// crates/iamule-model/src/pace.rs
pub(crate) const PROBE_TOKENS: usize = 32;
pub(crate) const REPROBE_TOKENS: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    Fixed(usize),
    Measured(usize),
}

#[derive(Debug)]
pub(crate) struct Pacer { /* private */ }

impl Pacer {
    pub(crate) fn new(pace: Pace) -> Self;
    /// Draft tokens to propose in the next call.
    pub(crate) fn ahead(&self) -> usize;
    /// A call confirmed `tokens` in `took`.
    pub(crate) fn record(&mut self, tokens: usize, took: Duration);
}
```

Regla del `Pacer` (para revisar contra el código):
- Opciones: `Fixed(k)` → `[k]` (nunca cambia); `Measured(k)` → `[k, k/2, 0]` sin repetidos consecutivos (`k=8` → `[8,4,0]`; `k=2` → `[2,1,0]`; `k=1` → `[1,0]`; `k=0` → `[0]`). Empieza por la primera (lo de hoy).
- La primera llamada del turno y la primera tras cada cambio de opción **no se miden** (`skip`): en ellas el borrador se pone al día de lo que no vio.
- Cada opción en uso acumula tokens confirmados y tiempo. Un «tramo» acaba al llegar a `PROBE_TOKENS` (32) si se está sondeando, o a `REPROBE_TOKENS` (512) si es la elegida. Al acabar: coste de la opción = segundos / tokens del tramo. Después: si queda alguna opción sin medir → sondear la primera sin medir; si no, y el tramo era de la elegida → sondear la medida hace más tiempo (otra que la de ahora); si no (acaba de sondear y todas medidas) → usar la de menor coste (empate: la primera), como elegida.

- [ ] **Step 1 (test que falla): crear `crates/iamule-model/src/pace.rs` con los tipos, los tests y un `record` que aún no hace nada** (así los tests compilan y se ven fallar). Contenido exacto:

```rust
//! How many draft tokens a turn proposes per call to the target: a fixed number,
//! or, measured during the turn, whichever of a few confirms tokens fastest. A
//! draft that costs about as much as the call it waits on (a small model on a GPU
//! the layers use too, or a slow CPU) makes drafting slower than one token per
//! call, and that depends on the machines and the chain: so it is measured.

use std::time::Duration;

/// Tokens an option generates before it is judged.
pub(crate) const PROBE_TOKENS: usize = 32;
/// Tokens generated with the fastest option before another is measured again.
pub(crate) const REPROBE_TOKENS: usize = 512;

/// How many draft tokens a turn proposes per call to the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    /// Always this many; 0 never calls the draft.
    Fixed(usize),
    /// This many, half as many or none, whichever confirms tokens fastest as
    /// measured during the turn, starting with this many.
    Measured(usize),
}

/// Chooses, call by call, the draft tokens of a turn that goes at a [`Pace`].
#[derive(Debug)]
pub(crate) struct Pacer {
    /// Draft tokens per call of each option; the first is tried first.
    options: Vec<usize>,
    /// Seconds per confirmed token of each option, when last measured.
    cost: Vec<Option<f64>>,
    /// When each option was last measured, counted in measures.
    measured: Vec<usize>,
    measures: usize,
    /// The option in use, and whether it is being probed (else it is the fastest).
    using: usize,
    probing: bool,
    /// The next call is not measured: the draft first catches up on what it missed.
    skip: bool,
    /// Tokens confirmed and time taken with the option in use since it was chosen.
    tokens: usize,
    time: Duration,
}

impl Pacer {
    pub(crate) fn new(pace: Pace) -> Self {
        let mut options = match pace {
            Pace::Fixed(k) => vec![k],
            Pace::Measured(k) => vec![k, k / 2, 0],
        };
        options.dedup();
        let n = options.len();
        Self {
            options,
            cost: vec![None; n],
            measured: vec![0; n],
            measures: 0,
            using: 0,
            probing: true,
            skip: true,
            tokens: 0,
            time: Duration::ZERO,
        }
    }

    /// Draft tokens to propose in the next call.
    pub(crate) fn ahead(&self) -> usize {
        self.options[self.using]
    }

    /// A call confirmed `tokens` in `took`.
    pub(crate) fn record(&mut self, tokens: usize, took: Duration) {
        let _ = (tokens, took);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(ms: f64) -> Duration {
        Duration::from_secs_f64(ms / 1e3)
    }

    /// Runs `pacer` for at least `tokens` tokens, each call confirming `ahead + 1`
    /// and taking `cost(ahead, first)` per token, `first` for the first call of
    /// the turn and the first after `ahead` changed. Answers the draft tokens per
    /// call each token was generated with.
    fn run(pacer: &mut Pacer, tokens: usize, cost: impl Fn(usize, bool) -> Duration) -> Vec<usize> {
        let mut used = Vec::new();
        let mut last = None;
        while used.len() < tokens {
            let ahead = pacer.ahead();
            let confirmed = ahead + 1;
            let first = last != Some(ahead);
            last = Some(ahead);
            pacer.record(confirmed, cost(ahead, first) * confirmed as u32);
            used.extend(std::iter::repeat_n(ahead, confirmed));
        }
        used
    }

    /// The share of `used` generated with `ahead` draft tokens per call.
    fn share(used: &[usize], ahead: usize) -> f64 {
        used.iter().filter(|&&a| a == ahead).count() as f64 / used.len() as f64
    }

    /// Per token: the draft slows the answer (one token per call is fastest).
    fn slow_draft(ahead: usize, _first: bool) -> Duration {
        if ahead == 0 { ms(1.0) } else { ms(2.0) }
    }

    /// Per token: the draft speeds the answer, the more it proposes the more.
    fn fast_draft(ahead: usize, _first: bool) -> Duration {
        match ahead {
            0 => ms(2.0),
            1..=4 => ms(0.8),
            _ => ms(0.5),
        }
    }

    #[test]
    fn a_fixed_pace_never_changes() {
        for k in [0, 4] {
            let used = run(&mut Pacer::new(Pace::Fixed(k)), 2000, slow_draft);
            assert!(used.iter().all(|&a| a == k), "k={k}");
        }
        let used = run(&mut Pacer::new(Pace::Measured(0)), 2000, slow_draft);
        assert!(used.iter().all(|&a| a == 0));
    }

    #[test]
    fn a_measured_pace_tries_the_most_then_half_then_none() {
        for (k, want) in [(8, vec![8, 4, 0]), (2, vec![2, 1, 0]), (1, vec![1, 0])] {
            let used = run(&mut Pacer::new(Pace::Measured(k)), 300, slow_draft);
            let mut tried: Vec<usize> = Vec::new();
            for a in used {
                if !tried.contains(&a) {
                    tried.push(a);
                }
            }
            assert_eq!(tried, want, "k={k}");
        }
    }

    #[test]
    fn a_draft_that_slows_the_answer_is_left_off() {
        let used = run(&mut Pacer::new(Pace::Measured(8)), 2000, slow_draft);
        assert!(share(&used, 0) >= 0.8, "{}", share(&used, 0));
    }

    #[test]
    fn a_draft_that_speeds_the_answer_is_kept() {
        let used = run(&mut Pacer::new(Pace::Measured(8)), 2000, fast_draft);
        assert!(share(&used, 8) >= 0.8, "{}", share(&used, 8));
    }

    #[test]
    fn the_options_left_off_are_measured_again() {
        let mut pacer = Pacer::new(Pace::Measured(8));
        let early = run(&mut pacer, 1000, slow_draft);
        assert!(share(&early, 0) >= 0.7, "{}", share(&early, 0));
        // The draft turns fast: within a few re-measures the pacer follows.
        let late = run(&mut pacer, 3000, fast_draft);
        let last = &late[late.len() - 1000..];
        assert!(share(last, 8) >= 0.7, "{}", share(last, 8));
    }

    #[test]
    fn the_first_call_after_a_change_is_not_measured() {
        // Catching up costs a second a token, once per change: ignored, the
        // draft still wins.
        let catching_up = |ahead, first| if first { ms(1000.0) } else { fast_draft(ahead, first) };
        let used = run(&mut Pacer::new(Pace::Measured(8)), 2000, catching_up);
        assert!(share(&used, 8) >= 0.8, "{}", share(&used, 8));
    }
}
```

  Y en `crates/iamule-model/src/lib.rs`: añadir la línea `mod pace;` justo después de `pub mod mtp;` (antes de `mod rope;`), y la línea `pub use pace::Pace;` justo después de `pub use mtp::{Mtp, MtpDraft, MtpSource};`.

  (Mientras `Pacer` no se use fuera de sus tests, clippy avisará de código muerto: es esperado solo en este paso intermedio; se resuelve en la Tarea 2. No ejecutar clippy aún.)

- [ ] **Step 2: ver fallar los tests.** `cargo test --release -p iamule-model pace::` → esperado: compila (con avisos `dead_code` permitidos en este paso), y fallan `a_measured_pace_tries_the_most_then_half_then_none`, `a_draft_that_slows_the_answer_is_left_off`, `the_options_left_off_are_measured_again` (con `record` vacío nunca cambia de opción); `a_fixed_pace_never_changes`, `a_draft_that_speeds_the_answer_is_kept` y `the_first_call_after_a_change_is_not_measured` pueden pasar ya (se quedan en 8). Al menos un `FAILED`.

- [ ] **Step 3: implementar `record`.** Sustituir el cuerpo de `Pacer::record` y añadir los tres métodos privados, dentro de `impl Pacer`:

```rust
    /// A call confirmed `tokens` in `took`.
    pub(crate) fn record(&mut self, tokens: usize, took: Duration) {
        if self.options.len() == 1 || std::mem::take(&mut self.skip) {
            return;
        }
        self.tokens += tokens;
        self.time += took;
        let stint = if self.probing {
            PROBE_TOKENS
        } else {
            REPROBE_TOKENS
        };
        if self.tokens < stint {
            return;
        }
        self.measures += 1;
        self.cost[self.using] = Some(self.time.as_secs_f64() / self.tokens as f64);
        self.measured[self.using] = self.measures;
        let (next, probing) = match self.cost.iter().position(Option::is_none) {
            Some(unmeasured) => (unmeasured, true),
            None if !self.probing => (self.stalest(), true),
            None => (self.fastest(), false),
        };
        self.choose(next, probing);
    }

    /// The option of the lowest cost measured; the first of those that tie.
    fn fastest(&self) -> usize {
        let cost = |i: usize| self.cost[i].unwrap_or(f64::INFINITY);
        (0..self.options.len())
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)))
            .unwrap_or(self.using)
    }

    /// The option other than the one in use measured longest ago.
    fn stalest(&self) -> usize {
        (0..self.options.len())
            .filter(|&i| i != self.using)
            .min_by_key(|&i| self.measured[i])
            .unwrap_or(self.using)
    }

    /// Goes on with option `next`, probing it or as the fastest; its first call
    /// is not measured if it is another than the one in use.
    fn choose(&mut self, next: usize, probing: bool) {
        self.skip = next != self.using;
        self.using = next;
        self.probing = probing;
        self.tokens = 0;
        self.time = Duration::ZERO;
    }
```

- [ ] **Step 4: tests en verde.** `cargo test --release -p iamule-model pace::` → `test result: ok. 6 passed; 0 failed`.
- [ ] **Step 5:** `cargo fmt`; `cargo fmt --check` limpio. (Clippy y la suite completa al final de la Tarea 2, cuando `Pacer` ya se usa.)

---

### Task 2: los bucles de generación siguen el `Pace` (`iamule-model/src/generate.rs`)

**Files:** Modify: `crates/iamule-model/src/generate.rs` (`continue_pipelined_stream` ~l. 235–357, `continue_hidden_stream` ~l. 359–469, `generate_pipelined_stream` ~l. 188–211, imports l. 9–14, tests l. 471–989).

**Interfaces:**
```rust
pub async fn continue_pipelined_stream<T: GreedyLm, D: GreedyLm>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    reuse: Reuse,
    max_new: usize,
    pace: Pace,          // antes: max_ahead: usize
    eos: &[u32],
    on_tokens: impl FnMut(&[u32]),
) -> Result<Continued>;

pub async fn continue_hidden_stream<T: GreedyLm, D: HiddenDraft>(
    target: &mut T,
    draft: &Mutex<D>,
    prompt: &[u32],
    reuse: usize,
    max_new: usize,
    pace: Pace,          // antes: k: usize
    eos: &[u32],
    on_tokens: impl FnMut(&[u32]),
) -> Result<Continued>;
```
`generate_pipelined` y `generate_pipelined_stream` **no** cambian de firma (siguen con `max_ahead: usize`).

- [ ] **Step 1 (tests que fallan):** en `mod tests` de `generate.rs`, al final del módulo (después de `fn pipelined_stops_at_eos`, ~l. 988), añadir:

```rust
    /// A model that takes `polls` polls to answer and sleeps `each` before each
    /// poll and before it answers: time spent as a GPU or the network spends it.
    struct TimedLm {
        inner: ToyLm,
        polls: usize,
        each: Duration,
    }

    impl GreedyLm for TimedLm {
        async fn argmax(&mut self, tokens: &[u32], offset: usize) -> Result<Vec<u32>> {
            for _ in 0..self.polls {
                std::thread::sleep(self.each);
                tokio::task::yield_now().await;
            }
            std::thread::sleep(self.each);
            self.inner.argmax(tokens, offset).await
        }
    }

    /// [`continue_pipelined_stream`] from scratch on `[1, 2, 3]` at `pace`.
    fn paced<T: GreedyLm, D: GreedyLm>(
        target: &mut T,
        draft: &mut D,
        max_new: usize,
        pace: Pace,
    ) -> Continued {
        block_on(continue_pipelined_stream(
            target,
            draft,
            &[1, 2, 3],
            Reuse::default(),
            max_new,
            pace,
            &[],
            |_| {},
        ))
        .unwrap()
    }

    #[test]
    fn a_measured_pace_gives_what_plain_generation_gives() {
        for draft in [target_rule as fn(u32) -> u32, sloppy_rule, |_| 0] {
            for delay in [0, 3, 8] {
                for k in [0, 1, 4] {
                    for max_new in [0, 1, 2, 17, 40, 300] {
                        let mut target = SlowLm {
                            inner: ToyLm::new(target_rule),
                            delay,
                        };
                        let done =
                            paced(&mut target, &mut ToyLm::new(draft), max_new, Pace::Measured(k));
                        let case = format!("delay={delay} k={k} max_new={max_new}");
                        assert_eq!(done.tokens, plain(max_new, &[]), "{case}");
                        assert_eq!(done.stats.target_calls, target.inner.calls, "{case}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_measured_pace_leaves_off_a_draft_slower_than_the_target() {
        // The target answers at once; each draft token takes 2 ms.
        let mut target = TimedLm {
            inner: ToyLm::new(target_rule),
            polls: 8,
            each: Duration::ZERO,
        };
        let mut draft = TimedLm {
            inner: ToyLm::new(target_rule),
            polls: 0,
            each: Duration::from_millis(2),
        };
        let done = paced(&mut target, &mut draft, 700, Pace::Measured(4));
        assert_eq!(done.tokens, plain(700, &[]));
        // Drafting all along would propose ~4 tokens a call, ~560 in all.
        assert!(done.stats.drafted < 250, "{:?}", done.stats);
    }

    #[test]
    fn a_measured_pace_keeps_a_draft_that_saves_calls() {
        // Each call takes ~2.25 ms whatever it carries; the draft is free and right.
        let mut target = TimedLm {
            inner: ToyLm::new(target_rule),
            polls: 8,
            each: Duration::from_micros(250),
        };
        let done = paced(&mut target, &mut ToyLm::new(target_rule), 700, Pace::Measured(8));
        assert_eq!(done.tokens, plain(700, &[]));
        // Plain generation would take 700 calls.
        assert!(done.stats.target_calls < 700 / 2, "{:?}", done.stats);
    }

    /// [`hidden_turn`] at `pace`.
    fn hidden_turn_at(
        target: &mut HiddenSumLm<SumDraft>,
        prompt: &[u32],
        reuse: usize,
        max_new: usize,
        pace: Pace,
        eos: &[u32],
    ) -> Continued {
        let draft = target.draft.clone();
        let mut streamed = Vec::new();
        let done = block_on(continue_hidden_stream(
            target,
            &draft,
            prompt,
            reuse,
            max_new,
            pace,
            eos,
            |t| streamed = t.to_vec(),
        ))
        .unwrap();
        assert_eq!(streamed, done.tokens);
        done
    }

    #[test]
    fn a_measured_hidden_pace_gives_what_plain_generation_gives() {
        let prompt = [1, 2, 3];
        for guess in GUESSES {
            for k in [0, 2, 3] {
                for max_new in [0, 1, 12, 150] {
                    let mut target = hidden_target(guess);
                    let done =
                        hidden_turn_at(&mut target, &prompt, 0, max_new, Pace::Measured(k), &[]);
                    let want = sum_plain(&prompt, max_new, &[]);
                    let case = format!("k={k} max_new={max_new}");
                    assert_eq!(done.tokens, want, "{case}");
                    assert_eq!(done.stats.target_calls, target.inner.sent.len(), "{case}");
                    let all: Vec<u32> = prompt.iter().chain(&want).copied().collect();
                    let draft = target.draft.lock().unwrap();
                    assert_draft_holds(&draft, &all, done.draft_valid);
                }
            }
        }
    }
```

  Y sustituir el cuerpo del helper existente `hidden_turn` (~l. 846–869) para que delegue (misma firma, `k: usize`):

```rust
    fn hidden_turn(
        target: &mut HiddenSumLm<SumDraft>,
        prompt: &[u32],
        reuse: usize,
        max_new: usize,
        k: usize,
        eos: &[u32],
    ) -> Continued {
        hidden_turn_at(target, prompt, reuse, max_new, Pace::Fixed(k), eos)
    }
```

  Notas: `Duration` ya está importado arriba en el fichero (`use std::time::{Duration, Instant};`) y `use super::*;` lo trae a los tests; `Pace` llegará con el import del Step 3. `SlowLm`, `ToyLm`, `plain`, `target_rule`, `sloppy_rule`, `GUESSES`, `hidden_target`, `sum_plain`, `assert_draft_holds`, `HiddenSumLm`, `SumDraft` ya existen en ese `mod tests`.

- [ ] **Step 2: ver fallar.** `cargo test --release -p iamule-model generate::` → esperado: **no compila** (`cannot find type `Pace`` / tipos que no casan: `continue_pipelined_stream` aún espera `usize`). Ese es el «rojo».

- [ ] **Step 3: implementar.**
  1. Imports (l. 9–14): añadir `use crate::pace::{Pace, Pacer};` tras `use candle_core::Tensor;`.
  2. `generate_pipelined_stream` (~l. 199–208): en la llamada a `continue_pipelined_stream`, cambiar el argumento `max_ahead,` por `Pace::Fixed(max_ahead),`.
  3. Doc de `continue_pipelined_stream` (~l. 235–240): sustituir las dos últimas frases («With `max_ahead` 0 the draft is never called: one token per call, as plain generation, for a conversation longer than the draft should hold.») por:
     ```rust
     /// At `Pace::Fixed(0)` the draft is never called: one token per call, as
     /// plain generation, for a conversation longer than the draft should hold.
     /// At `Pace::Measured` the draft tokens per call change during the turn to
     /// whichever confirms tokens fastest; the tokens are the same either way.
     ```
  4. Firma de `continue_pipelined_stream`: el parámetro `max_ahead: usize,` pasa a `pace: Pace,`.
  5. Justo después de `let mut draft_cached = reuse.draft.min(prompt.len());` (~l. 279) añadir `let mut pacer = Pacer::new(pace);`.
  6. Primera línea dentro del `while` (~l. 281, antes de `let committed = …`):
     ```rust
        let call = Instant::now();
        let max_ahead = pacer.ahead();
     ```
     (el resto del cuerpo sigue usando `max_ahead` sin cambios).
  7. Al final del cuerpo del `while`, entre `let confirmed = (tokens.len() - prompt.len()).min(max_new);` y `on_tokens(…)` (~l. 343–344), añadir:
     ```rust
        pacer.record(tokens.len() - 1 - committed, call.elapsed());
     ```
  8. `continue_hidden_stream`: en su doc (~l. 373–379) cambiar «After each target call the draft takes in the target's correction and proposes `k` tokens, which the next call checks along with it.» por «After each target call the draft takes in the target's correction and proposes the tokens `pace` says, which the next call checks along with it.», y «With `k` 0 the draft proposes nothing but still follows the conversation.» por «At `Pace::Fixed(0)` the draft proposes nothing but still follows the conversation.». Parámetro `k: usize,` → `pace: Pace,`. Tras `let mut draft_held = prompt.len() - 1;` (~l. 423) añadir `let mut pacer = Pacer::new(pace);`. Dentro del `while`: primera línea `let call = Instant::now();`; la línea `let k = k.min(max_new - (tokens.len() - prompt.len()) - 1);` pasa a `let k = pacer.ahead().min(max_new - (tokens.len() - prompt.len()) - 1);`; y entre el `for &t in proposal[..accepted]…{…}` y `on_tokens(&tokens[prompt.len()..]);` añadir `pacer.record(tokens.len() - 1 - committed, call.elapsed());`.
  9. Tests existentes que llaman con un número (cambiar solo el argumento):
     - helper `turn` (~l. 707–719): `4,` → `Pace::Fixed(4),`.
     - `without_drafting_the_draft_is_never_called` (~l. 790–799): `0,` (el sexto argumento) → `Pace::Fixed(0),`.
- [ ] **Step 4: verde en el crate.** `cargo test --release -p iamule-model generate::` → `test result: ok.`, `0 failed` (los tests nuevos: `a_measured_pace_gives_what_plain_generation_gives`, `a_measured_pace_leaves_off_a_draft_slower_than_the_target`, `a_measured_pace_keeps_a_draft_that_saves_calls`, `a_measured_hidden_pace_gives_what_plain_generation_gives`, y todos los de antes). Después `cargo test --release -p iamule-model pace::` → 6 passed.
- [ ] **Step 5: comprobaciones de la tarea (solo este crate; `iamule` aún no compila: `conversation.rs` pasa un `usize`).**
  - `cargo fmt`; `cargo fmt --check` limpio.
  - `cargo clippy -p iamule-model --all-targets --release` → sin `warning:`.
  - `cargo test --release -p iamule-model` → `0 failed`.
  - Si `a_measured_pace_keeps_a_draft_that_saves_calls` fallase por tiempo (Windows con temporizador grueso), **no** relajar a ciegas: imprimir `done.stats` (ya sale en el mensaje) y anotar en el informe; el umbral `700 / 2` deja un margen de ~2× sobre lo esperado (~190 llamadas).

---

### Task 3: el turno pasa `Pace::Measured` (`conversation.rs`, `client.rs`)

**Files:** Modify: `crates/iamule/src/conversation.rs` (trait `Draft` l. 28–49, impls l. 53–112, `Conversation::turn` l. 179–229, tests l. 346 y 443), `crates/iamule/src/client.rs` (imports l. 18–21, `Prepared::answer` l. 466–486, `Drafter::continue_stream` l. 569–596, `DraftSource::ahead` l. 630–637, `mod tests` l. 1655+), `crates/iamule/src/node.rs` (tests l. 4069, 4081, 4108, 4194, 4702), `crates/iamule/src/remote.rs` (tests l. 800, 808, 892), `crates/iamule/src/coordinate.rs` (un test nuevo en `mod tests`, tras el de ~l. 1165).

**Interfaces:**
```rust
// conversation.rs
pub trait Draft {
    fn continue_stream<T: GreedyLm>(
        &mut self, target: &mut T, prompt: &[u32], reuse: Reuse, max_new: usize,
        pace: Pace, eos: &[u32], on_tokens: impl FnMut(&[u32]),
    ) -> impl Future<Output = Result<Continued>>;
}
impl<T: Rebuild, D: Draft> Conversation<T, D> {
    pub async fn turn(&mut self, prompt: &[u32], last_message: usize, max_new: usize,
        pace: Pace, eos: &[u32], on_tokens: impl FnMut(&[u32])) -> Result<Turn>;
}
// client.rs
/// How a turn drafts: never when `alone`, else up to `most` draft tokens per call, as measured.
fn pace(alone: bool, most: usize) -> Pace;
```

- [ ] **Step 1 (test que falla):** en `crates/iamule/src/client.rs`, dentro de `mod tests` (empieza ~l. 1656, tras `use crate::node::tests::hear;`), añadir:

```rust
    #[test]
    fn a_turn_measures_its_pace_unless_it_drafts_beside_its_own_layers() {
        assert_eq!(pace(true, 8), Pace::Fixed(0));
        assert_eq!(pace(false, 8), Pace::Measured(8));
        assert_eq!(pace(false, 2), Pace::Measured(2));
        assert_eq!(pace(false, 0), Pace::Measured(0));
    }
```

- [ ] **Step 2: ver fallar.** `cargo test --release -p iamule a_turn_measures_its_pace` → **no compila** (`cannot find function `pace``, `Pace` sin importar, y `conversation.rs` pasando `usize` a `continue_pipelined_stream`).

- [ ] **Step 3: implementar `conversation.rs`.**
  1. Import (l. 9–12): añadir `Pace` a la lista: `Continued, GenStats, GreedyLm, HiddenDraft, Pace, Reuse, continue_hidden_stream, continue_pipelined_stream,`.
  2. Trait `Draft` (l. 36–48): doc «Answers `prompt`, the caches holding `reuse` of it, with `ahead` draft tokens per call to the target (0: none, as plain generation).» → «Answers `prompt`, the caches holding `reuse` of it, with the draft tokens per call to the target that `pace` says (`Pace::Fixed(0)`: none, as plain generation).»; parámetro `ahead: usize,` → `pace: Pace,`.
  3. `impl<D: GreedyLm> Draft for D` (l. 61–72): parámetro `ahead: usize,` → `pace: Pace,`; la llamada pasa `pace` en lugar de `ahead`: `continue_pipelined_stream(target, self, prompt, reuse, max_new, pace, eos, on_tokens).await`.
  4. `impl<H: HiddenDraft> Draft for Hidden<H>` (l. 96–111): parámetro `ahead: usize,` → `pace: Pace,`; en la llamada a `continue_hidden_stream`, `ahead` → `pace`.
  5. `Conversation::turn` (l. 182–206): parámetro `max_ahead: usize,` → `pace: Pace,`; en `.continue_stream(…)`, `max_ahead,` → `pace,`.
  6. Tests de `conversation.rs`: l. 346 `c.turn(prompt, last, max_new, 4, &[], |_| {})` → `c.turn(prompt, last, max_new, Pace::Fixed(4), &[], |_| {})`; l. 443 `c.turn(prompt, last, 10, 3, &[], |_| {})` → `c.turn(prompt, last, 10, Pace::Fixed(3), &[], |_| {})`. (El `mod tests` de este fichero hace `use super::*;`, que trae `Pace`.)

- [ ] **Step 4: implementar `client.rs`.**
  1. Import (l. 18–21): añadir `Pace` a `use iamule_model::{…}` (queda `…, MtpSource, Pace, PieceId, ROWWISE_MAX, …`; `cargo fmt` lo ordena).
  2. Encima de `/// A conversation tokenized and checked by [`ChatClient::prepare`].` (~l. 385), añadir la función libre:
     ```rust
     /// How a turn drafts: never when `alone` (a small model drafting on the GPU
     /// beside every layer of the chain, see [`Prepared::answer`]), else up to
     /// `most` draft tokens per call, or fewer or none as measured during the turn.
     fn pace(alone: bool, most: usize) -> Pace {
         if alone {
             Pace::Fixed(0)
         } else {
             Pace::Measured(most)
         }
     }
     ```
  3. `Prepared::answer` (l. 466–474): sustituir el bloque desde el comentario `// A small model drafting on the GPU…` hasta el `};` del `match alone` por:
     ```rust
        // A small model drafting on the GPU that also runs every layer of the chain
        // (a node's coordinator over itself) costs about as much per token as the
        // layers, and the two take turns there: drafting makes the answer several
        // times slower (Qwen3-4B on an RTX 3060 Ti: 12 tok/s against 59 without).
        // Anywhere else whether drafting pays is measured during the turn: a draft
        // on a GPU another process computes on too (`ask --local` beside this PC's
        // node: 31 tok/s against ~56 without) or on a slow CPU may not.
        let alone = parts.draft.on_gpu() && stages.all_own(&chat.target.inner.chain);
        let pace = pace(alone, parts.draft.ahead(prompt.len() + max_tokens));
     ```
     y en la llamada `.turn(` de debajo (~l. 481–487) el argumento `ahead,` → `pace,`.
  4. `Drafter::continue_stream` (l. 569–596): parámetro `ahead: usize,` → `pace: Pace,`; rama `Drafter::None`: el `0` → `Pace::Fixed(0)`; ramas `Model` y `Hidden`: `ahead` → `pace`.
  5. `DraftSource::ahead` (l. 630): doc «Draft tokens per call in a conversation of `positions`.» → «The most draft tokens per call in a conversation of `positions`.» (código igual).
- [ ] **Step 5: tests de otros ficheros que llaman a `turn` con número** (solo el cuarto argumento; usar la ruta completa para no tocar imports):
  - `crates/iamule/src/node.rs` l. 4069: `c.turn(&prompt1, 1, 8, 2, &[], |_| {})` → `c.turn(&prompt1, 1, 8, iamule_model::Pace::Fixed(2), &[], |_| {})`.
  - `node.rs` l. 4081: `.turn(&prompt2, prompt2.len() - 2, 2, 2, &[], |_| {})` → `.turn(&prompt2, prompt2.len() - 2, 2, iamule_model::Pace::Fixed(2), &[], |_| {})`.
  - `node.rs` l. 4108 y l. 4194: `c.turn(&prompt, 10, 6, 2, &[], |_| {})` → `c.turn(&prompt, 10, 6, iamule_model::Pace::Fixed(2), &[], |_| {})`.
  - `node.rs` l. 4702: `c.turn(prompt, prompt.len() - 3, 6, 4, &[], |_| {})` → `c.turn(prompt, prompt.len() - 3, 6, iamule_model::Pace::Fixed(4), &[], |_| {})`.
  - `crates/iamule/src/remote.rs` l. 800: `c.turn(&prompt1, 17, 24, 3, &[], |_| {})` → `c.turn(&prompt1, 17, 24, iamule_model::Pace::Fixed(3), &[], |_| {})`; l. 808: `c.turn(&prompt2, prompt2.len() - 2, 24, 3, &[], |_| {})` → `… 24, iamule_model::Pace::Fixed(3), &[], …`; l. 892: `c.turn(&prompt, prompt.len() - 3, 6, 4, &[], |_| {})` → `… 6, iamule_model::Pace::Fixed(4), &[], …`.
  - Comprobación de que no queda ninguna: `cargo build --release --tests -p iamule` → compila. Si el compilador señala otra llamada a `.turn(`/`continue_stream(` con un entero, aplicar el mismo cambio (`Pace::Fixed(<el número>)`).
- [ ] **Step 6: test de extremo a extremo en CPU (protección: pasa también sin el cambio; asegura que el texto no cambia con borrador medido y respuestas largas).** En `crates/iamule/src/coordinate.rs`, `mod tests`, justo después del test `a_node_answers_as_the_client_of_today_does_with_the_same_chain` (empieza ~l. 1165), añadir:

```rust
    /// A client drafting at a measured pace (the tiny model drafting for itself,
    /// on the CPU) writes what a client without a draft writes, past the probes.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_client_drafting_at_a_measured_pace_writes_what_one_without_writes() {
        let dir = tempfile::tempdir().unwrap();
        let path = tiny_file(&dir);
        let node = coordinating(&path, 0..TINY_LAYERS).await;
        let plain = client_of(&node, &path).await;
        let drafting = client_of_on(&node, &path, &Device::Cpu, Some(&path)).await;
        let answer = async |client: &ChatClient| {
            let messages = two();
            let asked = Arc::new(move |_| messages.clone());
            let prepared = client.prepare(asked, Some(200), Some(ModelId::Qwen3_4b));
            let done = client.complete(prepared.await.unwrap(), |_| {}, None).await;
            let done = done.unwrap();
            (done.text, done.stats.tokens)
        };
        let want = timeout(Duration::from_secs(120), answer(&plain)).await.unwrap();
        let got = timeout(Duration::from_secs(120), answer(&drafting)).await.unwrap();
        assert_eq!(got, want);
    }
```
  (Todo lo que usa ya está importado en ese `mod tests`: `tiny_file`, `TINY_LAYERS`, `coordinating`, `client_of`, `client_of_on`, `two`, `Device`, `Arc`, `ModelId`, `timeout`, `Duration`, `ChatClient`. Si el compilador dice que falta alguno, añadirlo al `use` de ese módulo; no tocar nada más.)

- [ ] **Step 7: verde.**
  - `cargo test --release -p iamule a_turn_measures_its_pace` → 1 passed.
  - `cargo test --release -p iamule a_client_drafting_at_a_measured_pace` → 1 passed.
  - `cargo test --release -p iamule conversation::` → `0 failed`.
- [ ] **Step 8: comprobaciones globales** (ver Global Constraints): `cargo fmt` + `cargo fmt --check`; `cargo clippy --all-targets --release` sin avisos; `cargo test --release -- --skip models::tests` con `0 failed` en todas las líneas.
- [ ] **Step 9: compila con CUDA.** Ejecutar `build-cuda.bat` (con ningún nodo abierto desde `target-cuda\release\iamule.exe`; si lo hay, avisar al usuario y esperar, nunca matarlo) → termina en `Finished`. Esto comprueba los caminos `#[cfg(feature = "cuda")]` del binario.

---

### Task 4: documentación del comportamiento

**Files:** Modify: `README.md` (l. 32 y l. 47), `crates/iamule/src/client.rs` (doc del módulo, l. 1–8, solo si hace falta: ver paso).

- [ ] **Step 1:** `README.md`, al final del párrafo de la l. 32 («**A node coordinates** only the model it serves, …»), añadir exactamente estas dos frases: « Whoever generates (the coordinator, or this machine with `--local`) measures during each answer whether drafting pays: it tries proposing the most draft tokens per call, half as many and none, keeps the fastest and measures the others again every 512 tokens; the text is the same either way. A coordinator whose draft model shares the GPU with every layer of its chain never drafts.»
- [ ] **Step 2:** `README.md` l. 47: «sets the draft tokens per call (default 2, at most 15)» → «sets the most draft tokens per call (default 2, at most 15; fewer or none if they do not pay, as measured)».
- [ ] **Step 3:** `crates/iamule/src/client.rs`, la doc de `IAMULE_MTP_DRAFT`/`MTP_DRAFT` (l. 58–60) dice «Draft tokens the MTP layer proposes per call»: cambiar a «The most draft tokens the MTP layer proposes per call (fewer or none if they do not pay, as measured)». No tocar más docs.
- [ ] **Step 4:** comprobaciones globales (fmt, clippy, suite) en verde.

---

### Task 5: Prueba real (en este PC, RTX 3060 Ti)

**Files:** ninguno (solo medir y anotar).

Antes de empezar: `Get-Process iamule -ErrorAction SilentlyContinue` → si hay algún `iamule` abierto que no lanzaste tú, **avisar al usuario y esperar** a que lo cierre él (los pasos cargan el 4B en la gráfica de 8 GB). Nunca `taskkill /IM iamule.exe`.

- [ ] **Step 1: medida en proceso (sin red).** Lanzar el test de medida existente, casos 4 y 5 («client, plain, ends on the GPU» y «client, draft, all on the GPU»), que necesita el entorno de `build-cuda.bat`. Crear un `.bat` temporal en `$env:TEMP` (no en el repo) copiando `build-cuda.bat` y cambiando solo su última línea por `cargo test --release -p iamule --features cuda --target-dir target-cuda %*`:
  ```powershell
  $bat = Join-Path $env:TEMP 'test-cuda.bat'
  (Get-Content build-cuda.bat) -replace '^cargo build --release -p iamule --features cuda --target-dir target-cuda %\*$', 'cargo test --release -p iamule --features cuda --target-dir target-cuda %*' | Set-Content -Encoding ascii $bat
  $env:IAMULE_MEASURE = '4,5'
  cmd /c $bat how_fast_a_node_on_the_gpu_answers -- --ignored --nocapture --test-threads=1
  Remove-Item Env:IAMULE_MEASURE
  ```
  Esperado (~4 min): dos líneas `client, plain, ends on the GPU: X tok/s` y `client, draft, all on the GPU: Y tok/s`. **Antes** del cambio el caso 5 iba muy por debajo del 4 (como el coordinador especulando: ~12 frente a ~59). **Ahora:** `Y ≥ 0,7 · X` (cada respuesta es de 200 tokens y paga los sondeos de 8 y 4: ~70 tokens a velocidad de borrador). Anotar X e Y. Si `Y < 0,7 · X`, no seguir: anotar los números y avisar.
- [ ] **Step 2: `ask --local` real (dos procesos, la red por loopback).**
  1. `build-cuda.bat` (si el Step 9 de la Tarea 3 ya lo dejó compilado y no has cambiado código, no hace falta).
  2. Lanzar el nodo **en segundo plano** (Bash/PowerShell con `run_in_background`): `target-cuda\release\iamule.exe -y`. Guardar el id de esa tarea para pararla al final.
  3. Esperar a que sirva el 4B entero: repetir `target-cuda\release\iamule.exe status` (cada ~15 s, máx. 5 min; usar Monitor si está disponible) hasta que diga que sirve todas las capas del 4B.
  4. `target-cuda\release\iamule.exe -y ask --local --max-tokens 400 "Write a long, detailed story about a lighthouse keeper who finds a map. /no_think"`
     Esperado al final: `400 tokens in … s (N tok/s[, …% of drafts accepted]) through 1 node`. **Antes: ~31 tok/s** (HANDOFF, 67 % aceptados). **Ahora: N ≥ 45** (normal ~56 menos los sondeos). El «% of drafts accepted» sigue saliendo (los sondeos proponen borradores).
  5. Repetir el `ask` del punto 4 una segunda vez (ya en caliente) y anotar N otra vez.
  6. Sin `--local`, para ver que el coordinador no cambia: `target-cuda\release\iamule.exe -y ask --max-tokens 400 "Write a long, detailed story about a lighthouse keeper who finds a map. /no_think"` → esperado en caliente ~55–59 tok/s, como antes (58,7 en el HANDOFF).
  7. Parar el nodo lanzado en el punto 2 (parar esa tarea en segundo plano, o `Stop-Process -Id <PID de ese proceso>`). Comprobar con `Get-Process iamule -ErrorAction SilentlyContinue` que no queda ninguno tuyo.
- [ ] **Step 3:** si N < 45 en el punto 4/5: no tocar umbrales a ciegas. Anotar N, el porcentaje de aceptación y X/Y del Step 1, y dejarlo como duda abierta en el informe (posible causa a mirar después: sondeos de 32 tokens demasiado ruidosos en una gráfica compartida entre dos procesos).

---

### Task 6: cierre

- [ ] **Step 1:** pasar `/simplify` sobre los cambios (`git diff`) y aplicar lo que mejore el código sin cambiar el comportamiento. Repetir las comprobaciones globales.
- [ ] **Step 2:** pasar `/code-review` (nivel medio) sobre el diff; arreglar lo que sea un fallo real, con test si es de lógica. Repetir las comprobaciones globales.
- [ ] **Step 3:** actualizar `HANDOFF.md`: al final, una sección `## Modo medido (2026-11-21, sin commitear)` con: qué se hizo (`Pace`/`Pacer` en `crates/iamule-model/src/pace.rs`; `Pace::Measured` en `Prepared::answer`; `alone` sigue sin borrador; regla: `k`, `k/2`, `0`, sondeos de 32 tokens, nueva medida cada 512, la primera llamada tras cambiar no cuenta), los tests nuevos por nombre, los números de la prueba real (X e Y del Step 1, N de los dos `ask --local`, tok/s del `ask` coordinado) frente a los de antes (31 y ~56), la verificación (fmt, clippy, suite) y lo que quede abierto. En «Propuestas pendientes (del agente de medida)», marcar la 1 como hecha con una referencia a esa sección. **Sin commit.**
