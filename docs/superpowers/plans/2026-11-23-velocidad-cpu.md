# Velocidad de decodificación en CPU — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Qwen3-4B en CPU AVX2 de ~7,0 a ≥ 8,5 tok/s generando token a token, sin que la verificación de varias filas (especulación) vaya más lenta que hoy.

**Architecture:** Q6_K deja de usar la copia expandida (`repack_x86`) con ≤ 16 filas; una rutina AVX2 nueva multiplica varias filas por un bloque Q6_K desempaquetado una sola vez, con los mismos bits que la de una fila; `Linear` deja de duplicar la fila en CPU; la atención corta va en un hilo y se le quita el sobrecoste fijo.

**Tech Stack:** Rust, candle-core 0.11.1 vendorizado (`vendor/candle-core`), intrínsecos AVX2/FMA, rayon.

**Spec:** `docs/superpowers/specs/2026-11-23-velocidad-cpu-design.md`

## Global Constraints

- Una posición da los **mismos bits** sola que en un lote de hasta `ROWWISE_MAX` = 16 filas, en CPU.
- GPU: sin cambios de comportamiento (`Linear` sigue duplicando la fila Q6_K fuera de la CPU).
- Versión de la red: `0.9.0` → `0.10.0`.
- Sin commits (los pide el usuario). Sin `git add -A`.
- Tests con modelos reales: `-- --ignored --test-threads=1`. Comandos largos en segundo plano.
- Al final: `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release` sin avisos, `cargo fmt --check`.
- Comentarios y docs del código en inglés, como el resto del repo; al usuario, en español.

## Estado de partida (prueba ya en el árbol, a dejar en limpio)

- `vendor/candle-core/src/quantized/repack_x86.rs:55`: `D::Q6K => m > if std::env::var_os("DIAG_Q6K")... { 1 } else { 16 }`.
- `crates/iamule-model/src/stage.rs:240`: `pad_single = ... && std::env::var_os("DIAG_PAD").is_some()`.
- `crates/iamule-model/src/cached_attention.rs` ~línea 111: rama `n < 512 && DIAG_PAR` sin rayon.
- `crates/iamule-model/examples/diag_matmul.rs`: medidor temporal (usa `stage::DIAG_T/DIAG_A`, ya borrados: hay que quitarle esa parte o borrarlo).
- `crates/iamule/src/memory.rs` (`Roomy`) y `crates/iamule/src/bench.rs` (lo usa): se quedan.

## Review Focus

1. Un lote de 2..=16 filas Q6_K con `n` no múltiplo de 4 (columnas de cola): los bits de cada fila iguales a la fila sola — test en Task 2.
2. La cabeza recortada del borrador (`DraftVocab`, filas no múltiplo de 16) sola y en lote — el test existente `a_cut_head_scores_its_ids_as_the_whole_head_does` debe seguir en verde (Task 1).
3. Un prefill de 17+ filas sigue yendo por la copia expandida y no cambia lo que generan las maneras de generar (tests existentes de especulación = generación simple).
4. Una máquina x86 sin AVX2: la rutina de varias filas no se usa y todo sigue igual que hoy en bits (rama `has_avx2_fma()`).
5. Una conversación larga (≥ 512 posiciones) sigue repartiendo la atención entre hilos y con los mismos bits — test existente `threads_do_not_change_the_bits` y uno nuevo para el umbral (Task 3).

---

### Task 1: Q6_K compacto hasta 16 filas en CPU y sin fila duplicada

**Files:**
- Modify: `vendor/candle-core/src/quantized/repack_x86.rs:43-60` (`select`)
- Modify: `crates/iamule-model/src/stage.rs:219-260` (`Linear`), comentario del test en ~`stage.rs:1137`
- Modify: `crates/iamule-model/src/moe.rs:78-87` (comentario de `Expert::forward`)

**Interfaces:**
- Produces: `repack_x86::select(D::Q6K, m, ..)` es `true` solo si `m > 16`. `Linear::from_arc` pone `pad_single = dtype == Q6K && !weights.device().is_cpu()`.

- [ ] **Step 1:** En `select`, `D::Q6K => m > 16` sin variable de entorno, con comentario: con ≤ 16 filas (una verificación) se usan los pesos compactos, para que una fila sola y un lote corto vayan por la misma rutina (mismos bits) y sin la lectura extra de la copia expandida.
- [ ] **Step 2:** En `Linear`, quitar `DIAG_PAD`; `pad_single` solo fuera de la CPU. Reescribir el doc de `Linear`: en CPU, Q6_K con ≤ 16 filas usa una rutina para cualquier número de filas; en GPU (MMVQ de 1 a 8 filas, sin comprobar aún en tarjeta) se sigue duplicando la fila. Actualizar el comentario de `moe.rs:83` y el del test de `stage.rs` (~1137) en el mismo sentido.
- [ ] **Step 3:** Ejecutar `cargo test --release -p iamule-model -- --skip models::tests` (en segundo plano). Esperado: todo en verde, incluidos los tests de igualdad fila/lote (`a_row_is_the_same_alone_or_in_a_short_batch`, los de `moe.rs`, `a_cut_head_scores_its_ids_as_the_whole_head_does`, especulación = generación simple).

### Task 2: Rutina AVX2 Q6_K × Q8_K de varias filas con los bits de la de una fila

**Files:**
- Modify: `vendor/candle-core/src/quantized/avx.rs` (junto a `vec_dot_q6k_q8k`, línea ~139)
- Modify: `vendor/candle-core/src/quantized/k_quants.rs` (trait `GgmlType`; `impl GgmlType for BlockQ6K`; `matmul`, ramas m > 1, líneas ~2558-2578)
- Test: `vendor/candle-core/src/quantized/avx.rs` (`#[cfg(test)] mod tests`) o el módulo de tests de `k_quants.rs`, donde ya haya tests de Q6_K

**Interfaces:**
- Produces:
  - `avx::vec_dot_q6k_q8k_rows(n: usize, xs: &[BlockQ6K], ys: &[&[BlockQ8K]], out: &mut [f32])` (`#[target_feature(enable = "avx2,fma")]`): `out[r]` = bits de `vec_dot_q6k_q8k(n, xs, ys[r])`; `ys.len() == out.len()`, de 1 a 16.
  - En `GgmlType`: `fn rows_dot_available() -> bool { false }` y `fn vec_dot_rows(n: usize, xs: &[Self], ys: &[&[Self::VecDotType]], out: &mut [f32])` con implementación por defecto fila a fila con `Self::vec_dot`. `BlockQ6K` las sobreescribe: disponible si `has_avx2_fma()` en x86/x86_64; `vec_dot_rows` llama a la rutina AVX2.

- [ ] **Step 1: Test que falla.** `q6k_rows_match_single_row_bits`: pesos Q6_K aleatorios (cuantizar f32 con `BlockQ6K::from_float`), k ∈ {256, 2560}, filas `r` ∈ {1, 2, 3, 4, 5, 8, 16}, activaciones cuantizadas a Q8_K; para cada fila, `out[r].to_bits() == vec_dot_q6k_q8k(k, xs, ys[r]).to_bits()`. Y `q6k_matmul_rows_match_alone`: `k_quants::matmul::<BlockQ6K>((m, k, n), ..)` con n = 18 (cola de 2 columnas) y n = 64, m ∈ {2, 5, 16}: cada fila del resultado, bits iguales a `matmul((1, k, n), esa fila)`.
- [ ] **Step 2:** `cargo test --release -p candle-core q6k_rows` → falla (la función no existe).
- [ ] **Step 3: La rutina.** Por cada bloque de pesos `x`: desempaquetar una vez los 8 vectores `q4_*` (2 vueltas de `j` × 4) y los 8 `scale_*` en arrays locales; luego, para cada fila `r`, repetir exactamente las operaciones de `vec_dot_q6k_q8k` sobre `ys[r][bloque]` (`maddubs` con `m32s`, `maddubs` q4·q8, `sub`, `madd` con la escala, las dos sumas a `sumi` en el mismo orden, `j` = 0 y luego 1) y `acc[r] = fmadd(broadcast(d_r), cvtepi32_ps(sumi), acc[r])` con `d_r = ys[r][b].d * x.d.to_f32()`; al final `out[r] = hsum_float_8(acc[r])`. Acumuladores en `[__m256; 16]`.
- [ ] **Step 4: Usarla en `matmul`.** En la rama m > 1 (mosaicos de `MATMUL_ROW_TILE` = 16 filas × grupos de 4 columnas), si `T::rows_dot_available()`, por cada columna del grupo una llamada a `T::vec_dot_rows` con las filas del mosaico, escribiendo `dst[row * n + col]`; las columnas de cola igual (por mosaicos de filas). Si no, el camino actual sin cambios. La rama m == 1 no cambia.
- [ ] **Step 5:** `cargo test --release -p candle-core q6k` → verde; luego `cargo test --release -p iamule-model -- --skip models::tests` → verde.
- [ ] **Step 6: Medir** con `diag_matmul` (Task 4 lo deja apuntando solo a las multiplicaciones): Q6_K `ffn_down` con 5 filas ≤ 1,2 ms y con 16 filas ≤ 3,5 ms en este portátil (antes de la tarea: 2,1 y 6,0; la copia expandida daba 1,1 y 3,1). Si no llega, informar las cifras sin tocar el diseño.

### Task 3: Atención corta en un hilo y sin sobrecoste fijo

**Files:**
- Modify: `crates/iamule-model/src/cached_attention.rs:96-133` (`attend_cached`)
- Modify (si la medida lo señala): `crates/iamule-model/src/attention.rs:110-156` (`attend_cached_f16`), `crates/iamule-model/src/stage.rs` (`GqaAttention::forward`)

**Interfaces:**
- Produces: `const SERIAL_POSITIONS: usize = 512;` en `cached_attention.rs` (por debajo, los trozos se calculan en el hilo que llama, en el mismo orden).

- [ ] **Step 1:** Quitar `DIAG_PAR`; dejar la rama sin rayon con `n < SERIAL_POSITIONS`, con doc: con pocas posiciones el reparto cuesta más que el trabajo y choca con los hilos de candle, que siguen girando tras cada multiplicación. Test `short_and_long_calls_give_the_same_bits_as_threaded`: para n = 300 (en un hilo) y n = 600 (repartido), el resultado de `attend_cached` es bit a bit el de calcular los trozos uno a uno en orden (o, más simple, el mismo que con un pool de rayon de 1 hilo, como `threads_do_not_change_the_bits`).
- [ ] **Step 2: Medir dónde se van los ~7,5 ms por token** (36 capas, 30 posiciones) de la llamada a `attend` en `GqaAttention::forward`: temporizar por partes (`q.flatten_all()?.to_vec1()`, `attend_cached`, `Tensor::from_vec`, el `transpose`/`reshape` posterior; dentro de `attend_cached`, reservas de `Vec` por trozo) con medidas temporales que se borran al acabar. Informar la tabla.
- [ ] **Step 3:** Quitar lo que cueste sin cambiar bits (p. ej. evitar copias o reservas por llamada). Meta: atender < 2 ms por token con 30 posiciones. Si lo que cuesta es inevitable, informar y no forzar.
- [ ] **Step 4:** `cargo test --release -p iamule-model -- --skip models::tests` → verde.

### Task 4: Versión de la red, medidas finales y limpieza

**Files:**
- Modify: `crates/iamule-net/src/lib.rs:55-58`, `crates/iamule-net/src/holdings.rs:3,44`, `crates/iamule-net/src/amino.rs:343` (y cualquier otro `0.9.0` de protocolo; buscar con Grep acotado a `crates/` y `docs/`/`README.md`)
- Delete: `crates/iamule-model/examples/diag_matmul.rs` (y el directorio `examples/` si queda vacío)
- Modify: `HANDOFF.md`

- [ ] **Step 1:** `NETWORK_VERSION` = `"0.10.0"`, `PROTOCOL_VERSION` = `"/iamule/0.10.0"`, holdings `/iamule/holdings/0.10.0`, el test de amino con `b"iamule/0.10.0"`. Motivo en el comentario de la versión si lo hay: el redondeo de Q6_K en CPU cambia.
- [ ] **Step 2: Medidas finales** (antes de borrar el medidor): `diag_matmul` por token y `iamule bench` del 4B sin especulación y con la especulación que use el bench por defecto, en este portátil, dos pasadas. Anotar antes/después en `HANDOFF.md` (antes: 7,0 tok/s, cabeza 24 ms, atender 11,3 ms).
- [ ] **Step 3:** Borrar `diag_matmul.rs`. `HANDOFF.md`: qué se hizo, la versión 0.10.0, lo que queda (Q4_K frente a llama.cpp; la copia expandida de Q6_K que convive con la compacta tras un prefill largo; comprobar en GPU la igualdad fila/lote de MMVQ antes de quitar allí la fila duplicada).
- [ ] **Step 4: Puertas:** `/simplify` sobre los cambios, `/code-review`, `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release` sin avisos, `cargo fmt --check`. Los tests con el modelo real que tocan bits (`-- --ignored --test-threads=1`, los de especulación = generación simple del 4B) también en verde.
