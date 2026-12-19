# Arreglos de la prueba real de GPU (tareas 6–7)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Origen:** HANDOFF, sección «Prueba real GPU tareas 6–7 (2026-11-21)». Logs completos en `node2.err.log` (log de la sesión, no incluido) (con gráfica) y `node3.err.log` (log de la sesión, no incluido) (solo CPU). Son temporales: si ya no están, bastan las líneas que se citan abajo.

**Relación con el plan `2026-11-21-capas-moe-partidas.md`:** el arreglo 1 es la parte «Presupuesto» de su Tarea 4, adelantada y sin depender de partir capas. Hacerlo **antes** que esa tarea. Cuando se llegue a la Tarea 4, `apart` ya estará generalizada y solo habrá que adaptarla al `Placement` de tres tramos.

## Global Constraints

Las mismas que el plan `2026-11-21-capas-moe-partidas.md` («Global Constraints» y «Comprobaciones»):
- Sin git.
- Los caminos de CPU no cambian ni un bit.
- Nunca `taskkill /IM iamule.exe`.
- Tests de gráfica uno a uno.
- Sin la suite de CPU mientras compila CUDA.

Tampoco cambian los tests de hoy de `auto::` con gráfica: sus aserciones se mantienen. Si alguno falla con el arreglo, **parar** y explicarlo antes de tocar el test.

---

### Arreglo 1: un nodo con gráfica planea más RAM de la que tiene (cachés a 0 MB, tramo de disco perdido)

**Lo que se vio** (GLM-4.7-Flash, este PC solo, `--no-internet`):

```
growing: from nothing to …: trunk layers 0..15 experts 0..64 on_gpu=0..9
memory after loading own_mb=5717 baseline_mb=348 pieces_mb=2172 factor="2.47"
taking layers 15..47 to run from disk: the network lacks them in memory
growing: from … 0..15 … to … 0..16 experts 0..64 on_gpu=0..9
memory after loading own_mb=6527 baseline_mb=348 pieces_mb=2517 factor="2.45"
stopped taking layers 15..47 on disk: what the network lacks from this node does not fit
```

`status`: con 0..15, `Caches: 0.0 MB of 497.6 MB`; con 0..16, `Caches: 0.0 MB of 0.0 MB`. El mismo nodo solo en CPU (`IAMULE_DEVICE=cpu`) se quedó en 0..7 y sí corrió su tramo de disco 7..47.

Con la memoria para cachés a 0 MB, el nodo no tiene sitio para una conversación: probablemente contestaría `no-room-memory` a cualquier pregunta. Y sin el tramo de disco, este PC solo no cubre el modelo.

**Causa probable:** `decide` (`crates/iamule/src/auto.rs`) suma al presupuesto de piezas **todo el hueco de la gráfica** (`s.gpu`, que es `GpuMemory::room`). Pero `Placement::of` mete en la gráfica **capas enteras** y deja sin usar el sobrante, que puede ser casi una capa: unos 0,47 GB en GLM.
- El hueco del log daba para unas 9,x capas; entraron 9 (`on_gpu=0..9`) y el resto no se usó.
- Al crecer de 0..15 a 0..16, `decide` contó la capa 15 como si cupiera en «RAM + hueco», pero fue entera a la RAM: se pasó de la RAM por lo que la gráfica no llenó.
- `runs_beside` y `runnable` sí cuentan bien lo que hay en la gráfica (`self.placement.gpu_bytes(..)`), así que vieron que la RAM ya no daba para correr el tramo de disco ni para cachés, y soltaron el disco.
- En CPU no hay hueco que sobre, y por eso no pasa.

El `apart` de ayer (commit `ab5af45`) solo cubre el caso extremo: un tronco al que le faltan expertos no usa nada de la gráfica. Este es el caso general: la gráfica se usa, pero menos que su hueco.

**Antes de arreglar, confirmar la causa con un test que falle:**
- [ ] `auto::tests`, `a_node_with_a_gpu_counts_only_what_the_gpu_takes`, con el modelo denso de siempre (`dense_layout(4)`), un nodo solo y `alone_with`:
  - Hueco en la gráfica de **1,5 capas** (entra una, sobra media) y RAM para 2 capas.
  - Hoy `decide(Adjust::Grow(target), …)` elige 4 capas (1 en gráfica, 3 en RAM: más que las 2 de la RAM). Con el arreglo, como mucho 3 (1 en gráfica, 2 en RAM).
  - Aserción: `Situation::in_ram(&want) <= piece_budget(target, caches)`, o el equivalente. Escribirla de forma que **falle hoy**.
  - Si no falla hoy, la causa no es esta: **parar** y volver a mirar el log con `RUST_LOG=iamule::auto=debug` (líneas `memory sample` y `no memory to run disk tramos`) antes de tocar nada.

**Arreglo:** generalizar `apart` en `auto.rs` (se usa en `decide` y en `decide_gpu_shrink`):

```rust
/// `decide` on `s`; if what it would hold then puts less on the GPU than the GPU's
/// room (`Placement::of(..).gpu_bytes`: whole layers go there, and what does not go,
/// a helper's experts or a trunk too short, is in RAM), decided again counting only
/// that much of the GPU: the RAM holds what the GPU does not, and the two add up only
/// as far as the GPU takes.
fn apart(s: &Situation, decide: impl Fn(&Situation) -> Change) -> Change {
    let change = decide(s);
    let held = match &change {
        Change::Shrink(h) | Change::Grow(h) => h,
        Change::Hold => s.mine,
    };
    let on_gpu = Placement::of(s.layout, held, s.gpu).gpu_bytes(s.layout, held);
    if on_gpu >= s.gpu {
        change
    } else {
        decide(&Situation { gpu: on_gpu, ..*s })
    }
}
```

- Una sola vuelta, sin iterar: con menos `gpu` se elige como mucho lo mismo, y es lo conservador.
- `gpu::goes_on_gpu` deja de hacer falta en `apart`: un tronco al que le faltan expertos da `gpu_bytes = 0`. No borrarlo si `Placement::of` lo sigue usando. Lo borra el plan de capas partidas.
- El test `a_trunk_lacking_experts_counts_the_ram_alone` de ayer sigue en verde sin tocarlo.

- [ ] Tests:
  - El nuevo, que ahora pasa.
  - Decidir otra vez sobre el resultado lo deja en `Hold` (sin oscilar), con hueco de 1,5 capas.
  - Los de hoy en verde: `a_node_with_a_gpu_grows_into_both_memories`, `the_layers_that_leave_the_gpu_go_to_ram_if_they_fit`, `a_mixed_node_of_a_model_with_experts_runs_whole_layers_on_its_gpu`, `a_trunk_lacking_experts_counts_the_ram_alone` y el resto de `auto::`.
- [ ] Si algún test de hoy usa un hueco que no es un número entero de capas y cambia su resultado: parar y explicar si el resultado nuevo es el correcto (la RAM no se pasa) antes de tocarlo.
- [ ] **Si con el arreglo el nodo sigue soltando el tramo de disco para crecer en RAM,** no cambiarlo sin preguntar. Es la regla del diseño 5.3 («RAM comes first», `decide_with_disk`): con una red que cubre el resto tiene sentido. Con un PC solo deja el modelo sin cubrir. Anotarlo en HANDOFF como decisión pendiente del usuario, con lo medido.
- [ ] Comprobaciones (CPU).

### Arreglo 2: el reparto entre gráfica y RAM no se ve

**Lo que se vio:** el plan esperaba «`A..B on the GPU and B..C`» en el log o en `status`, y no aparece en ninguno. Solo se ve `on_gpu=0..9` en la línea `growing:`. `describe_layers` (`node.rs`) solo se usa en el error `CACHE_LOST`.

- [ ] La línea `announcing: this node holds …` y el `Serving:` de `status` dicen dónde corre el tronco cuando hay gráfica: por ejemplo, `trunk layers 0..16 experts 0..64 (0..9 on the GPU) (1.5 ms per layer)`.
  - Usar `Held::gpu_parts()` / `trunk_parts()` (ya existen) o `describe_layers`.
  - Sin gráfica, el texto de hoy, sin cambios.
  - Lo que se anuncia **a la red** (`Holdings`) no cambia: solo el texto para personas.
- [ ] Test del texto: con gráfica y sin ella, al estilo de los tests de `describe` que ya hay.
- [ ] Cuando se haga la Tarea 4 de capas partidas, este texto pasa a decir los tres tramos. Lo pide ese plan; aquí basta con dos.
- [ ] Comprobaciones (CPU).

### Comprobación real (la hace otro agente; las piezas de GLM ya están bajadas)

Las piezas de GLM ya están en `models\GLM-4.7-Flash-Q4_K_M\pieces` (5,8 GB), así que no hace falta descargar nada para repetir el paso 2.

- [x] `build-cuda.bat`.
- [x] `target-cuda\release\iamule.exe --model-id glm-4.7-flash -y --no-internet`. Guardar el log en un fichero y anotar el PID.
- [x] Esperar a que deje de crecer (unos 5 minutos). Anotar de `status`:
  - el `Serving:`, que ahora dice cuántas capas van en la gráfica;
  - la línea `Caches: … of … MB`, que debe ser **mayor que 0**;
  - si mantiene el tramo de disco.
- [x] Si mantiene el tramo de disco y lo llega a correr, probar el paso 4 de la prueba de las tareas 6–7: `ask` con GLM. Anotar los tok/s, la línea `answered a turn` y si sale el mensaje del vocabulario recortado. Si no, anotar por qué.
- [x] Parar el nodo **por su PID**. Anotar todo en HANDOFF.

### Cierre

- [x] `/simplify` y `/code-review` sobre estos cambios. Arreglar y volver a pasar las comprobaciones. No existen como comandos en este entorno: se hizo revisión manual de los diffs; fmt, clippy (CPU y CUDA), suite y tests GPU en verde.
- [x] HANDOFF al día. Sin commit: lo pide el usuario. Incluye la corrección del hallazgo de la caché de GPU a cero y la nueva prueba real de GLM y 30B.
