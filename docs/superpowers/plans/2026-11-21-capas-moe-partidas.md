# Capas MoE partidas: atención en la gráfica, expertos en la RAM (como `--n-cpu-moe` de llama.cpp)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** que una capa de un modelo con expertos pueda tener su tronco (atención, enrutador, experto compartido) en la gráfica y **sus expertos en la RAM**, como hace llama.cpp con `--n-cpu-moe`. Así un PC normal (8 GB de VRAM, 15 GB de RAM) pone en la gráfica la atención de **todas** sus capas y los expertos que quepan, en vez de unas pocas capas enteras. De paso desaparece la regla «una capa va a la gráfica solo con todos sus expertos» (diseño 5.4): los expertos que se calculan fuera de la gráfica (en la RAM o en otro nodo) se calculan **sin el turno de la gráfica**. Y la memoria se cuenta por separado: la RAM cuenta solo lo que va en la RAM y la VRAM solo lo que va en la VRAM.

**Architecture:** sin capas ni traits nuevos.
- **`iamule-model`:** `computing_on` gana un compañero, `off_gpu(f)`, que suelta el turno de la gráfica mientras corre `f` (si el hilo lo tenía) y lo vuelve a tomar después. `MoeFfn::forward` pasa a la CPU las filas de los expertos que no tiene, y los pide dentro de `off_gpu`. Los expertos ya se combinan en la CPU (`to_vec1`), así que no cambia ningún bit.
- **`iamule`:** `Placement` gana un tercer tramo: capas en la gráfica **sin** sus expertos. Los expertos de esas capas van al banco de la RAM que ya existe (`Held::extra`, que `LocalFirst` ya consulta antes que la red). `build_held` carga hasta tres partes del tronco: gráfica con expertos, gráfica sin expertos y CPU. El presupuesto de memoria deja de suponer que la VRAM se llena entera: cuenta lo que de verdad va a cada sitio.

**Tech Stack:** Rust 2024, candle 0.11.1 (`vendor/candle-core`, no se toca), CUDA 13.4, RTX 3060 Ti de 8 GB, 15 GB de RAM.

**Origen:** HANDOFF, sección «`/simplify` y `/code-review` sobre todo lo anterior (2026-11-21)», «Plan siguiente pedido por el usuario». Diseño GPU: `docs/superpowers/specs/2026-11-20-gpu-cuda-design.md` (5.3, 5.4).

## Por qué así

1. **Los expertos ya salen de la gráfica.** En `MoeFfn::forward` (`crates/iamule-model/src/moe.rs`) la salida de cada experto se baja a la CPU (`t.flatten_all()?.to_vec1()`). Allí se suma con los pesos y se sube otra vez (`Tensor::from_vec(.., x.device())`). Un experto en la RAM solo añade subir a la CPU sus filas de entrada: unos KB por token.
2. **El turno de la gráfica es el problema, no los dispositivos.** El nodo calcula una petición entera dentro de `computing_on` (`node.rs`, `Job::Stage`). Ahí dentro, un experto en la RAM o en otro nodo tendría la gráfica parada. Peor: el carril de expertos del nodo (`answer_experts`), que atiende a otros nodos, también necesita la gráfica, así que dos nodos se esperarían el uno al otro. Por eso existía la regla 5.4. Con `off_gpu`, el cálculo fuera de la gráfica suelta el turno y la regla sobra.
3. **Lo que sale más a cuenta en la gráfica es la atención.** La atención y su caché KV se usan en cada token. De los expertos, A3B solo usa 8 de 128 por token. Es la misma apuesta de llama.cpp: con la atención entera en la VRAM y los expertos en la RAM, un MoE grande corre bien en un PC normal.
4. **Granularidad del reparto:** la atención capa a capa, y los expertos **por capas enteras** (todos los de una capa, en la VRAM o en la RAM). Igual que `--n-cpu-moe N`, y así no hay que saber qué expertos se usan más. Elegir los expertos «calientes» queda como mejora posible tras medir.

## Global Constraints

- **Otro agente puede estar haciendo la prueba real de las tareas 6–7** (nodos abiertos, `build-cuda.bat`). Antes de compilar o ejecutar tests, mirar `Get-Process iamule`: si hay alguno, **no matarlo** y esperar o preguntar al usuario. Nunca `taskkill /IM iamule.exe`.
- Sin `git add`, `git commit`, `git push`, `git stash`, `git checkout --` ni nada que cambie git: commitea el usuario.
- **Los caminos de CPU no cambian ni un bit.** Ningún test de CPU cambia sus aserciones numéricas. `to_device(&Device::Cpu)` de un tensor que ya está en la CPU no copia nada.
- **En la gráfica no se exige igualdad bit a bit** (diseño 5.6). Las tolerancias son las de siempre y no se relajan sin preguntar: una parte suelta, `relative_gap < GPU_PART_TOLERANCE` (`crates/iamule-model/src/testing.rs`); un tronco o un modelo entero, `worst < GPU_TOLERANCE` (`node.rs`) y el mismo token más probable. Si un test no las cumple: **parar**, anotar el valor y no tocar ni el test ni la tolerancia.
- **`computing_on` sigue sin ser reentrante.** `off_gpu` no lo es tampoco a la inversa: dentro de `off_gpu` se puede llamar a `computing_on` (es lo que hace el carril de expertos de otro hilo, o un experto remoto que acaba en este mismo proceso); dentro de `computing_on` no se llama a `computing_on`.
- **Antes de soltar el turno, nada en vuelo en la gráfica que dependa de él.** Lo que `f` necesita de la gráfica se baja a la CPU **antes** de `off_gpu`: `to_device(&Device::Cpu)` sincroniza el stream. El fallo de dos hilos a la vez en la gráfica venía del espacio de trabajo Q8_1 compartido (`vendor/candle-core/src/quantized/fast_mmvq.rs`); soltar el turno entre dos operaciones ya sincronizadas no lo provoca.
- Código, identificadores, comentarios y tests en inglés, al estilo de alrededor. SOLID práctico, sin capas ni traits nuevos. No tocar `vendor/`.
- Tests de gráfica: `#[cfg(feature = "cuda")]` + `#[ignore = "needs an NVIDIA GPU"]`, uno a uno por nombre con `-- --ignored --test-threads=1 <nombre> --nocapture`. Los de modelos reales, igual (15 GB de RAM).
- No ejecutar la suite de CPU mientras compila el build CUDA: los tests de `auto::` dependen del tiempo.
- **Descargas:** el usuario las autoriza para la prueba real **si este PC puede correrla**. La prueba real la hace **otro agente** (ver «Prueba real»).

### Comprobaciones al final de cada tarea (todas en verde)

```powershell
cargo fmt --check
cargo clippy --all-targets --release
cargo test --release -- --skip models::tests
```
Con `cuda`: igual que en el plan `2026-11-21-gpu-tareas-6-7.md` («Comprobaciones», el `%TEMP%\iamule-cargo-cuda.bat` fuera del repo): `clippy --all-targets --release -p iamule-model -p iamule --features iamule-model/cuda,iamule/cuda --target-dir target-cuda`, sin avisos.

## Review Focus

- `off_gpu` no deja nunca el turno tomado de más ni de menos: tampoco si `f` entra en pánico, y tampoco si se llama sin turno.
- Nada de la gráfica en vuelo al soltar el turno (ver «Global Constraints»).
- Los bits en CPU no cambian. En la gráfica, las tolerancias de siempre.
- `Placement` y el presupuesto: cada byte cuenta en la memoria donde va de verdad. Ningún nodo planea más RAM de la que tiene porque «la VRAM sobra».
- Sin oscilaciones entre crecer y soltar: decidir otra vez sobre el resultado de una decisión la deja igual.

---

### Task 1: Soltar el turno de la gráfica (`off_gpu`)

**Files:** `crates/iamule-model/src/source.rs`, `crates/iamule-model/src/lib.rs` (exportar `off_gpu`).

Hoy `computing_on` toma un `Mutex` estático y lo suelta al acabar `f`. El guardia pasa a un `thread_local`, para que `off_gpu` pueda soltarlo y volver a tomarlo:

```rust
static GPU: Mutex<()> = Mutex::new(());

thread_local! {
    /// The GPU's turn, while this thread holds it (`computing_on`).
    static TURN: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
}

pub fn computing_on<T>(device: &Device, f: impl FnOnce() -> T) -> T {
    if device.is_cpu() {
        return f();
    }
    in_turn(f)
}

/// Runs `f` holding the GPU's turn; gives it back when `f` ends, even by a panic.
fn in_turn<T>(f: impl FnOnce() -> T) -> T {
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            TURN.with_borrow_mut(Option::take);
        }
    }
    let turn = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    TURN.with_borrow_mut(|held| *held = Some(turn));
    let _release = Release;
    f()
}

/// Runs `f`, which does not compute on the GPU, without the GPU's turn: if this
/// thread holds it (`computing_on`), others may take it meanwhile, and it is taken
/// again when `f` ends (even by a panic). What `f` needs from the GPU must be
/// copied off it first: a copy to the CPU waits for what was queued there.
pub fn off_gpu<T>(f: impl FnOnce() -> T) -> T {
    let held = TURN.with_borrow_mut(Option::take);
    if held.is_none() {
        return f();
    }
    drop(held);
    struct TakeBack;
    impl Drop for TakeBack {
        fn drop(&mut self) {
            let turn = GPU.lock().unwrap_or_else(PoisonError::into_inner);
            TURN.with_borrow_mut(|held| *held = Some(turn));
        }
    }
    let _take_back = TakeBack;
    f()
}
```

El doc de `computing_on` añade: «`off_gpu` gives the turn up for a while».

- [x] **Tests** (en `source.rs`, sin gráfica: usan `in_turn` directamente, que es lo que hace `computing_on` con un dispositivo CUDA):
  - `another_thread_waits_for_the_gpu_turn`: el hilo A está en `in_turn` y avisa por un canal. B intenta `in_turn` y no entra mientras A siga dentro: comprobarlo con `recv_timeout` de 100 ms y un canal que B solo escribe al entrar. A sale y B entra.
  - `off_gpu_lets_another_thread_take_the_turn`: A, en `in_turn`, llama a `off_gpu`. Dentro avisa a B y espera (con tope de 5 s) a que B haya hecho su `in_turn` completo. Al volver de `off_gpu`, A comprueba que tiene el turno: un tercer hilo C no entra en 100 ms mientras A siga dentro.
  - `off_gpu_without_the_turn_just_runs`: `off_gpu(|| 7) == 7` sin turno, y después un `in_turn` en el mismo hilo no se cuelga.
  - `a_panic_in_off_gpu_leaves_the_turn_as_it_was`: dentro de `in_turn`, `catch_unwind(|| off_gpu(|| panic!()))`. Después, el mismo hilo sigue con el turno (otro hilo no entra en 100 ms); al salir de `in_turn`, otro hilo entra.
  - Usar canales y `recv_timeout` cortos (≤ 5 s de tope) para que un fallo no cuelgue la suite. Los tests comparten el `Mutex` estático: o bien un `static TEST: Mutex<()>` que serializa estos cuatro tests, o bien `in_turn` parametrizado por el `Mutex` en una función privada (`in_turn_of(&GPU, f)`), lo que el implementador vea más limpio sin exponer nada.
- [x] Comprobaciones (CPU y `cuda`).

### Task 2: El MoE pide fuera de la gráfica lo que no calcula en ella

**Files:** `crates/iamule-model/src/moe.rs`.

En `MoeFfn::forward`, el reparto `here`/`there` sigue igual. Cambia cómo se calcula `there`:

- Las filas de `there` se pasan a la CPU **antes** de soltar el turno (`input.to_device(&Device::Cpu)?`; en CPU no copia).
- `remote.compute(self.layer, there)` va dentro de `crate::source::off_gpu(|| …)`.
- `here` (el banco del propio stage, en su dispositivo) sigue igual, con el turno.

El bucle de hoy, `for (work, by) in [(here, local), (there, remote)]`, se queda: solo cambia la llamada de `there`. Por ejemplo, una closure `compute(work, by, off)`, o calcular `there` primero en su propia línea, lo que quede más claro. Las salidas ya se bajan con `to_vec1`, así que el resto no cambia. Actualizar el doc del módulo (punto 3: «the others are asked for … off the GPU's turn (`off_gpu`)»).

- [x] **Tests de CPU:** los de hoy en verde sin tocarlos (`tiny_experts_split_between_local_and_remote_give_the_same_bits`, `tiny_local_experts_in_the_middle_give_the_same_bits`, etc.). Uno nuevo, `the_experts_asked_for_come_on_the_cpu`: un `ExpertCompute` de test que comprueba que todas las filas que recibe están en la CPU (en CPU es trivial; el de gráfica es el que muerde).
- [x] **Test de gráfica** (`#[cfg(feature = "cuda")]`, ignorado): `a_tiny_moe_stage_on_the_gpu_asks_off_the_gpu_turn`.
  - Stage diminuto en la gráfica con la mitad de los expertos (`tiny_moe_gguf`, `experts: 0..TINY_EXPERTS/2`).
  - El resto lo calcula un `ExpertCompute` de test que, dentro de su `compute`, lanza **otro hilo** que hace `computing_on(&gpu, || …)` con un cálculo pequeño en la gráfica, y lo espera con un tope de 10 s.
  - Antes de este cambio se colgaría (el hilo del stage tiene el turno); ahora pasa.
  - El resultado frente al mismo stage en CPU: `relative_gap < GPU_PART_TOLERANCE`.
  - Llamar al stage como lo llama el nodo: dentro de `computing_on(&gpu, …)`.
- [x] Comprobaciones (CPU y `cuda`). Test de gráfica uno a uno.

### Task 3: Medir antes de seguir (puerta)

**Files:** `crates/iamule/src/bench.rs`.

`bench` gana `--cpu-moe N`, como `--n-cpu-moe` de llama.cpp: los expertos de las primeras `N` capas con expertos van a la RAM y el tronco de esas capas sigue en el dispositivo del bench.
- Se monta con lo que ya hay: un stage en la gráfica de esas capas con `experts: 0..0`, más un `ExpertBank` en CPU con sus expertos, que se pasa como `ExpertCompute`.
- El resto de capas va con todos sus expertos.
- Sin `--cpu-moe`, el bench es el de siempre.
- Validar `N` (como mucho las capas del corte) con un error claro.

- [x] Medir con el corte de 4 capas (`models\Qwen3-30B-A3B-first4.gguf`, comandos del paso 6.6 del plan `2026-11-21-gpu-tareas-6-7.md`), 32 tokens, 3 repeticiones, `--rtt-ms 0`, tok/s «plain», en cuatro configuraciones:
  - **A:** todo en CPU (`$env:IAMULE_DEVICE = "cpu"`);
  - **B:** todo en la gráfica;
  - **C:** `--cpu-moe 4`, la atención en la gráfica y todos los expertos en la RAM;
  - **D:** `--cpu-moe 2`.

  Anotar también la VRAM con `nvidia-smi` en B y en C.
- [x] **Puerta:** C ≥ **1,25 ×** A. Si no se cumple: **parar**. Anotar los cuatro números y la VRAM en HANDOFF y preguntar al usuario antes de seguir con la Tarea 4. (Las Tareas 1–2 se quedan igualmente: quitan la regla 5.4 aunque partir capas no compense.)
- [x] El texto de las cuatro configuraciones es el mismo que el de B (`same output`), o cumple la tolerancia de siempre si la columna lo mide así. Si no, parar y anotar.
- [x] Comprobaciones.

### Task 4: `Placement` con expertos en la RAM, y memoria contada donde va

**Files:** `crates/iamule/src/auto/gpu.rs`, `crates/iamule/src/auto.rs`, `crates/iamule/src/choose.rs`.

**`Placement`** pasa a tener tres tramos contiguos del tronco:

```rust
pub struct Placement {
    /// Layers on the GPU with their experts (the first ones).
    pub gpu: Range<u32>,
    /// Layers on the GPU whose experts stay in RAM (`Held::extra`).
    pub gpu_trunk: Range<u32>,
    /// Layers on the CPU.
    pub cpu: Range<u32>,
}
```

En un modelo denso, `gpu_trunk` siempre está vacío y todo queda como hoy (los tests de hoy de `Placement` siguen valiendo sin tocar las aserciones; solo cambia cómo se construyen).

**`Placement::of(layout, h, room)`**, con el tronco de `h` (capas `s..e`, expertos `t.experts`):
1. Tronco en la gráfica: el prefijo más largo de `s..e` cuyos trozos de tronco (`PieceId::Trunk(l)`, sin expertos) caben en `room`. Sea `s..m`.
2. Con lo que sobra, los expertos **que el tronco tiene** de las primeras capas de `s..m` (por capas enteras), mientras quepan. Sea `s..k`.
3. Resultado: `gpu = s..k`, `gpu_trunk = k..m`, `cpu = m..e`.

Para un denso, el paso 2 no tiene expertos y `k = m`. El resultado es el de hoy **si** «el prefijo que cabe» se mide igual. Hoy se mide con `layer_bytes_of` (tronco más expertos), que en un denso es el tronco. Comprobarlo con los tests de hoy.

- **La regla 5.4 se va:** se borran `goes_on_gpu` y `choose::all_experts`, si se quedan sin usos, y el «room 0» para troncos sin todos sus expertos. Un tronco con parte de los expertos se reparte igual. Los que no tiene los pide a la red fuera del turno (Tarea 2).
- `gpu_bytes(layout, h)`: los trozos de tronco de `gpu ∪ gpu_trunk` y los expertos que el tronco tiene de `gpu`.
- `moves_layers_from(before)`: cambia si cambia `gpu` o `gpu_trunk` (las dos ponen cosas en la gráfica).
- `auto.rs`: los usos de `Placement { gpu, cpu }` en tests y en `build_held` se adaptan. Los logs y el estado (`on_gpu = ?placement.gpu`, «`A..B on the GPU and B..C`») dicen los tres tramos, por ejemplo «`0..12 on the GPU, 12..47 on the GPU with their experts in RAM, 47..48 in RAM`»; un denso escribe lo de hoy.
- `sample_gpu`: la banda de la histéresis de la gráfica pasa a ser el mayor de los dos movimientos posibles, un trozo de tronco o los expertos de una capa (`choose::largest_trunk_bytes(layout).max(experts of the largest layer)`). Ya no hace falta la capa entera. Un denso queda como antes de la Tarea 6.

**Presupuesto (lo que pidió el usuario: la RAM cuenta solo la RAM, la VRAM solo la VRAM).** Hoy `decide` usa `piece_budget(target) + s.gpu`, y `auto::apart` decide otra vez sin `s.gpu` si el tronco no puede ir a la gráfica. Ahora `apart` se generaliza:

```rust
/// `decide` on `s`; if what it would hold then puts less on the GPU than the GPU's
/// room (`Placement::of(..).gpu_bytes`: what does not go there, a helper's experts or
/// a trunk too short, is in RAM), decided again counting only that much of the GPU:
/// the RAM holds what the GPU does not, and the two add up only as far as the GPU
/// takes.
fn apart(s: &Situation, decide: impl Fn(&Situation) -> Change) -> Change {
    let change = decide(s);
    let held = /* as today */;
    let on_gpu = Placement::of(s.layout, held, s.gpu).gpu_bytes(s.layout, held);
    if on_gpu >= s.gpu {
        change
    } else {
        decide(&Situation { gpu: on_gpu, ..*s })
    }
}
```

Una sola vuelta, sin iterar más: con menos `gpu` se elige como mucho lo mismo, y es lo conservador. Se aplica en `decide` y en `decide_gpu_shrink`, como hoy.

- [x] **Tests** (`auto::tests`, con `tiny_layout()` de expertos y el denso de siempre):
  - `placement_puts_every_trunk_on_the_gpu_before_any_experts`: con hueco para el tronco de las 2 capas y los expertos de 1, sale `gpu = 0..1, gpu_trunk = 1..2, cpu = 2..2`. Con hueco solo para un tronco, `0..0, 0..1, 1..2`. Con hueco para todo, `0..2, 2..2, 2..2`.
  - `a_trunk_lacking_experts_goes_on_the_gpu_too`: el tronco con la mitad de los expertos se reparte igual (sustituye a la aserción `placed(0..0, 0..2)` de `a_layer_goes_to_the_gpu_with_all_its_experts`, que se reescribe con el nuevo sentido).
  - `gpu_bytes_count_the_trunk_pieces_and_the_experts_on_the_gpu`.
  - `a_trunk_lacking_experts_counts_the_ram_alone` (de ayer) se reescribe: ahora el tronco sí va a la gráfica. La versión nueva comprueba la idea general: un nodo cuyo tronco no llena la gráfica (o con expertos de ayudante, que van a la RAM) no planea más RAM de la que tiene. Mantener el nombre si sigue siendo verdad o renombrarlo; que falle sin la nueva `apart`.
  - Decidir otra vez sobre el resultado lo deja igual (`Hold`), con y sin gráfica.
  - Los tests de hoy de denso con gráfica (`a_node_with_a_gpu_grows_into_both_memories`, `the_layers_that_leave_the_gpu_go_to_ram_if_they_fit`, …) en verde sin tocar sus aserciones.
- [x] Comprobaciones.

### Task 5: El nodo carga las tres partes; el nodo fijo deja de forzar la CPU

**Files:** `crates/iamule/src/auto.rs` (`build_held`, `follow_placement`), `crates/iamule/src/node.rs` (estado, `trunk_parts`/`gpu_parts` si hace falta), `crates/iamule/src/main.rs` (`fixed_device`).

- **`build_held`:** recorre `[(gpu, gpu, t.experts), (gpu_trunk, gpu, 0..0), (cpu, Cpu, t.experts)]` y carga un `Stage` por tramo no vacío.
  - La parte `gpu_trunk` lleva `experts: 0..0`.
  - Sus expertos van a `extra` (CPU), quitando el `.filter(|t| !t.trunk)` de las piezas de `extra`: el filtro `!in_trunk(layer, expert)` ya deja fuera lo que tiene el tronco.
  - `LocalFirst` ya consulta `extra` antes que la red, y `bank_of` (carril de expertos) ya incluye `extra` en CPU, así que no hace falta nada más para que se calculen ni para atender a otros nodos.
  - La reutilización (`reuse`) sigue buscando la parte del mismo dispositivo que más capas comparte. El banco de `extra` reutiliza también los expertos de partes de CPU, como hoy.
- `Held::parts` (`node.rs` ~831) ya recorre las partes del tronco por índice, sin límite fijo: tres partes de tronco más dos de disco funcionan sin cambios. Corregir solo su doc («up to four» → «up to five»). Comprobar que las cachés de las sesiones se guardan por parte del tronco (`Place::Trunk(i)`) y que una parte nueva en medio no confunde una sesión que sigue (el cambio de `trunk_parts` ya tira las sesiones, `node.rs` ~1569).
- **`Job::Stage`** sigue tomando el turno si la primera parte está en la gráfica. Lo de la CPU y la red ya lo suelta la Tarea 2. Opcional, solo si es trivial: la parte de CPU del tronco también dentro de `off_gpu`. Si no, anotarlo.
- **`fixed_device`:** devuelve siempre `stage_device()`. Se borran la regla 5.4 y su test (`main.rs` ~875), que pasa a comprobar que un tronco con parte de los expertos va a la gráfica del proceso. El nodo fijo no parte capas: eso es cosa del automático.
- [x] **Tests de CPU** (`auto::tests`, con «la gráfica es la CPU», como `a_mixed_node_of_a_model_with_experts_runs_whole_layers_on_its_gpu`):
  - `a_node_puts_its_trunk_on_the_gpu_and_some_experts_in_ram`: con hueco en la «gráfica» para los dos troncos y los expertos de una capa, `n.trunk_parts() == [0..1, 1..2]` y los expertos de la capa 1 están en `extra`.
  - Un nodo con dos partes de tronco y `extra` responde **lo mismo, bit a bit**, que uno todo en CPU: en CPU todo es el mismo cálculo.
- [x] **Tests de gráfica** (ignorados, uno a uno):
  - `a_node_on_the_gpu_with_experts_in_ram_answers_as_on_the_cpu`: nodo diminuto MoE con la parte `gpu_trunk`; `worst < GPU_TOLERANCE` y el mismo token.
  - `two_nodes_on_one_gpu_each_with_half_the_experts_answer_each_other`: dos nodos en este proceso, cada uno con la mitad de los expertos y el tronco en la gráfica, se piden expertos entre sí. Responden antes de 60 s y como en CPU dentro de la tolerancia. Es el caso que la regla 5.4 evitaba.
- [x] Comprobaciones (CPU y `cuda`).

### Task 6: Textos

- [x] **README:** la sección de GPU dice que un modelo con expertos pone en la gráfica la atención de todas sus capas y los expertos que quepan, y el resto de expertos en la RAM (como `--n-cpu-moe` de llama.cpp). Quitar «una capa va a la gráfica solo con todos sus expertos». Si mide bien, añadir los números de la Tarea 3.
- [x] **Diseño** (`docs/superpowers/specs/2026-11-20-gpu-cuda-design.md`, 5.4): una nota al final, «Cambiado el 2026-11-2x: …», con el porqué (`off_gpu`) y el enlace a este plan.
- [x] **HANDOFF:** sección nueva al final (qué se hizo, por tarea y con ficheros; las medidas de la Tarea 3; tests nuevos; qué queda).

### Prueba real (la hace otro agente; descargas autorizadas si este PC puede)

El usuario quiere que la prueba real la haga un agente aparte. Este PC tiene 15 GB de RAM, 8 GB de VRAM y ~1 TB libre en `D:`. No hay más PCs: lo que pida otro PC se salta y se anota.

1. **Qwen3-30B-A3B entero en este PC** (18 GB). Si está en la escalera de modelos: nodo automático con `--model-id` del 30B y `-y`. El log debe mostrar el tronco de **todas** las capas en la gráfica, parte de los expertos en la VRAM y el resto en la RAM, sin que el nodo oscile entre crecer y soltar ni se quede sin memoria. Anotar los tramos, `nvidia-smi` y la RAM libre. Después `ask` y anotar los tok/s, comparando con `IAMULE_DEVICE=cpu` si cabe. Si no cabe entero ni con el modo disco, anotar hasta dónde llega.
2. **GLM-4.7-Flash** (si la prueba de las tareas 6–7 bajó sus piezas): lo mismo. Comparar las capas en la gráfica antes y después (en las tareas 6–7 iban unas 8–11 capas enteras).
3. Anotar todo en HANDOFF. Parar los nodos por PID.

### Cierre

- [x] `/simplify` sobre los cambios; aplicar lo que mejore y volver a pasar las comprobaciones.
- [x] `/code-review`; arreglar y volver a pasar las comprobaciones y los tests de gráfica (uno a uno).
- [x] HANDOFF al día. Sin commit: lo pide el usuario.
