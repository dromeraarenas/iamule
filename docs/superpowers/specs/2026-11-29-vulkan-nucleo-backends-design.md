# Vulkan: núcleo y backends cargables — diseño (2026-11-29)

## Por qué

Un PC con una gráfica AMD o Intel calcula hoy en la CPU: candle solo trae CPU,
CUDA y Metal, y `variant.rs` solo avisa «no hay backend todavía». Se quiere un
**núcleo** (`iamule.exe`) que cargue o baje el backend de GPU según lo detectado,
como Ollama y llama.cpp con `GGML_BACKEND_DL`, y que conviva con el relevo
`iamule.exe` → `iamule-cuda12.exe`.

## Lo que condiciona el diseño

- `vendor/candle-core` no tiene Vulkan.
- `llama.dll` entero no sirve para un nodo: no ejecuta rangos de capas ni entra y
  sale con estados ocultos, y pide un GGUF completo cuando un nodo tiene piezas.
  Solo vale para `bench` (`llama.rs`).
- El cliente ya ejecuta embedding y cabeza en la CPU: solo el **tronco** (los
  bloques) necesita la gráfica.
- `Stage` es la costura: recibe y devuelve estados ocultos f32 `(1, filas, hidden)`
  y lleva una `KvCache` recortable por `offset`.

## Objetivos

1. AMD/Intel con runtime de Vulkan: detectar la gráfica y elegir Vulkan.
2. Backend = DLL de ggml sin modificar de la release oficial de llama.cpp,
   fijadas por tamaño y SHA-256, bajadas a `ggml\` junto al ejecutable (como
   `cuda\`) y cargadas por ruta absoluta, nunca del `PATH`.
3. Motor = grafo ggml construido desde Rust (tronco denso con rango de capas,
   KV f16 recortable); pesos con sus bloques GGUF tal cual.
4. NVIDIA con driver ≥ 570 sigue por el relevo CUDA, sin cambios.

## No objetivos

Sustituir la variante CUDA por `ggml-cuda.dll`; Linux/Mac/ARM; MoE y MLA en
Vulkan (siguen en CPU con aviso); actualizaciones automáticas; cambio de
protocolo (`NETWORK_VERSION` no sube: los estados ocultos siguen en f32).

## Enfoques considerados

| Alternativa | Por qué no |
|---|---|
| `llama.dll` entero como motor del nodo | sin rangos de capas ni estados ocultos; pide GGUF completo |
| Fork de llama.cpp con `n_layer_start/end` | cadena de compilación propia (Vulkan SDK, cmake); las DLL ya no serían las oficiales fijables por SHA |
| Backend wgpu/Vulkan en candle | reescribir núcleos cuantizados; semanas, y toca `vendor/candle-core` |
| `iamule-vulkan.exe` por relevo | un tercer binario sin ventaja: ggml ya es dinámico |

## Qué se hace

### Tabla de decisión (`variant::decide`)

| Lo que hay | Resultado |
|---|---|
| NVIDIA, driver ≥ 570 | relevo CUDA (igual que hoy) |
| NVIDIA, driver < 570 o sin driver | aviso y CPU (igual) |
| AMD o Intel con `vulkan-1.dll` en System32 | `Choice::Vulkan(gráfica)` |
| AMD o Intel sin runtime de Vulkan | aviso «actualiza el driver» y CPU |
| nada / adaptador por software | CPU sin avisos |
| NVIDIA usable + otra gráfica | relevo CUDA (manda la NVIDIA) |

Con varias AMD/Intel se elige la de más memoria dedicada (`DedicatedVideoMemory`
de DXGI). Una `IAMULE_DEVICE` explícita distinta de `cuda` (`cpu`, `vulkan`) ni releva ni avisa;
con `cuda` el relevo sigue, porque la build de CPU no tiene CUDA.

### Paquete de backends

`backends.rs`, análogo a `cuda_libs.rs`: zip de la release de llama.cpp fijado
por tamaño y SHA-256 (`b12835`, la del informe de GPU), solo las seis DLL
fijadas se extraen a `ggml\`, tamaño comprobado al arrancar. Se baja solo si hay
Vulkan elegido o `IAMULE_DEVICE=vulkan`, y se pregunta salvo con `-y`. Si se
rechaza o falla: aviso y CPU, salvo con `IAMULE_DEVICE=vulkan` explícito, que es
un error. Va solo por descarga: el zip de IAMule sigue siendo dos ejecutables y
`release.bat` no cambia.

### Motor

`ggml/sys.rs` (todo el `unsafe`, punteros a función con `libloading`), `ggml.rs`
(`Gpu`, uno por proceso, con `Mutex`) y `ggml/trunk.rs` (pesos, grafo por
llamada con todas las capas del rango, KV f16 con `kv::capacity_after`).
`Stage` elige tronco candle o ggml en un único `match` en `forward_layers` y otro
en `load_reusing`; embedding, cabeza y `GreedyLm` no cambian. Un modelo MoE o MLA
no puede usar el tronco ggml: avisa y sigue en CPU. La decisión la toma el hecho
de que el proceso haya cargado las DLL (`ggml::get().is_some()`), no solo la
variable `IAMULE_DEVICE`, para que también sirva cuando la gráfica se detecta
automáticamente.

### Memoria en gráficas integradas

Su «VRAM» es RAM del sistema: lo que se pone en una integrada se cuenta también
contra la RAM (no se ofrece dos veces) y solo se usa si mide más rápido que la CPU.
**Esta parte queda fuera de esta entrega.** Al elegir ggml, `stage_device()`
sigue devolviendo el dispositivo candle de CPU (embedding y cabeza), así que el
nodo anuncia RAM, no mide VRAM y no reparte capas por memoria de gráfica: el
planificador de ggml decide y avisa si alguna operación cae a su CPU. Integrar
`Placement`, `GpuSide` y `memory::Gpu` con una memoria no-candle exigiría tocar
~9 ficheros y no es verificable en este PC.

### Seguridad

DLL fijadas por SHA-256 al extraer, cargadas por ruta absoluta de `ggml\`, nunca
del `PATH` ni del directorio de trabajo. No se usa `SetDllDirectoryW` (lo ocupa
`cuda_libs::use_libs_dir`): se carga con `LOAD_WITH_ALTERED_SEARCH_PATH`. Los
backends se registran uno a uno con `ggml_backend_load` y sus rutas absolutas,
no con `load_all_from_path`, para que `GGML_BACKEND_PATH` no pueda colar una DLL
sin fijar. Con varios discretos se elige el de más memoria total, igual que
`variant.rs` elige por `DedicatedVideoMemory`.

## Cómo se comprueba

- Tests de todas las filas de la tabla de decisión (adaptadores simulados).
- Tests del paquete con `testserver` (descarga, SHA malo no deja nada).
- Tests reales (`#[ignore]`, `IAMULE_GGML_DIR` y, cuando hace falta,
  `IAMULE_TEST_MODEL`): carga del dispositivo con memoria, caché KV recortable y
  rollback de la especulación con estados ocultos frente a una ejecución limpia.
  Siempre `--test-threads=1`. La sonda de `mul_mat`, los rangos parciales y la
  cadena mixta se comprueban con el bench A/B y el nodo, no con tests
  automáticos.
- Medición frente a `llama-bench` Vulkan del mismo zip en la misma gráfica. No
  es una tarea de velocidad con umbral, pero la cifra se documenta.
- Prueba manual en un PC con AMD/Intel (sin ella la issue no cumple su criterio).

### Datos fijados (release `b12835`, Windows x64)

- Zip `llama-b12835-bin-win-vulkan-x64.zip`, 39 357 347 bytes, SHA-256
  `f6ed9c1f7ad2595047291fd71b895ce0a23103a0f24c4780ddfb2a31269139ec`; las DLL
  están en la raíz.
- Se extraen seis: `libomp.dll`, `ggml-base.dll` (toda la API C), `ggml.dll`
  (registro de backends), `ggml-vulkan.dll`, y `ggml-cpu-haswell.dll` /
  `ggml-cpu-x64.dll` (CPU de reserva del planificador). Tamaños y SHA-256 en
  `crates/iamule/src/backends.rs` (≈ 49,6 MB). **No** se extrae `ggml-rpc.dll`
  (abre red) ni las otras once variantes de CPU.
- Las DLL importan `MSVCP140`, `VCRUNTIME140` y `VCRUNTIME140_1`: hace falta el
  *Visual C++ Redistributable* (`iamule.exe` va con `+crt-static` y no lo exige).
  Si una DLL presente no carga, `ggml::load` lo dice y se calcula en la CPU,
  salvo con `IAMULE_DEVICE=vulkan` explícito, que termina con error.
- `ggml_backend_dev_type` distingue `IGPU` (integrada) de `GPU`: de ahí sale
  `Gpu::is_integrated()`, sin deducirlo de DXGI. Con varios discretos se elige
  el de más memoria total, igual que `variant.rs` hace con DXGI.
- `ggml_backend_load_all_from_path` también atiende `GGML_BACKEND_PATH`; no se
  usa: los tres backends fijados se registran uno a uno con `ggml_backend_load`.
- Sin paquete fijado (Linux, ARM, macOS): `backends::prepare` no hace nada y el
  código compila igual. Hay zips de Linux/ARM en la misma release (fuera de alcance).

## Estado de la implementación

Hecho (rama rebasada sobre `main`, con la issue #5):

- Tabla de decisión (`variant.rs` y `variant/{windows,linux}.rs`), con tests.
  `Choice::Vulkan` ya no avisa: de ofrecer el paquete se encarga `backends::prepare`.
- Paquete de fijado y descarga (`backends.rs`, sobre `cuda_libs::ensure_libs`,
  que pasó a ser neutral: `Archive`).
- Cargador de ggml (`iamule-model/src/ggml.rs` y `ggml/sys.rs`): carga por ruta
  absoluta con `LOAD_WITH_ALTERED_SEARCH_PATH`, registra los tres backends fijados
  con `ggml_backend_load`, elige entre las GPU discretas la de más memoria (o la
  integrada), lee su memoria y reenvía el log de ggml a `tracing`. Probado con
  las seis DLL reales sobre la RTX 3060 Ti (test `#[ignore]` con
  `IAMULE_GGML_DIR`).

Hecho después de bajar los GGUF (29-nov):

- **Puerta A: pasada.** La sonda de `mul_mat` con bloques Q4_K/Q6_K reales
  coincidió con candle y se ejecutó en Vulkan. El tronco denso
  (`ggml/trunk.rs`) sube once pesos por capa en su tipo GGUF original a buffers
  de la gráfica, mantiene K/V f16 en la gráfica y construye un grafo por llamada
  con el planificador `[Vulkan, ggml-CPU]`. El orden de operaciones sigue
  `qwen3.cpp` de `b12835`: RoPE NEOX se aplica **antes** de permutar;
  `q_attn` es `[dim, posiciones, cabezas]` para `flash_attn_ext`, y la caché se
  lee como `[dim, posiciones, cabezas_kv]` con strides, sin `permute`. Se eligió
  `parallel=false` y `op_offload=false`: el planificador reparte las operaciones
  que el driver rechaza, avisando por `warn!` con el nombre de la operación.
- Costura en `Stage`/`KvCache`: `enum Trunk { Candle, Ggml }` con dos `match`;
  la caché de ggml se crea bajo demanda y hereda `len`/`capacity`/`bytes`/
  `truncate`/`reaches`. `ModelConfig::is_dense()` decide si el tronco puede ser
  ggml; MoE y MLA avisan y siguen en CPU. `stage_device()` sigue devolviendo el
  dispositivo candle de CPU (embedding y cabeza siguen ahí), `bench` nombra el
  backend en su cabecera y `backends::prepare` informa de la gráfica al arrancar.
  Con `IAMULE_DEVICE=vulkan` explícito un fallo del paquete es error; sin esa
  petición, aviso y CPU.
- Medido con el comando canónico de 4B (48 tokens, 3 pasadas) en la RTX 3060 Ti:
  1296/1296 nodos en Vulkan para el target (36 capas) y 1008/1008 para el
  borrador (28), sin avisos de CPU, pico de 3321 MiB y el mismo texto que en
  CPU. Detalle y A/B en `docs/2026-11-29-vulkan-medidas.md`.
- **Puerta B: pasada sin tocar `Placement`.** `Stage::load` delega en
  `load_reusing`, así que el nodo automático (`build_held`), el nodo de capas
  fijas, `ask --local`, `api --local`, `test` y `bench` heredan el tronco ggml.
  Se corrigió la única incoherencia: la decisión ya no depende solo de
  `IAMULE_DEVICE`, sino de que las DLL estén cargadas, de modo que la detección
  automática de AMD/Intel no anuncie Vulkan mientras calcula en candle CPU. Con
  `IAMULE_DEVICE=vulkan` en el nodo, los anuncios siguen siendo conservadores
  (RAM, sin VRAM) y la memoria la gobierna el planificador de ggml.
- Revisión final: el tronco recorta la caché antes de enmascarar, así que una
  posición especulativa descartada no deja huecos; cada nodo de ggml se comprueba
  contra NULL antes de pasar al siguiente; los contextos y buffers se liberan en
  cualquier error; la lectura del GGUF ya no mantiene el cerrojo de la GPU; y la
  cabecera de `bench` solo dice Vulkan si el modelo es denso. Los tres tests
  reales de ggml (`loads_a_device_with_memory`, el recorte y el rollback) pasan
  con `-- --ignored --test-threads=1`.
- A/B en la RTX 3060 Ti: `llama-bench` CUDA 122,01 ± 0,18, Vulkan 120,81 ± 0,58;
  `llama.dll` Vulkan en IAMule 115,08 ± 0,36; tronco ggml de IAMule 45,28 ± 0,88
  (4,3× la CPU, que da 10,64 ± 0,19); candle CUDA 61,74 ± 0,95. Tabla de seis
  filas, pasadas alternadas y VRAM en `docs/2026-11-29-vulkan-medidas.md`.

Pendiente solo la prueba en GPU AMD/Intel, que **no se puede hacer en este PC** y
deja el criterio de la issue sin cumplir, y la memoria de integradas descrita
arriba, apartada para otra entrega. MoE y MLA siguen en CPU.
