# Vulkan: medidas y constancia de la verificación (29-nov-2026)

Este documento deja constancia de los requisitos V1–V5 del plan de la issue #4.
Todas las medidas se han tomado en este PC, con una NVIDIA GeForce RTX 3060 Ti
(8 GiB, driver 621.40) y ningún otro proceso cargando la GPU. Los ficheros
descargados viven fuera del repo, bajo `%TEMP%`, y no se versionan.

## Zip y exportaciones (V1, V2)

- Fecha de verificación: 2026-11-29.
- URL:
  `https://github.com/ggml-org/llama.cpp/releases/download/b12835/llama-b12835-bin-win-vulkan-x64.zip`.
- Tamaño medido: **39 357 347 bytes**.
- SHA-256 medido: `f6ed9c1f7ad2595047291fd71b895ce0a23103a0f24c4780ddfb2a31269139ec`.
- `digest` de la API de la release
  (`https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12835`):
  `sha256:f6ed9c1f7ad2595047291fd71b895ce0a23103a0f24c4780ddfb2a31269139ec`,
  con el mismo tamaño. **Tamaño y hash coinciden antes de extraer nada.**

`ggml-vulkan.dll` extraída del zip verificado:

- Tamaño: **45 309 440 bytes**.
- SHA-256: `d383f47c586562b01c1bb9a9e641b424a708a06a8b419b1492cafa9afdde6cef`
  (el fijado en `crates/iamule/src/backends.rs`).
- Exportaciones (9, todas `ggml_backend_*`):

```
ggml_backend_init
ggml_backend_is_vk
ggml_backend_vk_buffer_type
ggml_backend_vk_get_device_count
ggml_backend_vk_get_device_description
ggml_backend_vk_get_device_memory
ggml_backend_vk_host_buffer_type
ggml_backend_vk_init
ggml_backend_vk_reg
```

`ggml_backend_init` es el punto de entrada del cargador dinámico de ggml
(`GGML_BACKEND_DL`): confirma que la DLL es un backend cargable, no una librería
enlazada. `ggml_backend_vk_reg` es el registro del backend.

- `ggml.dll`: 16 exportaciones, entre ellas `ggml_backend_load`,
  `ggml_backend_load_all_from_path`, `ggml_backend_dev_count`,
  `ggml_backend_dev_get` y `ggml_backend_init_by_type`. IAMule usa
  `ggml_backend_load` con la ruta absoluta de cada backend fijado, de modo que
  `GGML_BACKEND_PATH` no pueda registrar una DLL ajena al paquete.
- `ggml-base.dll`: 698 exportaciones (toda la API C que usa el tronco).
- Importaciones de `ggml-vulkan.dll`: `ggml-base.dll`, `vulkan-1.dll`,
  `MSVCP140.dll`, `VCRUNTIME140.dll`, `VCRUNTIME140_1.dll` y `KERNEL32.dll`.

`llama-bench.exe --list-devices` desde el zip verificado:

```
ggml_vulkan: Found 1 Vulkan devices:
ggml_vulkan: 0 = NVIDIA GeForce RTX 3060 Ti (NVIDIA) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp4: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: NV_coopmat2v
load_backend: loaded Vulkan backend from ...\ggml-vulkan.dll
Available devices:
  Vulkan0: NVIDIA GeForce RTX 3060 Ti (8024 MiB, 7256 MiB free)
```

Las seis DLL del paquete (`libomp.dll`, `ggml-base.dll`, `ggml.dll`,
`ggml-vulkan.dll`, `ggml-cpu-haswell.dll` y `ggml-cpu-x64.dll`) se copiaron en
una carpeta aparte y sus tamaños y SHA-256 coinciden con `backends.rs`.

## Tronco en Vulkan (V3)

Mismo prompt y modelo canónico que el resto del A/B: `Qwen3-4B-Q4_K_M.gguf`
con el borrador `Qwen3-0.6B-Q8_0.gguf`, `--stages 1 --rtt-ms 0 --lookup 0
--tokens 48 --repeat 3`. Se usa el binario de CPU (`target\release\iamule.exe`):
no hay relevo CUDA por delante. Variables: `IAMULE_DEVICE=vulkan`,
`IAMULE_GGML_DIR=%TEMP%\iamule-i4-pkg` y
`RUST_LOG=info,iamule_model::ggml=debug`. `nvidia-smi` muestreó cada 100 ms en
otra consola (242 muestras). Las rutas de los fragmentos se escriben con
`%TEMP%` aunque el log las tenga absolutas.

```
DEBUG iamule_model::ggml::sys: ggml: ggml_vulkan: Found 1 Vulkan devices:
DEBUG iamule_model::ggml::sys: ggml: ggml_vulkan: 0 = NVIDIA GeForce RTX 3060 Ti (NVIDIA) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | ... | matrix cores: NV_coopmat2v
DEBUG iamule_model::ggml::sys: ggml: load_backend: loaded Vulkan backend from %TEMP%\iamule-i4-pkg\ggml-vulkan.dll
DEBUG iamule_model::ggml::sys: ggml: load_backend: loaded CPU backend from %TEMP%\iamule-i4-pkg\ggml-cpu-haswell.dll
INFO  iamule_model::ggml::trunk: computing layers 0..36 on Vulkan (NVIDIA GeForce RTX 3060 Ti): 1296 graph nodes, 1296 on the GPU, 0 on the CPU
INFO  iamule_model::ggml::trunk: computing layers 0..28 on Vulkan (NVIDIA GeForce RTX 3060 Ti): 1008 graph nodes, 1008 on the GPU, 0 on the CPU
```

Las dos formas que pide el plan aparecen: una fila (`DEBUG … computing 1 rows`)
y el prellenado de seis (`DEBUG … computing 6 rows` para el target y `7 rows`
para el borrador), con el mismo recuento 1296/1296 y 1008/1008 en todas las
llamadas. No hay ni un `WARN iamule`, ni `computing on the CPU`: las cuatro
ocurrencias de «on the CPU» del log son las cuatro líneas de colocación, todas
con cero nodos.

`nvidia-smi`: 691 MiB en reposo, pico **3321 MiB**, utilización máxima del
**85 %** (media del 26 % durante toda la captura, que incluye la descarga de
pesos y la lectura del log). La VRAM sube los ~2,6 GB que ocupan los pesos del
tronco y baja al terminar.

Control negativo:

- El mismo comando con `IAMULE_DEVICE=cpu` (sin `IAMULE_GGML_DIR`) da
  **10,73 ± 0,17 tok/s** y una VRAM plana (691–708 MiB, utilización máxima 2 %),
  frente a **42,19 ± 1,20 tok/s** de Vulkan: 3,9×. El texto de salida es
  byte a byte el mismo en los dos, y la columna «same output» del bench dice
  `yes, yes` en Vulkan y en CPU.
- Con `IAMULE_DEVICE=vulkan`, `IAMULE_GGML_DIR` apuntando a una carpeta vacía y
  rechazando la descarga (`n`), el proceso termina con `EXIT=1` y
  `Error: without llama.cpp's Vulkan libraries`; no calcula en CPU.
- Sin `IAMULE_GGML_DIR` y con `-y`, IAMule baja el zip oficial a
  `target\release\ggml\` (37,5 MB, `done, verified`), extrae las seis DLL con
  sus hashes y repite la ejecución: de nuevo 1296/1296 y 1008/1008 nodos en
  Vulkan y el mismo texto.

## A/B en la RTX 3060 Ti (V4)

Mismo GGUF, borrador y prompt que en V3, con `--stages 1 --rtt-ms 0 --lookup 0
--tokens 48 --repeat 3`. Las filas 1–2 son cuatro pares **alternados** de
`llama-bench b12835` (`-ngl 99 -p 6 -n 48 -r 3`), ejecutado desde las carpetas
verificadas de los zips Vulkan y CUDA. Las filas 4–5 son ocho ejecuciones
**alternadas** A, B, A, B… del comando canónico, sin recompilar entre ellas:

- A = `target\release\iamule.exe` con `IAMULE_DEVICE=vulkan` y
  `IAMULE_GGML_DIR=%TEMP%\iamule-i4-pkg`;
- B = `target-cuda\release\iamule.exe` (candle CUDA), con las librerías de NVIDIA
  bajadas una vez con `-y` a `target-cuda\release\cuda`.

Se esperó a que la VRAM volviera a ≤750 MiB entre ejecuciones. `nvidia-smi`
muestreó cada 100 ms con redirección de salida (más de 100 muestras por fila).
La fila 3 usa `IAMULE_ENGINE=llama` con el `llama.dll` del zip Vulkan y el
`iamule.exe` de CPU: es el techo del mismo bucle de `bench`, no el tronco de
IAMule.

| Fila | Qué | tok/s (media ± desv.) | Δ vs 121,65 | Pico VRAM | Mismo texto |
|---|---|---|---|---|---|
| 1 | llama.cpp `b12835` CUDA, `llama-bench` (referencia) | **122,01 ± 0,18** (4 pasadas) | +0,3 % | 3287 MiB | — |
| 2 | llama.cpp `b12835` Vulkan, `llama-bench` | **120,81 ± 0,58** (4 pasadas) | −0,7 % | 3159 MiB | — |
| 3 | `llama.dll` Vulkan en el `bench` de IAMule | **115,08 ± 0,36** (5 pasadas) | −5,4 % | 3209 MiB | `yes` |
| 4 | **IAMule, tronco ggml en Vulkan** (`IAMULE_DEVICE=vulkan`) | **45,28 ± 0,88** (4 pasadas) | −62,8 % | 3342 MiB | `yes, yes` |
| 5 | IAMule, candle CUDA (`iamule-cuda12`) | **61,74 ± 0,95** (4 pasadas) | −49,3 % | 4356 MiB | `yes, yes` |
| 6 | IAMule, CPU (`IAMULE_DEVICE=cpu`) | **10,64 ± 0,19** (1 pasada de 3) | −91,3 % | 720 MiB | `yes, yes` |

Pasadas sueltas (`%TEMP%\iamule-i4-{lb,ab,vr}-*.log`):

```
llama-bench Vulkan  tg48:  119,95 ± 1,57 | 121,09 ± 0,61 | 120,96 ± 0,73 | 121,22 ± 0,90
llama-bench CUDA    tg48:  122,11 ± 0,47 | 121,73 ± 0,63 | 122,10 ± 0,56 | 122,08 ± 0,35
IAMule Vulkan      plain:   43,99 ± 1,19 |  45,45 ± 1,33 |  45,86 ± 1,71 |  45,82 ± 2,05
IAMule CUDA        plain:   62,00 ± 0,80 |  60,35 ± 1,11 |  62,07 ± 0,51 |  62,52 ± 0,96
llama.dll Vulkan    real:  114,47 ± 0,84 | 115,20 ± 0,45 | 115,38 ± 0,37 | 115,09 ± 0,36 | 115,28 ± 0,42
IAMule CPU         plain:   10,64 ± 0,19
```

Con `-v`, `llama-bench` Vulkan confirma `offloaded 37/37 layers to GPU` y
ninguna capa en CPU. En las cuatro ejecuciones A del tronco propio aparecen las
mismas líneas de colocación que en V3 (`1296 graph nodes, 1296 on the GPU, 0 on
the CPU` para el target y `1008/1008` para el borrador) y la columna «same
output» dice `yes, yes` en todas las ejecuciones de IAMule, incluidas la CPU y
la CUDA.

**Cómo se lee.** La remedición CUDA (122,01) cae en la banda 120–122 de la
issue #2 y queda 0,3 % por encima de 121,65; Vulkan queda 0,7 % por debajo,
dentro de la reproducibilidad de `llama-bench`. El `llama.dll` Vulkan dentro de
IAMule (115,08) va 4,7 % por debajo de `llama-bench` porque el bucle de `bench`
incluye el prellenado y su propia lectura. El tronco ggml (45,28) gana 4,3× a la
CPU, pero está 62,5 % por debajo de `llama-bench` Vulkan y 26,7 % por debajo de
candle CUDA: ese es el coste propio de reconstruir el grafo en cada llamada,
dejar embedding y cabeza en candle CPU y copiar estados ocultos ida y vuelta. No
es una tarea de umbral: la tabla se entrega medida, no condiciona la fusión.

## Sin romper CUDA (paso 9)

- Clippy CUDA sin avisos y `build-cuda.bat` en verde con la versión final
  (`CUDA_PATH=C:\tmp\cuda-12.8.1`). El bench canónico de la fila 5 se ejecutó con
  el binario de `target-cuda\release\`, sin recompilar, dentro del A/B.
- De los 20 tests `#[ignore]` que piden NVIDIA, **pasaron los 20** uno a uno con
  `--test-threads=1` (con `target-cuda\release\cuda` en `PATH` y el GGUF de 0,6 B
  en `IAMULE_TEST_MODEL` para el test de dos hilos): el de `cuda.rs`, los de
  MTP/MoE triangulares, los de nodo/coordinador y la medida
  `how_fast_a_node_on_the_gpu_answers` con `IAMULE_MEASURE=0,2`. Los dos tests
  de MoE (`the_moe_cut_on_the_gpu_answers_as_on_the_cpu` y
  `trunk_with_a_helper_answers_like_one_node`) usaron
  `IAMULE_TEST_MOE=models\Qwen3-30B-A3B-first4.gguf`: el recorte de 4 capas está
  en la carpeta `models` del checkout (1,91 GB; se genera con
  `cargo test --release -p iamule make_moe_fixture -- --ignored` a partir del
  30B). No había tal modelo «perdido»: la ruta relativa `../../models` desde un
  worktree apuntaba a una carpeta inexistente; ahora se enlaza esa
  ruta con la carpeta `models` del checkout en cada pasada.
- `release.bat` terminó en verde y generó `dist\iamule-0.11.0-windows-x64.zip`
  (36 713 961 bytes, SHA-256 `ffe0f35c…af1af5b`) con `iamule.exe`,
  `iamule-cuda12.exe` y `SHA256SUMS`. Desde `dist\`, `iamule.exe bench …`
  imprimió `GeForce RTX 3060 Ti computes with iamule-cuda12.exe` y la cabecera
  `Cuda(CudaDevice(DeviceId(1)))`, sin ninguna mención a ggml, Vulkan ni a la
  descarga del paquete.
- La variante CUDA con `IAMULE_DEVICE=vulkan` usa la ruta ggml de forma
  explícita y termina con `EXIT=0`: informa de la gráfica, imprime 1296/1296 y
  1008/1008 nodos en Vulkan y la cabecera de `bench` dice `Vulkan on NVIDIA
  GeForce RTX 3060 Ti`. No hay un fallo ambiguo por tener compilado CUDA.

## Revisión final del tronco

- Con el registro explícito de los tres backends fijados
  (`ggml_backend_load` en vez de `load_all_from_path`), el bench canónico sigue
  imprimiendo 1296/1296 nodos en Vulkan para el target y 1008/1008 para el
  borrador, y la cabecera dice `Vulkan on NVIDIA GeForce RTX 3060 Ti`.
- Los tres tests reales de ggml pasan con
  `cargo test --release -p iamule-model -- --ignored --test-threads=1 ggml::`:
  carga del dispositivo con memoria, rechazo de un offset más allá de la caché y
  rollback de una posición especulativa con el mismo estado oculto que una
  ejecución limpia (tolerancia 0,01: los kernels de Vulkan no son bit-exactos
  entre lotes de una y dos filas).
- `cargo clippy --all-targets --release` sigue sin avisos.

## Lo que no se puede verificar aquí (V5)

> **Nota (issue #30):** la detección automática de Vulkan se retiró: solo se usa con
> `IAMULE_DEVICE=vulkan`. Los puntos 1, 6 y 7 de la lista (detección sin variable, aviso de
> driver sin runtime, nodo automático) ya no describen el comportamiento; la lista vigente
> está en `docs/2026-12-03-issue-30-vulkan.md`.

Este PC solo tiene una NVIDIA RTX 3060 Ti. Todo lo medido de Vulkan está hecho
sobre el driver Vulkan de NVIDIA forzando `IAMULE_DEVICE=vulkan`. **No se ha
verificado en ninguna GPU AMD ni Intel**, así que el criterio de la issue
«prueba en una GPU no NVIDIA» **sigue sin cumplirse**. Queda para un portátil
Ryzen 7 5700U con Radeon integrada, o el PC de un compañero con AMD/Intel:

1. **Sin variable y con ella** (la detección automática se retiró en la issue
   #30; ver el apartado 8 de `2026-12-03-issue-30-vulkan.md`): `iamule.exe bench
   --model-id qwen3-4b -y` sin `IAMULE_DEVICE` debe calcular en CPU con el aviso
   que nombra la gráfica y sin bajar el paquete; con `IAMULE_DEVICE=vulkan` debe
   ofrecer y bajar el paquete, cargarlo y repetir las líneas del apartado
   anterior con el nombre de la gráfica AMD/Intel y **0 nodos en CPU**. Aquí no
   se puede: no hay AMD/Intel en este PC.
2. **Corrección con otro driver:** texto de `ask --local` con y sin
   `IAMULE_DEVICE=cpu`; los shaders de `mul_mat` Q4_K/Q6_K y la atención pueden
   comportarse distinto con otros drivers (sin `NV_coopmat2`, otro soporte de
   fp16 y `int dot`).
3. **Velocidad:** tok/s en Vulkan frente a CPU en esa máquina. En una integrada
   puede perder: comprobar que se elige CPU y se dice.
4. **Memoria de una integrada (`IGPU`):** que `Gpu::is_integrated()` sea verdad y
   qué devuelve `Gpu::memory()`. El nodo sigue anunciando solo RAM, como en este
   PC: la memoria de gráfica no se presupuesta ni se anuncia dos veces.
5. **PC sin VC++ Redistributable:** el mensaje «install the Microsoft Visual C++
   Redistributable» y la caída a CPU (este PC sí lo tiene).
6. **Driver sin runtime de Vulkan** (`vulkan-1.dll` ausente): aviso de actualizar
   el driver y CPU.
7. Nodo + `test` desde otro PC, si el nodo automático entra finalmente en la
   rama de ggml.

V3 y la tabla A/B de V4 no sustituyen a esta prueba: solo demuestran que el
mismo binario funciona con el driver de NVIDIA.

