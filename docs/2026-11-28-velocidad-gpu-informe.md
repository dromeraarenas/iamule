# Issue #2 — Velocidad en GPU: informe (2026-11-28)

Rama de la issue #2. Incluye la
comparativa con llama.cpp añadida tras la revisión 3. Planteamiento y reglas en
`docs/superpowers/plans/2026-11-28-issue-2.md`.

## Método

Un solo prompt (48 tokens generados, 3 pasadas, `--stages 1 --rtt-ms 0 --lookup 0`),
mismo GGUF y mismo borrador en todas las medidas. Comando:

```bat
target-cuda\release\iamule.exe bench --model <Qwen3-4B-Q4_K_M.gguf> --draft <Qwen3-0.6B-Q8_0.gguf> --tokenizer <tokenizer.json> --stages 1 --rtt-ms 0 --lookup 0 --tokens 48 --repeat 3 "--prompt=The printing press changed Europe because"
```

SHA-256 verificados: 4B `7485fe6f…34fdf5`, tokenizer `aeb13307…2dae4`,
0.6B `9465e63a…bb031`. CUDA 12.8.1 redistribuible en `C:\tmp\cuda-12.8.1`
(el CUDA 13.4 del sistema no sirve para `build-cuda.bat`); DLLs comprobadas
contra `crates/iamule/src/cuda_libs.rs`.

## Cifras reales (RTX 3060 Ti, este PC)

| Medida | Simple (tok/s) | Especulativo (tok/s) | Lookup (tok/s) | Texto idéntico |
| --- | ---: | ---: | ---: | --- |
| Línea base, antes de tocar código | 54,88 ± 0,43 | 37,54 ± 0,71 | 54,64 ± 0,85 | sí, sí |
| Final, caché de ángulos RoPE (binario final) | **61,60 ± 0,45** | 40,89 ± 0,20 | 61,94 ± 0,33 | sí, sí |
| Cambio | **+12,2 %** | +8,9 % | +13,4 % | — |

A/B controlado con el mismo binario y conmutando la caché por variable de
entorno, dos pares alternados para evitar deriva térmica: sin caché 54,04 ±
1,07 y 54,15 ± 0,74; con caché 62,69 ± 0,30 y 62,61 ± 0,31 tok/s. Pico de
VRAM muestreado durante la ejecución final: **3649 MiB** (105 muestras,
resto de la GPU deducido).

El objetivo endurecido de **121,65 tok/s** (lo que mide llama.cpp b12835 en
este PC) **no se alcanza**: con el vendor de kernels y el árbol limpio la
medición canónica final es **62,66 ± 0,42 tok/s**, es decir ~1,94× por debajo.
El perfil real con `ncu` (ver `docs/2026-11-28-gpu-perfil.md`) sitúa el 52 %
del tiempo de GPU en el kernel MMVQ Q4_K, que ya trabaja al 86–89 % del ancho
de banda DRAM (~375–389 GB/s) con 94–100 % de ocupación: no hay margen para
acelerarlo retocando ese kernel. El objetivo quedó sin cerrar por decisión del
usuario el 28-nov: se prefiere documentar el resultado antes que seguir
optimizando.

## Comparativa con llama.cpp (RTX 3060 Ti, mismo GGUF)

Medido el 2026-11-28 con llama.cpp `b12835` (build `dc8e7ebf5`), backend CUDA y
las DLLs `cudart-llama-bin-win-cuda-12.4-x64.zip` de esa misma release, sobre el
mismo GGUF Qwen3-4B-Q4_K_M (SHA-256 `7485fe6f…34fdf5`) y la misma RTX 3060 Ti
(driver 621.40). La VRAM total se muestreó con `nvidia-smi` cada 200 ms.

| Medida | tok/s | VRAM pico (MiB) | Pasadas | Detalle |
| --- | ---: | ---: | ---: | --- |
| `llama-bench -ngl 99 -p 6 -n 48 -r 3` | 121,65 ± 0,93 | — | 3 | generación (`tg48`); prellenado 599,04 ± 90,97 tok/s |
| `llama-cli -ngl 99 -c 1024 -n 48 --temp 0 -s 42`, prompt fijo | 117,6 ± 0,3 | 3554 | 3 | 117,5 / 117,4 / 117,9 tok/s |
| IAMule, caché RoPE, prompt fijo | 61,60 ± 0,45 | 3649 | 3 | simple, `--stages 1 --rtt-ms 0 --lookup 0` |
| IAMule, árbol limpio + vendor, prompt fijo | **62,66 ± 0,42** | — | 3 | misma medición tras el perfil; sin instrumentación |

Prompt fijo en las dos últimas filas: `The printing press changed Europe
because`. Sin `-c 1024`, llama.cpp usa el contexto por defecto del modelo y
llega a 7070 MiB; con 1024 tokens queda en 3554 MiB, cifra comparable a los
3649 MiB de IAMule. En la medida canónica de `llama-bench`, llama.cpp va
**1,94×** más rápido que la última medición de IAMule (1,97× respecto a la
medición anterior); con el prompt fijo y contexto igualado, 1,88×.
llama.cpp sí supera 121,65 tok/s; IAMule se queda en el 51,5 % de esa cifra,
así que el objetivo sigue sin cerrarse para IAMule en esta GPU.

## Cierre por equipo (ronda de revisión 3)

El criterio de aceptación pide la misma tabla en la RTX 4050 y frente a
`ollama run qwen3:4b --verbose`, con el prompt fijo de 48 tokens, tres pasadas
y tok/s más VRAM (MiB). Estado real:

| Equipo / motor | Antes (tok/s) | Después (tok/s) | VRAM pico (MiB) | Tres pasadas | Estado |
| --- | ---: | ---: | ---: | --- | --- |
| RTX 3060 Ti, IAMule, 4B Q4_K_M | 54,88 ± 0,43 | **62,66 ± 0,42** | 3649 | sí | medido |
| RTX 3060 Ti, llama.cpp b12835, mismo GGUF | — | 121,65 ± 0,93 (`llama-bench`) | — | sí | medido |
| RTX 3060 Ti, llama.cpp b12835, prompt fijo | — | 117,6 ± 0,3 | 3554 | sí | medido |
| RTX 3060 Ti, `ollama run qwen3:4b --verbose` | — | — | — | no | **pendiente** |
| RTX 4050, IAMule, 4B Q4_K_M | — | — | — | no | **incumplido** |
| RTX 4050, Ollama, `qwen3:4b` | — | — | — | no | **incumplido** |

Comprobaciones de acceso de esta ronda: `nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv` sólo devuelve `NVIDIA GeForce RTX 3060 Ti`; `where.exe ollama` y `Get-Command ollama` no encuentran ejecutable; `%USERPROFILE%\.ollama\models` está vacío (sólo `cache\model-recommendations.json`). La 4050 está en el PC del compañero, fuera de este entorno, así que no se pudo medir ni con IAMule ni con Ollama. Además, el `qwen3:4b` de Ollama es Qwen3-4B Thinking 2507, no el GGUF Q4_K_M medido aquí: aunque hubiera ejecutable, la comparación exigiría anotar esa diferencia o repetir con el GGUF de IAMule.

**Criterio parcialmente cerrado.** Ya hay comparativa real en esta GPU:
llama.cpp con el mismo GGUF da 121,65 tok/s en `llama-bench` y 117,6 tok/s
con el prompt fijo y contexto 1024, frente a 62,66 tok/s de IAMule, con VRAM
comparable (3554 frente a 3649 MiB). IAMule sigue ~1,9× por detrás y no
alcanza los 121,65 tok/s exigidos. Siguen pendientes la 4050 y la cifra de
Ollama, por lo que no se puede afirmar que IAMule haya recuperado la distancia
en esa tarjeta.

## Pasos 2, 4 y 5: estado real (cierre del 28-nov)

| Paso | Exigencia del plan | Estado | Resultado |
| --- | --- | --- | --- |
| 2. Perfil | `ncu --set full`, cinco kernels dominantes, lanzamientos y ms/token | **Cerrado con `ncu`** | El bloqueo era el permiso de contadores del driver, no la herramienta: `ncu` funciona tras activar *Allow access to the GPU performance counter to all users*. Tabla real en `docs/2026-11-28-gpu-perfil.md`: MMVQ Q4_K 63 lanzamientos/1601,8 µs, MMVQ Q6_K 12/521,4, RMSNorm 44/197,7, Q8_1 76/194,9. `nsys` sigue sin instalarse. |
| 4. Fusiones Q8_1+MMVQ y RoPE+KV | Medir por separado antes/después y conservar sólo con ≥10 % | **No aplicadas; Q8_1 descartado con medida** | Q8_1 es el 6 % del tiempo de GPU, así que fusionarlo no puede dar el 2× necesario. MMVQ Q4_K está al 86–89 % de DRAM (375–389 GB/s) y 94–100 % de ocupación: tocarlo no tiene margen. RoPE+KV no se implementó. |
| 5. CUDA graphs | Sondeo de una capa, formas fijas, invalidar al crecer la caché o cambiar el lote; conservar sólo con ≥10 % | **Sondeado; límite superior medido, no integrado** | El error `CUDA_ERROR_INVALID_VALUE` venía de `cuGraphInstantiate` (lo que usa cudarc), no de candle: `cuGraphInstantiateWithParams` sí instantiates. Capturando un bloque completo y relanzándolo 20 veces dan 0,298 ms frente a 0,456 ms normales: ~1,5×, es decir ~94 tok/s como techo, por debajo de 121,65. Requiere además buffers y posiciones estables. |

Corrección importante: las notas anteriores daban por cerrados `ncu` y los
graphs por motivos que resultaron falsos. **`ncu` estaba disponible cambiando
un permiso y los graphs se pueden instantiar con la API nueva del driver.**
Se dejaron de explorar porque ni siquiera su límite superior alcanza el
objetivo, no porque la herramienta o candle lo impidieran.

El techo medido sigue siendo 62,66 tok/s y faltan 59 tok/s (1,94×) para los
121,65 exigidos. La decisión del usuario el 28-nov fue **parar la optimización
y documentar**: la PR #23 sigue abierta, sin merge, y la issue #2 no se cierra
por velocidad.

## KV fp8: probado y descartado (issue #31)

La PR #23 añadió `IAMULE_KV_DTYPE=fp8`: claves y valores de la caché en e4m3
(un byte) sólo en GPU, con una escala por buffer. Se retiró del código en la
issue #31 y **no existe ya**: la caché KV es siempre f16 y la variable se
ignora. Motivos:

- **Nunca se pudo medir.** En la RTX 3060 Ti (Ampere, sm_86) candle no tiene
  los kernels de conversión a e4m3: la sonda fallaba con
  `CUDA_ERROR_NOT_FOUND` y caía a f16. No hay cifra de tok/s, de VRAM, de
  desviación frente a `GPU_TOLERANCE = 0.12` ni de texto; sólo pruebas de
  ida/vuelta en CPU con diferencia absoluta < 0,1.
- **La escala saturaba.** Se fijaba en la primera escritura del buffer para que
  todas las posiciones significaran lo mismo, así que cualquier valor posterior
  mayor que el máximo de esa primera escritura se recortaba a 448 × escala.
- **La memoria anunciada no cuadraba.** `kv::announced_bytes` anunciaba la
  mitad de bytes por posición en `Stage::cache_bytes_per_position` mientras
  `ModelId::kv_bytes_per_position` (lo que usa `ladder.rs`) seguía reservando
  en f16.
- **Avisos con `eprintln!` en código de librería.**

Con la retirada desaparece también la desviación aceptada sobre las reservas de
`models.rs`: `Stage::cache_bytes_per_position` y
`ModelId::kv_bytes_per_position` vuelven a dar la misma cifra f16.

Si se retoma en una GPU Ada o posterior, hace falta antes de escribir código:
una escala que no dependa de la primera escritura (por tensor o recalculada al
crecer) y las cuatro medidas (tok/s, VRAM, desviación, texto) con ≥10 % de
ganancia en A/B alternado.

## Cambios aceptados

- `crates/iamule-model/src/rope.rs`: los cosenos/senos de una sola posición se
  calculan una vez y se reutilizan en las 36 capas. Se guarda sólo el último
  par `(posición, dtype)` para no retener VRAM a lo largo de la conversación;
  la CPU obtiene exactamente los mismos tensores, así que los bits no cambian.
  Es el único cambio con ≥10 % de ganancia medido.

## Cambios revertidos o no aplicados

- Atención f16 en GPU: +4,5 % medido en dos pares A/B; revertido.
- Quitar `.contiguous()` redundante: sin evidencia de ganancia; no aplicado.
- Fusionar Q8_1+MMVQ: descartado con el perfil real (Q8_1 es el 6 % del tiempo
  y MMVQ está al límite de DRAM); no conservado. RoPE+KV: no implementado.
- `indexed_moe_forward`: el modelo medido no tiene expertos.
- CUDA graphs: instantiables con `cuGraphInstantiateWithParams`, pero el
  límite superior medido es ~94 tok/s; no integrado ni conservado.
- Clon aislado con `vendor/candle-core` y `vendor/candle-kernels`: servía para
  perfilar y preparar fusiones. Sin cambios funcionales en los kernels; el
  vendor queda en el clon, no se ha fusionado en la rama de la PR.
- KV fp8 (`IAMULE_KV_DTYPE=fp8`): sin medir en esta GPU, con escala que
  saturaba y memoria anunciada incoherente; retirado en la issue #31 (ver
  «KV fp8: probado y descartado»).

## Igualdad y tolerancias

- CPU: `cargo test --release -- --skip models::tests` en verde (529 + 156 +
  66 + 20 + 15 + 9 tests, 0 fallos), repetido al cerrar el perfil del 28-nov. Los tests de filas/lotes y de RoPE
  comparan bits y siguen pasando; el caché de la CPU devuelve los mismos
  f32 convertidos a f16 que antes.
- GPU: el bench da el mismo texto en los tres modos; la comparación es de
  tokens y tolerancia, no de bits, como antes. El caché RoPE no introduce
  ninguna conversión nueva. El test
  ignorado `two_threads_on_the_gpu_answer_as_one_does` (0.6B, una sola pasada,
  `--test-threads=1`) también pasa con la caché compartida.
- `cargo clippy --all-targets --release`, el clippy CUDA y `cargo fmt --check`
  terminan sin avisos. Se repitieron los tres tras añadir el backend `llama.cpp`:
  los tests siguen en verde (529 + 156 + 66 + 20 + 15 + 9, 0 fallos) y no hay
  avisos nuevos.

## Ronda del 29-nov: backend alternativo `llama.cpp` (experimento, criterio sin cerrar)

Se añadió `crates/iamule/src/llama.rs`, un backend **opcional** que carga
`llama.dll` b12835 y el GGUF por la C API. No sustituye a candle: se activa sólo
con `IAMULE_ENGINE=llama` (y `IAMULE_LLAMA_DLL` apuntando al DLL). `bench.rs`
tiene una rama temprana que mantiene el **mismo comando canónico**, el mismo
prompt y la misma fila `plain/lookup` del bench sin borrador; no imprime las
columnas especulativa y pipelined porque este backend no las implementa. Antes de `llama_backend_init()`
se carga `ggml.dll` y `ggml_backend_load_all_from_path()` con el directorio del
DLL, que es lo que registra `ggml-cuda.dll`. La KV se reinicia/rewind según
`offset` y el argmax se mete en el grafo CUDA mediante una cadena de sampler
greedy attachada al contexto (`n_ctx` solicitado 54, que llama.cpp alinea a
256; `n_batch=2048`, `n_ubatch=512`, `-ngl` equivalente a 99).

| Motor (mismo prompt, 48 tokens, 3 pasadas) | tok/s canónicos | VRAM pico |
| --- | ---: | ---: |
| Candle, ruta por defecto | **61,52 ± 0,19** (media de 4 ejecuciones alternadas) | 3649 MiB (ronda anterior) |
| `llama.dll`, primer backend con argmax en Rust | 119,50 ± 0,02 | — |
| `llama.dll`, sampler greedy en el grafo (versión final) | **120,17 ± 0,06** (5 pasadas); 120,29 ± 0,17 (3 pasadas) | **3100 MiB** (256 muestras con `nvidia-smi`) |
| `llama-bench` b12835, referencia remeasure | 121,12 ± 0,48 (`-r 5`); 120,71 ± 0,60 (`-r 3`) | — |

A/B alternado candle/llama/llama/candle/llama/candle/candle/llama (8 ejecuciones
del comando canónico, sin cambiar nada entre ellas): candle **61,52 ± 0,19**,
llama **118,93 ± 0,07** con el binario de esa ronda, texto idéntico en las 8.
Es un **+93,4 % medido**, muy por encima del 10 % exigido para aceptar un
cambio. El binario final con sampler en grafo añadió ~1,2 tok/s más.

Última medición tras igualar la tabla de salida: 119,96 ± 0,39 tok/s, en el
mismo rango que la serie de 5 pasadas (120,17 ± 0,06).

**Criterio: aceptación por decisión del usuario, no por igualdad numérica.** La
medición canónica final del backend es 120,17 tok/s, es decir **1,48 tok/s
(1,2 %) por debajo de 121,65**. El usuario dio la PR por buena el 29-nov con
esta cifra, entendiéndola como «muy parecida a la de llama.cpp»; queda
registrado como **desviación aceptada**, no como que se haya alcanzado el
umbral. La misma
referencia remeasure en esta sesión dio 121,12 ± 0,48, así que el umbral está
casi al borde de la reproducibilidad de `llama-bench`, no sólo de IAMule. El
bench canónico incluye el prellenado de 6 tokens dentro del tiempo medido,
mientras `llama-bench` informa `tg48` por separado: descontando ~10 ms de
prellenado la decodificación pura quedaría cerca de 123 tok/s, pero esa es una
estimación, **no una medición canónica**, y no se usa para declarar el objetivo
cumplido. Tampoco se baja el umbral ni se cambia el comando para forzar el
pase.

## Lo que queda

Decisión del usuario (28-nov): **parar aquí la optimización de velocidad y
documentar**. La PR #23 permanece abierta, sin merge, y la issue #2 sigue sin
validar por velocidad. No se ha hecho commit ni push de esta ronda.

1. **[Desviación aceptada por el usuario]** La ruta candle sigue en 62,66
   tok/s y el backend `llama.cpp` opcional queda en 120,17 ± 0,06 frente a los
   121,65 de referencia (1,2 % menos). El usuario aceptó la PR con esta cifra;
   el acta deja claro que el umbral numérico no se alcanzó. La fusión/merge y el
   cierre de la issue #2 quedan para una instrucción explícita separada.
2. **[Pendiente de equipo]** Repetir la comparativa en la RTX 4050 y con
   `ollama run qwen3:4b --verbose` (prompt de 48 tokens, tres pasadas, tok/s y
   VRAM MiB). La comparativa en la 3060 Ti con llama.cpp ya está cerrada.
3. **[Cerrado en la issue #31]** KV fp8 retirado del código sin llegar a
   medirse; con él desaparece la desviación de las reservas f16 de
   `models.rs`.

## Ronda del 3-dic: issue #35

Detalle y tablas en [`2026-12-03-issue-35-medidas.md`](2026-12-03-issue-35-medidas.md).

- `llama.dll` con el modelo entero es ahora el motor por defecto del bench en PCs con CUDA (denso, una etapa local, sin
  latencia inyectada): 117,75 ± 0,45 tok/s frente a ~54,5 de candle. **El umbral de 121,65 no se alcanza** (117,84 frente
  a 119,03 de `llama-bench` en la misma sesión).
- El tronco ggml se rehízo: un planificador por tronco, grafo reutilizado mientras no cambia su clave, K/V con
  `ggml_set_rows` y ventana de atención en múltiplos de 256. En Vulkan: 39,4 → 56,3 tok/s (+43 %). En CUDA, con
  `IAMULE_ENGINE=ggml`: ~100 tok/s en una etapa y ~98 en dos, frente a candle.
- Los paquetes de llama.cpp para CUDA se descargan la primera vez (con confirmación) en `llama-cuda`; sin ellos, candle.

## Ronda del 21-dic: issue #198, motores de inferencia

Detalle, artefactos y método en [el acta](2026-12-21-motores-inferencia.md). RTX 3060 Ti, generación en tok/s.

Qwen3-4B-Q4_K_M, todo en GPU (VRAM pico ~3,0 GB con `llama-bench`):

| Motor | tok/s | Orden |
| --- | ---: | --- |
| ik_llama.cpp `91cf0daf` (compilado) | 127,9 ± 0,5 | `llama-bench -p 512 -n 48 -r 3 -ngl 99` |
| llama.cpp b12835 | 122,9 ± 0,1 | igual |
| llama.cpp b13584 | 121,8 ± 0,0 | igual |
| IAMule `llama.dll` b12835 | 115 | `iamule bench --stages 1 --rtt-ms 0` (columna *plain*) |
| IAMule tronco ggml CUDA | 104 | igual |
| IAMule candle CUDA | 64 | igual |
| IAMule ggml Vulkan | 58 | igual, `IAMULE_DEVICE=vulkan` |

Mejor motor en los demás modelos:

- Qwen3-0.6B: llama.cpp b13584, 385.
- Qwen3.5-9B: empate llama.cpp / ik_llama.cpp, 70-72.
- Qwen3-14B: llama.cpp con 36 de las capas en GPU, 22; `llama.dll` con todas en GPU desborda y da 15,3 (20,9 con `IAMULE_GPU_LAYERS=36`).
- Qwen3-30B-A3B y GLM-4.7-Flash: llama.cpp con expertos en RAM, 15 y 22.
- Qwen3.6-35B-A3B: Strata, 3,2 (llama.cpp 0,8); no cabe en la práctica en 15 GB de RAM.
