# Perfil de la decodificación en GPU (2026-11-28)

PC de este trabajo: RTX 3060 Ti (8 GiB, driver 621.40), Windows, binario
`target-cuda\release\iamule.exe` compilado con CUDA 12.8.1 redistribuible.
Modelo Qwen3-4B-Q4_K_M (36 capas densas), borrador Qwen3-0.6B-Q8_0, prompt
fijo «The printing press changed Europe because» (6 tokens), `--stages 1
--rtt-ms 0 --lookup 0`.

## Limitación de las herramientas de NVIDIA

- `ncu` **sí está instalado** (`Nsight Compute 2026.3.0`,
  `C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.0\target\windows-desktop-win7-x64\ncu.exe`)
  y detecta la RTX 3060 Ti. Hasta ahora terminaba con `ERR_NVGPUCTRPERM`: el
  acceso a los contadores viene restringido por defecto desde el driver 419.17.
  **No es una limitación de la herramienta ni hace falta ser administrador para
  perfilar**: basta activar una vez *Allow access to the GPU performance counter
  to all users* en NVIDIA App → System → Advanced → Developer → Manage GPU
  Performance Counters (el cambio sí requiere administrador). El intento anterior
  quedó en `%TEMP%\opencode\iamule-issue2\ncu-basic.log`.
- `nsys` no está instalado; no se ha comprobado todavía si su instalación
  necesita permisos distintos de los de `ncu`.
- Mientras no se active ese ajuste **no hay tabla de kernels con recuento de
  lanzamientos ni de ms/token**. Para no inventar cifras se instrumentó
  temporalmente el código con marcas que sincronizan la GPU y acumulan tiempo
  por fase (`IAMULE_PROFILE=1`); la instrumentación se retiró antes de cerrar.
  Esas cifras comparan fases entre sí, **no demuestran qué kernel domina**: las
  sincronizaciones de las marcas alteran el pipeline. En la ronda de revisión 3
  el paso 2 queda registrado como **parcial, no cerrado** en
  `docs/2026-11-28-velocidad-gpu-informe.md`.

## Fases dominantes (tiempos acumulados de una captura, no por token)

Captura de 8 tokens × 3 modos (simple, especulativo y lookup) más el
calentamiento. Los tiempos incluyen la sincronización de cada marca, así que
sirven para comparar fases entre sí, no como medida absoluta de tok/s.

| Fase (anidada) | Antes del caché de RoPE | Después | Qué hace |
| --- | ---: | ---: | --- |
| `blk_attn` | 1198 ms | 1020 ms | Toda la atención de un bloque |
| `attn_scores` | 527 ms | 489 ms | Conversión K/V a f32 y matmul por fila |
| `blk_ffn` | 422 ms | 341 ms | Dos lineales cuantizados del MLP |
| `attn_matmul_row` | 304 ms | 276 ms | `q·kᵀ` y `p·v` de cada posición |
| `attn_norm_rope` | 299 ms | 190 ms | RMS norm de q/k, cos/sin y RoPE |

El resto: `attn_qkv` 160 ms, `attn_kvwrite` 105 ms, K/V a f32 103 ms,
`attn_out` 90 ms, las dos RMS norm del bloque 76 ms. La atención es ~56 % del
tiempo de etapa y el MLP ~20 % después del cambio aceptado.

La mayor parte de `attn_norm_rope` se repetía 36 veces por token: cada bloque
volvía a calcular los mismos coseno/seno de una sola posición. Guardar el par
de la posición actual (un solo `(posición, dtype)`, no un historial) lo redujo
un 36 % en la captura y un 16 % en el A/B controlado de tok/s (ver el informe).

## Experimentos descartados o no cerrados

- **Atención f16 en GPU** (q, K y V en f16, sin convertir el caché a f32):
  63,99 tok/s de media frente a 61,20 de la ruta f32 en la misma compilación
  (dos pares A/B alternados, +4,5 %). Por debajo del 10 % exigido y con el
  texto idéntico: revertido.
- **f16 de extremo a extremo en la atención** (normas y RoPE en f16 además de
  los scores): 34,43 ± 1,92 tok/s frente a 58,59 ± 6,74 del mismo binario sin
  la variable. Texto idéntico, pero claramente peor: revertido. La conversión
  extra a f16 y las matrices f16 de candle no compensan.
- **`IAMULE_CLIENT_DEVICE=cuda`** (embedding y cabeza del cliente en GPU):
  38,30 ± 16,92 tok/s frente a 60,89 ± 0,45. Peor y con más varianza:
  descartado sin cambios en el código.
- **Quitar `.contiguous()`**: los de `attention.rs` son no-op sobre vistas ya
  contiguas o desplazan la copia al `reshape` posterior; los de `kv.rs` son
  necesarios para `slice_set`; el de `Linear` solo afecta a Q6_K, no al Q4_K
  medido. Sin ganancia esperable ni medida: sin cambios.
- **CUDA graphs del forward: la causa del fallo estaba mal diagnosticada.**
  El error `CUDA_ERROR_INVALID_VALUE` venía de `cuGraphInstantiate` /
  `cuGraphInstantiateWithFlags`, que es lo que llama `end_capture` de cudarc
  0.19.10. Una sonda con el log del driver comprobó que
  `cuGraphInstantiateWithParams` **sí instantiates** un grafo con una RMSNorm
  de candle en este mismo driver (`CUDA_SUCCESS`). No era un bloqueo de
  candle ni de las asignaciones, era la API antigua de instantiación.
  Con esa API se capturó un bloque completo (atención + MLP) y se relanzó
  20 veces: **0,298 ms por bloque** frente a **0,456 ms por capa y token**
  del comando canónico. Es ~1,5× (de ~58 a ~90 tok/s como límite superior),
  insuficiente para el objetivo de 121,65 tok/s. Además, para reutilizar el
  grafo harían falta buffers y posiciones estables, así que no se integró:
  el experimento se revertió y no se conserva ningún cambio.
- **Fusión Q8_1 + MMVQ y RoPE + escritura KV**: siguen sin medir. La fusión de
  Q8_1 no parece adecuada para decodificación (cada fila de salida tendría que
  recuantizar la entrada, de ahí el kernel separado actual).
- **`indexed_moe_forward`**: el modelo medido es denso; no hay expertos que
  justifiquen el experimento.

## Ruido de medición del 28 de noviembre

Durante la tarde hubo lecturas de IAMule entre 42 y 59 tok/s con desviaciones
de ±7 a ±17 en el comando canónico, mientras que llama.cpp b12835 medido justo
después daba 119,88 ± 1,92 tok/s con el mismo modelo: el ruido es del proceso
de IAMule, no del equipo. Por eso ningún experimento se acepta con una sola
lectura: se exige A/B alternado con el mismo binario y ≥10 % de ganancia.

## KV fp8 (descartado)

`IAMULE_KV_DTYPE=fp8` se probó y se retiró en la issue #31. En esta RTX 3060 Ti
(Ampere, sm_86) candle no tiene el kernel de conversión desde/hacia e4m3 y la
sonda fallaba con `CUDA_ERROR_NOT_FOUND`, así que nunca hubo medida. Motivos
completos en `docs/2026-11-28-velocidad-gpu-informe.md`, sección «KV fp8:
probado y descartado».

## Backend `llama.cpp` del 29-nov (perfil comparativo, no integrado como ruta por defecto)

El experimento de `crates/iamule/src/llama.rs` permite medir el mismo GGUF y el
mismo bucle del bench con `llama.dll` b12835. No cambia candle: se activa con
`IAMULE_ENGINE=llama`. Todas las cifras son del comando canónico de 48 tokens y
3 pasadas, salvo que se indique lo contrario.

| Prueba | Resultado (tok/s) | Decisión |
| --- | ---: | --- |
| Primer backend, argmax manual en Rust sobre los logits | 119,50 ± 0,02 | base del backend |
| Sólo calcular logits de las filas que se leen | 119,64 ± 0,29 vs 119,61 ± 0,29 | sin ganancia; se conserva porque es más barato |
| Cadena greedy en el host (`llama_sampler_sample`) | 114,64 ± 0,22 | revertido |
| Cadena greedy como sampler del contexto (argmax en el grafo CUDA) | 119,82 ± 0,39 | conservado: ~+0,3 tok/s |
| `llama_batch_ext` + `llama_process` en vez de `llama_batch_get_one` + `llama_decode` | 119,56 ± 0,11 vs 119,64 ± 0,29 | sin ganancia; revertido |
| `n_threads` 1 / 6 / 12 | 119,69 / 119,61 / 119,67 | sin ganancia; se deja el default |
| `n_batch`/`n_ubatch` 128/128 frente a 2048/512 | 119,55 vs 119,61 | sin ganancia |
| `n_ctx` 54 / 512 / 1024 | 119,20 / 119,16 / 119,37 (argmax manual) | se elige 54 por VRAM |
| `n_gpu_layers` 99 + defaults frente a -1 con overrides | 120,18 vs 119,82 | se conservan los defaults |
| Configuración final (`n_ctx` solicitado 54 —llama.cpp lo alinea a 256—, sampler en grafo, defaults) | **120,17 ± 0,06** (5 pasadas) | experimento documentado |
| Lookup 4 con este backend | 119,55 lookup vs 119,59 simple, 0 % aceptado | mismo texto |

VRAM pico del backend final: **3100 MiB** (256 muestras de `nvidia-smi` cada
100 ms), frente a 3649 MiB de candle en la misma GPU. El buffer de cómputo del
contexto bajó de 317,8 MiB (`n_ctx=1024`) a 65,3 MiB (`n_ctx=54`) al añadir el
sampler en grafo; los pesos ocupan ~2376 MiB.

Ninguno de estos ajustes alcanza numéricamente los 121,65 tok/s exigidos: el
mejor resultado canónico es 120,17 ± 0,06 (después de igualar la tabla, 119,96
± 0,39). La referencia `llama-bench` remeasure en la misma sesión dio 121,12 ±
0,48, así que la diferencia está dentro del ruido de la referencia. El usuario
aceptó la PR con esta cifra como «muy parecida a la de llama.cpp»; queda como
**desviación aceptada**, no como umbral alcanzado. El comando de medición no se
cambió.
