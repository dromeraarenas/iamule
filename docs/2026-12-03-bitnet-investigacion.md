# BitNet (bitnet.cpp): investigación para IAMule (issue #34, 3-dic-2026)

Todo lo descargado, compilado y medido vive fuera del repo, en `%TEMP%\iamule-i34\` (zips, clon de bitnet.cpp, scripts de medida en `scripts\`, logs en `logs\`). No se ha cambiado código del repo. Cada cifra va marcada **(citada)** si sale de una fuente externa o **(medida aquí)** con su log.

## Resumen y recomendación

**Descartado por ahora: no se abre ninguna issue de soporte BitNet.** Motivos, en orden de peso:

1. **No sirve para los modelos actuales.** I2_S/TL1/TL2 son formatos de pesos ternarios entrenados como ternarios (QAT). El cuantizador de bitnet.cpp no convierte un Qwen3 (ni su Q4_K_M) a ternario sin destruirlo, y `llama.dll` b12835 no carga ni un GGUF I2_S (error medido, pregunta 1).
2. **La ganancia medida aquí es modesta y no cumple la regla fijada de antemano.** BitNet 2B I2_S da 30,66 tok/s frente a 20,89 de Qwen3-1.7B Q8_0 en b12835 (1,47×, regla: ≥ 2×) y su pico de RAM es el 66 % (regla: ≤ 50 %). Falla las tres condiciones (pregunta 2).
3. **El ternario más grande oficial es de 2,4B** y es solo inglés: no encaja en la escalera GLM → Qwen3-14B → Qwen3-4B de la #21 ni cubre el español.
4. **Integrarlo es caro y no encaja con la red.** Un fork de llama.cpp no ejecuta rangos de capas ni estados ocultos (el motivo por el que IAMule usa candle); compilarlo en Windows exigió un parche local, y las ideas de kernel (tablas de consulta) cambian bits de salida (pregunta 3 y 4).
5. **El kernel de GPU de BitNet no aplica a Q4_K_M** y no es medible en este PC (pregunta 5).

Línea base de GPU de hoy (constancia Vulkan y A/B, requisito de esta issue): **ni `llama-bench` Vulkan (118,43) ni CUDA (118,59) igualan hoy 121,65 tok/s**; los dos motores quedan a −2,6 % y −2,5 %, empatados entre sí. La referencia no se baja ni se redefine.

## Entorno y modelos comprobados

- CPU AMD Ryzen 5 5600X (6 núcleos, 12 hilos, AVX2), 15 GB de RAM, NVIDIA GeForce RTX 3060 Ti 8 GiB, controlador 621.40 (`logs\env.txt`).
- Carpeta de modelos: `D:\apps\iamule\models`. El enlace `models` del worktree resuelve (`Test-Path` = True); `../../models` desde el worktree **no resuelve**: se usaron rutas absolutas. No faltaba ningún modelo.
- SHA-256 verificados (`logs\models.txt`):

| GGUF | Bytes | SHA-256 |
|---|---|---|
| `Qwen3-4B-Q4_K_M.gguf` | 2 497 280 256 | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` |
| `Qwen3-0.6B-Q8_0.gguf` | 639 446 688 | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| `Qwen3-30B-A3B-first4.gguf` | 2 050 612 256 | `9ca60d36082ece01e040455a310b03b50820db584b1db57b7d316b2e351032c7` |
| `Qwen3-30B-A3B-Q4_K_M.gguf` | 18 556 685 824 | `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5` |
| `GLM-4.7-Flash-first4.gguf` (recorte local para `glm_first4_matches_llama_cpp`; sin manifiesto) | 1 746 646 624 | `fd1dba5b138821b813519ab15417c4e276a6c26ba784448d25293de5487f2014` (calculado al revisar) |

Los GGUF descargados solo para medir (BitNet 2B I2_S y Qwen3-1.7B Q8_0) llevan URL, bytes y SHA-256 en la sección «Fuentes».

- Tests reales, rutas absolutas y `-- --ignored --test-threads=1` (`logs\real-*.log`), con `IAMULE_GGML_DIR=%TEMP%\iamule-i34\pkg`:

| Comando (filtro) | Modelo | Resultado |
|---|---|---|
| `ggml::` | `IAMULE_TEST_MODEL=…\Qwen3-4B-Q4_K_M.gguf` | 3 pasan (`loads_a_device_with_memory`, `truncating_the_kv_cache_rejects_offsets_beyond_it`, `rewinding_speculation_gives_the_same_hidden_states`) |
| `stage::` | `IAMULE_TEST_MODEL=…\Qwen3-0.6B-Q8_0.gguf` | 9 pasan, 1 falla: `glm_first4_matches_llama_cpp` pide `GLM-4.7-Flash-first4.gguf` en `IAMULE_TEST_MODEL` (su `#[ignore]` lo dice); no es un fallo del código |
| `glm_first4_matches_llama_cpp` | `IAMULE_TEST_MODEL=…\GLM-4.7-Flash-first4.gguf` | pasa |
| `moe::` | `IAMULE_TEST_MOE=…\Qwen3-30B-A3B-first4.gguf` | 4 pasan |
| `the_moe_model_has_48_layers_of_128_experts` | `IAMULE_TEST_MOE_FULL=…\Qwen3-30B-A3B-Q4_K_M.gguf` | pasa |

  Con el binario sin `--features cuda` no se ejecutó nada que exigiera NVIDIA: no hubo ningún test «no ejecutable». Las puertas `cargo test/clippy/fmt` se repiten aparte (esta rama no toca código).

## 1. ¿Sirve para los modelos actuales (Q4_K_M)?

**No.** (Fuentes: bitnet.cpp `0b341e582afbf9e1011f24744b554c96a3477eb5` y su submódulo `3rdparty/llama.cpp` `390c307752ab78fd8189f359d6954c9ba1be74af`, rama `release-bitnet-embedding-0.6b-270m`, leídos el 3-dic-2026.)

| Formato | Qué es | Dónde se ve |
|---|---|---|
| I2_S (`GGML_TYPE_I2_S = 36`) | 2 bits/peso, bloques de 128 valores {-1,0,+1} y un `f32` de escala por tensor | `src/ggml-bitnet-mad.cpp:12,51-95`, `ggml.h:426` del fork |
| TL1 / TL2 (`GGML_TYPE_TL2 = 42`) | índices de grupos de pesos ternarios para tablas de consulta (TL1 solo ARM, TL2 solo x86) | `ggml.h:433`; `setup_env.py:67-70` (`"arm64": ["i2_s","tl1"], "x86_64": ["i2_s","tl2"]`) |
| Cualquier otro (Q4_K_M, Q6_K, Q8_0, F16) | sin ruta de conversión a ternario | `setup_env.py` solo llama a `convert-hf-to-gguf-bitnet.py` con `--outtype i2_s/tl1/tl2` |

- El `usage` del README (`README.md:279-293`) lista `-q {i2_s,tl1}`, pero el código para x86 admite `i2_s` y `tl2`: el README está desfasado.
- El cuantizador I2_S **no es una cuantización de calidad**: `quantize_i2_s` fija un solo `scale = max|w|` y reduce cada peso a su signo (o 0 si |w| < 1e-6) (`src/ggml-bitnet-mad.cpp:51-95`); el conversor de Python (`utils/convert-hf-to-gguf-bitnet.py:666-705`) toma el primer valor no nulo como escala. Solo es correcto si los pesos de entrada ya son ternarios (modelos con `weight_scale`, línea 1085 y siguientes).
- **Lo que no se puede convertir:** cualquier GGUF de pesos no ternarios (Q4_K_M, Q6_K, Q8_0, F16) y cualquier modelo entrenado en precisión completa, como Qwen3. Redondear a {-1,0,+1} un modelo no entrenado así lo destruye. *Inferencia propia (ninguna fuente del repo lo dice literalmente):* BitNet b1.58 se entrena con cuantización en el entrenamiento y los pesos ternarios son parte del modelo; el propio conversor trata el signo como «peso».
- Medida (`logs\cpu-lb-on-i2s-t6.log`, medida aquí): `llama-bench` **b12835** con el GGUF I2_S oficial no lo carga: `tensor 'blk.0.ffn_down.weight' of type 36 (TYPE_IQ4_NL_4_4 REMOVED …) … failed to read tensor info`. El tipo 36 de BitNet colisiona con un tipo retirado de llama.cpp oficial: **el `llama.dll` que usamos no sirve para modelos BitNet.**
- Medida (`logs\cpu-bitnetfork-q3-4b-t6.log`): el fork **sí carga** nuestro `Qwen3-4B-Q4_K_M.gguf` (soporta `qwen3`, `llama-arch.cpp:36`) y da `tg48` = 16,57 ± 0,20 frente a 14,03 ± 1,26 de b12835 en la misma CPU (+18 %). **No es una aceleración BitNet:** los kernels I2_S/TL solo actúan sobre tensores ternarios y aquí no hay ninguno. Hipótesis no verificada: la diferencia viene del motor (otra base de llama.cpp, clang sin OpenMP frente al binario oficial); no se ha investigado más. Ojo: la base b12835 a 6 hilos tiene ±1,26; con 12 hilos da 14,10 ± 0,15 y la diferencia sigue siendo ~+17 %.

## 2. ¿Merece la pena soportar modelos de 1,58 bits?

**No por ahora.** Regla fijada antes de medir: se abre issue solo si BitNet 2B da ≥ 2× los tok/s del comparador de tamaño parecido **y** su pico de RAM es ≤ 50 % **y** hay un modelo ternario útil para un caso de la #21. Resultado: 1,47× (falla), 66 % de RAM (falla), modelo útil: no (falla).

| Modelo (motor) | Parámetros | Bits/peso (disco) | Disco | Calidad publicada (citada) | Contexto / idioma | Licencia |
|---|---|---|---|---|---|---|
| `microsoft/bitnet-b1.58-2B-4T` (bitnet.cpp) | 2,4 B | 3,94 (medida: 1 187 801 280 B × 8 / 2,4 B; incluye embedding) | 1,19 GB | media de benchmarks 54,19 frente a 55,23 de Qwen2.5-1.5B (ficha HF, 3-dic-2026) | 4096 / «English» | MIT |
| Falcon3-1B/3B/7B/10B-Instruct-1.58bit | 1–10 B | no medido | no medido | no leídos | no leído | `other` (licencia de TII) |
| Falcon-E-1B/3B-Instruct | 1–3 B | no medido | no medido | no leídos | no leído | `other` |
| Qwen3-1.7B Q8_0 (b12835) | 1,72 B | 8,53 | 1,83 GB | — | 40 960 / multilingüe | Apache-2.0 |
| Qwen3-4B Q4_K_M (b12835) | 4,02 B | 4,97 | 2,50 GB | — | 40 960 / multilingüe | Apache-2.0 |

Solo se descargó y midió el modelo de 2B; el resto de la tabla del README se cita por parámetros y licencia (API de Hugging Face, 3-dic-2026), sin medirlo.

**Relación con la #21** (leído de `docs/2026-11-30-issue-21-modelos-abertidos.md` en la rama de la #21, sin tocarlo): la #21 trabaja con modelos grandes (GLM-4.5-Air, GLM-4.7-Flash, MoE de 128 expertos y reparto por piezas). El mayor ternario oficial (2,4B, solo inglés, 4096 de contexto) no sustituye a nada de esa escalera; como máximo sería un peldaño inferior o un borrador, y ya hay borrador (Qwen3-0.6B-Q8_0).

## 3. Ideas reutilizables (kernels de CPU y reparto por piezas)

**Ninguna aplicable hoy sin cambiar bits de salida.**

- **I2_S** (`src/ggml-bitnet-mad.cpp:203-243`): los 2 bits se desempaquetan con `srli`/`and 0x03` y se multiplican por activaciones `int8` con `_mm256_maddubs_epi16` (AVX2). Es un `vec_dot` de pesos de 2 bits contra `Q8`: nada que no haga ya el `vec_dot` de Q4_K de candle con otro ancho de peso.
- **TL1/TL2** (`utils/codegen_tl2.py:171,248,324`, `_mm256_shuffle_epi8`): tablas de consulta por `pshufb`. Esto depende de que el peso tenga 3 valores (*inferencia propia:* con 3 pesos ternarios hay 3³ = 27 combinaciones, que caben en una tabla de 16 + signo; con pesos de 4 bits el índice por grupo explota). Lo que ya está descartado (issue #3; `HANDOFF.md`) y sigue descartado: tabla `q8s` de Q6_K, tile Q4_K de 2 368 B con acumulación i16, `dot4` en atención, fusión Q8_1+MMVQ en GPU, MMVQ Q4_K ya al 86–89 % del ancho de banda de DRAM.
- **Candidata sobre el papel, no implementada: LUT de 4 bits al estilo T-MAC** (`microsoft/T-MAC`, README, 3-dic-2026: «W4A16 from GPTQ/gguf», 4~5× sobre llama.cpp para 2 bits, 3B BitNet en Surface Laptop 7; **citada**). Qué cambiaría: un `vec_dot` nuevo en `vendor/candle-core/src/quantized/` con repack de pesos y activaciones cuantizadas distinto del actual → **cambia los bits de salida** y rompería los hashes dorados y la comparación bit a bit en CPU. Estimación propia (no medida): la CPU de 4B Q4_K_M da 10,64 tok/s en IAMule y 14 en b12835, es decir ~26–35 GB/s de pesos, cerca del ancho de banda de memoria de un DDR4 doble canal, así que un LUT que ahorra cómputo y no tráfico daría poco. No merece issue sin una medida previa de cuánto del tiempo de CPU es cómputo.
- **Pesos por piezas:** ahorro de tráfico/RAM de I2_S (3,94 bits/peso frente a 4,97 de Q4_K_M) es propio de un modelo ternario; no es una técnica aplicable a las piezas actuales.

## 4. Integración posible, coste y licencia

**Tres opciones; ninguna compensa hoy.**

1. **Backend tipo `llama.dll` con el fork de BitNet.** El fork ofrece los 18 símbolos de la API que usa `crates/iamule/src/llama.rs` (`llama_model_load_from_file`, `llama_init_from_model`, `llama_sampler_chain_init`, `ggml_backend_load`, … comprobados con `git grep` sobre `include/llama.h` y `ggml/include`; el único «faltante» de la comprobación, `llama_path`, es un identificador propio de `llama.rs`). Pero: (a) su tipo 36 choca con el de llama.cpp oficial, así que no puede convivir con el `llama.dll` b12835 en el mismo proceso; (b) el fork es de julio de 2026 (último commit 2026-07-15, 9 918 commits, historial hasta 2023), no una base antigua, pero no tiene tag `bNNNN` comparable a `b12835`; (c) un fork de llama.cpp no ejecuta rangos de capas ni estados ocultos: solo serviría para un modelo entero en local, no para la red.
2. **Kernels ternarios dentro de candle.** Habría que escribir el lector del tipo I2_S, `BitLinear` con activaciones int8 y un kernel AVX2 ternario en `vendor/candle-core`, y cambiaría bits y versión de red. Sin un modelo ternario útil (pregunta 2), no hay para qué.
3. **No hacer nada.** Recomendada.

**Coste de toolchain medido aquí** (`logs\bitnet-build*.log`): no hay `clang`, `cmake` ni componente ClangCL de VS 2022. Vía portable: LLVM 23.1.7 oficial (SHA-256 verificado) + `cmake`/`ninja` por `pip` en un venv, entorno de las Build Tools 2019. Tres intentos: (1) DLLs: `undefined symbol: quantize_i2_s` (el kernel vive en `src/` y no se enlaza a `ggml-base.dll`) → `-DBUILD_SHARED_LIBS=OFF`; (2) `common/` no compila con la STL de MSVC 14.29 (`reinterpret_cast … casts away qualifiers` en `jinja/value.h:720`) → parche local de una línea en la copia descargada, `target<func_hptr>()` → `target<func_hptr*>()` (`logs\bitnet-local-patch.diff`); (3) `undefined symbol: __kmpc_dispatch_deinit` → `-DGGML_OPENMP=OFF`. Resultado: `llama-bench.exe`, `llama-cli.exe` y el resto compilados; se ejecutó solo el código compilado de ese clon (Python solo para leer/descargar). Esto es un coste de integración real: `setup_env.py` no funciona en este PC sin instalar ClangCL.

**Licencia:** BitNet es MIT (`LICENSE`: «MIT License, Copyright (c) Microsoft Corporation») y el fork de llama.cpp, MIT («The ggml authors»); compatibles. La ficha del modelo 2B es MIT; los Falcon y Falcon-E son `other` (TII).

## 5. GPU

**No aporta nada a Qwen3-4B-Q4_K_M.** `gpu/README.md` (citado): kernel CUDA propio W2A8 (pesos de 2 bits, activaciones de 8, `__dp4a`: `gpu/bitnet_kernels/bitnet_kernels.h:71`), pensado solo para BitNet-b1.58-2B-4T; parte de safetensors bf16 convertidos a un checkpoint propio (**no GGUF**), con `torch`/`xformers` y `compile.sh` (`nvcc … -fPIC --shared … -o libbitnet.so`, `compute_80`, es decir Linux y A100). Sus cifras publicadas (**citadas**, A100, µs por GEMV frente a BF16, p. ej. 18,75 µs frente a 59,51 µs en 13 824×2 560) no son tok/s ni son comparables con nuestra RTX 3060 Ti.

**No se ha podido medir en este PC:** requiere Linux con CUDA Toolkit; aquí no hay WSL de usuario (solo `docker-desktop` y `docker-desktop-data`, paradas) y Docker Desktop no está en marcha (`docker info`: el cliente responde, el demonio no). No se arranca Docker ni se instala una distro en el PC del usuario. **Prueba pendiente:** en un Linux con una GPU NVIDIA: `cd gpu/bitnet_kernels && bash compile.sh`, `python test.py`, y el flujo `convert_safetensors.py` → `convert_checkpoint.py` → `generate.py` de `gpu/README.md` con 6 tokens de entrada y 48 de salida.

Comparación con nuestra línea base: el cuello de botella medido en GPU con Q4_K_M es el ancho de banda de memoria del MMVQ (86–89 % de DRAM) y el coste de lanzar kernels en candle, no la falta de un kernel ternario.

## Medidas en este PC

### CPU y memoria

6 hilos (núcleos físicos) y, como segunda serie, 12; `-p 6 -n 48 -r 3`; se lee `tg48`. Tanda definitiva con el PC en reposo de cargas propias (`logs\cpu-*.log`; la primera tanda, con otras issues compilando, está en `logs\cpu-tanda1\` y dio cifras ruidosas, p. ej. 7,85 ± 4,34 para el 4B). Comandos en cada log. Pico de RAM = `PeakWorkingSet64` (MiB).

| Motor | Modelo | Parámetros | Bits/peso | Hilos | Métrica | tok/s ± desv. | Pico RAM (MiB) | Disco |
|---|---|---|---|---|---|---|---|---|
| bitnet.cpp (fork, I2_S) | BitNet b1.58 2B-4T | 2,4 B | 3,94 | 6 | `tg48` | **30,66 ± 0,95** | 1 218 | 1,19 GB |
| bitnet.cpp (fork, I2_S) | BitNet b1.58 2B-4T | 2,4 B | 3,94 | 12 | `tg48` | 16,70 ± 1,93 | 1 218 | 1,19 GB |
| llama.cpp b12835 | Qwen3-1.7B Q8_0 | 1,72 B | 8,53 | 6 | `tg48` | 20,89 ± 0,78 | 1 848 | 1,83 GB |
| llama.cpp b12835 | Qwen3-1.7B Q8_0 | 1,72 B | 8,53 | 12 | `tg48` | 19,40 ± 0,30 | 1 848 | 1,83 GB |
| llama.cpp b12835 | Qwen3-0.6B Q8_0 | 0,6 B | 8,53 | 6 | `tg48` | 55,91 ± 1,95 | 709 | 0,64 GB |
| llama.cpp b12835 | Qwen3-0.6B Q8_0 | 0,6 B | 8,53 | 12 | `tg48` | 45,35 ± 2,73 | 709 | 0,64 GB |
| llama.cpp b12835 | Qwen3-4B Q4_K_M | 4,02 B | 4,97 | 6 | `tg48` | 14,03 ± 1,26 | 4 173 | 2,50 GB |
| llama.cpp b12835 | Qwen3-4B Q4_K_M | 4,02 B | 4,97 | 12 | `tg48` | 14,10 ± 0,15 | 4 174 | 2,50 GB |
| bitnet.cpp (fork) | Qwen3-4B Q4_K_M | 4,02 B | 4,97 | 6 | `tg48` | 16,57 ± 0,20 | 4 160 | 2,50 GB |
| bitnet.cpp (fork) | Qwen3-1.7B Q8_0 | 1,72 B | 8,53 | 6 | `tg48` | 21,43 ± 0,85 | 1 835 | 1,83 GB |
| IAMule CPU (`IAMULE_DEVICE=cpu`, candle) | Qwen3-4B Q4_K_M | 4,02 B | 4,97 | 12 (por defecto) | `plain tok/s` de `iamule bench` (incluye prefill, cabeza y embedding; **no** es `tg48`) | 10,28 ± 0,14 | 5 816 | 2,50 GB |

Derivados:

- Ganancia de modelo **más** kernel: 30,66 / 20,89 = **1,47×**; frente al 4B, 30,66 / 14,03 = 2,19× (*mezcla modelos de tamaño distinto: no es el kernel*).
- Solo motor, mismos GGUF no ternarios (el kernel I2_S no interviene): el fork da 16,57 / 14,03 = +18 % (4B Q4_K_M) y 21,43 / 20,89 = 1,03× (1,7B Q8_0). Parte del 1,47× puede ser motor: **no se puede atribuir por entero al kernel ternario**.
- RAM: 1 218 / 1 848 = 66 %. Bytes por peso: I2_S 3,94 bits frente a 4,97 de Q4_K_M (el embedding F16/Q6_K infla la cifra del ternario).
- BitNet con 12 hilos va peor que con 6 (16,70 frente a 30,66): hay SMT que no ayuda al kernel.
- Contraste de IAMule con la cifra de la issue #7 (10,64 ± 0,19 el 29-nov, `docs/2026-11-29-vulkan-medidas.md`): 10,28 ± 0,14 hoy.
- Calidad cualitativa (`logs\calidad.txt`, `-n 96 --temp 0`, `-no-cnv`, sin plantilla de chat, solo orientativo): BitNet 2B entra en bucles de repetición en los tres prompts y no responde en español («The cielo is azul»); Qwen3-1.7B Q8_0 responde coherente y en español. No es una conclusión de calidad (el modelo es de instrucciones y se usó sin plantilla); esa sale de las tablas publicadas.

### Línea base de GPU: constancia Vulkan y A/B Vulkan / CUDA

- **Zip oficial `llama-b12835-bin-win-vulkan-x64.zip`** (`logs\vk-zip.txt`), verificado **antes** de extraer: 39 357 347 bytes y SHA-256 `f6ed9c1f7ad2595047291fd71b895ce0a23103a0f24c4780ddfb2a31269139ec`, iguales al `digest` del asset en la API de la release b12835. También verificados contra su `digest`: `llama-b12835-bin-win-cuda-12.4-x64.zip`, `cudart-llama-bin-win-cuda-12.4-x64.zip` y `llama-b12835-bin-win-cpu-x64.zip`.
- **`ggml-vulkan.dll`**: 45 309 440 bytes, SHA-256 `d383f47c586562b01c1bb9a9e641b424a708a06a8b419b1492cafa9afdde6cef` (el fijado en `crates/iamule/src/backends.rs`). **9 exportaciones `ggml_backend_*`** (`logs\vk-exports.txt`, script propio `pe_exports.py`; `dumpbin` no está en el PATH; se usó la alternativa `pe_exports.py`): `ggml_backend_init`, `ggml_backend_is_vk`, `ggml_backend_vk_buffer_type`, `ggml_backend_vk_get_device_count`, `ggml_backend_vk_get_device_description`, `ggml_backend_vk_get_device_memory`, `ggml_backend_vk_host_buffer_type`, `ggml_backend_vk_init`, `ggml_backend_vk_reg`. Coincide con lo esperado.
- **V3, `IAMULE_DEVICE=vulkan`** (`logs\v3.log`, `RUST_LOG=info,iamule_model::ggml=debug`): `computing layers 0..36 on Vulkan (NVIDIA GeForce RTX 3060 Ti): 1296 graph nodes, 1296 on the GPU, 0 on the CPU` (target); `computing layers 0..28 … 1008 graph nodes, 1008 on the GPU, 0 on the CPU` (borrador); cabecera `Vulkan on NVIDIA GeForce RTX 3060 Ti`; **0** líneas `computing on the CPU`, **0** `runs on ggml's … backend`; `same output` = `yes, yes`. No cae a CPU.
- **V4, A/B** en la RTX 3060 Ti, Qwen3-4B-Q4_K_M. Cinco pasadas alternadas (orden invertido en las pares) de cuatro medidas, 20 medidas con código de salida 0, comprobando solo al empezar cada pasada que no hubiera compilaciones propias en curso (los procesos de otras issues no se vigilaron entre medidas) (`logs\ab-*.log`, picos de VRAM de `nvidia-smi -lms 200` en `ab-*.vram`; resumen con `scripts\summ.py`). Error típico de la media = desv./√5.

| Medida | Métrica | P1–P5 | Media ± desv. (err. típico) | Δ vs 121,65 | Pico VRAM | ¿Iguala 121,65? |
|---|---|---|---|---|---|---|
| `llama-bench` b12835 Vulkan | `tg48` | 119,14 · 118,62 · 118,51 · 117,88 · 118,00 | 118,43 ± 0,51 (0,23) | −3,22 (−2,6 %) | 3 530 MiB | **No** |
| `llama-bench` b12835 CUDA 12.4 | `tg48` | 118,71 · 118,64 · 118,35 · 118,70 · 118,56 | 118,59 ± 0,15 (0,07) | −3,06 (−2,5 %) | 3 658 MiB | **No** |
| `iamule bench` Vulkan (ggml del tronco) | `plain tok/s`, fila 0 ms (otra métrica: incluye prefill; no compite con el umbral) | 40,90 · 41,35 · 42,55 · 39,68 · 39,77 | 40,85 ± 1,19 (0,53) | — | 3 717 MiB | No aplica |
| `iamule bench` CUDA (candle, `target-cuda`) | `plain tok/s`, fila 0 ms (ídem) | 51,66 · 57,87 · 56,77 · 57,20 · 52,12 | 55,12 ± 2,98 (1,33) | — | 4 729 MiB | No aplica |

  Lectura: los dos `llama-bench` están empatados entre sí (diferencia 0,16 tok/s, menor que el error típico combinado ≈ 0,24: empate) y a unos 3 tok/s de la referencia. Hay un hueco real de ~2,5 % que no es ruido (err. típico 0,07–0,23), y afecta por igual a Vulkan y a CUDA: hipótesis, sin medir: estado de la máquina hoy (controlador 621.40 frente al de las medidas de noviembre, que no consta; reloj; procesos de otras issues entre medidas), no una diferencia de backend. Las cifras anteriores (121,65 ± 0,93; 120,81 ± 0,58; 120,85 ± 0,49; 122,01 ± 0,18; 119,30 ± 3,98) están en `docs/2026-11-28-velocidad-gpu-informe.md` y `docs/2026-11-29-vulkan-medidas.md`. **La referencia de 121,65 no se baja.**
- **Tanda descartada (conservada en `logs\tanda1\`):** una primera tanda dio `iamule bench` «CUDA» a 8–10 tok/s: el binario `target-cuda` calculaba en CPU porque faltaba la carpeta `target-cuda\release\cuda\` con cuBLAS (`WARN iamule::cuda_libs: without the CUDA libraries; computing on the CPU`). Se copió esa carpeta desde `target-cuda\release\cuda\` de otro worktree, un bench suelto confirmó `Cuda(CudaDevice(DeviceId(1)))` a ~55 tok/s y se repitió la tanda completa (la de arriba). En esa primera tanda `llama-bench` dio además 103,57 ± 10,03 (Vulkan) y 114,09 ± 2,15 (CUDA) en la pasada 1, coincidiendo con el hash de 20 GB de modelos leyendo disco.

### Lo que no se puede verificar aquí

- **AMD/Intel no se puede verificar en este PC:** solo hay una NVIDIA RTX 3060 Ti; todo lo de Vulkan se midió forzando `IAMULE_DEVICE=vulkan` sobre el controlador de NVIDIA. **Pruebas pendientes en otro entorno** (portátil Ryzen 7 5700U con Radeon integrada o PC de un compañero): (1) detección automática sin variable con `iamule.exe bench --model-id qwen3-4b -y` → Vulkan, 1296/1296 y 1008/1008 nodos en GPU con el nombre de la gráfica AMD/Intel; (2) mismo texto que con `IAMULE_DEVICE=cpu`; (3) tok/s frente a CPU en esa máquina; (4) memoria de una integrada; (5) mensajes sin VC++ Redistributable y sin `vulkan-1.dll`.
- Kernel de GPU de BitNet: ver pregunta 5.
- ARM (TL1, NEON) y AVX-512: la CPU es un 5600X (AVX2, sin AVX-512); TL2 no se midió (el modelo oficial usa I2_S en x86).
- Las cifras de 2,37×–6,17× y 55–82 % de energía del README de BitNet (**citadas**, A100/CPUs del informe técnico `arxiv.org/abs/2410.16144`) no se han reproducido aquí.

## Recomendación: issues de seguimiento o descarte

Descartado (motivos: ver Resumen). Reabrir solo si aparece (1) un modelo ternario multilingüe de ≥ 4B con calidad de Qwen3-4B, **y** (2) una medida que supere la regla (≥ 2×, RAM ≤ 50 %) frente al comparador de tamaño parecido.

Observaciones sin issue propuesta (no son de BitNet): el A/B de GPU de hoy queda un 2,5 % por debajo de 121,65 en **los dos** backends; antes de dar por válida una comparación de velocidad futura, repetirla con el PC y los controladores en el mismo estado.

## Para `HANDOFF.md`

> **Issue #34 (BitNet, 3-dic-2026): descartado.** `docs/2026-12-03-bitnet-investigacion.md`. I2_S/TL1/TL2 solo sirven para modelos ternarios entrenados como tales; el `llama.dll` b12835 no carga I2_S (tipo 36 colisiona); el fork de BitNet carga Qwen3-4B Q4_K_M pero sin kernels BitNet. BitNet 2B en el 5600X: 30,66 tok/s (`tg48`, 6 hilos) frente a 20,89 de Qwen3-1.7B Q8_0 (1,47×, RAM 66 %): no cumple la regla ≥ 2× y ≤ 50 %. Constancia Vulkan: zip b12835 verificado, 9 exportaciones, 1296/1296 y 1008/1008 nodos en GPU. A/B de hoy: `llama-bench` Vulkan 118,43 y CUDA 118,59 tok/s (−2,6 %/−2,5 % vs 121,65, no iguala); `iamule bench` Vulkan 40,85 y CUDA 55,12 (otra métrica). Pendiente: AMD/Intel en otro PC.

(`HANDOFF.md` no se ha editado en esta rama: lo tocaba la issue #21; este párrafo queda listo para quien fusione.)

## Fuentes

- BitNet: `https://github.com/microsoft/BitNet` commit `0b341e582afbf9e1011f24744b554c96a3477eb5`; fork `https://github.com/isHuangXin/llama.cpp` commit `390c307752ab78fd8189f359d6954c9ba1be74af` (rama `release-bitnet-embedding-0.6b-270m`), leídos el 3-dic-2026.
- Modelo: `https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf` (`ggml-model-i2_s.gguf`, 1 187 801 280 B, SHA-256 `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`, verificado) y ficha `microsoft/bitnet-b1.58-2B-4T`.
- Comparador: `https://huggingface.co/Qwen/Qwen3-1.7B-GGUF` (`Qwen3-1.7B-Q8_0.gguf`, 1 834 426 016 B, SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`, verificado; no hay Q4_K_M en ese repo).
- llama.cpp `b12835`: `https://github.com/ggml-org/llama.cpp/releases/tag/b12835` (zips Vulkan, CUDA 12.4, cudart y CPU).
- LLVM `23.1.7` (`clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.xz`, SHA-256 `3e54d03209f260e806a303304766ce1c8451b931f846fbfb94938416c632eac0`).
- T-MAC: `https://github.com/microsoft/T-MAC` (README, 3-dic-2026); informe técnico de BitNet `https://arxiv.org/abs/2410.16144`.
- Documentos propios: `HANDOFF.md`, `docs/2026-11-28-velocidad-gpu-informe.md`, `docs/2026-11-28-gpu-perfil.md`, `docs/2026-11-29-vulkan-medidas.md`, `docs/2026-11-29-issue-7-vulkan.md`; #21: `docs/2026-11-30-issue-21-modelos-abertidos.md` (rama de la #21).
- Logs y scripts (fuera del repo): `%TEMP%\iamule-i34\logs\` y `%TEMP%\iamule-i34\scripts\`.
