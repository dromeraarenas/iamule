# Motores de inferencia: el más rápido para cada modelo (issue #198)

Investigación y medidas en un solo PC. No cambia código. Rutas: `<descargas>` es la carpeta de artefactos descargados y `<scratch>` la de salidas crudas, ambas fuera del repositorio.

## Equipo y método

- RTX 3060 Ti (8 GB), controlador 621.47, 15 GB de RAM, Windows 11. Modelos en SSD salvo los que se indican en el disco USB.
- llama.cpp, ik_llama.cpp: `llama-bench -m <gguf> -p 512 -n 48 -r 3 -ngl <N>`; `pp512` es prellenado y `tg48` generación (tok/s, media ± desviación).
- IAMule: `iamule bench --model <gguf> --stages 1 --rtt-ms 0`; se apunta la columna *plain* (generación de la conversación, 48 tokens, 3 pasadas) de los tres prompts. No imprime prellenado. Las dos herramientas no miden exactamente lo mismo: `tg48` es solo decodificación; *plain* incluye el coste del pipeline de IAMule.
- Cada medida espera a tener la GPU libre (menos de 1,5 GB ocupados). Se descartaron y repitieron las tomadas con otro proceso usando la GPU. La VRAM pico es la de `nvidia-smi` muestreada cada 0,4 s (incluye el escritorio, unos 0,2-0,5 GB).

## Qué es Strata

- Proyecto [Niko1221/Strata](https://github.com/Niko1221/Strata), licencia [MIT](https://github.com/Niko1221/Strata/blob/v0.2.37/LICENSE), C++. No es el proyecto del mismo nombre [ro99/strata](https://github.com/ro99/strata) (Apache-2.0, otro motor de MoE, pequeño).
- Versión mirada: [v0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37) (21-dic), motor `strata-q4-lite` 0.1.89 (commit `eeafb7efee3c`).
- Plataformas: Windows y Linux con NVIDIA (CUDA 12 o 13), AMD (HIP), Intel Arc (Linux), Apple (Metal). CUDA 13 pide controlador 580 o posterior ([INSTALL](https://github.com/Niko1221/Strata/blob/v0.2.37/docs/INSTALL.md)).
- Qué es: un motor propio para **MoE grandes que no caben en la VRAM**, con expertos repartidos entre VRAM, RAM y SSD y redactor MTP. No es un motor de uso general: admite familias concretas (Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Qwen4-35B-A3B, Inkling 2 Mini, Hy4-Flash, Ling 3.2 Air, NemoChonk), en GGUF de determinadas cuantizaciones o en su formato `.strata` ([README](https://github.com/Niko1221/Strata/blob/v0.2.37/README.md), [MODELS](https://github.com/Niko1221/Strata/blob/v0.2.37/docs/MODELS.md)).
- Requisitos: según la familia; los paquetes de Qwen4 arrancan con 6 GB de gráfica; Qwen3.6-35B planifica 32 GB de RAM para su cuantización más pequeña publicada (UD-Q4_K_XL, 22,9 GB) ([MODELS](https://github.com/Niko1221/Strata/blob/v0.2.37/docs/MODELS.md)).
- Integración: se reparte como ejecutable (`strata.exe`, servidor y línea de órdenes). No publica biblioteca ni API C. Reparte capas entre varias GPU de una máquina ([MULTI_GPU](https://github.com/Niko1221/Strata/blob/v0.2.37/docs/MULTI_GPU.md)), no ejecuta un tramo de capas con estado oculto de entrada y salida.
- «A veces es más rápido»: cifras publicadas por el autor, en una RTX 3060 de 12 GB con Qwen3.6-35B UD-Q4_K_XL, frente a `llama-server` con su mejor reparto de expertos (`-ncmoe 28`) ([QWEN36](https://github.com/Niko1221/Strata/blob/v0.2.37/docs/QWEN36.md)). Gana en MoE que no caben en VRAM, en prellenado largo y con redactor. Para modelos densos que caben enteros no tiene motor.

## Criba de motores

Versiones miradas el 21-dic. «Embebible» = se puede usar desde Rust sin lanzar un servidor aparte.

| Motor | Versión | Licencia | Windows nativo | GGUF | Embebible | ¿Se mide? y motivo |
| --- | --- | --- | --- | --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | b12835 (fijada) y b13584 | MIT | sí | sí | API C | sí |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | commit `91cf0daf` | MIT | sí, compilando | sí | API C | sí |
| [Strata](https://github.com/Niko1221/Strata) | v0.2.37 | MIT | sí | solo familias admitidas | no | sí, en el modelo que admite |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | v0.9.5 | MIT | sí; binario publicado solo CPU | sí | crate de Rust | sí, compilando con CUDA |
| [ExLlamaV2](https://github.com/turboderp-org/exllamav2) | v0.3.2 (jul-2025) | MIT | sí | no (EXL2/GPTQ) | no (Python) | no: otro formato y requiere Python |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | v1.7.5 | MIT | sí | no (EXL3) | no (Python y Triton) | no: otro formato y requiere Python |
| [vLLM](https://github.com/vllm-project/vllm) | v0.35.0 | Apache-2.0 | [no; solo WSL](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/gpu.md) | [plugin experimental](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/quantization/gguf.md) | no (Python) | no: sin Windows; pensado para servir lotes |
| [SGLang](https://github.com/sgl-project/sglang) | v1.0.0 | Apache-2.0 | [no, instrucciones solo Linux](https://docs.sglang.io/get_started/install.html) | no se anuncia | no (Python) | no: sin Windows; servidor de lotes |
| [MLC-LLM](https://github.com/mlc-ai/mlc-llm) | rama principal (12-dic) | Apache-2.0 | sí | no: [compila cada modelo a su formato](https://llm.mlc.ai/docs/get_started/introduction.html) | runtime C++ de TVM | no: no lee el GGUF |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | v1.3.0 | Apache-2.0 con excepciones | no: [instalación solo Linux](https://nvidia.github.io/TensorRT-LLM/installation/linux.html) | no | no (Python) | no: sin Windows ni GGUF |
| [Ollama](https://github.com/ollama/ollama) | v0.40.25 | MIT | sí | sí | no (servidor) | no: envuelve llama.cpp, que ya se mide |

## Artefactos (URL, versión, tamaño, SHA-256, comprobación de carga)

| Artefacto | Versión | Bytes | SHA-256 (publicado = medido) | Carga |
| --- | --- | ---: | --- | --- |
| [llama-b12835-bin-win-cuda-12.4-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b12835/llama-b12835-bin-win-cuda-12.4-x64.zip) | b12835 | 370266071 | `8876727d558ac10bf73c46a0da08d2051d358de9aa273560dde6df72d89ed65e` | `llama-bench` ejecuta; `llama.dll` (`b3716bb3215b7e27d11a30b5819b2aa591c75a8770f9255d50bcd91140eef01b`) la carga IAMule |
| [llama-b13584-bin-win-cuda-12.4-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b13584/llama-b13584-bin-win-cuda-12.4-x64.zip) | b13584 (commit `30b3543c`) | 407686610 | `922db537f07f4b24088c2476643cc88988b12f27df6b7c2315a02a9d6e0685ea` | `llama-bench` ejecuta; `llama.dll` extraída 4719104 bytes, SHA-256 medido `4c533ab5ea4b755caae506f9d2a419eaf7348f05a58d6e819b4f99335a6fe335`, la carga IAMule (pero fallan 3 de 4 pruebas reales de sesión) |
| [cudart-llama-bin-win-cuda-12.4-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b13584/cudart-llama-bin-win-cuda-12.4-x64.zip) | la misma en ambas | 391443627 | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` | acompaña a las dos |
| [strata-q4-lite-0.1.89-windows-x86_64-cuda-cuda13.tar.gz](https://github.com/Niko1221/Strata/releases/download/v0.2.37/strata-q4-lite-0.1.89-windows-x86_64-cuda-cuda13.tar.gz) | v0.2.37 / motor 0.1.89 | 561983608 | `2999584688b54ecb7e81c8f01ee14d7dff57bb29b8242387721cb6ae6c0976cf` | `strata.exe --version` → `strata 0.1.89` |
| ik_llama.cpp (sin binarios publicados: compilado aquí) | commit `91cf0daf602c41b2cf11a3ef6b8c2a01b9916aed` | `llama-bench.exe` 1964544, `llama.dll` 7942144, `ggml.dll` 492879872 | medidos: `f88b0105e17cb6c04790d787d88009e2f32206834b97441071fbe6b692b19d16`, `89e7fd2531d691cf904455ca3522391f6bde916a9fd5d585d2909bab5f4756d9`, `c7b96f8fcd3541ada0476cf880d3ae57ad3eb2d13bbaa9b12e5fba5b3a1769a4` | `llama-bench` ejecuta |
| [mistral.rs](https://github.com/EricLBuehler/mistral.rs) (código fuente clonado, sin binario publicado con CUDA) | v0.9.5 (commit `465191d0b0a7e2432d327b0de06204ab3f94d3a2`) | código fuente (git), sin archivo descargado | no aplica (no hubo archivo descargado); commit fijado | no se compiló un binario CUDA usable en Windows (ver «Pendientes») |

Compilación de ik_llama.cpp: CUDA 13.4, VS 2019 BuildTools, Ninja, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_SHARED_LIBS=ON`.

**Interfaz de `llama.dll`.** La prueba `the_pinned_llama_dll_binds_every_symbol` pasa con b12835 y con b13584, aunque con b13584 fallan pruebas reales (ver «Recomendación y coste»). Para ejecutarla hay que poner la carpeta de la DLL en `PATH`; sin ello el binario de test no encuentra las dependencias de `ggml-cuda.dll`, también con b12835. A la `llama.dll` de ik_llama.cpp le faltan 18 de los símbolos que usa `crates/iamule/src/llama.rs`: `llama_batch_ext_*` (6), `llama_memory_seq_rm`, `llama_get_memory`, `llama_model_free`, `llama_process`, `llama_sampler_*` (5), `llama_set_embeddings_nextn`, `llama_get_embeddings_nextn_ith`, `llama_get_sampled_token_ith`. Strata no publica ninguna DLL.

## Tabla motor × modelo

tok/s, media ± desviación de 3 pasadas. En negrita, el más rápido en generación.

### llama-bench y Strata (prellenado 512 / generación 48)

| Modelo | `-ngl` / expertos en CPU | llama.cpp b12835 | llama.cpp b13584 | ik_llama.cpp | Strata 0.1.89 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B Q8_0 | 99 | 16151±6554 / 357,8±11,0 | 15664±7014 / **384,7±9,7** | 14600±7237 / 352,1±11,9 | no admite |
| Qwen3-4B Q4_K_M | 99 | 4827±117 / 122,9±0,1 | 3642±2075 / 121,8±0,0 | 3903±1051 / **127,9±0,5** | no admite |
| Qwen3.5-9B Q4_K_M | 99 | 2605±65 / 70,3±0,2 | 2534±223 / **71,7±0,1** | 2138±570 / 70,3±0,2 | no admite |
| Qwen3-14B Q4_K_M | 32 | 986±167 / 15,9±1,1 | 1025±36 / 15,6±1,1 | — | no admite |
| Qwen3-14B Q4_K_M | 36 | 1201±51 / 21,5±0,3 | 959±143 / **22,3±0,1** | 1149±99 / 16,4±1,2 | no admite |
| Qwen3-14B Q4_K_M | 99 (desborda) | 343±11 / 15,8±0,2 | — | — | no admite |
| Qwen3-30B-A3B Q4_K_M (disco USB) | 99, `-ncmoe 34` | 61±47 / **15,0±4,1** | 51±48 / 12,8±2,4 | 44±11 / 6,4±4,0 | no admite |
| GLM-4.7-Flash Q4_K_M (disco USB) | 99, `-ncmoe 33` | 64±51 / **22,0±1,4** | 67±32 / 20,5±4,1 | 193±156 / 20,3±2,5 | no admite |
| Qwen3.6-35B-A3B UD-Q4_K_M (disco USB) | 99, `-ncmoe 30` (Strata: 0 de 256 expertos en GPU, contexto 4096) | 2,25±0,01 / 0,78±0,20 | 2,29±0,03 / 0,78±0,23 | no ejecutado | 7,8 / **3,2** (pasadas 3,0, 3,9, 2,6) |
| MoE recortado, 4 bloques (coste por capa; no es el tok/s del modelo) | 99 | 27112±13503 / 722,6±6,4 | 27718±14652 / **751,6±4,8** | 21799±16687 / 668,8±10,5 | no admite |

VRAM pico (MiB): 0.6B 1298; 4B 3040; 9B 5800; 14B 7190 (ngl 32), 7860 (ngl 36); 30B 6464; GLM 6966; 35B 7526 (llama.cpp), 6782 (Strata); 4 bloques 2494.

«No admite»: Strata solo abre un GGUF directamente en la familia `qwen35moe`; con Qwen3-4B y Qwen3-30B responde `unknown argument: --model`. Qwen3.6-35B con el contexto por defecto (32768) falla con `a context of 32768 tokens does not fit on this graphics card`; con `--max-context 4096` arranca.

### IAMule (generación, media de los tres prompts)

| Modelo | candle CUDA | tronco ggml CUDA | `llama.dll` b12835 | ggml Vulkan | candle CPU (16 tokens, 1 pasada) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 83 | 233 | **342** | 102 | 22 |
| Qwen3-4B | 64 | 104 | **115** | 58 | 8 |
| Qwen3.5-9B | 33 | (candle: 33) | **69** | (candle en CPU: 3,6) | — |
| Qwen3-14B | 10 | 13 | **15,3** (20,9 con `IAMULE_GPU_LAYERS=36`) | error: `ggml could not allocate the weights buffer` | — |
| Qwen3-30B-A3B `--cpu-moe 34` | **1,2** (un prompt; agotó 30 min) | — | rechaza: con `--cpu-moe`, `the llama.cpp backend is local only`; sin él, `could not load` (sin memoria de GPU) | — | — |
| GLM-4.7-Flash `--cpu-moe 33` | sin cifra en 30 min | — | rechaza, como en el 30B | — | — |
| MoE recortado, 4 bloques | 118 | (candle: 120) | **706** | (candle en CPU: 57) | — |

- En Qwen3.5 y en los MoE el tronco ggml no cubre el modelo objetivo (solo el borrador): la columna es candle, en Vulkan sobre CPU.
- VRAM pico de `llama.dll`: 0.6B 1162, 4B 5567, 9B 5456, 14B 7842, 4 bloques 2342.

### Ruido

Control de Qwen3-4B con b12835 en cinco sesiones: 122,85, 122,37, 123,20, 122,90 y 122,81 tok/s (0,7 %). ik_llama.cpp en tres: 127,93, 127,91 y 127,76. En el resto de modelos no hay control repetido: una diferencia de menos del 5 % se trata como empate. Las celdas de MoE que no caben en VRAM paginan desde el disco USB y varían mucho.

## Uso por capas o modelo entero

| Motor | Por capas (estado oculto de entrada y salida, como una etapa de IAMule) | Modelo entero en un nodo |
| --- | --- | --- |
| candle | sí (es el motor por capas) | sí |
| tronco ggml de IAMule | sí, en las arquitecturas que cubre | sí |
| llama.cpp (`llama.dll`) | no con la API pública; su [backend RPC](https://github.com/ggml-org/llama.cpp/tree/b13584/tools/rpc) reparte tensores con otro protocolo | sí (lo que hoy usa IAMule) |
| ik_llama.cpp | no, igual que llama.cpp | con cambios: faltan 18 símbolos |
| Strata | no: reparte capas solo entre GPU de la misma máquina | solo como servidor aparte, y solo sus familias |
| mistral.rs | con cambios: reparte capas dentro de su proceso, sin API de estado oculto entre máquinas | sí, como crate (no medido) |

## Recomendación y coste

| Modelo | Más rápido medido | Frente a lo que IAMule usa hoy | ¿Supera el ruido? |
| --- | --- | --- | --- |
| Qwen3-0.6B | llama.cpp b13584 | +13 % sobre `llama.dll` (herramientas distintas) | probable; sin control repetido |
| Qwen3-4B | ik_llama.cpp | +4,1 % sobre llama.cpp b12835 en `llama-bench`; `llama.dll` de IAMule da 115 | sí |
| Qwen3.5-9B | empate llama.cpp / ik | `llama.dll` da 69, igual | no |
| Qwen3-14B | llama.cpp con 36 capas | **+37 %** con el mismo `llama.dll` (20,9 frente a 15,3): es el reparto de capas, no el motor | sí |
| Qwen3-30B-A3B | llama.cpp con expertos en RAM | ×12 sobre candle (15 frente a 1,2; herramientas distintas: `tg48` de `llama-bench` frente a *plain* de `iamule bench`, un solo prompt y corte a los 30 min) | sí como orden de magnitud, aunque la cifra varía ±4 |
| GLM-4.7-Flash | llama.cpp con expertos en RAM | candle no dio cifra | sí |
| Qwen3.6-35B-A3B | Strata | ×4 sobre llama.cpp; ambos inusables con 15 GB de RAM | sí, pero sin utilidad aquí |

**Conclusión.** No hay un motor nuevo que compense integrar. La ganancia grande está en usar mejor llama.cpp, que ya se distribuye:

- **Capas en GPU.** IAMule pide todas las capas por defecto y, cuando no caben, la memoria desborda. `IAMULE_GPU_LAYERS=36` sube 14B de 15,3 a 20,9 tok/s.
- **MoE con expertos en RAM.** `llama.dll` no se usa con `--cpu-moe`; `llama-bench -ncmoe` da 15-22 tok/s donde candle da 1.
- **Subir el pin a b13584: no sin tocar código.** En `llama-bench` es empate en 4B y gana poco en 0.6B (+7 %), 9B (+2 %) y 14B (+4 %). Enlaza todos los símbolos, pero con su `llama.dll` fallan 3 de las 4 pruebas reales de sesión (`llama.cpp could not sample output`; con b12835 pasan las 4). Algo cambió en la interfaz o en el comportamiento y habría que averiguarlo antes.
- **ik_llama.cpp: no.** +4 % solo en 4B; más lento en 14B con 36 capas y en el MoE de 30B; sin binarios publicados, 18 símbolos que faltan y una `ggml.dll` de 493 MB que habría que compilar y alojar.
- **Strata: no por ahora.** MIT, pero solo ejecutable, solo sus familias, 562 MB de descarga y controlador 580 o posterior. Solo tendría sentido como servidor externo para MoE grandes en PCs con 32 GB de RAM o más, y habría que medirlo allí.

### Issue propuesta

**Título:** `llama.dll`: elegir las capas en GPU según la VRAM libre y usarlo en MoE con expertos en RAM.

**Cuerpo:** para modelos que no caben en la gráfica, calcular las capas en GPU en vez de pedirlas todas, y en MoE permitir que `llama.dll` deje en RAM los expertos de N capas (equivalente a `llama-bench -ncmoe`). Cifras a igualar en la RTX 3060 Ti con b12835: Qwen3-14B-Q4_K_M ≥ 21,5 tok/s; GLM-4.7-Flash-Q4_K_M ≥ 22 tok/s; Qwen3-30B-A3B-Q4_K_M ≥ 15 tok/s. Sin artefacto nuevo: sirve el fijado en `backends.rs`. Ficheros previsibles: `llama.rs`, `engine.rs`.

## Pendientes

- **mistral.rs v0.9.5 (PENDING por entorno):** no compila con CUDA en Windows. Primero fallan los kernels con CUDA 13.4 (preprocesador de MSVC y `std::to_string`, salvable con opciones de `nvcc`) y después `mistralrs-core` no compila (`fa3_prepare_decode_metadata`, `Fa3DecodeMetadata` y otros dos errores de Rust). Medirlo en Linux con CUDA.
- **Strata con sus modelos objetivo:** PC con al menos 12 GB de VRAM y 32 GB de RAM; incluir redactor MTP frente a la columna especulativa de `iamule bench`.
- **Qwen3.6-35B:** ni ik_llama.cpp ni candle se ejecutaron; con llama.cpp ya pagina a 0,8 tok/s. Repetir en un PC con 32 GB de RAM.
- **Motores de servidor (vLLM, SGLang, TensorRT-LLM):** solo en Linux, si interesa el caso de muchas peticiones a la vez.
- **Control repetido** en los modelos distintos de Qwen3-4B antes de decidir por diferencias pequeñas.

## Verificación

Hecha el 22-dic a las 08:06 (puertas y pruebas iniciales) y 08:25 (prueba MoE de la ronda 2), con el código de `crates/` sin cambios:

- `cargo fmt --check`: sin diferencias. `cargo test --release -- --skip models::tests` y `cargo clippy --all-targets --release`: correctos.
- `cargo test --release -p iamule-model moe::tests -- --ignored --test-threads=1` con `IAMULE_TEST_MOE=<modelos>\Qwen3-30B-A3B-first4.gguf` (recorte de 4 bloques): 5 correctas.
- `cargo test --release -p iamule-model the_moe_model_has_48_layers_of_128_experts -- --ignored --test-threads=1` con `IAMULE_TEST_MOE_FULL=<modelos>\Qwen3-30B-A3B-Q4_K_M.gguf` (modelo MoE completo): 1 correcta (0,00 s; 48 capas de 128 expertos). No se repitió `moe::tests`.
- Prueba real con `llama.dll` (Qwen3-4B): `IAMULE_TEST_MODEL=<modelos>\Qwen3-4B-Q4_K_M.gguf IAMULE_LLAMA_DLL=<descargas>\llama-b12835-cuda\llama.dll cargo test --release -p iamule llama::tests::a_ -- --ignored --test-threads=1`. Con b12835, 4 correctas; con b13584 (misma orden, cambiando `IAMULE_LLAMA_DLL` a la carpeta de b13584), 1 correcta y 3 fallan. Salida guardada en `<scratch>\out`.
- No se ejecutó el resto de la batería `--ignored`: carga modelos ajenos a este trabajo.

## Comandos

```text
llama-bench -m <gguf> -p 512 -n 48 -r 3 -ngl <N> [-ncmoe <M>]
iamule bench --model <gguf> --stages 1 --rtt-ms 0 [--cpu-moe <M>]
  IAMULE_ENGINE=candle|ggml|llama · IAMULE_LLAMA_DLL=<descargas>\llama-b12835-cuda\llama.dll (ggml y llama)
  IAMULE_DEVICE=vulkan|cpu · candle CPU con --tokens 16 --repeat 1
strata.exe --model <gguf> --max-context 4096 --bench-pp 512 --bench-tg 48
```

`iamule.exe` es el de `release.bat`. Las salidas crudas de cada celda están en `<scratch>\out`, una por motor y modelo.
