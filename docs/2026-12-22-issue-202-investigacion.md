# #202 · ¿Soportar DeepSeek V4.1 Flash 1214? (investigación, 22-12-2026)

## Respuesta corta

Existe y es como dice la tarea. **Recomendación: esperar** (no descartar). IAMule ya lee todos los formatos de peso que necesita, pero la atención, el Engram y el transporte entre etapas son nuevos, y para servirlo hacen falta unos 300 GB de RAM repartidos más unos 210 GB de disco.

## Qué es

- Publicado el 14-12-2026 en [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), licencia **MIT** (repositorio y pesos). [Nota de DeepSeek](https://api-docs.deepseek.com/news/news261214/).
- 763B parámetros en el repo oficial (el GGUF declara 748B-A16B). Según la [ficha de V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/README.md): 552B de red principal y 196B de Engram; 8B activos por token en prefill y 16B en decodificación; contexto de 1M; con visión.
- 1214 es la misma arquitectura que 1017 con nuevo postentrenamiento (agentes, herramientas en paralelo, uso del ordenador) según [VentureBeat](https://venturebeat.com/technology/deepseek-v4-1-flash-1214-arrives-as-open-weights-under-mit-license-with-autonomous-desktop-control). La nota oficial no habla de arquitectura.

## Arquitectura

Fuentes: [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/main/config.json), ficha, [informe técnico](https://arxiv.org/pdf/2609.19969) (no lo he leído entero) y [`deepseek41.cpp` de llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/deepseek41.cpp).

- 40 capas, anchura 5120, 64 cabezas de consulta con **una sola clave/valor** de 512. «Encoder-decoder causal» de 20 + 20.
- **MoE:** 384 expertos + 1 compartido, 6 activos, FFN 2304, puerta `sqrt(softplus)` con sesgo. Los expertos vienen **ya en FP4** (MXFP4) de fábrica.
- **Atención CSA2:** ventana de 128 posiciones más un pasado comprimido (1 fila por cada 2 tokens en las capas 2–19, 1 por token en 20–39). Un «indexer» puntúa las filas comprimidas y se queda con 512; las capas profundas solo puntúan dentro de 2048 bloques candidatos elegidos en la capa 20.
- **Reutilización entre capas:** solo las capas 2, 8, 14 y 20 guardan KV; las demás leen la de su capa fuente. La selección de filas solo se calcula en 2, 8, 14, 20, 24, 28, 32 y 36.
- **Engram:** tabla de 768 M filas × 256. Un hash de n-gramas (hasta 4 tokens) elige 24 filas por token en las capas 1 y 14.
- **mHC de una pasada** con 4 copias del estado (el estado entre capas mide 20 480 valores).
- DSpark (borrador especulativo, GGUF aparte de ~8 GB) y visión (~1 GB): opcionales.

**Frente a DeepSeek anteriores:** V3/R1 (`deepseek2`) usan MLA y MoE; V4-Flash (`deepseek4`) introduce atención comprimida con ventana, mHC y esa puerta. V4.1 **no usa MLA** y añade Engram, KV compartida entre capas, indexer jerárquico y FP4 nativo. La ficha cifra la KV global en 890 bytes/token, ~1/4 de V4-Flash.

## Tamaños GGUF

Repo [`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), GB = 10⁹. Desglose sacado de las cabeceras GGUF leídas por rangos (sin descargar pesos).

| Cuantización | Total | Engram | Expertos | Resto | Por capa |
|---|---|---|---|---|---|
| UD-IQ1_S | 233 | 111 (IQ4_NL) | 115 | ~7 | 2,8–3,6 |
| UD-Q2_K_XL | 335 | 135 (Q5_K) | — | — | — |
| UD-IQ3_XXS | 395 | 161 (Q6_K) | — | — | — |
| **UD-Q4_K_XL** | **507** | 209 (Q8_0) | 289 (MXFP4) | ~9 (Q8_0) | **7,4** |
| Q8_0 | 515 | 209 (Q8_0) | 289 (MXFP4) | ~17 | 7,6 |
| BF16 | 699 | 393 | 289 | ~17 | — |

El candidato es **UD-Q4_K_XL**: usa solo MXFP4, Q8_0, BF16 y F32, que el candle de IAMule ya lee. Los IQ1/IQ2 no están en candle. [Hay otros repos GGUF](https://huggingface.co/models?search=DeepSeek-V4.1-Flash-1214-GGUF) (magnitudedev, AtomicChat…) que no he revisado. La tabla Engram se puede [cambiar de precisión](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/engram/README.md) por separado; la MXFP8 de UD-Q8_K_XL no carga en llama.cpp oficial.

## Estado en llama.cpp

- Soporte **fusionado** en master el 25-10-2026: [PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086) (texto, visión, DSpark). El [#30817](https://github.com/ggml-org/llama.cpp/pull/30817) de Unsloth se cerró a su favor.
- Sigue en movimiento, con fallos abiertos: [#34913](https://github.com/ggml-org/llama.cpp/issues/34913) (lee filas de ventana no calculadas si el último sublote es corto; medido con 1214), [#31480](https://github.com/ggml-org/llama.cpp/issues/31480) (basura en Vulkan con flash attention), [#31385](https://github.com/ggml-org/llama.cpp/issues/31385) (problemas con GGUF) y [#34996](https://github.com/ggml-org/llama.cpp/pull/34996) (reescritura de la caché KV V4/V4.1, sin fusionar).

## Memoria y nodos (UD-Q4_K_XL)

Cálculos míos a partir de los tamaños; no se ha ejecutado nada.

- **Una capa completa (7,4 GB) no cabe en la práctica en una GPU de 8 GB** (faltan KV y memoria de trabajo).
- Capas sin expertos: ~0,2 GB cada una, unos 8 GB las 40 → 2 GPUs de 8 GB (o más, con holgura). Los expertos (289 GB) van en RAM: MXFP4 ya se calcula en CPU en IAMule. Embeddings y salida: ~1,4 GB en quien pregunta.
- Reparto por capas completas en RAM (298 GB sin Engram):

| RAM por nodo | Capas por nodo (estimado) | Nodos |
|---|---|---|
| 16 GB | 1 | 40 |
| 32 GB | 3 | 14 |
| 64 GB | 6–7 | 6–7 |
| 128 GB | 15 | 3 |

- **Engram:** +209 GB de SSD (111 GB con IQ4_NL). Lee ~13 KB por token en 48 accesos aleatorios, así que no necesita RAM.
- **KV:** pequeña. 2,5 filas × 640 valores por token; en f32, ~0,8 GB a 128K y ~6,5 GB a 1M, repartidos.
- **Red:** el estado entre etapas en f32 son ~82 KB por token y salto (10 000 tokens de prompt ≈ 820 MB por salto). Para internet es mucho; convendría mandarlo en f16.
- **Expertos remotos** (`/iamule/experts`): 40 rondas secuenciales por token; solo razonable en LAN. **Capas desde disco** (un solo PC): ~4,5 GB de expertos a leer por token sin caché, del orden de 1 s o más por token.

## Qué tiene IAMule y qué falta

Leído en `C:\iamule-wt\issue-234`.

**Ya sirve:** MXFP4 (GPT-OSS), MoE con expertos por piezas y remotos, router sigmoide con sesgo, mHC de 4 copias (`mhc.rs`, GLM-5.3), hash de n-gramas con tabla en disco troceada (`ngram_ple.rs`, Qwen4), YaRN, sumideros de atención en el camino ggml.

**No ayuda:** MLA (`mla.rs`) no se usa en V4.1; la DSA de GLM-5.3 (`dsa.rs`) agrupa posiciones y su indexer es distinto, así que solo sirve de referencia.

| Pieza | Tamaño | Líneas aprox. |
|---|---|---|
| 1. Metadatos `deepseek41`, piezas, manifiesto y catálogo | S | 300–400 |
| 2. Puerta `sqrt(softplus)` | S | 50–100 |
| 3. Atención CSA2: ventana, compresor, indexer, candidatos, salida por grupos | L | 1200–1600 |
| 4. Caché KV comprimida con estado y retroceso | M | 500 |
| 5. mHC de una pasada | S | 200–300 |
| 6. Engram (mapa de tokens, hash, puerta) | M | 300–400 |
| 7. **Transporte entre etapas** (filas comprimidas, selección, candidatos, pre-mezcla; cambia `NETWORK_VERSION`) | L, el de más riesgo | 500–800 |
| 8. **Reparto de la tabla Engram** (209 GB no pueden exigirse a quien pregunta) | M–L | 400–600 |
| 9. Plantilla de chat DSML y herramientas | M | 300–500 |
| 10. Tests y paridad | M–L | 500–800 |

**Coste total estimado: 4000–6000 líneas**, dos o tres veces `inkling.rs` (~2150). Es una estimación por comparación con módulos existentes, sin diseño detallado. Fuera: visión y DSpark.

**Paridad:** contra llama.cpp con el modelo real exige ~510 GB de disco y muchísima paginación si no hay 300 GB de RAM. Lo viable es un modelo sintético con pesos aleatorios; no sustituye del todo a la prueba real.

## Recomendación: esperar

Motivos: trabajo grande; la referencia (llama.cpp) aún corrige fallos y va a rehacer la caché; y solo lo podría servir una red con ~6 nodos de 64 GB. IAMule ya ofrece modelos grandes (GLM-5.3-Flash, Qwen3.5-397B).

**Revisar cuando se cumplan:** (a) #34996 resuelto y #34913 cerrado, y (b) exista una red real con ≥350 GB de RAM sumada y alguien que quiera este modelo. Entonces empezar por las piezas 3 y 7 con modelo sintético.

## No confirmado

- No he verificado byte a byte que el `config.json` de 1017 sea igual al de 1214.
- Ningún rendimiento ni consumo medido en hardware propio; tampoco la RAM/disco de los equipos disponibles.
- El desglose de expertos y resto de las cuantizaciones marcadas «—» no lo he leído.
- Los ~13 KB por token del Engram suponen la tabla Q8_0; no se ha medido la latencia real de esos accesos.
