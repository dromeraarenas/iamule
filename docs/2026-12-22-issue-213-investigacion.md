# Muse Glimmer 1.5: investigación para IAMule (tarea #213, 22-dic-2026)

Código leído en `C:\iamule-wt\issue-234` (versión 0.12.2), sin compilar ni cargar modelos. De los GGUF solo se han leído las cabeceras. Cada afirmación es **comprobada** (ficha, config, API o código) o **deducida** (se indica).

## Veredicto

**Existe tal como se describe, y conviene añadirlo (solo texto). El trabajo es pequeño o mediano.**

- Publicado por Meta el 18-dic-2026 en [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B): denso, unos 29,6B (**incluido** el codificador de visión, de unos 1,8B), texto, imagen y vídeo de entrada, texto de salida, orientado a agentes y programación, 1M de contexto ([ficha](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/README.md), [blog](https://research.meta.ai/blog/muse-glimmer-1-5)). No tiene restricción de acceso.
- **Licencia: Apache 2.0** (ficha, etiqueta del repo y fichero `LICENSE`). **Matiz:** el repo trae además una [política de uso](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) (prohíbe, entre otros, uso militar, armas o infraestructuras críticas, y menores de 18), y la ficha dice que no debe usarse incumpliéndola. No es el texto de Apache; conviene mencionarla en `NOTICE` o en la ficha del catálogo.
- **llama.cpp ya carga el texto, y la versión fijada en IAMule (b12835) la incluye.** El soporte de Glimmer 1.0 entró en [PR #26841](https://github.com/ggml-org/llama.cpp/pull/26841) (b10353, según la [ficha de 1.0](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF)) y 1.5 usa la misma arquitectura. En b12835 están `muse-glimmer` y el pre-tokenizador `inkling2` (comprobado en el código de esa etiqueta); su grafo coincide con el de `master`. **Deducido:** que b12835 ejecute bien el GGUF de 1.5 no se ha probado cargándolo.

## Arquitectura (config.json, cabecera GGUF y [muse-glimmer.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/muse-glimmer.cpp))

| Parámetro | Valor |
|---|---|
| `general.architecture` | `muse-glimmer` |
| Capas / ancho / FFN | 52 / 6656 / 19968 (SwiGLU densa, sin expertos) |
| Cabezas Q / KV / tamaño | 32 / 2 / 128 |
| Patrón | 3 locales (ventana 2048) + 1 global, repetido: 39 locales y 13 globales |
| RoPE | θ = 500 000, **solo en las capas locales**; en el GGUF, disposición NORM (pares consecutivos) |
| Norma QK | RMS; la escala 3,87 ya va metida en `attn_q_norm` |
| Atención con puerta | `ctx * sigmoid(attn_gate(x_normada))` antes de la proyección de salida |
| Normas por capa | cuatro: `attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`; eps 1e-5 en las previas y **1e-8** en las posteriores |
| Entrada | **RMS sin pesos sobre el embedding** |
| Salida | logits × 0,19612 y después `20·tanh(z/20)`; `lm_head` no atado |
| Vocabulario | 202 048 |

Las 731 tensores por GGUF son: `token_embd`, `output_norm`, `output` y 14 por capa (`attn_q/k/v/gate/output`, `attn_q_norm/k_norm`, las cuatro normas y `ffn_gate/up/down`). No hay sesgos.

## GGUF disponibles

Oficial de Meta: [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). Es el entrenado para 4 bits (INT4) reempaquetado sin pérdida como Q4_K, todo en Q4_K. **Es el que recomiendo fijar.**

| Fichero | Bytes | SHA-256 |
|---|---|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15 686 273 440 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (visión) | 1 664 293 760 | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |
| `dflash-…-INT4-Q4_K.gguf` (borrador DFlash) | 1 883 980 192 | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |

El GGUF principal está también en ModelScope (`meta-models/…-GGUF`), con el mismo tamaño y SHA-256.

Otras cuantizaciones del modelo de texto:

| Repo / fichero | Bytes | SHA-256 |
|---|---|---|
| [unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) BF16 | 55 725 521 120 | `f370c4c7b51cf69b9e53070555a724067efb1e11ac64b324cc17e802dd953e87` |
| unsloth Q8_0 | 29 612 982 336 | `3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f` |
| unsloth NVFP4 | 16 358 746 144 | `5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24` |
| unsloth UD-Q6_K_XL | 26 245 435 936 | `0ebdc4f468f57a18a26afb9bb1d62cef9afb8d98d88c2dc669a6632412606bfc` |
| unsloth UD-Q5_K_XL | 21 777 060 128 | `875403b2b9fa8764ad62953b323f196814361ef3067f50e645f329f31869cb54` |
| unsloth UD-Q5_K_L | 19 768 552 224 | `4f458a45a6bf5e9d58652ec482935ea43933432d017cec881510059433507ca4` |
| unsloth UD-Q5_K_M | 19 194 299 168 | `522167651d54599f1531eff28071d08617be6128256eb2079afae07f0662f349` |
| unsloth UD-Q4_K_XL | 15 686 273 120 | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |
| unsloth UD-IQ4_XS | 15 678 766 368 | `99ffe674d68fe1fa100f27b635cf7f75387f08a1660accad96a27609b89f412b` |
| unsloth UD-Q3_K_XL | 14 115 152 160 | `8a52c27e22b8b87391d601a379ba122d27dc7e23b97ac7a477e85ea34cf8e5e0` |
| unsloth UD-IQ3_M | 13 354 025 248 | `35f3b01dde6e168d973ce8af4b6a7495acd92c4d05eb116af53f991168e71595` |
| unsloth UD-IQ3_XXS | 13 124 419 872 | `918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1` |
| unsloth UD-Q2_K_XL | 12 439 331 104 | `757a054e63a25605232c29a333909737d67536b99e1ba04416fdcd706ce95b26` |
| unsloth UD-IQ2_M | 12 251 578 656 | `83973dd66f8775abfddc37c5cf19c84be5e5834fd07ae50c1cfbe0dcfacd5043` |
| unsloth UD-IQ2_XS | 11 508 309 792 | `156983ef904295d7f4d729ea319eb59c305b182d9c58dd7659a256675c2b8909` |
| unsloth UD-IQ2_XXS | 10 740 580 128 | `e47bd96abd79f277b86a73869b8cdcd29236b8a3a292940aff608cf5ea921339` |
| [ggml-org](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) BF16 | 55 725 521 120 | `651f3e7ef198452db679b9c8d45f77a04dc74d8a8d60df0a569a4440044deecb` |
| ggml-org Q8_0 | 29 612 982 336 | `96a42f913739867535d7d8ee2037ac74f7d2d8d858f08da9afb511af79459af5` |
| ggml-org Q4_K_M (mezcla Q8_0 y Q4_K) | 19 246 235 712 | `46f1b94507d91fe7ffe943504e99e6c82dd763ba7cb380de85d9f6cbca16719a` |

El Q4_K_M de ggml-org declara `tokenizer.ggml.pre = llama4` (los de Meta y unsloth, `inkling2`): no usarlo sin comprobar. Hay además variantes «uncensored» de terceros: no deben entrar en el catálogo.

## Tokenizer, plantilla, herramientas y parada

- `tokenizer.json`: 28 129 897 bytes, SHA-256 `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`, en `meta-models/Muse-Glimmer-1.5-30B` (Hugging Face y ModelScope, idénticos). BPE de 200 000 con `ignore_merges = true` (lo admite `tokenizers` 0.23.2, la de IAMule), más 2048 especiales. BOS `<|begin_of_text|>` (200000); la plantilla ya lo escribe, así que no debe añadirse otra vez.
- Plantilla (`chat_template.jinja`), formato de mensajes con destinatario:
  `<|begin_of_text|><|start|>system<|message|>…<|eot|><|start|>user<|message|>…<|eot|><|start|>assistant to=self<|message|>razonamiento<|eom|><|start|>assistant to=user<|message|>respuesta<|eot|>`
  El sistema lleva identidad fija, fecha de corte 2026-02-28, fecha actual, `Reasoning strength: N.` (low 8, medium 32, high 256, **xhigh 512, por defecto**) y la lista de destinatarios válidos. No hay modo «sin razonar»: lo más parecido es `8` y, **deducido**, abrir ya `to=user<|message|>`; hay que comprobar la calidad.
- **Parada:** `<|eot|>` (200008) y `<|end_of_text|>` (200001). `<|eom|>` (200007) **no** para: separa mensajes dentro del turno. Relleno: 200018.
- **Herramientas:** definiciones en el sistema (líneas JSON bajo `// Function schemas`). Llamada:
  ```
  <|start|>assistant to=NOMBRE<|message|><atem:function_calls>
  <atem:invoke name="NOMBRE">
  <atem:parameter name="p">valor</atem:parameter>
  </atem:invoke>
  </atem:function_calls>
  ```
  Una llamada por mensaje; varias van en mensajes seguidos separados por `<|eom|>`. Resultado: `<|start|>tool NOMBRE<|message|><tool_output name="NOMBRE">\n…\n</tool_output><|eot|>`. La plantilla además neutraliza `<|` en el texto del usuario (`< |`).
- Muestreo recomendado: temperatura 1,0, top_p 0,95, top_k 64.

## Multimodal

La visión va **aparte**, en el `mmproj` (ViT-G/14, 50 capas). El GGUF de texto no tiene tensores de visión (comprobado), así que **se sirve solo texto sin problema**. La visión de 1.5 en llama.cpp entró con el [PR #35153](https://github.com/ggml-org/llama.cpp/pull/35153) (18-dic, posterior a b12835). IAMule no hace visión y queda fuera de esta tarea.

Pendiente en llama.cpp: [PR #35154](https://github.com/ggml-org/llama.cpp/pull/35154) (abierto), KV en 4 bits para las capas globales. Es un ahorro opcional. La [guía provisional](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md) de Meta aún dice que el soporte nativo no está completo (visión, KV híbrida y velocidad).

## Memoria: ¿vale una GPU de 8 GB?

Calculado sobre la cabecera del GGUF oficial:

- Pesos: 15,67 GB = 52 capas × 272 MB + 0,76 GB de embedding + 0,76 GB de salida.
- KV en f16: 13 KiB por posición (capas globales; unos 436 MB a 32k) + 78 MiB fijos (ventanas de las 39 locales).

Consecuencias:

- **Una GPU de 8 GB sola: no.** Caben unas 20–23 capas (deducido); el resto tendría que ir a CPU (`IAMULE_GPU_LAYERS` en `bench` con `llama.dll`) o a disco, mucho más lento. Un nodo no usa `llama.dll` si no tiene todas las capas en la GPU.
- **Dos nodos de 8 GB: tampoco** (26 capas ≈ 7,1 GB más embedding y KV).
- **Tres nodos de 8 GB: sí** (17–18 capas ≈ 4,7–4,9 GB, más 0,76 GB en los extremos).
- Entero en CPU: unos 16 GB solo de pesos; razonable a partir de 24–32 GB de RAM (deducido).
- Ni la cuantización más pequeña (10,7 GB) cabe en 8 GB.

## Qué le falta a IAMule, capa a capa

| Pieza | Estado |
|---|---|
| Denso, GQA 32/2, SwiGLU con SiLU, sin sesgos | Ya está |
| Norma QK | Ya está |
| RoPE NORM | Ya está (`rope_pairs`, hoy solo para `llama`) |
| Ventana deslizante con patrón | Ya está (claves `attention.sliding_window[_pattern]`, anillo en `LayerKv`) |
| RoPE solo en capas locales | **Falta** la regla (`uses_rope` = capa deslizante) |
| Puerta `attn_gate` | Ya está (la de MiniCPM5, `stage.rs`, `GqaAttention`) |
| Cuatro normas por capa | La forma existe en `gemma.rs`, **falta** en `Residual::Plain` de `stage.rs` (hoy `ffn_norm` **o** `post_attention_norm`) |
| eps distinto en normas posteriores (1e-8) | **Falta** |
| RMS sin pesos sobre el embedding | **Falta** (solo en la etapa que tiene el embedding) |
| Softcap | Ya está para gemma4; **falta** leerlo aquí |
| `logit_scale` | **Falta** (no cambia el voraz, sí el muestreo) |
| `muse-glimmer` en la lista de arquitecturas y sus claves | **Falta** (`ModelConfig::from_metadata`) |
| Tokenizer | Ya sirve |
| Plantilla con destinatarios | **Falta** (lo más parecido es Harmony de gpt-oss) |
| Herramientas `atem` | **Falta** un dialecto nuevo en `tools.rs`, incluido no cortar en `<|eom|>` |
| Separar `to=self` / `to=user` | **Falta** |
| Motor `llama.dll` b12835 (nodo entero en CUDA) | Sirve tal cual: el modelo cuenta como denso (`is_dense`) |
| Tronco ggml (CUDA y Vulkan por capas) | **No sirve** (`fits_ggml_trunk` exige RoPE NEOX y no tiene puerta ni normas posteriores) |
| DFlash, visión | No están; fuera de alcance |

**Límite de rendimiento:** repartido entre nodos irá por candle (CUDA o CPU), no por el tronco ggml; en PC con GPU no NVIDIA, **deducido**, las capas irían a CPU. Ampliar el tronco ggml a esta arquitectura sería otra tarea.

## Pasos de implementación

1. `iamule-model`: arquitectura `muse-glimmer` en `stage.rs` (`rope_pairs`, `qk_norm`, `attn_gate`, RoPE por capa, cuatro normas con dos eps, RMS del embedding, escala y softcap). Modelo sintético en `testing.rs` y tests.
2. `models.rs`: `ModelId` nuevo con el GGUF y el tokenizer de arriba y sus espejos; KV 13 312 bytes por posición y 81 788 928 fijos.
3. Manifiesto con `iamule manifest` (necesita el GGUF real, o al menos comprobar que el subcomando admite la cabecera) y brazo en `manifest.rs`.
4. `client.rs`: plantilla, escapado de `<|`, paradas `<|eot|>` y `<|end_of_text|>`, nivel de razonamiento (propongo `low` y respuesta directa en el chat, como con gpt-oss).
5. `tools.rs`: dialecto `atem` (escribir y leer). Es la parte que justifica el modelo; sin ella, poco valor para agentes.
6. `llama.rs`: `muse_glimmer_matches_llama_cpp`. No tocar `catalogue.rs`; `ladder.rs` no (se elige a mano).
7. READMEs (ambos), `NOTICE` y `CHANGELOG`.

## Sin GPU y con GPU

**En el PC sin GPU:** pasos 1, 2, 4, 5 y 7 con modelos sintéticos; comparar el texto de la plantilla y las llamadas con el `.jinja`; `cargo test`, `clippy` y `fmt`. Solo con RAM suficiente (24–32 GB) y descargando 15,7 GB: manifiesto, comprobación de cabeceras y paridad en CPU (lenta).

**En la RTX 3060 Ti (8 GB):**
1. Descargar y verificar el GGUF; generar el manifiesto si no se hizo.
2. Paridad candle ↔ `llama.dll` b12835, con prompts de **más de 2048 tokens** (para ejercitar la ventana). Con 8 GB, con capas parciales o en CPU.
3. Confirmar que b12835 carga el GGUF de 1.5 y responde con sentido (`IAMULE_GPU_LAYERS` ≈ 20).
4. Calidad de la plantilla con razonamiento `8` y una vuelta completa de herramientas.
5. Velocidad con capas parciales y, si hay más equipos, reparto en tres. El umbral de 121,65 tok/s es de Qwen3-4B y no aplica aquí; habría que medir la referencia propia con `llama-bench`.

## No confirmado

- Que b12835 y candle den la salida correcta con este GGUF (no se ha cargado nada).
- La compilación exacta de llama.cpp que publica la visión de 1.5 (irrelevante para texto).
- Las cifras de calidad de Meta (ficha) no se han contrastado; [Artificial Analysis](https://artificialanalysis.ai/articles/meta-muse-glimmer-1-5) le da 31 en su índice v5.1, frente al 34 (v5.0.2) de la ficha.
- El blog de Meta se cita por los resultados de búsqueda; no se ha leído entero.
