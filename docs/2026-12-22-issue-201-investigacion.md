# Issue #201: Nemotron-Labs-Cascade-3-30B-A3B (investigación, 2026-12-22)

Código leído: `C:\iamule-wt\issue-234` (commit b366070). No se compiló, no se cargó ningún modelo ni se bajaron pesos: solo configs, tokenizers y cabeceras GGUF por rangos.

## Veredicto

**Viable y barato.** El modelo existe y es como dice la issue. Es la misma arquitectura que Nemotron-3.5-Lightning-30B-A3B, que IAMule ya soporta: mismos 401 tensores con las mismas formas y el mismo vocabulario. No hace falta código de capas nuevo. El trabajo está en el catálogo, el formato de los resultados de herramientas y la elección del GGUF.

Riesgos: no hay GGUF oficial de NVIDIA ni de ggml-org; no cabe en una sola GPU de 8 GB; y el modelo razona por defecto, mientras que IAMule no separa el razonamiento en la respuesta.

## El modelo

- [Ficha](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B): repo creado el 2026-12-18, revisión `69f8b67`, sin restricción de acceso. 31.577.937.344 parámetros, unos 3B activos. Post-entrenado desde Nemotron-3-Nano-30B-A3B-Base con Cascade RL, para programación con agentes y uso de herramientas.
- Licencia: **OpenMDW-1.1** ([texto](https://openmdw.ai/license/1-1/)), la misma que Lightning.
- [config.json](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/main/config.json): `NemotronHForCausalLM`; 52 bloques (23 Mamba2, 23 MoE, 6 de atención completa sin RoPE efectivo); oculto 2688; 128 expertos relu² (6 por token) de 1856 y uno compartido de 3712; 32 cabezas y 2 KV; Mamba2 con estado 128, convolución 4 y 8 grupos; vocabulario 131.072; contexto 1.048.576 (Lightning declara 262.144 en su GGUF).

## GGUF

NVIDIA solo publica safetensors (63 GB). Todo lo GGUF es de la comunidad. Hashes y tamaños son los LFS que da la API de Hugging Face, no comprobados sobre el fichero.

| Repo | Fichero | Bytes | SHA-256 |
|---|---|---|---|
| [Jpluethe](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | cascade-3-Q4_0-experts-Q8_0.gguf | 18.898.091.424 | `7c339b1f80e0087f77f35e75eaf4479d0970d4ee775e9390a2b93e7483548b48` |
| Jpluethe | cascade-3-Q4_K_M.gguf | 24.515.129.760 | `bfd84c35ff27b8e539d92d7bc4af7541cf7aa506c1df13bf4ba03d75b930f7ec` |
| [bartowski](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | ...-Q4_0.gguf | 18.272.333.056 | `5cbf353d79c5ce80c30d2ff8b55024e7f7f0391c7cdf233e061ec053b658c3c9` |
| bartowski | ...-Q4_K_M.gguf | 24.725.747.968 | `03a38c83897fe361cd2f30dd0e53c86dcbe76049191f590ef5c2ab279415501a` |
| bartowski | ...-Q5_K_M.gguf | 26.212.523.776 | `b1a8cfbb4d57fc4f65672af7ca24116ece09d82745e0f1da1580df8230aacd42` |
| bartowski | ...-Q8_0.gguf | 33.585.503.488 | `82900b52e767786fe6511b198df0c92202a45fbec642801479dcbc16b4f69537` |

Hay además otros repos (mradermacher, netprojects, Xylolabs, prithivMLmods, etc.).

**Recomendado: el Q4_0 + expertos de Jpluethe.** Comparada la cabecera con el Q4_0 de ggml-org que IAMule usa para Lightning: mismos tensores, formas y **tipo de cuantización tensor a tensor** (237 F32, 118 Q8_0, 46 Q4_0). Pegas: autor desconocido (él mismo lo llama experimental, sin imatrix) y **no tiene espejo en ModelScope** (404).

Alternativa: el Q4_0 de bartowski. Autor más conocido y con espejo en ModelScope, pero mezcla Q4_0, Q4_1, Q5_0 y Q8_0 (p. ej. `ssm_in` en Q4_0 y dos `ffn_down_exps` en Q4_1): habría que confirmar que los kernels CPU y CUDA cubren esa mezcla. Los Q4_K_M "de 30B" son en realidad casi todo Q5_0 en los expertos (1856 y 2688 no son múltiplos de 256) y ocupan unos 24,5 GB sin ventaja para nosotros.

## Tokenizer, plantilla y herramientas

- [tokenizer.json](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/main/tokenizer.json): 17.078.326 bytes, SHA-256 `3e2ca77237bf38244493a2cc8259ee308923fe008459f886178a523b981f66f8`. Respecto al de Lightning solo cambia el `post_processor` (añade `<s>` si se piden tokens especiales). IAMule codifica con `add_special = false` (`client.rs:359`), así que no afecta. Sin espejo en ModelScope en esa ruta (404).
- BOS: `tokenizer_config` dice `add_bos_token: false`, pero los GGUF traen `add_bos_token = true` (Lightning, `false`). La plantilla no escribe `<s>`. Vigilarlo en la prueba de paridad.
- Parada: `<|im_end|>` (11) y `</s>` (2). IAMule ya para en `<|im_end|>` para Lightning.
- Plantilla: ChatML. Razonando (por defecto) la respuesta abre con `<think>`; con `enable_thinking=false`, con `<think></think>`, igual que Lightning.
- Herramientas: listadas en XML tras el texto de sistema; llamadas `<tool_call>\n<function=nombre>\n<parameter=p>\nvalor\n</parameter>\n</function>\n</tool_call>` (parser `qwen3_coder` en vLLM). Es lo que ya hace `Dialect::Lightning`.
- **Diferencia con Lightning:** los resultados van en un turno de rol `tool` (`<|im_start|>tool`), no `user`. Varios resultados seguidos comparten turno.
- Otras diferencias de plantilla (`truncate_history_thinking` pasa a `False` por defecto) no cambian nada con el razonamiento vacío.
- **Aviso:** quien hizo el GGUF de Jpluethe [indica](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) que en su ejemplo la llamada automática a herramientas falló sin razonamiento. Es una sola muestra, pero el modelo está entrenado para razonar.

## llama.cpp

Soportado como `nemotron_h_moe` desde el [PR #18058](https://github.com/ggml-org/llama.cpp/pull/18058) (fusionado el 2025-12-16), [primera etiqueta b7418](https://github.com/ggml-org/llama.cpp/commit/2995341730f18deb64faa4538bda113328fd791f). El b12835 de referencia del proyecto es posterior. No he ejecutado Cascade 3 en llama.cpp.

## Memoria y hardware

- Pesos: 18,9 GB (17,6 GiB) con el Q4_0 recomendado.
- Por conversación: 47,6 MiB fijos de Mamba2 más 6 KiB por posición (lo de Lightning). Con 8k tokens, unos 95 MiB.
- **Una GPU de 8 GB no basta.** Varios nodos sí, porque las piezas y el reparto de expertos de Lightning valen tal cual. Dos de 8 GB no llegan; tres van muy justas (estimación mía, sin medir); con nodos mezclados GPU y CPU, o un PC de 32 GB de RAM, hay holgura.
- El coordinador necesita unos 0,75 GB de tensores de los extremos.
- El backend `llama.dll` solo sirve modelos densos: esto va por candle.
- No hay en `docs/` ninguna cifra de velocidad de Lightning, así que no puedo prever tok/s.

## Qué le falta a IAMule

| Capa | Estado |
|---|---|
| Carga GGUF `nemotron_h_moe` (`stage.rs`) | Hecho |
| Mamba2, MoE relu², atención completa | Hecho |
| Reparto entre nodos y piezas de expertos | Hecho (mismos bloques MoE que Lightning) |
| Tokenizer y cabeceras ChatML | Falta solo el brazo del modelo nuevo |
| Lista de herramientas y llamadas | Hecho (`Dialect::Lightning`) |
| Resultados de herramientas en rol `tool` | **Falta** |
| Catálogo, manifiesto, constantes | **Falta** |
| Separar el razonamiento en la respuesta | No existe para ningún modelo |
| Deshacer posiciones de la caché | No (igual que Lightning): sin especulación |

## Pasos de implementación

1. `models.rs`: constantes del GGUF y del tokenizer, variante `ModelId` (p. ej. `NemotronCascade3_30bA3b`) y los mismos brazos que `NemotronLightning30bA3b` (`is_moe`, KV 6144, estado fijo, sin borrador, `rolls_back` falso).
2. `manifest.rs` y manifiesto: con la disposición idéntica, los rangos saldrán como los de Lightning, pero hay que generarlo con `iamule manifest` sobre el GGUF completo (necesita sus hashes por pieza). Añadirlo a las listas de los tests (52 bloques, 128 expertos).
3. `client.rs`: cabecera `assistant` = `<|im_start|>assistant\n<think></think>` y `tool` = `<|im_start|>tool\n`.
4. `tools.rs`: dialecto como Lightning con resultados en rol `tool` (variante nueva de `Dialect`), y actualizar el texto de `unsupported`.
5. Tests de la plantilla comparando con la salida real del Jinja. Revisar de paso los saltos de línea: `written()` hace `trim()` del contenido y la plantilla deja un `\n` antes de `<|im_end|>` en turnos con llamadas o resultados, y `<think></think>\n<tool_call>` cuando no hay texto. Puede que Lightning ya se desvíe ahí (**sin confirmar**).
6. `llama.rs`: `nemotron_cascade3_matches_llama_cpp` (puede recortarse a 6 bloques, como `first6` de Lightning).
7. Contexto: el GGUF declara 1M; comprobar que nada reserva por `max_positions` o fijar un tope (262.144 como Lightning).
8. README, README.es, CHANGELOG (0.12.2) y `docs/design.md`. Fuera de la escalera automática.

## Sin GPU (PC del trabajo)

- Pasos 1, 3, 4, 5, 7 y 8, con los tests rápidos, clippy y fmt.
- El manifiesto, si se dispone de disco para bajar 18,9 GB (generarlo no carga el modelo).
- La paridad recortada en CPU con `llama.dll`, si hay disco y RAM.

## A validar en la RTX 3060 Ti

- Paridad con llama.cpp (incluido el BOS) en CUDA.
- Reparto real entre varios nodos con el modelo completo.
- tok/s y VRAM ocupada, frente a `llama-bench` en la misma máquina.
- Llamadas a herramientas con un agente real (OpenCode) sin razonamiento. Si fallan a menudo, decidir si se activa el razonamiento, lo que exige separarlo en `reasoning_content` antes (tarea aparte).

## Decisiones para el usuario

1. GGUF: Jpluethe (idéntico a lo ya soportado, autor desconocido, sin espejo), bartowski (con espejo, mezcla por comprobar) o convertir uno propio desde los safetensors (bajar 63 GB y publicarlo).
2. Razonamiento desactivado en esta primera versión (lo propuesto, coherente con el resto) o hacer antes la separación del razonamiento.
