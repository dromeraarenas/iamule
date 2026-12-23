# Capacidades de los modelos

El selector de modelo del chat muestra de cada modelo una **valoración orientativa**, de 1 a 4 estrellas, en tres capacidades: razonamiento, código y agentes. Lo que no está valorado figura como «sin datos».

- Las estrellas viven en `ModelId::stars` (`crates/iamule/src/models.rs`); la API las sirve en `GET /api/models`.
- **Agentes:** si `tools::dialect(modelo)` devuelve `None` (IAMule no sabe manejar sus herramientas), no hay estrellas de agentes.
- Un modelo nuevo entra como «sin datos» en las tres hasta que el usuario dé sus estrellas (ver «Añadir un modelo» en [AGENTS.md](../AGENTS.md)).

## Tabla

| Modelo (`--model-id`) | Razonamiento | Código | Agentes |
|---|---|---|---|
| `qwen3.5-0.8b` | ★☆☆☆ | ★☆☆☆ | sin datos |
| `qwen3.5-2b` | ★☆☆☆ | ★☆☆☆ | sin datos |
| `qwen3-4b` | ★★☆☆ | sin datos | sin datos |
| `qwen3-4b-2507` | sin datos | sin datos | sin datos |
| `qwen3.5-4b` | ★★★☆ | ★★☆☆ | ★★☆☆ |
| `nemotron-bolt-e2b` | sin datos | sin datos | sin datos |
| `nemotron-bolt-e4b` | ★★☆☆ | sin datos | sin datos |
| `qwen3.5-9b` | ★★★☆ | ★★☆☆ | ★★☆☆ |
| `sensenova-loop-9b` | sin datos | sin datos | sin datos |
| `qwen3-14b` | ★★☆☆ | ★☆☆☆ | ★☆☆☆ |
| `minicpm5-15b-a2.5b` | sin datos | sin datos | sin datos |
| `gpt-oss-20b` | ★★☆☆ | ★★☆☆ | sin datos |
| `gemma-4-26b-a4b` | ★★★☆ | ★★★☆ | sin datos |
| `inkling-2-mini` | sin datos | sin datos | sin datos |
| `qwen3.8-27b` | ★★★★ | ★★★★ | ★★★★ |
| `raon-1-mini` | sin datos | sin datos | sin datos |
| `glm-4.7-flash` | ★★☆☆ | sin datos | sin datos |
| `muse-glimmer-1.5-30b` | sin datos | sin datos | sin datos |
| `nemotron-3.5-lightning-30b-a3b` | ★★★☆ | ★★☆☆ | ★★☆☆ |
| `nemotron-cascade-3-30b-a3b` | sin datos | sin datos | sin datos |
| `qwen3-30b-a3b` | ★★☆☆ | sin datos | sin datos |
| `qwen3-30b-a3b-2507` | sin datos | sin datos | sin datos |
| `nanbeige4.3-33b` | sin datos | sin datos | sin datos |
| `qwen3.5-35b-a3b` | ★★★☆ | sin datos | sin datos |
| `qwen3.6-35b-a3b` | ★★★☆ | ★★★☆ | ★★☆☆ |
| `qwen4-35b-a3b` | sin datos | sin datos | sin datos |
| `maxwell-v1-flash` | sin datos | sin datos | sin datos |
| `flint-v1.1` | sin datos | sin datos | sin datos |
| `glm-4.5-air` | ★★★☆ | sin datos | sin datos |
| `qwen3.5-122b-a10b` | ★★★★ | ★★★☆ | ★★★☆ |
| `hy3` | ★★★★ | ★★★★ | sin datos |
| `glm-5.3-flash` | ★★★★ | ★★★★ | ★★★★ |
| `qwen3.5-397b-a17b` | ★★★★ | ★★★☆ | ★★★☆ |
