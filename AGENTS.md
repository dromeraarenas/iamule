# Reglas para agentes de IA en IAMule

Guía común y pública para cualquier agente de IA que trabaje en este repositorio.

## Por dónde empezar

- Visión general y uso: [README.md](README.md)
- Mapa de crates y módulos: [ARCHITECTURE.md](ARCHITECTURE.md)
- Flujo de contribución, CI y releases: [CONTRIBUTING.md](CONTRIBUTING.md)
- Base de conocimiento de rendimiento: [docs/2026-11-28-velocidad-gpu-informe.md](docs/2026-11-28-velocidad-gpu-informe.md) y [docs/2026-11-28-gpu-perfil.md](docs/2026-11-28-gpu-perfil.md) (cifras de candle y `llama.dll`, configuración del backend opcional y experimentos medidos y descartados).

## Idiomas

- `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `NOTICE`, `CLA.md`, workflows y comentarios de scripts: **inglés**.
- Comentarios del código, nombres de test y mensajes de error en `crates/**/*.rs`: **inglés** (los únicos textos en español en Rust son etiquetas de la interfaz de escritorio y del asistente de instalación, y datos de prueba/vocabulario).
- `AGENTS.md`, `docs/` y actas: **español**.
- `README.es.md` es la traducción al español de `README.md`: cualquier cambio en uno se hace también en el otro.

## Calidad: al terminar cualquier trabajo

1. **Principios SOLID, prácticos y no estrictos:** responsabilidades claras e interfaces pequeñas, pero sin sobreingeniería (nada de capas, traits o abstracciones que hoy no hacen falta). La arquitectura hexagonal también es pragmática: se evalúa al final, no se reestructura a mitad de un trabajo.
2. **Pasada de simplificación** sobre los cambios (reutilizar, simplificar, eficiencia) y aplicar lo que mejore el código.
3. **Revisión independiente** antes de dar por terminado el trabajo y dejar en verde:
   - `cargo test --release -- --skip models::tests`
   - `cargo clippy --all-targets --release` (sin avisos)
   - `cargo fmt --check`
4. **Umbral de rendimiento:** una tarea de velocidad no se da por terminada ni se fusiona hasta igualar o superar, en el mismo equipo y con el mismo modelo, la referencia medida del motor competidor. Para la issue #2: **≥ 121,65 tok/s** en la RTX 3060 Ti con Qwen3-4B-Q4_K_M (lo que mide llama.cpp b12835 aquí), no los ~110 tok/s originales.

## Git

- No hacer `git commit` ni `git push` sin que se pida explícitamente.
- `git add` con ficheros concretos, nunca `git add -A`.
- Sin atribución a ninguna IA en commits ni PRs.
- Antes de publicar o recomendar un push al repo público, auditar que no se incluye nada privado: `git status --short --untracked-files=all` y `git grep -I -n -i -E 'token|password|secret|api[_-]?key|Bearer|http://[^/]+:[^@/]+@|C:\\Users\\' HEAD`. El repo público lleva solo código y documentación de IAMule.

## Tests con modelos reales

- Los tests `--ignored` cargan un modelo cada uno en memoria: ejecutarlos siempre con `-- --ignored --test-threads=1` para no cargar varios a la vez.

## Trampas del proyecto

- No matar `iamule.exe` por nombre de imagen (por ejemplo `taskkill /IM iamule.exe`): puede haber un nodo del usuario en marcha.
- Con un nodo abierto en Windows, el sistema bloquea `target\release\iamule.exe` al compilar.

## Ficheros de modelos

- Un modelo está verificado solo si existe `<fichero>.verified` junto al `.gguf` (tamaño y SHA-256 comprobados).
- Un `.prefetch` o `.part` es una descarga en curso: no borrarlo ni moverlo.
- En los modelos troceados (`-0000N-of-0000M`), el primer trozo puede ser diminuto a propósito (solo cabecera, para la red); no es una descarga rota.

## Recetas

### Añadir un modelo

1. **`crates/iamule/src/models.rs`**: añade las constantes `ModelFile` (URL, tamaño, SHA-256, tokenizer y espejo), la variante de `enum ModelId` y sus brazos en los métodos del enum.
2. **`crates/iamule/src/manifest.rs`**: añade el brazo en `Manifest::builtin` con `include_str!("../manifests/<id>.json")` (generado con la receta «Añadir un manifiesto»).
3. **`crates/iamule/src/client.rs`**: añade la plantilla de chat y los tokens de parada del modelo.
4. **`crates/iamule/src/llama.rs`**: añade la prueba de paridad `*_matches_llama_cpp` frente a llama.cpp.
5. **`crates/iamule-model/src/stage.rs`** (y, solo si la arquitectura lo requiere, módulos existentes como `moe.rs`, `rope.rs`, `kda.rs`, `mla.rs` o un bloque nuevo) y **`crates/iamule-model/src/testing.rs`** (modelo sintético si los tests lo necesitan).
6. **No editar `crates/iamule/src/catalogue.rs`**: deriva el catálogo automáticamente desde `ModelId`.
7. **`crates/iamule/src/ladder.rs`**: se toca solo si el modelo debe entrar en la escalera automática (los modelos de catálogo que se eligen a mano con `--model-id`, como `GptOss20b` o `Raon1Mini`, no la tocan).
8. **Estrellas:** un modelo nuevo entra como «sin datos» en razonamiento, código y agentes (su brazo en `ModelId::stars`, en `models.rs`) hasta que el usuario dé sus estrellas; entonces se apuntan ahí y en [docs/2026-12-22-capacidades-modelos.md](docs/2026-12-22-capacidades-modelos.md).

Se valida con:
- Tests rápidos: `manifest::tests::model_ids_have_cli_names`, `manifest::tests::builtin_manifests_parse_and_cover_every_piece`, `manifest::tests::builtin_manifests_have_real_piece_hashes`, `models::tests::every_pinned_file_has_a_modelscope_mirror`.
- Tests con ficheros reales (`-- --ignored --test-threads=1`): `manifest::tests::builtin_manifests_match_the_layout_of_the_real_headers` y el `*_matches_llama_cpp` del modelo.

### Añadir un manifiesto

1. Genera el JSON con el subcomando oculto `iamule manifest` (`ManifestArgs` y `sources` en `crates/iamule/src/manifest.rs`):
   ```text
   iamule --model-id <id> manifest [--sha256 <hex>] [--mtp-from <FILE>]... <GGUF>... > crates/iamule/manifests/<nombre>.json
   ```
   - `--sha256 <hex>` solo afecta al primer GGUF (el que nombra `--model-id`).
   - `--mtp-from <FILE>` es repetible: un safetensors con la capa MTP por trozo, en el orden en que el manifiesto los lista.
   - En modelos troceados, pasa **todos** los GGUF y en orden (su número debe coincidir con `ModelId::files()`).
2. Enlaza el JSON en `Manifest::builtin` dentro de `crates/iamule/src/manifest.rs`.

Se valida con:
- `manifest::tests::builtin_manifests_parse_and_cover_every_piece`
- `manifest::tests::json_round_trips_and_validation_catches_bad_manifests`
- `manifest::tests::the_cli_pins_every_gguf_of_a_split_model_in_order`

### Medir rendimiento

1. Ejecuta en el mismo equipo y con el mismo modelo, sin compilaciones ni otras cargas pesadas en paralelo:
   - Pipeline de IAMule (`crates/iamule/src/bench.rs`): `iamule bench --model <gguf> --stages 1 --rtt-ms 0`
   - Autoprueba local frente a red (`crates/iamule/src/selftest.rs`): `iamule test`
   - Microbenchmark de kernels CPU: `cargo run --release -p iamule-model --example cpu_kernels -- --only q4k --rows 1,5,16`
   - Tiempo de atención en decodificación: `cargo test --release -p iamule-model time_attend_decode -- --ignored --nocapture --test-threads=1`
   - Referencia competidora con `llama-bench` de la misma versión de llama.cpp: `llama-bench -m <gguf> -p 512 -n 48 -r 3 -ngl 99`
2. Anota las cifras comparables en `docs/2026-11-28-velocidad-gpu-informe.md` y en el acta del trabajo.
3. Aplica el umbral de la sección **Calidad** (≥ 121,65 tok/s en la RTX 3060 Ti con Qwen3-4B-Q4_K_M para paridad con llama.cpp b12835).
