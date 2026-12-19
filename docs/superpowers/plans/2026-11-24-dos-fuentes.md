# Dos fuentes de descarga — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** que las piezas y los ficheros del modelo se bajen de Hugging Face y de ModelScope a la vez, pieza a pieza, sin aceptar nunca un byte sin su SHA-256.

**Architecture:** una función `models::mirrors(url)` da las fuentes de cada fichero (Hugging Face y su espejo de ModelScope). Los ficheros enteros, las cabeceras y `PieceStore::fetch` prueban las fuentes en orden. La descarga de muchas piezas (`PieceStore::fetch_all`) usa una cola común y un hilo por fuente; una pieza fallida vuelve a la cola para otra fuente, y al final la fuente libre repite la pieza que la lenta aún baja.

**Tech Stack:** Rust, `ureq` (síncrono), hilos de `std`, servidor HTTP de pruebas `testserver.rs`.

**Spec:** `docs/superpowers/specs/2026-11-24-dos-fuentes-design.md`

## Global Constraints

- Sin `git commit` ni `git push`: el usuario commitea. `git add` nunca con `-A`.
- Verde al final de cada tarea: `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release` sin avisos, `cargo fmt --check`. Los tests de `models::tests` que se añadan o toquen se pasan aparte: `cargo test --release -p iamule models::tests::<nombre>` (4 de ese módulo fallan solo en este PC, por eso se saltan en la orden global).
- Comandos lentos en segundo plano y vigilados (`CARGO_BUILD_JOBS=4`: poca RAM); primer plano con timeout ≤ 30 s; Grep con `path` acotado. Nunca `taskkill /IM iamule.exe`. PowerShell 5.1 sin `&&`.
- Sin release ni zip, y sin pruebas reales con otros PCs (decisión del usuario, 24-nov): solo tests automáticos.
- Ningún byte aceptado sin su SHA-256: piezas y cabeceras contra el manifiesto compilado; ficheros enteros contra `ModelFile::sha256`.
- URL de ModelScope: `https://www.modelscope.cn/models/<dueño>/<repo>/resolve/master/<fichero>` a partir de `https://huggingface.co/<dueño>/<repo>/resolve/main/<fichero>`; dueño `zai-org` → `ZhipuAI`, el resto igual. Otras URL: una sola fuente.
- Sin opción nueva para el usuario. Sin protocolo de red nuevo (la versión de red no cambia).
- Inglés en el código, estilo del código vecino (comentarios con frases completas). SOLID práctico: nada de traits ni capas que hoy no hagan falta.

## Review Focus

1. **Una fuente que se queda colgada a mitad de pieza** (acepta la conexión y no manda nada): la descarga acaba con la otra fuente, sin esperar al tiempo de espera de la colgada. Test en la tarea 3 (`a_held_source_does_not_hold_the_download`).
2. **Una fuente que da bytes malos en todas las piezas:** ninguna pieza suya entra, la descarga acaba con la otra, y la mala queda apartada en vez de repetir sin fin. Test en la tarea 3 (`a_corrupt_source_never_gets_a_piece_in`).
3. **Cancelar mientras los dos hilos bajan:** `fetch_all` vuelve con «cancelled» poco después (entre trozos de 16 MB), sin dejar hilos bajando. Test en la tarea 3 (`cancel_stops_every_source`).
4. **Un `.part` de un fichero entero empezado en una fuente:** se continúa desde la otra fuente sin volver a empezar (los bytes son los mismos). Test en la tarea 2 (`a_download_resumes_from_the_other_source`).
5. **Un fichero con una sola fuente** (URL que no es de Hugging Face, como las de los tests o las bibliotecas CUDA): todo funciona como hoy, con un hilo. Test en la tarea 3 (`one_source_fetches_everything`).

---

### Task 1: las fuentes de un fichero

**Files:**
- Modify: `crates/iamule/src/models.rs` (junto a `http()`)

**Interfaces:**
- Produces: `pub(crate) fn mirrors(url: &str) -> Vec<String>`: la URL tal cual primero, después su espejo de ModelScope si la URL es de Hugging Face; nunca vacía.
- Produces (solo tests): `#[cfg(test)] pub(crate) fn set_mirrors(url: &str, others: Vec<String>)`: fija, para todo el proceso, las fuentes adicionales de `url` (los hilos de la tarea 3 no heredan un `thread_local`). Las URL de los servidores de prueba son únicas por puerto, así que los tests no se pisan.

- [ ] **Step 1: tests que fallan** en `models::tests`:
  - `mirrors_of_hugging_face_add_modelscope`: `mirrors("https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf")` == `[esa URL, "https://www.modelscope.cn/models/Qwen/Qwen3-14B-GGUF/resolve/master/Qwen3-14B-Q4_K_M.gguf"]`.
  - `mirrors_rename_zai_org`: la URL de `model-00048-of-00048.safetensors` de `zai-org/GLM-4.7-Flash` da como segunda `https://www.modelscope.cn/models/ZhipuAI/GLM-4.7-Flash/resolve/master/model-00048-of-00048.safetensors`.
  - `mirrors_of_other_urls_are_just_them`: `mirrors("http://127.0.0.1:1234/file") == ["http://127.0.0.1:1234/file"]`, y lo mismo con una URL de las bibliotecas CUDA de `cuda_libs.rs`.
  - `every_pinned_file_has_a_modelscope_mirror`: para cada `ModelId` (`file()`, `tokenizer()`, `draft()`, `mtp()`), `mirrors(url).len() == 2`.
  - `set_mirrors_adds_test_sources`: tras `set_mirrors(u, vec![v])`, `mirrors(u) == [u, v]`.
- [ ] **Step 2:** `cargo test --release -p iamule models::tests::mirrors` y `...::set_mirrors` → fallan (no existe `mirrors`).
- [ ] **Step 3:** implementar `mirrors` y `set_mirrors` (un `Mutex<HashMap<String, Vec<String>>>` estático bajo `cfg(test)`).
- [ ] **Step 4:** los mismos tests → pasan; luego las tres órdenes globales.

### Task 2: ficheros enteros, cabeceras y piezas sueltas prueban las fuentes en orden

**Files:**
- Modify: `crates/iamule/src/models.rs` (`transfer`, `download`)
- Modify: `crates/iamule/src/store.rs` (`PieceStore::fetch`, `PieceStore::header`)
- Modify: `crates/iamule/src/testserver.rs` (`Mode::Gone`)

**Interfaces:**
- Consumes: `mirrors`, `set_mirrors` (tarea 1).
- Produces: `transfer` recibe la URL a usar (`url: &str`) en vez de leer `file.url`. `download(file, dir, progress)` mantiene su firma. `PieceStore::fetch(&self, id)` y `header` mantienen la suya.
- Produces: `fn fetch_piece_from(&self, id: &PieceId, source: usize, stop: &dyn Fn() -> bool) -> Result<()>` en `store.rs` (privada al módulo o `pub(crate)`): baja la pieza entera de la fuente `source` de cada fichero de sus rangos (`mirrors(url)[source]`, o error si ese fichero no tiene tantas fuentes), la verifica y la guarda; `stop()` se consulta entre trozos y, si es cierto, devuelve un error «stopped» sin guardar nada. La usan `fetch` (con `|| false`) y la tarea 3.
- Produces: `Mode::Gone` en `testserver.rs`: toda petición recibe 404.

- [ ] **Step 1: tests que fallan:**
  - `models::tests::a_gone_source_falls_to_the_next`: servidor A en `Mode::Gone`, B normal con el mismo cuerpo; `ModelFile` con `url` = A y `set_mirrors(A, [B])`; `download` acaba y el fichero tiene el SHA esperado.
  - `models::tests::a_download_resumes_from_the_other_source` (Review Focus 4): un `.part` con la primera mitad del cuerpo ya en el directorio; A en `Mode::Gone`, B normal; tras `download`, el primer inicio de rango que llega a B (`B.starts`) es la mitad del cuerpo, no 0.
  - `models::tests::a_corrupt_source_is_left_for_the_next`: A en `Mode::Corrupt`, B normal; `download` acaba con el fichero correcto (hoy, un SHA malo descarta y falla).
  - `store::tests::a_piece_falls_to_the_other_source`: manifiesto sintético servido por A en `Mode::Gone` y B normal; `store.fetch(&id)` guarda la pieza y `store.read(&id)` la verifica.
  - `store::tests::a_header_falls_to_the_other_source`: lo mismo con `store.headers()`.
- [ ] **Step 2:** correr esos tests → fallan.
- [ ] **Step 3:** `download` recorre `mirrors(file.url)`: con cada fuente hace lo de hoy (intentos, esperas, reanudación del `.part`); si la fuente agota sus intentos o su fichero no pasa el SHA (el `.part` se borra en ese caso), pasa a la siguiente; falla solo cuando la última falla, con el error de la última y una línea por fuente en el `warn!`. `fetch` prueba `fetch_piece_from(id, k, &|| false)` para cada `k` en orden; `header` igual con `fetch_range` sobre cada fuente.
- [ ] **Step 4:** los tests nuevos pasan; los de `store::tests` y `models::tests` que ya existían siguen pasando (`cargo test --release -p iamule store::tests`, `... models::tests::` uno a uno si alguno es de los 4 que fallan en este PC); luego las tres órdenes globales.

### Task 3: muchas piezas, las dos fuentes a la vez

**Files:**
- Modify: `crates/iamule/src/store.rs` (nueva `PieceStore::fetch_all`)
- Modify: `crates/iamule/src/auto.rs` (`fetch_missing`, ~línea 862)

**Interfaces:**
- Consumes: `fetch_piece_from` (tarea 2), `mirrors`/`set_mirrors` (tarea 1).
- Produces: `pub fn fetch_all(&self, ids: &[PieceId], cancel: &AtomicBool) -> Result<()>` en `PieceStore`: guarda todas las piezas de `ids` que falten, o falla.

Reglas (de la spec, §«Cómo» 2–6):
- Un hilo por fuente (`std::thread::scope`); el número de fuentes es el máximo de `mirrors(url).len()` entre los ficheros del manifiesto que usan las piezas pedidas. Una pieza cuyo fichero no tiene la fuente `k` no la coge el hilo `k`.
- Cola común: cada hilo coge la siguiente pieza que falta y que no haya fallado ya en su fuente. Una pieza que falla (red tras los reintentos por trozo, o SHA) vuelve a la cola apuntando qué fuente falló; la fuente que falla queda apartada antes de coger otra pieza: 5 s la primera vez, el doble cada vez seguida, hasta 60 s; un éxito la devuelve a 0.
- Una pieza que ha fallado en todas las fuentes que la tienen hace fallar `fetch_all` (con el error de la última), y los demás hilos paran.
- Al final: con la cola vacía, un hilo libre coge una pieza que otro aún baja y que no ha fallado en su fuente; la primera copia verificada se guarda, y la otra para en el siguiente trozo (`stop` = `self.has(id)` o `cancel`).
- `cancel` se mira antes de cada pieza y entre trozos (`stop`); con `cancel`, `fetch_all` devuelve error «cancelled».
- Registro (`info!`): al empezar, piezas y MB; cada 100 piezas guardadas; al acabar, por fuente (host) piezas, MB y MB/s; `warn!` al apartar una fuente, con el motivo.
- `fetch_missing` en `auto.rs` llama a `store.fetch_all(&missing, cancel)` en lugar de su bucle (mantiene su `ensure!(download, …)` y su log de inicio y fin, sin duplicar lo que ya registra `fetch_all`).

- [ ] **Step 1: tests que fallan** en `store::tests` (manifiesto sintético con varias piezas, dos servidores A y B con el mismo cuerpo, `set_mirrors(A, [B])`):
  - `both_sources_fetch_pieces`: A y B normales; tras `fetch_all` de todas las piezas, todas se leen verificadas y tanto `A.starts` como `B.starts` recibieron peticiones.
  - `a_held_source_does_not_hold_the_download` (Review Focus 1): `A.hold()` antes de empezar; `fetch_all` acaba en menos de 10 s con todas las piezas verificadas (B baja también la que A tenía); después `A.release()`.
  - `a_corrupt_source_never_gets_a_piece_in` (Review Focus 2): A en `Mode::Corrupt`; `fetch_all` acaba, todas las piezas se leen verificadas; A quedó apartada: pidió menos piezas que el total (contar en `A.starts` los inicios de rango distintos y compararlos con el número de piezas).
  - `a_piece_bad_everywhere_fails_the_download`: A y B en `Mode::Corrupt`; `fetch_all` devuelve error y no queda ninguna pieza guardada.
  - `cancel_stops_every_source` (Review Focus 3): A y B con `hold()`; otro hilo pone `cancel` a los 200 ms y luego hace `release()` de los dos; `fetch_all` devuelve un error que contiene «cancelled» en menos de 5 s.
  - `one_source_fetches_everything` (Review Focus 5): sin `set_mirrors`; `fetch_all` guarda todas las piezas desde A.
- [ ] **Step 2:** correr `cargo test --release -p iamule store::tests` → los nuevos fallan (no existe `fetch_all`).
- [ ] **Step 3:** implementar `fetch_all` con las reglas de arriba y cambiar `fetch_missing`.
- [ ] **Step 4:** tests de `store::tests` y `auto::tests` → pasan; luego las tres órdenes globales.

### Task 4: cierre

**Files:**
- Modify: `README.md` (donde habla de descargas: piezas por rangos de Hugging Face → de Hugging Face y ModelScope a la vez, cada pieza comprobada con el SHA-256 que lleva el ejecutable), `HANDOFF.md` (parte (a) de «entrar en la red rápido y fiable» hecha; siguiente, (b) piezas de otros nodos).

- [ ] **Step 1:** `/simplify` sobre los cambios y aplicar lo que mejore.
- [ ] **Step 2:** `/code-review` y arreglar lo confirmado.
- [ ] **Step 3:** verde final: las tres órdenes globales y los tests nuevos de `models::tests`.
- [ ] **Step 4:** README y HANDOFF.
