# Pantalla de arranque con fases reales: plan de implementación

> **Para agentes:** SUB-SKILL OBLIGATORIA: superpowers:executing-plans (o superpowers:subagent-driven-development). Los pasos usan `- [ ]`.

**Objetivo:** al abrir la app, una lista con lo que se está cargando, y entrar sola cuando todo está listo.

**Arquitectura:** el nodo escribe su fase en `identity.startup.json`; el tipo vive en `iamule-control`, que comparten nodo y app. La app lo lee junto a su sondeo, una función pura decide qué pasos enseñar y cuándo entrar, y una página Slint los pinta encima de todo.

**Diseño:** `docs/superpowers/specs/2026-12-23-pantalla-de-arranque-design.md`

## Restricciones globales

- Cuatro pasos: Arrancando, Buscando nodos, Cargando el modelo, Preparándolo.
- Las descargas no retienen la pantalla. **Entrar de todos modos**: al fallar un proceso, o a los 60 s sin avanzar.
- Solo al abrir la app (si ella arranca el nodo) y tras la pregunta del primer arranque.
- No se toca `identity.status.json` ni la versión web.
- Código, comentarios, nombres de test y `msgid` en inglés; traducción en `lang/es` (y `lang/en`, `.pot`).
- **No hacer `git commit`** sin que el usuario lo pida. Sin atribución a IA.
- Trabajo en `C:\iamule-wt\primera-experiencia`, rama `primera-experiencia`.
- Comandos largos en segundo plano.

## A vigilar en la revisión

Cada línea tiene su test en la tarea indicada.

1. Fichero de fase de un arranque anterior que dice «ready» → se borra antes de lanzar (tarea 1).
2. Fichero a medias, corrupto o con una fase desconocida → se trata como «sin fase», sin fallar (tarea 1).
3. El proceso del nodo muere mientras carga → botón con el motivo, sin esperar 60 s (tarea 3).
4. La carga falla y el nodo reintenta: la fase no avanza → botón a los 60 s (tarea 3).
5. La fase llega a «ready» antes de que responda la API → no se entra sin la lista de modelos (tarea 3).

---

### Tarea 1: la fase de arranque (`iamule-control`)

**Ficheros:**
- Crear: `crates/iamule-control/src/startup.rs` (con sus tests)
- Modificar: `crates/iamule-control/src/lib.rs` (módulo y `pub use`), `crates/iamule-control/src/supervisor.rs` (`Supervisor::start`)

**Produce:**

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "kebab-case")]
pub enum Startup {
    Starting,
    Downloading,
    Loading { model: String },
    Warming { model: String },
    Ready,
    Nothing { why: Idle },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Idle { NotSharing, NoDownload, NothingToTake }

pub fn startup_file(base: &Path) -> PathBuf;          // base.with_extension("startup.json")
pub fn write_startup(base: &Path, phase: &Startup);   // temp file + rename; a failure only warns
pub fn read_startup(base: &Path) -> Option<Startup>;  // None: missing, unreadable or unknown
```

`base` puede ser la identidad o el fichero de estado: dan la misma ruta.

- [ ] **Paso 1: tests que fallan**
  - `a_phase_written_beside_the_identity_is_read_back`: `write_startup(dir/identity.key, Loading{model:"qwen3-4b"})`; `read_startup(dir/identity.status)` devuelve lo mismo y existe `dir/identity.startup.json`.
  - `a_broken_or_unknown_phase_reads_as_none`: sin fichero, con `{"phase":"loa` y con `{"phase":"teleporting"}` → `None`.
  - En `supervisor.rs`, `starting_removes_the_phase_of_an_earlier_run`: con un `Ready` escrito, tras `start` (con el doble de ejecutable que ya usan los tests de ese módulo) `read_startup` no devuelve `Ready`.
- [ ] **Paso 2:** `cargo test --release -p iamule-control startup` → fallan.
- [ ] **Paso 3:** implementar. En `start`, borrar `startup_file(&self.identity)` justo antes de `self.launch`.
- [ ] **Paso 4:** `cargo test --release -p iamule-control` → en verde.

### Tarea 2: el nodo marca su fase (`iamule`)

**Ficheros:**
- Modificar: `crates/iamule/src/peers.rs` (o donde esté `PeerTable`), `crates/iamule/src/auto.rs` (`load`, `Adjuster::grow`, `grown`, `follow_memory`), `crates/iamule/src/main.rs` (`Round::serve`, `join`, camino de capas fijas)

**Consume:** `Startup`, `Idle`, `write_startup`.
**Produce:** `PeerTable::set_startup(&self, phase: &Startup)`; escribe junto al fichero de estado publicado, y no hace nada si la tabla no publica.

| Dónde | Fase |
|---|---|
| `Round::serve`, tras obtener `status_file` | `Starting` |
| `ladder_auto` / `fixed_auto` cuando tienen algo que descargar, antes de bajar | `Downloading` |
| `Round::serve` sin `auto` (no se permite descargar) | `Nothing { NoDownload }` |
| `join` pedido por no compartir, y `!ready` en capas fijas | `Nothing { NotSharing }` / `Nothing { NoDownload }` |
| `load`, si `fetch_missing` tiene piezas que bajar | `Downloading` |
| `load`, antes de `build_held` | `Loading { model }` |
| `load`, antes de `warm_up` | `Warming { model }` |
| `grown`, rama `Ok`, tras `announce`; capas fijas, al publicar la tabla | `Ready` |
| `follow_memory`, `Change::Hold` sin nada cargado ni creciendo | `Nothing { NothingToTake }` |

En capas fijas, `Loading` y `Warming` se escriben con `write_startup` (la tabla aún no existe). `join` recibe el `Idle` como parámetro.

`load` corre en tareas aparte: pásale un `Arc<Mutex<PeerTable>>`, no el `Adjuster`.

- [ ] **Paso 1: tests que fallan**
  - `a_published_table_writes_the_startup_phase_beside_its_status` (junto a los tests de `PeerTable`).
  - En `auto.rs`, sobre el arnés de los tests de `Adjuster` con modelo sintético: `a_node_that_takes_layers_ends_ready` (última fase `Ready`) y `a_node_with_nothing_to_take_says_so` (`Nothing { NothingToTake }`).
- [ ] **Paso 2:** `cargo test --release -p iamule startup` → fallan.
- [ ] **Paso 3:** implementar la tabla.
- [ ] **Paso 4:** `cargo test --release -p iamule -- --skip models::tests` → en verde.

### Tarea 3: qué enseñar y cuándo entrar (`iamule-desktop`)

**Ficheros:**
- Crear: `crates/iamule-desktop/src/startup.rs` (con sus tests)
- Modificar: `crates/iamule-desktop/src/lib.rs`

**Consume:** `Startup`, `Idle`.
**Produce:**

```rust
pub const STALL: Duration = Duration::from_secs(60);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark { Pending, Running, Done, Skipped }
pub struct Seen<'a> {
    pub phase: Option<&'a Startup>,
    pub api_answering: bool,      // it answered anything, even "starting"
    pub ready_api: bool,          // status and model library received
    pub failed: Option<&'a str>,  // why a process is gone
}
pub struct View {
    pub marks: [Mark; 4],
    pub model: Option<String>,    // id of the model being loaded
    pub note: Option<String>,     // one line under steps 3 and 4
    pub problem: Option<String>,  // Some: offer "Enter anyway"
    pub enter: bool,
}
pub struct Splash { /* last marks and when they changed */ }
impl Splash {
    pub fn new(now: Instant) -> Self;
    pub fn view(&mut self, seen: &Seen, now: Instant) -> View;
}
```

Reglas:
- Paso 1 hecho con cualquier fase o si la API contesta. Paso 2 hecho con `ready_api`; en curso desde que el 1 está hecho.
- `Loading` → 3 en curso. `Warming` → 3 hecho, 4 en curso. `Ready` → ambos hechos. `Nothing` y `Downloading` → ambos `Skipped`, con nota.
- `enter` = `ready_api` y (fase `Ready`, `Nothing`, `Downloading` o `None`). `None` es un nodo sin fases.
- `problem` = `failed`; si no, el aviso de tardanza cuando `marks` lleva `STALL` sin cambiar.

Notas (`msgid`): «Downloading in the background: follow it in Downloads.», «This PC is not sharing.», «Downloads are not allowed: nothing to load.», «Nothing to load: the network covers it or there is no room here.», «It is taking longer than usual.»

- [ ] **Paso 1: tests que fallan**, en inglés y con `Instant` explícitos:
  - `each_phase_marks_its_steps` (una aserción de `marks` por fila de las reglas).
  - `ready_before_the_api_does_not_enter`.
  - `nothing_and_downloading_enter_with_a_note`.
  - `a_node_without_phases_enters_when_the_api_is_ready`.
  - `a_failed_process_offers_to_enter_at_once`.
  - `sixty_seconds_without_progress_offer_to_enter`: a los 59 s `problem == None`, a los 60 s `Some`; un cambio de marca reinicia la cuenta.
- [ ] **Paso 2:** `cargo test --release -p iamule-desktop --lib startup` → fallan.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** mismo comando → en verde.

### Tarea 4: la página y su conexión

**Ficheros:**
- Crear: `crates/iamule-desktop/ui/startup.slint`
- Modificar: `ui/app.slint` (junto a `WelcomePage`), `src/main.rs`, `lang/{es,en}/LC_MESSAGES/iamule-desktop.po`, `lang/iamule-desktop.pot`
- Test: `crates/iamule-desktop/tests/ui.rs` y los de `main.rs`

**Consume:** `Splash`, `View`, `read_startup`.
**Produce:** en `AppWindow`, `startup-visible: bool`, `startup-rows: [StartupRow]` (`{label: string, mark: int, note: string}`), `startup-problem: string`, callback `startup-skip()`.

- `StartupPage` tapa todo como `WelcomePage` (con su `TouchArea`), con los colores y tamaños de `theme.slint`. El botón «Enter anyway» solo si hay `problem`.
- `main.rs`: la `Splash` se crea al arrancar el nodo al abrir (`starts_on_open`) y en `on_welcome_chosen` si `first_choice` sale bien y no hay `no_start`. El temporizador de 250 ms la actualiza; al `enter` o al pulsar el botón se descarta y no vuelve.
- `failed`: el error guardado del arranque, o «The node stopped. Its log says why.» si `governance` es `Stopped` tras haberlo lanzado.
- El paso 3 pone el nombre del modelo de la biblioteca si ya se tiene; si no, el id.

- [ ] **Paso 1: tests que fallan**
  - En `ui.rs`: `the_startup_page_lists_four_steps_and_offers_to_enter_only_with_a_problem`.
  - En `main.rs`: `the_startup_page_shows_only_when_the_app_starts_the_node` (abrir con el nodo en marcha no la enseña; parar y arrancar a mano tampoco).
- [ ] **Paso 2:** `cargo test --release -p iamule-desktop startup` → fallan.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `cargo test --release -p iamule-desktop` → en verde (incluye `catalogues`).
- [ ] **Paso 5: calidad** (AGENTS.md): `/simplify`, `/code-review`, `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release`, `cargo fmt --check`.
- [ ] **Paso 6: en la app real.** Copiar `iamule.exe` e `iamule-app.exe` a `C:\iamule\target\release` y abrir con `APPDATA`/`LOCALAPPDATA` temporales, `IAMULE_MODELS_DIR=C:\iamule\models`, `IAMULE_INSTANCE_ADDR=127.0.0.1:4777`, `IAMULE_API_ADDR=127.0.0.1:4778`. El usuario mira la pantalla.
