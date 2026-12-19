# Plataformas (matriz viva)

Última actualización: 2026-12-05. Diseño: `docs/superpowers/specs/2026-11-29-plataformas-design.md`.

Un backend por plataforma, elegido por el propio binario: NVIDIA con CUDA 12.8 (relevo a `iamule-cuda12`), otra GPU (NVIDIA sin CUDA, AMD, Intel) con Vulkan, y CPU en cualquier otro caso. Desde la issue #71 el archivo de release lleva todas las librerías (`cuda\` y `ggml\`) y **ninguna variable es obligatoria**: sin `IAMULE_DEVICE`, si este proceso no calcula en CUDA, la carpeta `ggml` está entera y hay una GPU NVIDIA/AMD/Intel, una sonda en un proceso hijo (`iamule vulkan-probe`, plazo de 60 s) arranca el controlador; si muere, se cuelga o da una gráfica integrada o por software, se calcula en CPU con un aviso; nunca se descarga nada sin pedirlo. `IAMULE_DEVICE=cpu|cuda|vulkan` solo fuerza (`vulkan` descarga el paquete si falta y es un error si falla). En Windows x64 con NVIDIA, `bench` ofrece además el paquete CUDA de llama.cpp (`llama-cuda`, que el archivo no lleva) para medir con `llama.dll`; `IAMULE_ENGINE=candle|llama|ggml` elige motor (issue #35). Vulkan en AMD/Intel sigue **sin verificar** (no hay esa GPU): ver `docs/2026-12-05-issue-71-verificacion.md`.

«Escrito» = el código está en el repo pero no se ha compilado ni probado en esa plataforma.
Windows x64 y Linux x86-64 (en WSL2) se han compilado y probado; macOS y el resto siguen escritos sin verificar.

| Plataforma | Target | Backend | GPU | Estado |
|---|---|---|---|---|
| Windows x64 | `x86_64-pc-windows-msvc` | CPU AVX2 (núcleos elegidos en ejecución) | relevo a `iamule-cuda12.exe`; Vulkan automático con sonda | **probado** (28 comprobaciones totales; plataforma de desarrollo): zip completo (694.736.253 bytes) instalado y probado por las tres vías (issue #71) |
| Linux x86-64 | `x86_64-unknown-linux-gnu` | CPU AVX2 | relevo a `iamule-cuda12` con `cuda/` empaquetado (precarga por ruta); Vulkan con `ggml/` empaquetado | **verificado en WSL2** (issue #71, `docs/2026-12-05-issue-71-e2e-linux.txt`): `.tar.gz` de 738.706.032 bytes con CUDA y Vulkan, `test-install.sh` pasa (19 comprobaciones) con `dash` y con `bash`, instalar copia `cuda/` y `ggml/`, app abierta, 4B descargado, chat por la API; **pendiente**: CUDA estable en WSL2 (`CUDA_ERROR_UNKNOWN` en la tercera pasada), detección de la GPU de WSL2 (sin PCI), Vulkan en un Linux nativo |
| Windows ARM | `aarch64-pc-windows-msvc` | CPU NEON | ninguna | **escrito, sin verificar**: `release-arm64.bat`; `crt-static` en `.cargo/config.toml` **pendiente** (receta abajo) |
| Linux aarch64 | `aarch64-unknown-linux-gnu` | CPU NEON | ninguna | **escrito, sin verificar**: `release.sh` |
| macOS Apple Silicon | `aarch64-apple-darwin` | CPU NEON (Metal por medir) | Metal tras puerta de medida | `release.sh` + `packaging/macos/make-app.sh` (`IAMule.app` en un `.dmg`, CPU) **escritos, solo comprobada la forma del bundle**; **`memory.rs` pendiente** (receta abajo, sin Mac no se escribe); Metal sin medir |

## Instalador (issue #48)

Cada archivo de release lleva su instalador por usuario (sin administrador; ver README, «Install»), que deja `iamule` en el PATH, un acceso al panel (`iamule ui --open`) y un desinstalador que conserva modelos y configuración. Los modelos viven en una carpeta fija por plataforma (README, «Where the models are»).

| Plataforma | Instalador | Estado |
|---|---|---|
| Windows x64 | `install.cmd` / `install.ps1` (copia `cuda\` y `ggml\`, abre la app al terminar) | **probado** (28 comprobaciones; entorno redirigido con el zip real, `docs/2026-12-05-issue-71-e2e-windows.txt`): `test-install.ps1` y prueba real de extremo a extremo con el zip de la release en un entorno limpio con raíces redirigidas (`docs/2026-12-03-issue-48-e2e-windows.txt`). Pendiente: instalación con rutas por defecto en un Windows limpio (PATH real, menú Inicio, *Aplicaciones instaladas*): no hay Windows Sandbox en este PC; ver receta abajo |
| Windows ARM | igual | **escrito, sin verificar** (receta abajo) |
| Linux x86-64 | `install.sh` / `uninstall.sh` | **verificado** con el binario real en WSL2 (Ubuntu 24.04, glibc 2.39): `test-install.sh` pasa (19 comprobaciones) con `dash` y con `bash`, instala `cuda/` y `ggml/`, y deja constancia en `docs/2026-12-05-issue-71-e2e-linux.txt`; después `download`, `ask`, panel/API, desinstalar, reinstalar y `--purge-models`. Sin probar en distribuciones con glibc antigua ni con `iamule-cuda12` |
| Linux aarch64 | igual | **escrito, sin verificar** (receta abajo) |
| macOS | `IAMule.app` en un `.dmg` (`packaging/macos/`), o `install.sh` / `uninstall.sh` con el `.tar.gz` | **escrito, sin verificar**: no hay Mac ni se ha ejecutado ninguna rama `Darwin` (receta abajo) |

Recetas de lo pendiente:

- **Windows ARM:** en un Windows ARM, `release-arm64.bat`; descomprimir el zip, `install.cmd`, y `powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\test-install.ps1 -Binary <iamule.exe>` (esperado `PASS: 28 checks`); después, con una terminal nueva, `iamule status`, `iamule download --model-id qwen3-4b` y chatear (`iamule ask`), y `uninstall.ps1 [-PurgeModels]`.
- **Linux (x86-64 y aarch64):** en un Linux o contenedor `rust:<versión>-bullseye` (por digest; `linux/arm64` con QEMU para aarch64), clonando dentro: `bash release.sh` (sin `CUDA_PATH` hace el archivo solo de CPU), `sh packaging/unix/test-install.sh dist/iamule` (esperado `PASS: 19 checks`; repetir con `dash`), descomprimir `dist/iamule-<ver>-linux-<arch>.tar.gz`, `sh install.sh`, y con `HOME` limpio `iamule status` (línea `Models: …/.local/share/iamule/models (default…)`), `iamule download --model-id qwen3-4b -y`, nodo + `iamule ask`, y comprobar que instala `cuda/` y `ggml/`; `sh uninstall.sh` (los modelos siguen) y `--purge-models`.
- **macOS, bundle (#71):** en un Mac, tras el `memory.rs` pendiente: `bash release.sh` (deja `dist/iamule-<ver>-macos-arm64.tar.gz` y `dist/IAMule-<ver>-macos-arm64.dmg`), abrir el `.dmg`, arrastrar `IAMule.app` a Aplicaciones y abrirla con doble clic (clic derecho → Abrir la primera vez: firmada ad hoc, sin notarizar), descargar el 4B, preguntar, y `IAMule.app/Contents/Resources/uninstall.command [--purge-models]`. **Escrito, pendiente sin probar**: compilación (no hay SDK de Apple en este PC y `cargo check --target aarch64-apple-darwin` no puede enlazar), bundle, `.dmg`, Gatekeeper y Metal.
- **macOS:** en un Mac, tras el `memory.rs` pendiente de #5: `bash release.sh`, `sh packaging/unix/test-install.sh dist/iamule`, y comprobar `~/Applications/IAMule.command`, `~/.zprofile` (bloque `# >>> IAMule >>>`), que no queda la cuarentena (`xattr -l`), que `current_exe` resuelve bien a través del enlace `~/.local/bin/iamule` y la ruta `~/Library/Application Support/IAMule/models`.
- **Windows limpio con rutas por defecto:** descomprimir el zip, doble clic en `install.cmd`, abrir una terminal nueva y ejecutar `iamule status` e `iamule models --dir` por nombre; comprobar el menú Inicio → IAMule y *Aplicaciones instaladas → IAMule*; desinstalar desde ahí.

## Qué hay que ejecutar para verificar cada fila (sin verificar)

- **Linux x86-64** (WSL2 o Docker, clonando **dentro** de Linux, nunca sobre `/mnt/c`):
  - `cargo build --release`
  - `cargo test --release -- --skip models::tests`
  - `cargo clippy --all-targets --release` (sin avisos)
  - `cargo fmt --check`
  - GPU: `CUDA_PATH=<CUDA 12.8> bash build-cuda.sh`, `ldd target-cuda/release/iamule`
    (no debe pedir `libcudart.so`) y `CUDA_PATH=<CUDA 12.8> bash release.sh`; después,
    `dist/iamule` debe relevar en `iamule-cuda12` (log «computes with iamule-cuda12»),
    Ctrl+C debe pararlo y no debe quedar un proceso huérfano.
  - Texto greedy de 48 tokens con el mismo GGUF y prompt frente a Windows x64: debe coincidir.
  - glibc mínima: compilar en una imagen Debian 11 (glibc 2.31) y anotarla aquí.
  - Pendiente de decisión: librerías de NVIDIA fijadas para Linux (`cuda_libs::LIBS`
    vacío fuera de Windows). Con ellas, en `cuda_libs::use_libs_dir` (Linux) precargar
    por ruta absoluta, con `libloading::Library::new`, `libcublasLt.so.12`, luego
    `libcublas.so.12` y `libcurand.so.10` de `libs_dir()`, guardadas en un
    `static OnceLock<Vec<Library>>` para que sigan vivas; cudarc las encuentra ya
    cargadas. Si no basta, `LD_LIBRARY_PATH` antes del `exec`. No se escribe sin Linux
    donde probarlo (el código no se compila hoy: `LIBS` está vacío).
- **Windows ARM:**
  - `rustup target add aarch64-pc-windows-msvc`, componente
    `Microsoft.VisualStudio.Component.VC.Tools.ARM64` de MSVC y clang.
  - Añadir a `.cargo/config.toml` (no se pudo aplicar en la sesión de implementación:
    el entorno bloquea la edición de ese fichero, tratado como sensible; quien coordinaba
    o el usuario debe añadirlo a mano):
    ```toml
    [target.aarch64-pc-windows-msvc]
    rustflags = ["-C", "target-feature=+crt-static"]
    ```
  - `cargo build --release --target aarch64-pc-windows-msvc -p iamule` y
    `cargo clippy --release --target aarch64-pc-windows-msvc`; `release-arm64.bat`.
  - `dumpbin /headers` debe decir ARM64 y `dumpbin /dependents` no pedir el
    redistribuible. Ejecutarlo necesita un Windows ARM.
  - Si la cadena de C cruzada no se deja montar: el x64 bajo emulación sirve en Windows ARM.
- **Linux aarch64:** contenedor `linux/arm64` (QEMU) o cruzado con
  `gcc-aarch64-linux-gnu`: `bash release.sh` y `cargo test --release -- --skip models::tests`;
  `file dist/…` debe decir aarch64. Texto greedy de 48 tokens con el 0.6B frente a x86-64:
  si difiere, se documenta (no se arregla).
- **macOS:** en un Mac, primero escribir `memory.rs` (hoy `sys` cae en el `bail!` de
  «sistema desconocido» y `statvfs` solo compila en Linux). Receta: ampliar `disk` a
  `any(linux, macos)` y añadir un `mod sys` con `cfg(target_os = "macos")` que use
  (crate `libc`, `#[allow(deprecated)]` por las llamadas mach):
  - `free_ram`: `host_statistics64(mach_host_self(), HOST_VM_INFO64, …)`; suma de
    `free_count + inactive_count + purgeable_count` por `sysconf(_SC_PAGESIZE)`.
  - `total_ram`: `sysctlbyname("hw.memsize")` (u64).
  - `own_ram`: `task_info(mach_task_self(), MACH_TASK_BASIC_INFO, …)`, `resident_size`.
  - `free_disk`: `disk::free`.
  Después `cargo build --release`, las tres comprobaciones,
  `cargo test --release -p iamule memory`, `iamule status` con cifras creíbles frente a
  «Monitor de Actividad», y `bash release.sh`. Medir Metal según el plan del diseño
  (candle descuantiza en CPU en Metal). Binario firmado ad hoc, sin notarizar:
  `xattr -d com.apple.quarantine iamule`.

## Hecho en esta issue

- `variant.rs` queda con lo puro (`decide`, `pinned`, `verified`, `find`,
  `relay_if_any`); lo de Windows (DXGI, `nvcuda.dll`, Job Object) pasa sin cambios
  a `variant/windows.rs`; `variant/linux.rs` es nuevo (sysfs PCI, `libcuda.so.1`, `exec`).
  `NAME` es `iamule-cuda12.exe` en Windows y `iamule-cuda12` en el resto (con test).
  La variante bajada recibe el bit de ejecución en Unix.
- `main.rs`: el relevo se compila solo en x86-64 de Windows o Linux y sin `cuda`.
- `memory.rs`: `sys` propio de Linux (`/proc`, `statvfs`); macOS pendiente (receta arriba).
- `llama.rs` (solo `bench`): nombres de librería por sistema.
- `cuda_libs.rs`: `LIBS` por sistema (vacío fuera de Windows); precarga en Linux por ruta absoluta de las librerías de `cuda/` (#71). `cuda::DRIVER` es `nvcuda` en Windows y `cuda` en Linux (antes se pedía `libnvcuda.so`, que no existe).
- `release.bat` deja `iamule-<ver>-windows-x64.zip` y `SHA256SUMS`; `release.sh`,
  `build-cuda.sh` y `release-arm64.bat` son nuevos. Los scripts `.sh` se invocan con
  `bash` (el entorno no permitió registrar el bit de ejecución con `git update-index`;
  si se quiere `./release.sh`: `git update-index --chmod=+x build-cuda.sh release.sh`).

## Pendiente

- `.cargo/config.toml` (`crt-static` para `aarch64-pc-windows-msvc`): el entorno de
  esta sesión bloquea editar ese fichero (permiso denegado por ser sensible). Va en la
  receta de Windows ARM de arriba; `release-arm64.bat` depende de ello.
- Inventario de herramientas de este PC (Paso 0 del plan): tabla en el diseño; ningún
  comando se pudo ejecutar en la sesión de implementación.
- Núcleos de atención y hashes dorados para NEON, CI, notarización y Metal: fuera de esta issue.

## App de escritorio (`iamule-app`, issue #60)

- Se compila con `-p iamule-desktop` (binario `iamule-app`) y los scripts `release.*` la incluyen en el archivo junto a `iamule`. En Windows es un exe de subsistema GUI (sin consola); los hijos (nodo y API) van ocultos y escriben en `iamule-node.log` / `iamule-api.log`.
- **Windows x64:** verificado (`packaging/windows/test-app.ps1`, ver `docs/2026-12-04-issue-60-verificacion.md`).
- **Linux:** paquetes de compilación probables: `libfontconfig1-dev`, `libxkbcommon-dev`, `libwayland-dev`, `libxcb1-dev`, `libx11-dev`. La bandeja necesita StatusNotifierItem (GNOME sin extensión no la muestra). **Sin compilar ni probar** salvo que se indique lo contrario en la verificación.
- **macOS:** sin Mac; **sin verificar**. `install.sh` enlaza `IAMule.command` a la app.
- Windows ARM: `release-arm64.bat` la incluye, sin verificar.
