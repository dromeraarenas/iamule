# Un solo ejecutable que elige su variante — plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `iamule.exe` (el de CPU) detecta la gráfica al arrancar y, con una NVIDIA usable, releva en `iamule-cuda12.exe` (fijado por tamaño y SHA-256); si no puede, avisa y sigue en CPU.

**Architecture:** Un módulo nuevo `crates/iamule/src/variant.rs` con tres partes: detección (DXGI + `cuDriverGetVersion`, solo Windows), decisión pura (tabla del diseño) y relevo (verificar o descargar la variante, lanzarla con la misma consola y salir con su código). Solo existe sin la feature `cuda`. `release.bat` compila las dos y fija la variante en la puerta de entrada con `option_env!`.

**Tech Stack:** Rust 2024, crate `windows` 0.62.2 (ya en el árbol; features `Win32_Graphics_Dxgi`, `Win32_System_Console`), `libloading` 0.9.1 (ya en el árbol), `sha2`, `ureq` y `models::{ModelFile, ensure}` existentes. Windows 11, CUDA 12.8 para la variante.

**Spec:** `docs/superpowers/specs/2026-11-23-un-ejecutable-design.md`

## Global Constraints

- Nunca `git commit` (lo decide el usuario). Nada de `git add -A`.
- La variante se llama `iamule-cuda12.exe` y vive junto a `iamule.exe`.
- Driver NVIDIA mínimo: `cuDriverGetVersion` ≥ `12080` (CUDA 12.8, driver ≥ 570).
- `VendorId`: `0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel; se ignora el adaptador por software (`DXGI_ADAPTER_FLAG_SOFTWARE`, o `VendorId` `0x1414` Microsoft).
- Variables de compilación (leídas con `option_env!`): `IAMULE_CUDA12_SIZE` (bytes, decimal), `IAMULE_CUDA12_SHA256` (hex minúsculas), `IAMULE_RELEASE_URL` (base sin barra final; opcional). Sin `SIZE`/`SHA256` no hay relevo.
- `IAMULE_DEVICE=cpu`: ni detección ni relevo ni avisos.
- Todo el código de relevo bajo `#[cfg(all(windows, not(feature = "cuda")))]`; en el resto de plataformas y en la variante, `iamule` se comporta como hoy.
- Mensajes al usuario en inglés, como el resto del programa.
- Tests rápidos: `cargo test --release -p iamule variant`; al final, puertas del proyecto: `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release` sin avisos, `cargo fmt --check`.
- Comandos largos en segundo plano; un comando por llamada.

## Review Focus

1. **La variante releva en sí misma (bucle de procesos):** imposible porque el relevo no se compila con `cuda`; el revisor comprueba el `cfg` y que `main` solo llama a `variant::relay_if_any` bajo él.
2. **Variante vieja junto a una puerta de entrada nueva** (el usuario sustituyó solo `iamule.exe`): SHA-256 distinto ⇒ no se usa; se descarga o se avisa y CPU. Test en Task 2.
3. **Descarga rechazada o imposible (repo privado, sin internet):** aviso y CPU, nunca error de salida. Test en Task 2.
4. **Ctrl+C con la variante en marcha:** la puerta de entrada no muere antes que la variante ni deja la consola huérfana; la variante sale ordenada y el código de salida llega al terminal. Comprobación a mano en Task 3.
5. **Varias gráficas** (portátil con Intel integrada + NVIDIA): manda la NVIDIA aunque no sea la primera de la lista. Test en Task 1.

---

### Task 1: detectar y decidir

**Files:**
- Create: `crates/iamule/src/variant.rs`
- Modify: `crates/iamule/src/main.rs` (solo `mod variant;`, con el `cfg` de las restricciones)
- Modify: `crates/iamule/Cargo.toml` (`[target.'cfg(windows)'.dependencies]`: `windows = { version = "0.62.2", features = ["Win32_Graphics_Dxgi", "Win32_System_Console"] }`, `libloading = "0.9.1"`)

**Interfaces:**
- Produces:
  ```rust
  #[derive(Debug, Clone, Copy, PartialEq, Eq)]
  pub enum Vendor { Nvidia, Amd, Intel, Other(u32) }
  #[derive(Debug, Clone, PartialEq, Eq)]
  pub struct Adapter { pub vendor: Vendor, pub name: String }
  #[derive(Debug, Clone, PartialEq, Eq)]
  pub enum Choice { Cpu, Warn(String), Cuda12 }
  pub fn decide(adapters: &[Adapter], nvidia_driver: Option<i32>) -> Choice;
  pub fn adapters() -> Vec<Adapter>;          // DXGI; vacía si falla, sin software
  pub fn nvidia_driver() -> Option<i32>;      // nvcuda.dll + cuDriverGetVersion; None si no carga
  ```
  `Vendor::from_id(u32) -> Vendor`.

- [ ] **Step 1: tests de `decide`** en `variant.rs` (`#[cfg(test)] mod tests`), con `fn gpu(vendor, name) -> Adapter`:
  - `an_nvidia_with_a_new_driver_takes_cuda12`: `[Nvidia "RTX 4050"]`, `Some(12080)` ⇒ `Cuda12`; también `Some(13000)` ⇒ `Cuda12`.
  - `an_nvidia_with_an_old_driver_warns`: `Some(12060)` ⇒ `Warn(m)` con `m` que contiene `"RTX 4050"`, `"570"` y `"12.6"`.
  - `an_nvidia_without_its_driver_warns`: `None` ⇒ `Warn(m)` con `"570"`.
  - `amd_and_intel_warn_there_is_no_backend_yet`: `[Amd "Radeon 780M"]` ⇒ `Warn(m)` con `"Radeon 780M"` y `"no backend"`.
  - `no_gpu_is_the_cpu_without_a_word`: `[]` ⇒ `Cpu`; `[Other(0x1414) "Microsoft Basic Render Driver"]` ⇒ `Cpu`.
  - `the_nvidia_wins_over_an_integrated_gpu`: `[Intel "Iris Xe", Nvidia "RTX 3060"]`, `Some(12080)` ⇒ `Cuda12`.
  - `vendor_ids`: `from_id(0x10DE) == Nvidia`, `0x1002` Amd, `0x8086` Intel, `0x1414` `Other(0x1414)`.
- [ ] **Step 2:** `cargo test --release -p iamule variant` ⇒ falla (no compila).
- [ ] **Step 3: implementar `decide`, `Vendor::from_id`, `adapters`, `nvidia_driver`.** Versión de CUDA en el aviso: `v / 1000`.`(v % 1000) / 10`. `adapters`: `CreateDXGIFactory1` → `EnumAdapters1` hasta `DXGI_ERROR_NOT_FOUND`, `GetDesc1`, saltar `DXGI_ADAPTER_FLAG_SOFTWARE`; nombre de `Description` (UTF-16 hasta el 0). `nvidia_driver`: `libloading::Library::new("nvcuda.dll")`, símbolo `cuDriverGetVersion: unsafe extern "system" fn(*mut i32) -> i32`, resultado 0 ⇒ `Some(v)`.
- [ ] **Step 4:** test `adapters_and_driver_never_panic` (llama a las dos y no comprueba nada más) y `cargo test --release -p iamule variant` ⇒ todo en verde.

### Task 2: la variante y el relevo

**Files:**
- Modify: `crates/iamule/src/variant.rs`
- Modify: `crates/iamule/src/main.rs` (llamada en `main`, justo después de iniciar `tracing` y antes de `cuda_libs::prepare`)

**Interfaces:**
- Consumes: `decide`, `adapters`, `nvidia_driver`, `Choice` (Task 1); `models::{ModelFile, ensure}`.
- Produces:
  ```rust
  pub const NAME: &str = "iamule-cuda12.exe";
  pub fn pinned() -> Option<ModelFile<'static>>;   // de IAMULE_CUDA12_SIZE/SHA256/RELEASE_URL
  pub fn verified(path: &Path, size: u64, sha256: &str) -> bool;  // tamaño y SHA-256
  pub fn find(dir: &Path, file: &ModelFile, assume_yes: bool) -> Result<Option<PathBuf>>;
  pub fn run(program: &Path, args: impl IntoIterator<Item = OsString>) -> Result<i32>;
  pub fn relay_if_any(assume_yes: bool);           // si releva, nunca vuelve (process::exit)
  ```
  `pinned()` con `url` = `"{IAMULE_RELEASE_URL}/iamule-cuda12.exe"`, o `""` sin esa variable (entonces no se descarga). Como `ModelFile` pide `&'static str`, usar `concat!`/`option_env!` o `Box::leak` una vez.

- [ ] **Step 1: tests** (con `tempfile`):
  - `a_variant_with_its_bytes_is_verified` / `a_variant_with_a_changed_byte_is_not`: fichero de 1.000 bytes, su SHA-256 ⇒ `true`; mismo tamaño con un byte cambiado ⇒ `false`; tamaño distinto ⇒ `false`.
  - `find_takes_the_variant_next_to_it`: fichero correcto en el dir ⇒ `Ok(Some(dir/NAME))`.
  - `find_without_a_url_gives_none`: fichero ausente o cambiado, `url == ""` ⇒ `Ok(None)` sin descargar ni preguntar.
  - `find_with_an_unreachable_url_gives_none`: `url = "http://127.0.0.1:9/iamule-cuda12.exe"`, `assume_yes = true` ⇒ `Ok(None)` (el fallo se avisa, no se devuelve como error).
  - `run_returns_the_exit_code`: `run("cmd", ["/c", "exit 3"])` ⇒ `Ok(3)`.
  - `nothing_is_pinned_in_a_plain_build`: sin las variables, `pinned() == None`.
- [ ] **Step 2:** `cargo test --release -p iamule variant` ⇒ falla.
- [ ] **Step 3: implementar.**
  - `find`: si `verified(dir/NAME)` ⇒ ese camino. Si no y hay `url`: un fichero cambiado se borra antes; `models::ensure(dir, &[file], assume_yes)`; rechazado o error ⇒ `warn!("cannot get the GPU build ({motivo}); computing on the CPU")` y `Ok(None)`; tras descargar, `verified` otra vez.
  - `run`: `Command` con stdin/stdout/stderr heredados; antes de esperar, `SetConsoleCtrlHandler(None, true)` para que la puerta de entrada ignore Ctrl+C (la consola se lo manda también a la variante); código de salida (`-1` si no hay).
  - `relay_if_any`: `IAMULE_DEVICE=cpu` ⇒ nada. `pinned()` `None` ⇒ nada. `decide(&adapters(), nvidia_driver())`: `Cpu` ⇒ nada; `Warn(m)` ⇒ `warn!("{m}")`; `Cuda12` ⇒ `find(dir_del_exe, …)`; `Some(p)` ⇒ `info!("this PC's {gpu} computes with {NAME}")`, `std::process::exit(run(&p, args_os().skip(1))?)` (si `run` falla, `warn!` y CPU).
  - En `main`: `if computes { variant::relay_if_any(cli.net.yes) }` con el `cfg` de las restricciones, en un `spawn_blocking` como `prepare`.
- [ ] **Step 4:** `cargo test --release -p iamule variant` ⇒ verde; `cargo build --release` (sin variables) y `target\release\iamule.exe --help` funciona igual que antes.

### Task 3: compilar, repartir y documentar

**Files:**
- Create: `release.bat`
- Modify: `README.md` (sección «NVIDIA GPU»: un solo zip, qué detecta, `release.bat`), `HANDOFF.md` (quitar el punto 0 de «Pendiente» salvo lo que quede: release pública y Vulkan; comandos), `.gitignore` (`dist/`)

**Interfaces:**
- Consumes: variables de compilación de las restricciones; `build-cuda.bat` (CUDA 12.8, deja `target-cuda\release\iamule.exe`).

- [ ] **Step 1: `release.bat`** (CRLF, `cd /d "%~dp0"`, `setlocal`):
  1. `call build-cuda.bat` (falla ⇒ sale con error).
  2. `dist\` limpio; copia `target-cuda\release\iamule.exe` a `dist\iamule-cuda12.exe`.
  3. Tamaño y SHA-256 con PowerShell (`(Get-Item …).Length`, `(Get-FileHash -Algorithm SHA256 …).Hash.ToLower()`) a `IAMULE_CUDA12_SIZE` / `IAMULE_CUDA12_SHA256`; `IAMULE_RELEASE_URL` se respeta si ya viene puesta.
  4. `cargo build --release -p iamule` y copia `target\release\iamule.exe` a `dist\`.
  5. `Compress-Archive` de los dos a `dist\iamule-<NETWORK_VERSION>-windows.zip` (la versión se lee de `crates\iamule-net\src\lib.rs`, línea `pub const NETWORK_VERSION`).
- [ ] **Step 2:** ejecutar `release.bat` en segundo plano (con `CUDA_PATH=C:\tmp\cuda-12.8.1`); comprobar que `dist\` tiene los dos `.exe` y el zip.
- [ ] **Step 3: comprobaciones a mano en este portátil (sin NVIDIA)**, desde una copia de `dist\` en una carpeta temporal:
  - `iamule.exe bench --model <4B> --stages 1 --rtt-ms 0 --tokens 8` (o la orden corta equivalente) termina en CPU sin avisos de GPU.
  - Con `iamule-cuda12.exe` borrado: igual.
  - Forzar el relevo para probarlo sin gráfica: no hay interruptor; basta con que `run_returns_the_exit_code` pase. Ctrl+C con la variante en marcha queda para el PC del compañero (anotar en HANDOFF).
- [ ] **Step 4: README y HANDOFF** según «Files». HANDOFF: cómo hacer una release (`release.bat`, `CUDA_PATH`), qué se reparte (`dist\iamule-<ver>-windows.zip`), y pendiente: probar en la RTX 4050 (relevo, Ctrl+C, aviso con driver < 570), publicar la release cuando el repo sea público (`IAMULE_RELEASE_URL=https://github.com/dromeraarenas/iamule/releases/download/v<ver>`), Vulkan como variante.
- [ ] **Step 5: puertas** (en segundo plano, una por llamada): `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release` sin avisos, `cargo fmt --check`.
