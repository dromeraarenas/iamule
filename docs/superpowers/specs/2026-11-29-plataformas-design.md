# Plataformas: Linux x86-64, ARM y macOS — diseño (2026-11-29)

Plan: `docs/superpowers/plans/2026-11-29-issue-5.md`. Estado vivo: `docs/plataformas.md`.

## Decisiones

1. **Un backend por plataforma, elegido por el binario, sin opciones.**
   Windows x64 y Linux x86-64: CPU AVX2 con relevo a `iamule-cuda12` si hay
   NVIDIA con driver ≥ 570. Windows ARM, Linux aarch64 y macOS: CPU NEON.
   Metal en macOS solo si una medida en un Mac lo justifica (candle descuantiza
   en CPU en Metal, así que con pesos Q4_K no gana por sí solo).
2. **`variant.rs` por responsabilidad, sin trait:** la decisión y el fijado son
   puros y portables; detección y lanzamiento van en `variant/<sistema>.rs` con
   las mismas funciones (`adapters`, `nvidia_driver`, `run`), elegidas con `cfg`.
   Linux: sysfs PCI, `libcuda.so.1` y `exec`.
3. **El relevo solo existe en x86-64** (Windows y Linux).
4. **Sin código a ciegas:** lo que no se pueda compilar aquí ni en una máquina
   del usuario queda «sin verificar» en la matriz, con su receta.
5. **Sin cambio de protocolo:** `NETWORK_VERSION` no cambia. Una cadena mixta
   x86/ARM puede dar un texto distinto (como con las GPU); se documenta.

## Distribución (a acordar con el usuario)

- Artefactos `iamule-<ver>-<so>-<arq>.zip` (Windows) o `.tar.gz` (Linux/macOS,
  conserva el bit de ejecución), más `SHA256SUMS`.
- Recomendado para la release: GitHub Actions con runners de Windows, Ubuntu,
  Ubuntu ARM y macOS llamando a los scripts del repo, cuando el repo sea público.
  Hoy: a mano (Windows en este PC, Linux en WSL2/Docker, macOS en un Mac).
- Linux: compilar en una imagen antigua (glibc 2.31) y anotar el mínimo.
- Librerías de NVIDIA en Linux: wheels `nvidia-cublas-cu12`/`nvidia-curand-cu12`
  fijados por SHA-256 si traen los mismos `.so`; si no, solo avisar.
- macOS: firma ad hoc, sin notarizar; documentar `xattr -d com.apple.quarantine`.
- Windows ARM: binario nativo; alternativa, el x64 bajo emulación.

## Decisiones abiertas (cada una con recomendación; las acuerda el usuario en la PR)

1. **Bits entre arquitecturas.** Los núcleos NEON (ARM) y AVX2 (x86-64) suman en
   otro orden, así que una cadena mixta x86/ARM puede dar un texto distinto, igual
   que ya pasa entre GPU y CPU. *Recomendación:* medirlo (texto greedy de 48 tokens
   con el 0.6B, Linux aarch64 frente a x86-64), documentarlo y no tocar los hashes
   dorados; no prometer bits idénticos entre arquitecturas. Entre Windows x64 y
   Linux x86-64 sí deben coincidir (mismos núcleos AVX2): si no, investigar.
2. **Metal (macOS).** En Metal, `QMetalStorage::dequantize` de candle descuantiza
   en CPU y sube f32: los pesos cuantizados no se multiplican en la gráfica.
   *Recomendación:* macOS en CPU NEON por defecto y medir Metal en un Mac antes de
   integrarlo. Plan de medida: rama aparte con la feature `metal`
   (`candle-core/metal`, `candle-nn/metal`, `candle-transformers/metal`) y
   `IAMULE_DEVICE=metal`; bench canónico con (a) pesos cuantizados tal cual y (b)
   tronco descuantizado a f16 al cargar, anotando tok/s y memoria frente a la CPU.
   Metal entra solo si (a) o (b) gana en tok/s con una memoria que quepa para el 4B
   en 16 GB (la memoria unificada cuenta también contra la RAM). Si no, queda como
   experimento descartado y los núcleos cuantizados de Metal pasan a otra issue.
   **Estado: sin Mac, sin medir.**
3. **Librerías de NVIDIA en Linux.** Opciones: (a) wheels `nvidia-cublas-cu12` y
   `nvidia-curand-cu12` de PyPI, que son zip y sirven con el `extract` actual;
   (b) los `.tar.xz` del redistribuible de NVIDIA, que piden dependencias nuevas;
   (c) solo avisar, como hoy. *Recomendación:* (a) si al comprobarlo traen los
   mismos `.so` que el redistribuible; si no, (c) y anotarlo. Hoy `LIBS` está vacío
   fuera de Windows (no se fija ningún hash que no se haya medido).

## Inventario de este PC (Paso 0 del plan)

No se pudo ejecutar ningún comando de inventario en esta sesión (el entorno pide
aprobación para `rustup`, `wsl`, `docker`, `clang` y `cmake`), así que la tabla
dice lo que hay que ejecutar, no lo que hay:

| Herramienta | Comando | Resultado |
|---|---|---|
| Targets de Rust | `rustup target list --installed` | sin comprobar |
| WSL2 | `wsl -l -v` | sin comprobar |
| Docker | `docker version` | sin comprobar |
| clang | `clang --version` | sin comprobar |
| cmake | `cmake --version` | sin comprobar |
| MSVC ARM64 | buscar `Microsoft.VisualStudio.Component.VC.Tools.ARM64` con `vswhere` | sin comprobar |
| Hardware (Mac, Windows ARM, Linux aarch64) | preguntar al usuario | sin respuesta |

Sin WSL2 ni Docker no hay Linux y no se cumple ni la mitad de la matriz: es lo
primero que hay que resolver antes de dar por cerrada la issue.

## Fuera de alcance

Publicar la release, CI, Vulkan (issue #4), Intel Mac, musl, Jetson, paquetes de
sistema, notarización.
