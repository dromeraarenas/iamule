# Acta de la prueba real (issue #14) — 29-nov-2026 (revisada el 3-dic-2026)

## Condición y alcance

- Plan seguido: `docs/superpowers/plans/2026-11-30-issue-14.md`. **Estado: bloqueada**, no revisada como hecha: los escenarios A–E son los criterios de aceptación y ninguno se ha podido ejecutar. **Esta rama es una entrega parcial (acta de bloqueo)**: la issue #14 debe seguir **abierta**; el commit y el PR no llevan `Closes`/`Fixes #14`, y el PR debe decir explícitamente que los criterios A–E siguen sin cumplir y pendientes de la prueba con 4–6 PCs.
- **Precondición del plan no cumplida** (releída el 3-dic): exige #10–#13 cerradas y en `main`. `main` incluye ya #7, #8 y #11; #13 sigue en `editing` y #12 también está en `editing`; el estado de #10 en `main` no se ha confirmado en esta pasada (comprobarlo al repetir la precondición). Faltan además 4–6 PCs reales, la RTX 4050 y la distribución manual del zip.
- Alcance: solo esta acta y `HANDOFF.md`, sin release ni arreglo de código (el arreglo de avisos preparado durante el análisis no se aplicó). Solapo: a 3-dic las issues activas (#13, #14 y #16) no tocaban `HANDOFF.md` ni el acta; el cambio aquí se limitó a una sección corta y tres punteros para acotar posibles conflictos con la #12, y quien fusione después debe resolverlos.

## Candidato

| Elemento | Valor |
| --- | --- |
| Zip | `dist\iamule-0.11.0-windows-x64.zip`, 36.854.766 bytes |
| SHA-256 del zip | `67b1ba3d0c61869475b70d42edf8f6903106a69981f4a6779b7d4552edb77751` |
| `dist\iamule.exe` | 35.118.592 bytes (CPU; `ask` no releva a CUDA salvo `--local`), SHA-256 `2b5a2501a72456d67812b86d7b54bc8ca3aba3cf9016602c87a88ef2801443e0` (`Get-FileHash`, 3-dic) |
| `dist\iamule-cuda12.exe` | 87.290.368 bytes, SHA-256 `9a41392b87e22633b6954ae2b3796983dda7bb2a939d21a78dff7c236108adcb` |
| Red | `0.11.0` (trozo `Waiting`, `ram` en anuncios, códigos `NoRoomCoordinator`/`NotCovered` 4 y 5). No se cambia el cable. |
| Generación | `release.bat` con `CUDA_PATH=C:\tmp\cuda-12.8.1`; el SHA del zip es el que figura en `dist\SHA256SUMS`. |

## Equipo disponible y modelos

- Un solo PC: AMD Ryzen 5 5600X (6 núcleos), RTX 3060 Ti de 8 GiB, driver `621.40`, 15,9 GiB de RAM visibles. **No hay RTX 4050**; las cifras a batir (5,48 tok/s solo CPU y 7,44 con la 4050 del 23-nov) quedan sin medir en esta tanda.
- Memoria libre durante el intento: 781,9 MB en el primer intento y 299,3 / 264,7 MB en el último, con los dos nodos 4B cargados.
- GGUF usados (SHA-256):
  - `Qwen3-4B-Q4_K_M.gguf`: `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`.
  - `Qwen3-14B-Q4_K_M.gguf`: `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0`.
  - `Qwen3-0.6B-Q8_0.gguf`: `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`.
  - Verificado de nuevo el 30-nov con `Get-FileHash` y tamaño de fichero: 4B 2.497.280.256 bytes y 14B 9.001.752.960 bytes contra `crates/iamule/manifests/`; 0.6B 639.446.688 bytes contra `models.rs::DRAFT`; el zip contra `dist\SHA256SUMS`. No hizo falta descargar nada.
- Prompt canónico, greedy, 64 tokens de salida:

    Write a Python function `is_prime(n)` that returns True if n is a prime number.

    ```python

- Entorno de los nodos aislados: `IAMULE_DEVICE=cpu`, `RUST_LOG=info,libp2p_mdns=warn,libp2p_swarm=warn,quinn_udp=error,libp2p_kad=error`, `--no-mdns --no-internet`, identidades temporales y `--peer` a `127.0.0.1`. Un guion temporal (`prueba-c.ps1`, no versionado) arrancó dos nodos con esos parámetros, uno por tramo de capas, y luego el cliente. Los PIDs arrancados por el guion se pararon por PID; no se tocó ningún nodo del usuario ni se usó `taskkill /IM iamule.exe`.

## Resultado por escenario

| Escenario | Estado aquí | Motivo |
| --- | --- | --- |
| A — 14B sube y responde | **No ejecutable** | `status` ofrece 0,0 MB y pide 12,03 GiB para el 14B (lo muestra como GB); un solo PC no alcanza los 4–6 nodos ni la reserva de 3,36 GiB para coordinar. Sin `answered a turn` ni tok/s nuevos. |
| B — 4050 cortada a mitad | **No ejecutable** | No hay RTX 4050 ni nodos suficientes para que otro sirva las capas 15–21. No se tocaron `ladder.rs`, `auto.rs` ni `chain.rs`. |
| C — el cliente dice qué espera | **No reproducible de extremo a extremo**; hallazgo por lectura (ver abajo) | Los dos nodos se vieron y formaron cadena, pero no hubo memoria para coordinar ni para la caché del turno; no se emitió texto y no se pudo cortar una cadena a media respuesta. |
| D — logs por fuente | **No ejecutable** | Sin descargas de 4–6 PCs: no hay líneas `fetched from source`, `fetched from peer` ni MB/s que comparar con 42 / 11. |
| E — nodos que calculan mal | **No ejecutable** | Sin red con varios PC ni GPU 4050; no hay comparación token a token ni ID de nodo discrepante. |

## Intento de escenario C en loopback

Dos nodos aislados sirvieron `Qwen3-4B-Q4_K_M.gguf` en tramos `0..18` y `18..36` (36 capas), con identidades `12D3KooWQvg1GWX…` y `12D3KooWBDVSJu6…`, puertos 4701/4702 y RTT de 0,3–1,2 ms. `status` mostró la cadena completa:

```text
Serving: Qwen3-4B-Q4_K_M.gguf: trunk layers 0..18 (9.5 ms per layer)
Peers connected: 1 (1 serving a model)
  12D3KooWBDVSJu6uqdJc1Fo4m52dJYuhvTH55g3agrrms7aJ3tdM  rtt    1.2 ms  Qwen3-4B-Q4_K_M.gguf: trunk layers 18..36 (6.3 ms per layer)
```

El cliente pidió el prompt canónico con `--model-id qwen3-4b --max-tokens 64`. Ninguno de los dos nodos pudo coordinar y el cliente pasó a responderlo él mismo, pero tampoco hubo caché para la conversación:

```text
a coordinator did not answer: this PC has 299.3 MB free, and coordinating qwen3-4b takes 925.0 MB or more
no node could coordinate qwen3-4b (...): this machine writes the answer itself, the nodes running the layers.
WARN iamule::remote: no-room-memory: the turn needs 18874368 bytes of cache and this node can free 0; choosing the nodes again (1 of 3)
Error: no-room-memory: the turn needs 18874368 bytes of cache and this node can free 0
```

El primer intento había fallado igual con 781,9 MB libres. No se capturó texto, ni `answered a turn`, ni un `waiting:`; por tanto no se pudo provocar la reconstrucción de cadena tras el primer texto, que es el caso que el escenario C quiere observar.

## Hallazgo por lectura (no aplicado)

Con la red incompleta, `Narrator::say` / el bucle de `NOTICE_EVERY` de `coordinate.rs` emiten `Waiting` hasta que llega el primer texto: `Narrator::spoke()` pone `spoken` y aborta la tarea que repetía los avisos. Una reconstrucción a media respuesta pasa por `TurnState::rechoose()` y `Replaying::argmax()` en `remote.rs`: lo que allí se registra es un `warn!` en el closure de espera, no un `Waiting` hacia el cliente; el `on_wait` de `client.rs` se usa al crear la conversación (`new_chat`) y no llega a esa reconstrucción. El cliente ya acepta `Waiting` después del texto y reinicia su temporizador de inactividad, pero el coordinador no lo envía en ese momento.

Si la prueba con 4–6 PCs reproduce el silencio, el arreglo mínimo sería: (1) que los avisos puedan reanudarse tras el texto cuando aparezca un motivo nuevo, y (2) que `rechoose()` propague ese motivo al notificador de espera; revisar entonces el test `the_narrator_repeats_its_reason_until_the_text_starts`. No se amplió `SPOKEN_IDLE_TIMEOUT` (60 s, `chat.rs`) porque no hay evidencia de que el cliente se rindiera: el cable ya soporta `Waiting` posterior al texto. Tampoco se subió la versión de red.

**Decisión:** no aplicar ese cambio sin reproducción. Propagar el motivo desde `remote.rs` queda fuera de lo permitido por el plan y tocar `coordinate.rs` queda condicionado a reproducir el silencio. Se descartó el prototipo preparado durante el análisis.

## Incidencias y decisiones

- **Resuelta por lectura de código (3-dic): no es un defecto.** `the turn needs 18874368 bytes of cache and this node can free 0` sale de `Refused::Memory` (`admission.rs`: `room = cache_memory − busy`, saturado a 0). Un nodo de capas fijas calcula `cache_memory` con `memory::fixed_cache_memory(free, caches, total) = (free + caches) − 10 % × total` (`FIXED_MARGIN = 0,10`, `memory.rs`; se aplica en `node.rs`). Con 15,9 GiB de RAM el margen es ≈ 1,59 GiB (≈ 1,7 GB); con 299,3 MB libres y 0 de cachés, `299 MB − 1,7 GB` satura a **0**, y con 781,9 MB también. El turno pedía 18 MiB > 0 y no había sesiones que soltar, así que la negativa es la esperada: el nodo deja libre el 10 % del total antes de aceptar caché. Para que un nodo coordine y acepte el turno hacen falta ≈ 1,7 GB libres + 18 MiB (más 925 MB del coordinador). `Reserve`/`decide` (`auto.rs`) no intervienen: gobiernan la elección de capas, no esta caché. El mensaje «can free 0» es poco claro (significa «presupuesto de caché 0 por el margen»), pero no se cambia: queda como mejora de texto, no del criterio A. En la prueba real, el criterio A debe repetirse con memoria libre suficiente.
- El 29-nov el directorio de compilación compartido tenía artefactos mezclados y se usó `--target-dir target-release`. El 30-nov cada worktree compilaba en su propio destino, así que bastaron los comandos sin `--target-dir`.
- Un `bench` ajeno (PID 23160, iniciado desde el directorio de compilación compartido) estuvo ocupando memoria durante los primeros intentos; **no se tocó**. Al terminar, la memoria libre siguió siendo insuficiente para el 4B con dos nodos en este PC.
- No se ajustaron `coordinator`/`cache_reserve` en `ladder.rs` ni `Reserve`/`decide` en `auto.rs`: no hay `status` de 4–6 PCs que justifique el ajuste.
- No se publicó release ni se repartió el zip.

## Comprobaciones

- `cargo fmt --check`: en verde. `cargo clippy --all-targets --release`: en verde, sin avisos (3-dic).
- `cargo test --release -- --skip models::tests`: en verde sin carga (3-dic: 602 tests del binario principal, 160 de `iamule-model`, 72 de `iamule-net`, 20 de `internet`, 19 de `two_nodes`, 9 de `planner`; 0 fallos).
- **Fallo intermitente identificado (3-dic).** Repetida la suite con 12 procesos saturando la CPU, falló una vez `generate::tests::a_measured_pace_leaves_off_a_draft_slower_than_the_target` (`iamule-model`, `generate.rs:1407`): `GenStats { tokens: 700, target_calls: 339, drafted: 361, accepted: 361, elapsed: 6.27s }`, con `drafted < 250` esperado. Otra repetición bajo la misma carga salió en verde, y sin carga también. **Decisión: test frágil, no defecto.** Su pasada `Pace::Measured` mide con `Instant` el tiempo real de cada llamada y el test supone un objetivo «instantáneo» (0 ms) frente a 2 ms por token de borrador; con la CPU saturada, los hilos que duermen 2 ms tardan mucho más y el ritmo medido deja de ver al borrador como más lento. La lógica de ritmo es correcta (el texto sale igual, `assert_eq!(done.tokens, …)` pasó); lo que falla es el umbral temporal. No se tocó el test (fuera del alcance documental de esta issue); seguimiento: darle holgura o inyectar un reloj. El segundo fallo de la pasada original no se anotó entonces y no se reprodujo en dos repeticiones más bajo carga: probable el mismo mecanismo (otro test temporizado), sin evidencia de otro.
- **Tests con modelos reales (3-dic), en serie** (`cargo test --release --no-fail-fast -- --ignored --test-threads=1`, ningún nodo corriendo, 6,8 GB libres): `iamule` 13 de 13 en verde; `iamule-model` 18 de 23 en verde y 5 en rojo **por entorno, no por código**: `ggml::tests::loads_a_device_with_memory` y los tres `ggml::trunk::tests::*` piden `IAMULE_GGML_DIR` (paquete de DLL de ggml) y `stage::tests::glm_first4_matches_llama_cpp` pide `IAMULE_TEST_MODEL` = `GLM-4.7-Flash-first4.gguf` (sin la variable cargó el 0.6B por defecto). Repetidos con esas variables (los DLL Vulkan de otro worktree, en solo lectura, y el GGUF de GLM): **los 5 pasan** (`glm_first4_matches_llama_cpp` en 26 s; los cuatro de ggml en 21 s). Total: todos los `--ignored` en verde.
- Nota de shell: en PowerShell 5.1 `cargo.cmd` no acepta el `--` literal; el mismo comando pasó invocando `cargo.exe`, que sí pasa los argumentos.
- `/simplify` y `/code-review` (3-dic) sobre el diff, que es solo documental (acta y `HANDOFF.md`): nada que reutilizar ni simplificar en código (cero cambios de código); la revisión pidió cerrar las comprobaciones abiertas y la aclaración de entrega parcial, hecho aquí. SOLID: sin cambios de diseño. Cerrados: SHA-256 de `dist\iamule.exe`, tests `--ignored`, fallo intermitente y cálculo de `can free 0`. Sigue abierto lo que exige la prueba con PCs reales (A–E).

## Queda para la prueba real con compañeros

1. Cerrar #10–#13 y confirmar que todo está en `main`; repetir desde ahí la precondición.
2. Repartir a mano el zip `0.11.0` (SHA-256 indicado arriba) a 4–6 PCs, con al menos una RTX 4050, y ejecutar A–E con `RUST_LOG=info`.
3. Capturar `status`, `answered a turn`, texto y tok/s por vuelta; comparar con 5,48 / 7,44 tok/s; completar las columnas de fuentes y MB/s de D y la comparación token a token de E.
4. Solo entonces, si C calla tras el primer texto, aplicar el arreglo descrito y repetir C.
