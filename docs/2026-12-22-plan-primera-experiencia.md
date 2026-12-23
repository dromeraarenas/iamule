## Plan: primera experiencia de IAMule (0.12.2 y siguiente)

Solo lectura: no he compilado ni ejecutado nada; todo sale de leer el código de `C:\iamule-wt\issue-201` (rama issue-230-229). Las rutas son relativas a `C:\iamule-wt\issue-201\crates\`. Verifiqué en el código las causas de los seis problemas; quedan como estimación el porqué exacto de las 12 capas y cuál de dos causas dejó el chat en «Auto».

### Causas y solución mínima, por impacto

**A. «Elegir» desaparece y el chat solo dice «Auto» (problema 3 y parte del 4). Sigue igual en la 0.12.2.**
- Causa: `/api/models` devuelve como `selected` lo que da `asker.chosen()`, que es el modelo fijado o, en Auto, el que sirve la red (`iamule/src/api.rs:892`, `iamule/src/asker.rs:322-324`). La app no distingue «fijado por mí» de «lo que Auto usa ahora».
- Efecto: `iamule-desktop/src/view.rs:534` oculta «Elegir» en esa fila, y `view.rs:552` deja de marcar Auto como activo aunque lo esté.
- El chat tiene su propio modelo por conversación (`iamule-desktop/src/bridge.rs:544-560`). Elegir Qwen en Modelos no cambia su etiqueta: sigue «Modelo: Auto».
- Si `/api/models` aún responde 503 (API arrancando), el selector solo ofrece Auto y lo que haya en la red (`view.rs:1254-1270`). No sé cuál de las dos causas vio el usuario.
- `qwen3-0.6b` es el borrador: `selectable: false` (`iamule/src/ui_status.rs:1321-1324`). El chat lo lista, pero elegirlo no hace nada (`iamule/src/api.rs:1028-1037`).
- Solución: la API añade `"fixed"` (`asker.fixed()`), y la app usa `can_choose = selectable && id != fixed` y `auto = fixed.is_empty()`. La etiqueta de Auto en el chat dice cuál está fijado, y el borrador sale del selector.

**B. En Auto, sin `-y`, el nodo no sirve un GGUF que ya está en disco (problema 2). Sigue pasando en modo Local, que es el modo por defecto.**
- La 0.12.2 solo pasa `-y` en Internet con «Descargar piezas» activado (`iamule-control/src/supervisor.rs:91-93`; por defecto `Mode::Local`, `iamule-control/src/mode.rs:23`).
- Sin `-y`, `ladder_auto` acepta un peldaño solo si `store.has_node_pieces()` (`iamule/src/main.rs:975-979`). Abrir el almacén no enlaza el GGUF (`iamule/src/store.rs:394-413`).
- La adopción la hace el otro proceso, la API, en segundo plano (`iamule/src/api.rs:379`). El nodo lo evalúa una sola vez al arrancar.
- Si no acepta ninguno, se queda en «joining the network without serving» (`main.rs:820-826`) hasta que cambie el fichero de elección. Por eso funcionó escribir `iamule-ui-model.txt` (`main.rs:811`).
- Solución: `ladder_auto` adopta las copias locales de los peldaños antes de calcular `on_disk`. `import.lock` ya coordina los dos procesos.

**C. El chat no dice que faltan capas ni qué hacer (problema 4).**
- El rechazo llega en inglés y con el consejo de terminal: «no node runs layers 12..36» más `NO_CHAIN_ADVICE` con `peers.txt` (`iamule/src/chain.rs:180-183`, `:107`). `say()` lo muestra tal cual (`iamule-desktop/src/session.rs:34-53`).
- La app ya tiene el dato y no lo usa en el chat: `status.network[].covered` y `layers` (`iamule-desktop/src/status.rs:227-235`).
- Por qué 12 de 36 con 16 GB (estimación, faltan las cifras de ese PC):
  - El nodo usa el 70 % de la RAM **libre** más la propia, no de la total (`iamule/src/memory.rs:73,131,157-160`).
  - Cada byte de pieza en CPU ocupa ×2,4 reales (`memory.rs:93`), y reserva un 25 % para cachés (`memory.rs:76`, `iamule/src/auto.rs:225`).
  - Un 4B Q4 entero pide del orden de 6 GB reales, es decir unos 9 GB libres. Con unos 4 GB libres salen unas 12 capas.
- «Cabe en este PC» usa otra regla: bytes de pieza sin el ×2,4 contra 0,7 × RAM **total** + VRAM (`iamule/src/ui_status.rs:1139-1142`). Por eso promete lo que el nodo no cumple.
- Solución ahora: una frase en el chat con «faltan N de M capas» y un botón, y traducir el rechazo. Alinear «Cabe en este PC» con la regla del nodo va aparte.

**D. «Descargando 0 %» (problema 5).**
- El porcentaje solo cuenta ficheros completos: `download_of` → `Progress::of((bytes, here))` (`iamule/src/ui_status.rs:1165-1180`, `:77-95`). Un GGUF de un solo fichero marca 0 % hasta terminar. `view.rs:484` y `:1376` lo muestran.
- Solución: en `library()` (`iamule/src/api.rs:904-908`), sumar a la fila que descarga los bytes en curso de `transfers::global().rows()` con ese `model`.
- «Sin nodos / sin pares»: tres vocabularios para lo mismo. Inicio dice «Sin pares conectados» (`iamule-desktop/src/connection.rs:70`), Red dice «Todavía no hay nodos en la red» (`iamule-desktop/ui/network.slint`) y el chat «ningún nodo conectado que sirva el modelo». Solución: solo «nodo» en `lang/es/.../iamule-desktop.po`.

**E. «hole punching failed» sin explicación (problema 1).**
- El motivo solo va al fichero de texto de `iamule status` (`iamule/src/peers.rs:1071-1091`; sugerencia de cortafuegos en `:883-885`).
- El JSON que lee la app lleva `reach` y `relays`, pero no `upnp` ni los nodos vistos sin conectar (`peers.rs:613-644`). `ui_status::Status` no tiene nada de alcance (`iamule/src/ui_status.rs:108-131`).
- Un enlace por relé no lleva tráfico de IAMule (`iamule-net/src/lib.rs:302-304`).
- El instalador no crea regla de cortafuegos: no hay ninguna mención en `packaging/`.
- Solución ahora: publicar `upnp` y `unreached`, y un aviso en Inicio con un botón que reinicia el nodo (reintenta UPnP, arreglado en `1651dda`). No hay botón que arregle dos NAT cerrados; eso va aparte.

**F. La gráfica que no se usa (problema 6).**
- El motivo solo va al registro como `warn!` (`iamule/src/backends.rs:424-446`; razones en `accept`, `:315-333`).
- El estado queda en `unknown` (`ui_status.rs:1451-1461`) e Inicio pinta «GPU —» (`view.rs:1421-1424`).
- Solución: guardar un código de motivo y el nombre, publicarlo y mostrarlo.

### Qué entra en la 0.12.2 y qué va aparte

| Entra en 0.12.2 | Motivo |
|---|---|
| T1 (A), T2 (B), T4 (D), T7 (vocabulario) | Pequeñas, locales, sin cambio de red ni de ficheros; quitan las dos ediciones a mano de hoy |
| T3 (C) y T5 (E), si hay un día más | Solo cambian el estado local y los textos |

| Aparte (0.12.3) | Motivo |
|---|---|
| T6 (F) | No bloquea responder |
| Regla de «Cabe en este PC» igual a la del nodo | Cambia el texto de muchos modelos; antes hay que medir en el PC de 16 GB |
| Regla de cortafuegos en el instalador | Necesita elevación y probar el instalador |
| Tráfico por relé entre dos NAT | Cambio de protocolo y de versión de red |
| Pantalla de «añadir nodo» (sustituir `peers.txt`) | Sin puerto abierto no arregla nada; después del relé |
| Panel web (`iamule/src/ui.rs:322-327`) | Tiene la misma mezcla que A; no es el camino del usuario nuevo |

### Textos exactos (español; el msgid va en inglés en los dos `.po`)

- Modelos, fila que usa Auto: etiqueta «lo usa Auto» y botón «Elegir» visible. Fila fijada: «elegido por ti».
- Chat, opción Auto con modelo fijado: «Auto (fijado en Modelos: qwen3-4b)». Sin fijar queda como hoy: «Auto (elige: qwen3-4b)».
- Chat, faltan capas: «Qwen3-4B no puede responder todavía: faltan 24 de 36 capas. Este PC sirve 12 y ningún otro nodo conectado sirve el resto.»
  - Botón si el modelo cabe aquí y la cuota de RAM es menor del 90 %: «Dejar que IAMule use más memoria» (abre Ajustes › Memoria).
  - Botón en modo Local: «Conectar a internet».
  - En otro caso: «Ver la red».
- Chat, rechazo por capas: «Faltan capas del modelo: ningún nodo conectado las sirve.» (sin el consejo de terminal).
- Chat, nodo parado: «El nodo está parado.» con botón «Arrancar».
- Inicio, sin alcance: «Este PC no acepta conexiones desde internet: solo conecta con nodos que sí las aceptan.»
  - Con nodos vistos: «Hay 1 nodo de IAMule a la vista, pero no se puede conectar con él.»
  - Botón: «Reintentar abrir el puerto».
  - Ayuda: «Si sigue igual, abre el puerto {puerto} (TCP y UDP) en tu router hacia este PC.» El puerto es 4664 salvo que esté ocupado (`iamule/src/main.rs:164,316-322`); hay que publicar el real.
- Conexión: «Ningún nodo conectado», «{} nodos conectados», fila «Nodos».
- GPU: «No se usa: {nombre} es una gráfica integrada; se calcula con la CPU» / «No se usa: el controlador Vulkan de {nombre} no arrancó; se calcula con la CPU».

### Tareas para Sonnet (una por PR; al final `cargo test --release -- --skip models::tests`, clippy y fmt)

- **T1 Fijado y elegido.**
  - `iamule/src/api.rs` (`library`): añadir `"fixed"`.
  - `iamule-desktop/src/library.rs`: `fixed: String` con `serde(default)`.
  - `iamule-desktop/src/view.rs`: `catalogue_row`, `catalogue_view`, `auto_label`; `chat_model_options` filtra `role == "draft"`.
  - `iamule-desktop/ui/models.slint`: etiqueta.
  - Tests: `api::tests::the_library_says_the_fixed_model_apart_from_the_one_auto_picks`; `view::tests::the_row_auto_picks_can_still_be_chosen_by_hand`; `view::tests::the_chat_selector_does_not_offer_the_draft`; ajustar `the_catalogue_rows_say_size_memory_place_and_state` (`view.rs:1821`).
- **T2 Adoptar antes de aceptar peldaños.**
  - `iamule/src/store.rs`: `pub fn adopt_local(models: impl IntoIterator<Item = ModelId>)`, y `adopt_local_models` la usa.
  - `iamule/src/main.rs` (`ladder_auto`, antes de `:942`): llamarla en `spawn_blocking` con los peldaños.
  - Tests: `store::tests::adopting_only_the_given_models_links_their_local_copies`; conservar `a_node_that_may_download_accepts_rungs_without_pieces_on_disk`.
  - Coste a medir: la primera vez puede calcular el hash del GGUF y retrasar el arranque.
- **T3 El chat dice qué falta.**
  - `view.rs`: `pub fn chat_blocker(status, library, fixed, internet, running) -> Option<(String, BlockerAction)>`, con un enum de cuatro acciones.
  - `bridge.rs` (`show_chat`), `ui/chat.slint` (franja sobre la caja de texto), `main.rs` (callback).
  - `session.rs` (`say`): prefijos «no node runs layers» y «no node holds».
  - Tests: `view::tests::the_chat_says_how_many_layers_are_missing_and_what_to_do`; `session::tests::a_refusal_for_missing_layers_is_said_in_plain_words`.
- **T4 Porcentaje real.**
  - `iamule/src/api.rs` (`library`): sumar los bytes en curso.
  - Test: `api::tests::the_library_counts_the_bytes_of_a_file_still_downloading` (patrón de `downloads_lists_the_rows_of_this_process`, `api.rs:3600`).
- **T5 Alcance.**
  - `iamule/src/peers.rs` (`write_json`): `upnp`, `unreached`, `port`.
  - `iamule/src/ui_status.rs`: `Status.reach`, leído como `gpu` en `:846`.
  - `iamule-desktop/src/status.rs`; `connection.rs`: `pub fn reach_notice(internet, reach) -> String`.
  - `ui/home.slint` y `main.rs`: el botón llama a `restart_children`.
  - Tests: `peers::tests::status_json_says_upnp_and_the_nodes_seen_but_not_connected`; `ui_status::tests::the_status_carries_the_reach_of_the_node`; `connection::tests::a_node_that_cannot_be_reached_says_so`.
- **T6 Motivo de la GPU.**
  - `iamule/src/backends.rs`: `OnceLock` con código y nombre, y `pub fn skipped()`.
  - `peers.rs` (`gpu_skipped`), `ui_status.rs`, `view.rs` (`node_summary`).
  - Tests: `backends::tests::a_rejected_gpu_leaves_its_reason`; `view::tests::the_summary_says_why_the_gpu_is_not_used`.
- **T7 Vocabulario.**
  - `iamule-desktop/lang/es/LC_MESSAGES/iamule-desktop.po`.
  - Tests a ajustar: `connection::tests::every_step_has_its_text`, `view::tests::the_node_summary_counts_peers_credits_and_device`.

### Decisiones que son del usuario

1. **¿Retrasar la 0.12.2 para meter T1, T2, T4 y T7?** El changelog ya está fechado hoy. Recomiendo que sí: sin T1 y T2, un usuario nuevo en Local repite lo de hoy.
2. **¿El borrador `qwen3-0.6b` se ve en el chat?** Recomiendo ocultarlo: no puede responder solo.
3. **Modo por defecto.** Local y sin modelos no deja responder a nadie. Recomiendo mantener Local por privacidad, y que el chat vacío ofrezca dos botones: «Conectar a internet» y «Descargar un modelo para este PC».
4. **Regla de cortafuegos al instalar** (pide administrador una vez). Recomiendo que sí, en la 0.12.3.
5. **Tráfico por relé entre dos PC tras NAT.** Es la única solución real de «se ven y no conectan». Recomiendo abrir una issue propia: toca protocolo y capacidad.
6. **«Cabe en este PC» con la regla del nodo** (RAM libre, ×2,4). Recomiendo hacerlo tras medir en el PC de 16 GB. Más modelos dirán «Necesita la red», pero será verdad.

### Critical Files for Implementation
- C:\iamule-wt\issue-201\crates\iamule-desktop\src\view.rs
- C:\iamule-wt\issue-201\crates\iamule\src\api.rs
- C:\iamule-wt\issue-201\crates\iamule\src\main.rs
- C:\iamule-wt\issue-201\crates\iamule\src\peers.rs
- C:\iamule-wt\issue-201\crates\iamule\src\ui_status.rs
