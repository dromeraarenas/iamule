# Que la red aguante una prueba real — plan de implementación

> **Para agentes:** SUB-SKILL OBLIGATORIA: usar superpowers:subagent-driven-development (recomendado) o superpowers:executing-plans para implementar este plan tarea a tarea. Los pasos usan casillas (`- [ ]`).

**Objetivo:** que un nodo no suelte capas que solo él sirve mientras otro solo las coge; que la red solo suba de modelo con sitio para dos conversaciones de 8k y un coordinador en un PC, y que el reparto lo respete; que el cliente vea por qué espera.

**Arquitectura:**
- (a) `PeerTable::network` separa lo que los peers sirven de lo que cogen. Se suelta con lo servido y se elige con ambos.
- (b) Reserva por modelo (`ModelId`) sumada en la escalera, más una condición de un solo PC para el coordinador. En el reparto, el presupuesto de piezas aparta la caché de cada capa, y el nodo de más RAM aparta el coordinador.
- (c) Nuevo trozo `ChatChunk::Waiting` que el coordinador manda antes del texto, `Heard::Waiting` en el cliente y la red sube a `0.11.0`.

**Tecnología:** Rust, tokio, libp2p (crates `iamule`, `iamule-net`).

**Spec:** `docs/superpowers/specs/2026-11-23-red-aguanta-design.md` (leerla entera antes de cada tarea; §5.4 son decisiones ya tomadas).

## Restricciones globales

- Sin `git commit` ni `git push`: el usuario commitea. Cada tarea acaba con los ficheros listos, sin commit.
- `git add` nunca con `-A` (si el usuario lo pide).
- Verde al final de cada tarea: `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release` sin avisos, `cargo fmt --check`.
- Si se toca `auto/gpu.rs` o código bajo `cfg(feature = "cuda")`: clippy CUDA con `%TEMP%\iamule-cargo-cuda.bat clippy --all-targets --release -p iamule-model -p iamule --features iamule-model/cuda,iamule/cuda --target-dir target-cuda`.
- Tests con modelos reales: siempre `-- --ignored --test-threads=1`.
- Comandos lentos en segundo plano y vigilados; foreground con timeout ≤ 30 s. Grep siempre con `path` acotado.
- Nunca `taskkill /IM iamule.exe`. PowerShell 5.1 sin `&&`.
- Ningún cambio de bits en la salida del modelo.
- Constantes de la reserva: **2 conversaciones**, **8.192 tokens** cada una, en un solo sitio y con nombre.
- Versión de red: `0.10.0` → **`0.11.0`**, una sola subida para `Waiting` y el campo de RAM.
- SOLID práctico: nada de traits ni capas nuevas que hoy no hagan falta.
- Comentarios y nombres en el estilo del código vecino (inglés en el código; frases completas).

## Lo que más puede fallar (Review Focus)

1. **Dos nodos en espera mutua:** A conserva su copia mientras B coge, B termina y sirve, y A tiene que soltar la suya en la decisión siguiente. Test en la tarea 1 (`a_sole_copy_goes_once_the_other_serves_it`).
2. **La escalera deja de subir al 14B con las cifras del 23-nov** (13,1 GB ofrecidos). Test en la tarea 5 (`the_14b_of_the_first_internet_test_still_fits`).
3. **Oscilación al cargar el coordinador:** su memoria y la de las cachés no deben bajar la oferta, o la red bajaría de modelo al empezar a contestar. Test en la tarea 6 (`loading_the_coordinator_leaves_the_offer`).
4. **Bajo presión real, el nodo sigue soltando incluso la única copia** (el PC del dueño manda). Test existente `shed_drops_even_the_only_copy` en verde, y nuevo en la tarea 1 (`a_shrink_still_drops_the_only_copy_others_take`).
5. **Un cliente `0.10.0` con un nodo `0.11.0`:** no deben encontrarse (versión de identify). Test existente en `lib.rs:2141` actualizado a la nueva versión en la tarea 3.

---

### Tarea 1: soltar solo lo que otro ya sirve (a)

**Ficheros:**
- Modificar: `crates/iamule/src/peers.rs:145-195` (`network`) y su test `peers_whose_holdings_just_changed_are_rivals` (≈1393-1440).
- Modificar: `crates/iamule/src/choose.rs:505-535` (`choose`).
- Modificar: `crates/iamule/src/auto.rs`: `Situation` (45-70), `decide_together` (134-192), los dos sitios que construyen `Situation` (≈1246 `follow_memory`, ≈1817 `would_take`), el de disco (≈2171) y los helpers de test que construyen `Situation`/`Coverage` (≈2520-2740, ≈3738, ≈5573-5690).
- Modificar: `crates/iamule/src/auto/gpu.rs` solo si su `shed` necesitara otra cobertura (no debería: usa `s.coverage`, que pasa a ser solo lo servido).

**Interfaces:**
- Produce `pub struct Network { pub served: Vec<Holdings>, pub taking: Vec<Holdings>, pub rivals: Vec<(PeerId, Holdings)> }` en `peers.rs`, y `PeerTable::network(&self, model, now, window) -> Network`.
  - `served`: lo que cada peer sirve (`tramos`, `disk`), sin `taking`/`disk_taking`.
  - `taking`: por cada peer que no es rival y coge algo, un `Holdings` con `tramos = taking` y `disk = disk_taking` (como hoy los rivales).
  - `rivals`: igual que hoy.
- Produce `Network::with_taking(&self) -> Vec<Holdings>`: la vista de hoy (`served` y `taking` juntos por peer, como `Holdings::with_taking`), para el disco.
- Produce `Situation::taking: &'a Coverage`: cobertura de lo que los peers no rivales están cogiendo.
- Produce la nueva firma `choose::choose(layout, coverage: &Coverage, taking: &Coverage, model, mine, budget, me, rivals) -> Holdings`.
  - `fit` usa solo `coverage`.
  - La selección (`Sel`) usa `coverage` + `taking` + los rivales de `PeerId` menor.

- [ ] **Paso 1: tests que fallan**
  - `peers.rs`: adaptar `peers_whose_holdings_just_changed_are_rivals`. Pasada la ventana, el `taking` del peer aparece en `network.taking` y **no** en `network.served`. Antes de la ventana sigue en `rivals`.
  - `auto.rs`: `a_sole_copy_stays_while_another_only_takes_it`.
    - A sirve las capas 0..4 de `TINY` y está por encima de su presupuesto `spare` (como en `the_reserve_never_sheds_the_only_copy`, 2792).
    - Un peer B lleva más de `rival_window` con `taking = 0..4` y sin `tramos`.
    - `decide(Adjust::Grow(..))` no devuelve un `Shrink` que quite ninguna de 0..4.
  - `auto.rs`: `a_sole_copy_goes_once_the_other_serves_it`. Mismo escenario, pero B ya sirve 0..4 (`tramos`). Ahora `decide` devuelve `Shrink` sin esas capas (como hoy con un duplicado).
  - `auto.rs`: `a_shrink_still_drops_the_only_copy_others_take`. Con `Adjust::Shrink` por debajo de lo que ocupa A y B solo cogiendo, `Shrink` puede quitar capas de 0..4 (el PC del dueño manda).
  - `choose.rs`: `a_taken_layer_is_not_chosen_again`. Con `taking` cubriendo 0..2 y la red sin nada más, `choose` no elige 0..2 si hay capas sin cubrir (la regla 3 de hoy sigue valiendo para lo cogido).
- [ ] **Paso 2: comprobar que fallan.** `cargo test --release -p iamule a_sole_copy` → FAIL (el primero suelta 0..4), y no compila hasta cambiar las firmas.
- [ ] **Paso 3: implementar.**
  - `network()` según la interfaz y el comentario de 172-173 reescrito: lo que un peer coge ya no cuenta como servido.
  - `choose()` suma `taking` a la cobertura de la selección.
  - `decide_together` pasa `s.taking` a `choose`; `fit`/`shed` siguen con `s.coverage`.
  - `follow_memory`/`would_take` construyen `Coverage::from_network(.., network.served.iter())` y otra `Coverage` con `network.taking`.
  - El disco (≈2171) usa `network.with_taking()` para mantener su comportamiento.
- [ ] **Paso 4: verde.** Los cuatro tests nuevos, `cargo test --release -- --skip models::tests`, clippy (también el de CUDA, porque `auto/gpu.rs` usa `Situation`) y fmt.

### Tarea 2: un «cogiendo» que no avanza se retira solo (a)

**Ficheros:**
- Leer: `crates/iamule/src/auto.rs` (`grow`/`grown` ≈1980-2080, el camino de disco ≈2340-2400), `crates/iamule/src/store.rs` (`fetch_range_in`, carga desde disco), `crates/iamule-model/src/disk.rs`.
- Modificar: solo lo que haga falta según lo encontrado.

**Interfaces:**
- No produce nada nuevo para otras tareas.

- [ ] **Paso 1: rastrear todo camino entre «anuncia `taking`/`disk_taking`» y «sirve o falla».**
  - Por cada espera, anotar si tiene tope: lectura HTTP, trozos y reintentos (ya acotados el 23-nov), lectura de disco, carga a GPU, espera de cerrojos.
  - Escribir la lista en el informe de la tarea.
- [ ] **Paso 2: tapar los huecos.** Por cada espera que pueda colgarse sin error, un tope que la convierta en error. Con eso `grown` hace `claim()` y retira el `taking`.
  - Si no hay ninguna, no se toca código y el informe lo dice.
  - Si hay alguna, test con un doble lento que comprueba que el error llega y el anuncio deja de llevar `taking`. Nombre: `a_stalled_take_is_withdrawn`.
- [ ] **Paso 3: verde** (las tres órdenes de las restricciones globales).

### Tarea 3: protocolo 0.11.0 — `ChatChunk::Waiting` y RAM ofrecida

**Ficheros:**
- Modificar: `crates/iamule-net/src/lib.rs:55-58` (`NETWORK_VERSION` = `"0.11.0"`; `PROTOCOL_VERSION` sale de él).
- Modificar: `crates/iamule-net/src/holdings.rs`:
  - `HOLDINGS_PROTOCOL` = `/iamule/holdings/0.11.0`;
  - nuevo campo de `Holdings`;
  - `encode`/`decode`/`with_taking`.
- Modificar: `crates/iamule-net/src/amino.rs:343` (test con la versión).
- Modificar: `crates/iamule-net/src/chat.rs`:
  - `ChatChunk::Waiting`, `encode_chunk`/`decode_chunk` con etiqueta **3** y texto UTF-8 tras ella;
  - `is_last` = falso.
- Modificar: lo que deje de compilar por los `match` sobre `ChatChunk` (p. ej. `asker.rs` `ask_one`, que en esta tarea ignora `Waiting`; la tarea 5 lo usa).

**Interfaces:**
- Produce `ChatChunk::Waiting(String)`.
- Produce `Holdings::ram: u32`: RAM que el nodo puede dar, **bytes reales** en unidades de `OFFER_UNIT`, 0 = no dice.
  - Se codifica como `r{units}`, solo si > 0, y se decodifica rechazando 0 como hacen `o`/`a`.
  - Una oferta sin modelo puede llevarla, igual que `offer`.

- [ ] **Paso 1: tests que fallan.**
  - `chat.rs`: `a_waiting_chunk_round_trips`. `decode_chunk(encode_chunk(&Waiting("faltan las capas 15–20".into())))` devuelve lo mismo y `!Waiting(..).is_last()`.
  - `chat.rs`: `waiting_chunks_keep_the_client_waiting`.
    - Un servidor de prueba (los dobles que ya tenga `chat.rs`) manda `Waiting` y luego `Text`.
    - El cliente recibe los dos y `spoke` solo pasa a verdadero con el `Text`. Hace falta poder fijar `IDLE_TIMEOUT` corto en tests: `#[cfg(test)]`, como `BACKOFF` en `store.rs`.
    - Se comprueba que `Waiting` cada menos de `IDLE_TIMEOUT` mantiene viva la espera.
  - `holdings.rs`: `ram_round_trips`. `ram: 37` se codifica con `r37` y vuelve igual. `r0` no decodifica.
  - `lib.rs` y `amino.rs`: los tests de versión dicen `0.11.0`.
- [ ] **Paso 2: comprobar que fallan.** `cargo test --release -p iamule-net` → FAIL.
- [ ] **Paso 3: implementar** según las interfaces.
- [ ] **Paso 4: verde.** `cargo test --release -p iamule-net`, después las tres órdenes globales.

### Tarea 4: el coordinador dice por qué espera (c)

**Ficheros:**
- Modificar: `crates/iamule/src/chain.rs:678-725` (`wait_without`) y sus llamadas: `chain.rs:639`, los tests ≈1474-1645, `client.rs:1072-1090` (`new_chat`) y `remote.rs:249-256` (`rechoose`).
- Modificar: `crates/iamule/src/client.rs:467-495` (`Prepared::answer`, parámetro nuevo) y su otra llamada en `ChatClient::complete`.
- Modificar: `crates/iamule/src/coordinate.rs`:
  - `answer` (≈283-323) y `generate` (≈330-380);
  - `Coordinator::load` (≈466-478): prefijo del rechazo.

**Interfaces:**
- Consume `ChatChunk::Waiting` (tarea 3).
- Produce la firma `wait_without(&self, patience, settle, without, notice: impl FnMut(&Missing, bool))`.
  - `notice` se llama la primera vez a `NOTICE_AFTER.min(patience / 2)`, como hoy, y **después cada `NOTICE_EVERY` = 15 s** mientras falte cobertura.
  - El `bool` es `assembling(&missing)`.
  - `wait(..)` cambia igual.
  - Quien hoy solo registra en el log lo sigue haciendo **una vez** (bandera local en el cierre).
- Produce `Prepared::answer(self, stages, coverage, on_text, taken, new_chain, on_wait: &mut (dyn FnMut(&str) + Send))`.
  - `new_chat` llama a `on_wait` con el texto de cada aviso de cobertura.
  - `ChatClient::complete` pasa un cierre que no hace nada.
- Produce, en `coordinate.rs`, el tipo privado `Narrator`:
  - va guardado junto al `reply` del turno;
  - `say(&self, text: &str)` guarda el motivo actual y lo manda enseguida como `ChatChunk::Waiting` si cambió;
  - una tarea suya lo repite cada `NOTICE_EVERY` mientras no haya salido texto;
  - `spoke(&self)` la para;
  - se para también al soltarlo.
- Produce los textos fijos (inglés, como el resto de mensajes al cliente):
  - turno: `"waiting for a turn: {n} questions ahead"`. Si contar las que van delante no es trivial con el semáforo de `Place`, `"waiting for a turn"`;
  - piezas: `"loading what coordinating {model} takes"`;
  - cobertura: `"waiting for nodes to cover the model: {missing}"`, más `" (nodes are taking them)"` si `assembling`;
  - por defecto, mientras dura el turno sin otro motivo: `"the nodes are working on it"`. Cubre las reconstrucciones de cadena, que no se narran por separado.
- Produce el rechazo de `Coordinator::load` con el formato `format!("{NO_ROOM_MEMORY}: this PC has {} free, and coordinating {model} takes {} or more", ..)`. Así `NoRoom::of` lo reconoce y el cliente pasa al siguiente candidato.

- [ ] **Paso 1: tests que fallan.**
  - `chain.rs`: `notice_repeats_while_the_model_is_not_covered`. Con `NOTICE_EVERY` corto en test y una red con hueco, `notice` se llama más de una vez antes de rendirse, y el `bool` es verdadero si un peer anuncia `taking` de lo que falta.
  - `coordinate.rs`: `a_coordinator_says_it_waits_for_coverage`. Una pregunta a un coordinador de prueba con la cadena incompleta recibe al menos un `ChatChunk::Waiting` que empieza por `"waiting for nodes to cover the model"` antes del `Error` final. Usar `testserver.rs` o los dobles existentes de `coordinate.rs`; si no hay forma barata, test de `Narrator` aislado más un test de que `new_chat` llama a `on_wait`.
  - `coordinate.rs`: `a_coordinator_without_room_says_no_room_memory`. El mensaje del rechazo por RAM cumple `iamule_net::is_no_room_memory`.
- [ ] **Paso 2: comprobar que fallan.**
- [ ] **Paso 3: implementar.** `answer` crea el `Narrator`:
  - `say` del turno antes de `place.turn()`;
  - `say` de las piezas antes de `parts()`;
  - `generate` le pasa a `prepared.answer` un `on_wait` que llama a `say`;
  - al primer trozo de texto, `spoke()`.
  - `Narrator` envía por el mismo `mpsc::Sender<ChatChunk>` que el texto.
- [ ] **Paso 4: verde** (tres órdenes globales).

### Tarea 5: el cliente lo enseña (c)

**Ficheros:**
- Modificar: `crates/iamule/src/asker.rs`:
  - `Heard` (73-86);
  - `ask_among` (≈349-370: espera de ocupados);
  - `ask_one` (≈432-490: trozo `Waiting`).
- Modificar: `crates/iamule/src/ask.rs:60-80` (imprimir `Waiting`).
- Modificar: `crates/iamule/src/selftest.rs:351-384` (`coordinated` deja de ser muda) y la impresión del paso 3/3 (≈304-313).
- Modificar: `asker.rs:583-585` (formato de pruebas), `api.rs:463` y `draft_vocab.rs:86` solo si su `match` lo exige (ignoran `Waiting`).

**Interfaces:**
- Consume `ChatChunk::Waiting` (tarea 3).
- Produce `Heard::Waiting(&'a str)`.
  - `ask_one` lo emite por cada trozo `Waiting`.
  - `ask_among` lo emite antes de cada espera por ocupados: `"every coordinator is busy: asking again in {s} s"`.

- [ ] **Paso 1: tests que fallan.**
  - `asker.rs`: `the_asker_hears_why_the_coordinator_waits`. Con el doble de coordinador de los tests de `asker.rs`, que manda `Waiting("x")` y luego texto, `on` recibe `Heard::Waiting("x")` antes de `Heard::Text`.
  - `asker.rs`: `busy_waits_are_heard`. Con todos los candidatos ocupados, `on` recibe un `Heard::Waiting` que empieza por `"every coordinator is busy"` antes del error.
- [ ] **Paso 2: comprobar que fallan.**
- [ ] **Paso 3: implementar.**
  - `ask` imprime `Waiting` como `"  {peer}: {text}"` (el peer de la última `Asking`). Usa el mismo estilo que `"{peer} cannot: {why}"`.
  - `iamule test`, en el paso 3/3, imprime `Asking`, `Failed` y `Waiting` con el mismo formato que `ask`, y no imprime `Text`.
- [ ] **Paso 4: verde** (tres órdenes globales).

### Tarea 6: reserva por modelo y escalera (b)

**Ficheros:**
- Modificar: `crates/iamule/src/models.rs`: `ModelId::kv_bytes_per_position` y el test `#[ignore]`.
- Modificar: `crates/iamule/src/ladder.rs`:
  - `Rung` (≈100);
  - `Ladder::builtin` (≈134-150);
  - `fits_with` / `needed` (≈227-234);
  - `Offer` (≈110);
  - tests.
- Modificar: `crates/iamule/src/peers.rs`: `offers` (≈199) para leer `ram`, y `render_network` (≈680-700) para mostrar la reserva.
- Modificar: `crates/iamule/src/memory.rs`: constantes de la reserva.

**Interfaces:**
- Consume `Holdings::ram` (tarea 3).
- Produce en `memory.rs`: `pub const RESERVED_CONVERSATIONS: u64 = 2;` y `pub const RESERVED_TOKENS: u64 = 8192;`.
- Produce `ModelId::kv_bytes_per_position(self) -> u64`: bytes de caché f16 por posición sumando todas las capas, como `Stage::cache_bytes_per_position(0..layers)`. Valores de partida, a confirmar con el test:

  | Modelo | Cálculo | Valor |
  |---|---|---|
  | Qwen3-14B | 40 × 2·8·128·2 | 163.840 |
  | Qwen3-4B y 4B-2507 | 36 × 4.096 | 147.456 |
  | Qwen3-30B-A3B y 2507 | 48 × 2·4·128·2 | 98.304 |
  | GLM-4.7-Flash | 47 × 1.152 (`stage.rs:1553-1554`) | 54.144 |

  El borrador Qwen3-0.6B va aparte en `draft_kv_bytes_per_position(self) -> u64`: 28 × 4.096 = 114.688 para los Qwen y 1.152 (una capa MTP) para GLM.
- Produce el test `kv_per_position_matches_the_gguf` (`#[ignore]`, con `IAMULE_TEST_MODEL` y los GGUF presentes en `D:\apps\iamule\models\`). Lee la cabecera y compara con `layer_cache_bytes_per_position × capas` para cada modelo cuyo GGUF esté (este PC: 4B, 0.6B, 30B). Los demás se saltan con un aviso.
- Produce `pub fn coordinator_bytes(id: ModelId, manifest: &Manifest) -> u64`, en `ladder.rs`:
  - tokenizer (`id.tokenizer().size`);
  - `Ends` del manifiesto;
  - `id.draft()` (tamaño del fichero) o la pieza `Mtp`;
  - la caché del borrador: `RESERVED_CONVERSATIONS × RESERVED_TOKENS × draft_kv_bytes_per_position`.

  Son bytes reales, igual que `client::needed`, sin store.
- Produce `Rung::cache_reserve: u64` (bytes reales: `RESERVED_CONVERSATIONS × RESERVED_TOKENS × kv_bytes_per_position`) y `Rung::coordinator: u64` (bytes reales, `coordinator_bytes`).
- Produce `Offer::ram: u64` (bytes reales, de `Holdings::ram`).
- Produce la nueva regla de `fits_with(offers, i, margin)`:
  1. `offered(offers, i) >= need × margin + reserve_pieces(i)`, donde `reserve_pieces(i) = (cache_reserve + coordinator) / factor`, con `factor` = `DEFAULT_FACTOR_MOE` si `id.is_moe()` y si no `DEFAULT_FACTOR_DENSE` (la oferta cuenta la RAM con ese factor);
  2. y alguna oferta que cuenta para `i` tiene `ram >= coordinator`.

  Una red en la que **ninguna** oferta lleva `ram` (todas 0) solo existe con binarios viejos, que la versión ya separa: no hace falta compatibilidad.
- Produce `Ladder::needed(i, margin) -> f64`, que incluye `reserve_pieces(i)`, para que `render_network` y los clientes muestren la misma cifra.

- [ ] **Paso 1: tests que fallan** (en `ladder.rs`).
  - `a_rung_that_fits_only_its_weights_is_not_chosen`. Ofertas = `need × LADDER_UP_MARGIN` exactos y `ram` de sobra → `affordable` no elige ese peldaño.
  - `a_rung_nobody_can_coordinate_is_not_chosen`. Ofertas de sobra pero todas con `ram < coordinator` → no se elige.
  - `the_14b_of_the_first_internet_test_still_fits`.
    - Cinco ofertas que suman 13,1 GB de bytes de pieza, como en la prueba (p. ej. 4,0 + 3,0 + 2,5 + 2,0 + 1,6 GB), la mayor con `ram` de 8 GB, todas aceptando todos los peldaños.
    - `affordable` devuelve el peldaño de Qwen3-14B (GLM no cabe).
    - Si con las cifras reales no cabe, **parar y avisar**: es un antiobjetivo de la spec.
  - `coordinator_bytes_of_the_14b`: valor = 11.422.654 + 1.075.727.360 + 639.446.688 + 2 × 8.192 × 114.688.
- [ ] **Paso 2: comprobar que fallan.**
- [ ] **Paso 3: implementar** según las interfaces. `render_network` enseña la reserva junto a lo que hace falta (p. ej. `needs 8.5 GB + 2.4 GB reserved`).
- [ ] **Paso 4: verde.** Tres órdenes globales, y después `cargo test --release -p iamule kv_per_position -- --ignored --test-threads=1` con `IAMULE_TEST_MODEL` puesto.

### Tarea 7: el reparto respeta la reserva (b)

**Ficheros:**
- Modificar: `crates/iamule/src/memory.rs`: `Footprint`, nueva función de presupuesto.
- Modificar: `crates/iamule/src/auto.rs`:
  - `Situation` (nuevos campos);
  - `decide_together` (≈160-176);
  - `follow_offer` (≈1618-1632): anunciar `ram`;
  - `announcement`/`offered` (para que `ram` salga también con modelo fijo);
  - los sitios que construyen `Situation` (≈1246, ≈1817);
  - helpers de test.
- Modificar: `crates/iamule/src/peers.rs`: nueva `coordinator_host`.

**Interfaces:**
- Consume `Holdings::ram` (tarea 3), `RESERVED_*`, `ModelId::kv_bytes_per_position` y `coordinator_bytes` (tarea 6).
- Produce `Footprint::piece_budget_reserving(&self, target: u64, sessions: u64, cache_per_piece: f64) -> u64`:
  - `room = target − baseline`;
  - resultado `min(room / (factor + cache_per_piece), (room − sessions) / factor)`, saturando en 0.
  - Es decir: cada byte de pieza lleva su caché, y las cachés vivas cuentan dentro de esa reserva, no encima.
- Produce `Situation::cache_per_piece: f64`, que vale `RESERVED_CONVERSATIONS × RESERVED_TOKENS × kv_bytes_per_position / need` (bytes reales de caché por byte de pieza del modelo; `need` = `Ladder::need(manifest)`). Con modelo fijo se calcula igual, desde el manifiesto del modelo.
- Produce `Situation::coordinator: u64`: `coordinator_bytes` si este nodo es el anfitrión del coordinador (ver abajo), si no 0. Se resta de `target` antes de repartir, igual que `disk_work`.
- Produce `PeerTable::coordinator_host(&self, model: &str, me: PeerId, my_ram: u64) -> PeerId`: entre los peers con ese modelo y este nodo, el de mayor `ram`, con desempate por el `PeerId` menor.
- `follow_offer` anuncia `ram = offer_units(target.saturating_sub(baseline))`, en bytes reales.
  - Se anuncia **siempre**, también con modelo fijo: `ram` no pasa por `offers_memory()`.
  - `target` ya sale de `free + own`: el coordinador y las cachés cargados cuentan en `own` y no bajan la oferta. El test lo fija.

- [ ] **Paso 1: tests que fallan.**
  - `memory.rs`: `a_reserving_budget_leaves_each_piece_its_cache`.
    - `Footprint { baseline: 0, factor: 2.0 }`, `target` 12 GB, `sessions` 0, `cache_per_piece` 1.0 → 4 GB.
    - Con `sessions` 10 GB → 1 GB.
  - `auto.rs`: `a_node_covering_the_model_keeps_room_for_its_caches`.
    - Nodo solo, red sin nada, `cache_per_piece > 0`.
    - `decide(Grow)` elige menos piezas que con `cache_per_piece = 0`.
    - `Footprint::cache_memory(target, piezas elegidas) >= cache_per_piece × piezas elegidas` (con margen de redondeo).
  - `auto.rs`: `the_coordinator_host_keeps_room_to_coordinate`. Con `coordinator > 0`, el presupuesto de piezas baja en `coordinator / factor`, y `cache_memory` deja al menos `coordinator` libre además de las cachés.
  - `peers.rs`: `the_coordinator_host_is_the_largest_ram`.
    - Tres peers con `ram` 4, 8 y 8 GB → el de 8 con `PeerId` menor.
    - Si cambia la RAM del ganador a 2 GB, pasa al otro de 8.
  - `auto.rs`: `loading_the_coordinator_leaves_the_offer`. Con el mismo `free + own` repartido de otra forma (`own` crece en `coordinator` bytes y `free` baja lo mismo), `follow_offer` no cambia `offer` ni `ram`.
- [ ] **Paso 2: comprobar que fallan.**
- [ ] **Paso 3: implementar.**
  - En `decide_together` (rama `Grow`), `next_to` usa `piece_budget_reserving(target − coordinator, caches, cache_per_piece)` en la parte de RAM.
    - La GPU (`s.gpu`) se suma como hoy: su caché ya la cubre el 25 % de `room_of`.
    - `spare` sigue con `CACHE_RESERVE`, acotado por `cover`.
  - La rama `Shrink` no cambia: bajo presión real manda el dueño.
  - `follow_memory` y `would_take` calculan `coordinator` con `coordinator_host`.
- [ ] **Paso 4: verde.** Tres órdenes globales y clippy CUDA.

### Tarea 8: el cliente pregunta primero a quien puede coordinar (b)

**Ficheros:**
- Modificar: `crates/iamule/src/chain.rs:758-799` (`coordinators`).

**Interfaces:**
- Consume `Holdings::ram` (tarea 3), `coordinator_bytes` (tarea 6) y `PeerTable::coordinator_host` (tarea 7).
- `ChainFinder` necesita `coordinator_bytes` de su modelo. Se añade el campo `coordinator: u64` donde se construye (`ChainFinder::new`/`of`), sacado del manifiesto incorporado del modelo.

- [ ] **Paso 1: test que falla.** `chain.rs`: `those_who_can_coordinate_are_asked_first`.
  - Dos peers de la cadena con el mismo `layer_micros`, uno con `ram < coordinator` y otro con `ram >= coordinator`: el segundo va primero.
  - Entre los de rango 2, el anfitrión (`coordinator_host`) va el primero.
- [ ] **Paso 2: comprobar que falla.**
- [ ] **Paso 3: implementar.** En los rangos 1 y 2, ordenar primero por «puede coordinar» (`ram >= coordinator`). El rango 0 (modelo entero) no cambia.
- [ ] **Paso 4: verde** (tres órdenes globales).

### Tarea 9: cierre

**Ficheros:**
- Modificar: `README.md` (red `0.11.0`, la reserva, los avisos de espera), `HANDOFF.md` (estado y pendiente: el punto 1 hecho salvo la prueba real) y la nota de versión donde se hable de `0.10.0`.

- [ ] **Paso 1:** `/simplify` sobre los cambios y aplicar lo que mejore.
- [ ] **Paso 2:** `/code-review` y arreglar lo confirmado.
- [ ] **Paso 3:** verde final:
  - las tres órdenes globales;
  - clippy CUDA;
  - `cargo test --release -- --ignored --test-threads=1 kv_per_position` con modelos.
- [ ] **Paso 4:** actualizar `README.md` y `HANDOFF.md`.
- [ ] **Paso 5:** con permiso del usuario, generar el zip: `set CUDA_PATH=C:\tmp\cuda-12.8.1` y `release.bat` (≈10 min, en segundo plano, vigilado). Deja `dist\iamule-<ver>-windows.zip`.
- [ ] **Paso 6:** la prueba real de la spec §8, con el usuario.
