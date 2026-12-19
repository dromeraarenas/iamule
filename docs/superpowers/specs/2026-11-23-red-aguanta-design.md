# Que la red aguante una prueba real

> 23-nov. Punto 1 del orden acordado en `HANDOFF.md`, tras la primera prueba por internet (Qwen3-14B entre 4–6 PCs).

## 1. Por qué

En la prueba del 23-nov la red respondió (5,48 tok/s solo CPU; 7,44 con la RTX 4050), pero se rompió sola tres veces:

1. **Huecos.** Un nodo (…vEiB) servía él solo las capas 15–21. La RTX 4050 anunció que las cogía, pero se quedó atascada descargando. El primer nodo las soltó y la red se quedó sin las capas 15–20.
2. **Subida sin sitio.** La red subió al 14B: se ofrecían 13,1 GB y hacían falta 8,5. Después de repartir las capas, ningún nodo tenía memoria para la caché de una conversación («no-room-memory … can free 0»). Tampoco tenía ninguno 1,61 GB libres para coordinar («coordinating qwen3-14b takes 1.61 GB»).
3. **Cuelgue mudo.** En el segundo `iamule test`, el paso «Asking the network, a node generating» pasó más de 3 minutos sin decir nada.

Para poder repetir la prueba con más gente, la red tiene que:

- no abrir huecos ella misma;
- no subir a un modelo con el que luego no puede contestar;
- y, cuando espera, decir por qué.

## 2. Objetivos, no-objetivos y antiobjetivos

**Objetivos**

- **(a)** Un nodo no suelta una capa de la que es la única copia servida mientras otro solo la esté cogiendo. La suelta cuando el otro la sirve de verdad.
- **(b)** La red solo sube a un modelo si quedan, además de las capas:
  - memoria para **dos conversaciones de 8.192 tokens** (decisión del usuario: «más generoso»);
  - memoria para **un coordinador cabiendo entero en un solo PC**.

  El reparto de capas respeta esa reserva después de subir.
- **(c)** El cliente ve por qué espera: faltan capas, hay cola de turno, el coordinador carga sus piezas… Y la causa del cuelgue del 23-nov queda arreglada.

**No-objetivos**

- Pedir piezas a otros nodos, aprovechar GGUF ya presentes o usar ModelScope: es el punto 2 del orden.
- Velocidad.
- Cambiar la política de admisión de conversaciones (`admission.rs`). Solo cambia cuánta memoria le queda.
- Cubrir huecos por los dos lados, o ajustar el tramo de disco sin pararlo: son ideas anotadas aparte.

**Antiobjetivos** (aunque funcione, sería un fracaso)

- Que el PC del dueño deje de mandar. Bajo presión real de memoria, un nodo sigue pudiendo soltar incluso la única copia (`shed_drops_even_the_only_copy`, regla de la spec «red estable»). Lo de (a) solo se aplica a soltar **sobrantes**, no a soltar por falta de memoria.
- Que dos nodos se queden sirviendo lo mismo para siempre porque cada uno espera al otro.
- Que la red no suba nunca al modelo grande en la configuración de la prueba. Con 13,1 GB ofrecidos, el 14B debe seguir cabiendo (ver §5.2).
- Cambiar los bits de la salida.

## 3. Cómo funciona hoy (resumen de la investigación)

### (a) Lo que otro está cogiendo cuenta como servido

- `Holdings` ya separa lo servido (`tramos`, `disk`) de lo que se está cogiendo (`taking`, `disk_taking`). Un tramo pasa a `tramos` solo tras cargarlo y empezar a servirlo (`auto.rs` `grown`).
- **El fallo está en `PeerTable::network`** (`peers.rs:154-195`):
  - durante los primeros 10 s (`RIVAL_WINDOW`), lo que un peer coge va a `rivals`;
  - **pasado ese tiempo va a `settled` con `with_taking()`**, como si ya lo sirviera.
- `Coverage::from_network` cuenta copias sobre `settled`. Con eso deciden `fit` → `shed_spares` (crecer, `auto.rs:178`) y `shed` (encoger, `auto.rs:158`; GPU, `auto/gpu.rs:178`).
- Resultado: las capas 15–21 de A pasaron a tener «cobertura 1» y a ser sobrantes, y A las soltó.
- **Si la descarga falla**, `grown` vuelve a anunciar lo que el nodo sirve sin el `taking` (`claim()`), así que deja de anunciar que coge.
  - El 23-nov la descarga no fallaba: se colgaba sin error.
  - Eso ya se arregló el mismo día (espera por lectura, trozos de 16 MB, 5 intentos por trozo).

### (b) La escalera solo cuenta los pesos

- **Lo que necesita un modelo:**
  - `Ladder::need` (`ladder.rs:153`) = Σ bytes de `node_pieces()`, sin `Ends` ni `Mtp`;
  - se compara `offered >= need × margen`, con margen 1,15 para mantener y 1,30 para subir (`ladder.rs:27-31`, `227-234`).
- **Lo que ofrece cada nodo:** `follow_offer` (`auto.rs:1618`) anuncia `piece_budget(target, 0)`. Está en «bytes de pieza» (memoria real ÷ factor: 2,4 denso, 2,5 MoE, 1,2 GPU) y no aparta nada para sesiones.
- **El coordinador** (`client::needed`) carga tokenizer + `Ends` + borrador (Qwen3-0.6B, o `Mtp` en el GLM). Para el 14B son 1,61 GiB, y `Coordinator::load` exige `free_ram >= eso + 500 MB` (`coordinate.rs:462`).
- **Las cachés:** al repartir (`decide_together`, `auto.rs:160-176`), las piezas que la red no cubre pueden gastar todo el presupuesto. Solo los duplicados dejan `CACHE_RESERVE` (25 %). Si la red llega justa a cubrir el modelo, cada nodo llena su objetivo y le quedan 0 bytes para cachés.
- **En GPU** ya se aparta el 25 % (`auto/gpu.rs:232`).

### (c) El cuelgue

- **El cliente.** `iamule test` → `coordinated` (`selftest.rs:351`) hace dos preguntas (calentamiento y medida) con un callback mudo. `ChatReply::next` espera **hasta 600 s la primera palabra** (`IDLE_TIMEOUT`, `chat.rs:63`).
- **El coordinador** acepta la pregunta y espera a que la cadena esté cubierta (`wait_without`, `chain.rs:678-723`):
  - 120 s (`COVERAGE_WAIT`);
  - **ampliables hasta 15 min (`SWITCH_WAIT`) mientras algún nodo anuncie que coge las capas que faltan** (`assembling()`).
- El aviso de esa espera solo sale en el log del coordinador.
- **Causa más probable del 23-nov:** hueco en 15–20 y la 4050 anunciando `taking` atascada. El coordinador esperaba hasta 15 min y el cliente aguantaba 10 en silencio. Se multiplica por cada coordinador candidato y por las dos preguntas del test.
- **Otras esperas sin aviso:**
  - la cola de turnos del coordinador (`Place::turn`, sin límite);
  - la carga de sus piezas (`parts()`);
  - una etapa remota que no responde (`STAGE_REQUEST_TIMEOUT` 300 s + reconstrucciones).
- **Fallo menor visto de paso:** el rechazo «this PC has X free» de `Coordinator::load` no lleva el prefijo `no-room-memory`. El cliente lo toma por «ocupado» y reintenta con el mismo nodo, en vez de pasar al siguiente.

## 4. Enfoques considerados para (b)

1. **Solo en la escalera.** Se suma la reserva a lo que necesita cada modelo.
   - Barato.
   - Pero solo mira el total de la red: no garantiza que un PC concreto pueda coordinar, y tras subir, las capas sin cubrir vuelven a llenar todos los nodos.
2. **Escalera y reparto (elegido por el usuario).** Además de sumar la reserva en la escalera:
   - la escalera exige que algún nodo pueda alojar el coordinador;
   - el reparto deja en cada nodo la caché de sus capas y, en un nodo concreto, el hueco del coordinador.
   - Toca `ladder.rs`, `choose.rs` y `auto.rs`, pero es lo que de verdad evita el «can free 0».

Para (a) y (c) solo había una vía sensata (§5.1 y §5.3).

## 5. Diseño

### 5.1 (a) Soltar solo lo que otro ya sirve

- **Dos vistas de cobertura.** `network()` deja de meter `with_taking()` en `settled`.
  - **Para soltar** (`fit`/`shed_spares`/`shed`, en RAM y en GPU) cuenta solo lo **servido** (`tramos`).
  - **Para elegir qué coger** (`choose`, regla 3) sigue contando también lo que otros cogen, para no coger lo mismo. Hoy `choose()` llama a `fit` con la misma cobertura (`choose.rs:521`): hay que pasarle las dos.
- **El disco** (`auto.rs:2170-2172`) puede seguir con la vista actual. La regla 82(a) de «red estable» ya conserva un tramo de disco mientras nadie más lo sirva en disco.
- **Ganar al otro.** `outranked()` (`auto.rs:1766-1786`) decide quién cede cuando dos cogen lo mismo. No cambia: ceder **algo que aún no sirvo** está bien. Lo que no debe pasar es soltar algo que sí sirvo porque otro lo está cogiendo.
- **Qué pasa después.** Cuando B termina y sirve 15–21, A ve dos copias servidas y suelta las suyas en la siguiente decisión, como hoy. Mientras tanto hay dos copias en memoria: es un sobrecoste temporal y aceptado.
- **«Cogiendo» atascado.**
  - Con las descargas acotadas del 23-nov, una descarga que no avanza acaba fallando, y el nodo retira su `taking` (`claim()` en `grown`).
  - **El constructor comprueba que esto vale también para la carga desde disco y para el modo disco** (`disk_taking`). Si encuentra un camino que puede quedarse colgado sin fallar, le pone un tope.
  - No se añade caducidad del `taking` vista desde fuera.
- **Tests:**
  - (peers) pasada la ventana, el `taking` de un peer no cuenta como copia servida;
  - (auto/choose) A conserva su única copia mientras B la coge, y la suelta cuando B la sirve;
  - (GPU) lo mismo con `shed` en `auto/gpu.rs`;
  - adaptar `peers_whose_holdings_just_changed_are_rivals` (`peers.rs:1421-1440`), que fija el comportamiento actual.

### 5.2 (b) Reserva al subir y al repartir

**Cuánto se reserva, por modelo:**

- **Caché:** `2 × 8.192 × kv_por_posición(todas las capas)`, en bytes reales.
  - La caché es f16: `layer_cache_bytes_per_position`, `stage.rs:126`.
  - Para el 14B, unos 160 KiB por posición → **~2,5 GiB** las dos conversaciones.
  - Las constantes (2 conversaciones, 8.192 tokens) van juntas, con nombre, en un solo sitio.
- **Coordinador:** lo que carga `client::needed` (tokenizer + `Ends` + borrador o `Mtp`). Son **1,61 GiB** en el 14B, más la caché del borrador para las mismas dos conversaciones de 8k.
- **Origen de los datos:** el kv por posición tiene que estar disponible al construir la escalera, sin la cabecera GGUF.
  - Si el manifiesto ya tiene los metadatos (`Manifest::layout`), se calcula de ahí.
  - Si no, se fija por `ModelId` con un test que lo compare con el GGUF real (`#[ignore]`, con modelos).

**Unidades.** La oferta se anuncia en bytes de pieza (memoria real ÷ factor). La reserva se pasa a esas mismas unidades con el mismo factor con que se calculó la oferta, para comparar lo mismo con lo mismo. Al ser memoria real ya contada, no se multiplica otra vez por el factor.

**Escalera** (`ladder.rs`). Un modelo cabe si se cumplen las dos condiciones:

1. `Σ ofertas >= need × margen + reserva_caché + reserva_coordinador`. Los márgenes 1,15/1,30 se quedan. Antes de subirlos, ver si con la reserva sobran.
2. **Al menos una oferta individual** llega para el coordinador más algo de sus capas. Mínimo: `oferta_i >= reserva_coordinador`.

Esto lo aplican igual nodos y clientes (`climb`, `follow.rs`), y lo muestra `render_network`, que debe enseñar la reserva.

Ejemplo con la prueba del 23-nov (14B; ofrecidos 13,1 GB, ya en bytes de pieza): pesos 7,38 × 1,30 = 9,6, más reserva (~4,1 GiB reales, ÷ 2,4 ≈ 1,7). Hacen falta unos 11,3 y hay 13,1: sigue subiendo. Hay que comprobar con los números reales que el 14B no queda fuera en esta configuración (antiobjetivo).

**Reparto** (`decide_together`, `choose.rs`):

- **Cada pieza de capa cuesta sus pesos × factor más la caché de esa capa** para las dos conversaciones de 8k (`2 × 8.192 × kv_por_capa`). Así, un nodo que coge una capa no cubierta deja sitio para su caché, aunque gaste todo su presupuesto.
  - Esta es la forma propuesta, porque evita depender de cuántas capas acabe cogiendo.
  - El constructor puede elegir otra equivalente si encaja mejor con `piece_budget`/`next_to`.
- **El coordinador:** un nodo, el de **mayor oferta** (desempate por `PeerId`, igual en todos los nodos porque todos ven las mismas ofertas), resta `reserva_coordinador` de su presupuesto de piezas.
  - Si ese nodo se va o cambia la oferta, el papel pasa al siguiente en la siguiente decisión, con las esperas normales de «red estable», sin prisas especiales.
- **GPU:** ya aparta el 25 % para cachés en VRAM. El constructor decide si la caché por capa sustituye a ese 25 % o se suma, sin contar la caché dos veces. El coordinador va en RAM: la reserva del coordinador sale de la RAM del nodo elegido aunque tenga GPU.
- **`CACHE_RESERVE`** (25 % en duplicados) se mantiene.

**Tests:**

- escalera: un modelo que cabe solo por pesos pero no con la reserva no se elige;
- escalera: ninguna oferta individual llega al coordinador → no se elige;
- reparto: con la red justa, cada nodo deja la caché de sus capas y el de mayor oferta deja el coordinador;
- reparto: el nodo con el papel de coordinador cambia cuando cambia la mayor oferta;
- ejemplo con las cifras del 23-nov: el 14B sigue subiendo.

### 5.3 (c) Decir por qué se espera

- **Protocolo.** Nuevo trozo `ChatChunk::Waiting(String)` en el stream de respuesta (`iamule-net/src/chat.rs`).
  - El coordinador lo manda **antes del primer texto**, al empezar cada espera y luego cada ~15 s mientras dura:
    - turno («2 preguntas delante»);
    - carga de las piezas del coordinador;
    - cobertura («faltan las capas 15–20; el nodo X las está cogiendo»);
    - reconstrucción de cadena.
  - Cuenta como señal de vida para `IDLE_TIMEOUT`, pero no como texto: no pasa al `SPOKEN_IDLE_TIMEOUT`.
  - **Cambia el protocolo: la versión de red sube de `0.10.0` a `0.11.0`** y todos los nodos deben llevar el binario nuevo, como ya pasa hoy.
- **Cliente.**
  - Nuevo `Heard::Waiting(&str)` en `asker.rs`.
  - `iamule ask` y `iamule test` lo imprimen. `test` deja de usar el callback mudo: imprime también «asking X» / «X cannot: …», con el mismo formato que `ask`.
  - La API compatible con OpenAI lo ignora (no es texto).
- **Esperas.**
  - `COVERAGE_WAIT` (120 s) y la ampliación mientras alguien coge (`SWITCH_WAIT`, 15 min) se quedan como están. Es una decisión del diseño: un cambio de modelo baja piezas durante minutos, y la spec «red estable» lo acepta. Con (a), un `taking` atascado se retira solo, y con `Waiting` el usuario ve por qué espera.
  - Si el constructor ve, al probar, que 15 min sigue siendo demasiado en la práctica, lo anota en lugar de cambiarlo.
- **Rechazo del coordinador sin memoria.** «this PC has X free…» lleva el prefijo `no-room-memory`. Así el cliente pasa al siguiente coordinador en vez de reintentar como «ocupado».
- **Tests:**
  - ida y vuelta de `Waiting` en el protocolo;
  - el cliente recibe `Waiting` y no corta por `IDLE_TIMEOUT` mientras llegan;
  - el coordinador manda `Waiting` cuando falta cobertura (con `testserver.rs` o los dobles que ya haya);
  - el rechazo por memoria del coordinador pasa al siguiente candidato.

### 5.4 Decisiones tras la revisión (decisiones de Claude, a revisar por el usuario)

1. **La RAM se anuncia aparte.**
   - Hoy la oferta mezcla RAM ÷ 2,4 y VRAM ÷ 1,2 en un solo número, y con eso no se sabe si un PC puede coordinar.
   - `Holdings` gana un campo con la **RAM ofrecida en bytes reales**.
   - Va en la misma subida de protocolo que `Waiting` (`0.11.0`, una sola subida).
   - La condición 2 de la escalera y la elección del nodo que guarda el coordinador usan ese campo.
   - La condición 1 sigue con la oferta total. Para la reserva se pasa la parte de caché con el factor de cada nodo y la del coordinador con el de RAM. El constructor puede simplificarlo si lo justifica.
2. **El cliente prefiere a quien puede coordinar.** Entre los candidatos, `ChainFinder::coordinators` pone delante a los que anuncian RAM suficiente para `client::needed`, empezando por el que guarda la reserva. Así las preguntas no rebotan antes en nodos sin sitio.
3. **La oferta mide capacidad, no lo libre en este momento.**
   - El coordinador y las cachés que el propio nodo tiene cargados cuentan como suyos (`own`). Por tanto, cargarlos no baja su oferta ni hace bajar de modelo a la red.
   - El constructor comprueba que hoy es así (`follow_offer`, `memory.rs`). Si no lo es, lo arregla.
   - Test: un nodo que carga el coordinador y abre dos conversaciones no cambia lo que la escalera elige.
4. **Modelo fijo (sin escalera).**
   - El coste de caché por capa se aplica igual.
   - La RAM ofrecida del punto 1 se anuncia siempre, también con modelo fijo, para que el nodo que guarda el coordinador se elija por memoria y no solo por `PeerId`.
5. **El cliente también narra sus esperas.** Los reintentos por «ocupado» (`BUSY_WAITS`) y el enfriamiento entre candidatos emiten `Heard::Waiting` desde el propio cliente, con el mismo formato que los del coordinador.

## 6. Restricciones

- **Reglas de `CLAUDE.md`:**
  - SOLID práctico, sin capas nuevas;
  - `/simplify` y `/code-review` al final;
  - en verde: `cargo test --release -- --skip models::tests`, `cargo clippy --all-targets --release` sin avisos, `cargo fmt --check`;
  - tests con modelos reales siempre con `-- --ignored --test-threads=1`.
- **Ningún cambio de bits** en la salida.
- **CUDA:** compilar y pasar clippy también con las features `cuda` (comando en `HANDOFF.md`), porque `auto/gpu.rs` cambia.
- **Reparto:** el zip se genera con `release.bat` (`CUDA_PATH=C:\tmp\cuda-12.8.1`).
- **Sin commits** hasta que el usuario lo pida.

## 7. Lo que queda para el constructor

- De dónde sale el kv por posición al construir la escalera (manifiesto o constante por modelo con test).
- La forma exacta de cargar la caché por capa en el reparto (§5.2), y su relación con el 25 % de la GPU.
- La cadencia exacta de `Waiting` y el texto de cada motivo.
- Comprobar que la carga desde disco y el modo disco no pueden quedarse colgados con un `taking` anunciado (§5.1).
- El orden de las tareas. Sugerido: (a), luego (c), luego (b). Así (a) y (c) se pueden probar pronto en la red, y (b) es el cambio más grande.

## 8. Prueba real (con el usuario)

Repetir la prueba del 23-nov con el zip nuevo:

- el 14B sube y algún nodo coordina sin «can free 0»;
- forzar un nodo que coja capas y no termine (cortarle la red mientras descarga): el que las servía no las suelta;
- `iamule test` muestra los `Waiting` y no se queda mudo.
