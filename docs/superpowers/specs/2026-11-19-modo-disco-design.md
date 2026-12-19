# Modo disco: capas que se ejecutan leyéndolas de disco

> Diseño del 2026-11-19. Rama de partida: `feat/glm-4.7-flash` (GLM-4.7-Flash con MTP).
> Lo siguiente, en otro diseño: bajar el factor de memoria de CPU de 2,4 a ~1,4 (variante B: quedarse solo con la copia reordenada de candle).

## 1. Intención y porqué

El 2026-11-19 se probó GLM-4.7-Flash (47 capas, 18,3 GB en disco) con 3 PCs de la oficina, solo CPU. Los nodos se repartieron las capas solos y crecieron hasta llenar su memoria: cubrieron las capas 0..25 y se quedaron ahí. Las 22 restantes no cabían en la RAM de nadie (en CPU cada capa del GLM ocupa ~0,9 GB: 0,39 GB de piezas × factor 2,4), así que `ask` se negó a contestar.

Palabras del usuario: «hay que asumir que no vamos a tener esas capas». Una red abierta casi nunca tendrá RAM para el modelo más capaz entero (GLM-5.3 será mucho mayor). **La red tiene que contestar igualmente, aunque sea lento.** Cada nodo, en cada paso: si puede tener la capa en RAM (o VRAM), responde desde ahí; si no, la lee de disco y responde igual. Es la idea de AirLLM, pero repartida entre los discos de los nodos.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**
- Con la red de hoy (3 PCs que cubren 0..25 en RAM), `ask` y la API contestan con GLM-4.7-Flash, con las capas 25..47 ejecutadas desde el disco de los nodos.
- Automático, sin parámetros: los nodos cogen capas de disco solos, como hoy cogen las de RAM.
- La RAM manda siempre: el cliente usa una capa de disco solo si nadie la tiene en RAM; cuando alguien la coge en RAM, la de disco se suelta.
- Misma salida: una capa ejecutada desde disco da los mismos bits que la misma capa cargada en RAM en esa máquina (mismos pesos, mismo cálculo). Con decodificación voraz, la salida no cambia por pasar por disco.

**No objetivos (de este diseño)**
- Velocidad. Basta con que conteste («me vale que conteste aunque sea lento»). Nada de leer la capa siguiente mientras se calcula la actual, ni de mantener en RAM las capas de disco más usadas. Se apunta como mejora futura.
- Bajar el factor de memoria (variante B): diseño siguiente.
- Que el PC que pregunta ejecute capas desde su disco: lo hacen los nodos de la red (decisión del usuario).
- GPU para capas de disco: se ejecutan en CPU.
- Ficheros mapeados en memoria (mmap): candle no calcula sobre un fichero mapeado; no aporta frente a leer la pieza.

**Antiobjetivos** (sería un fracaso aunque funcione)
- Que una red que sí cubre el modelo en RAM se vuelva lenta porque el cliente o los nodos prefieren capas de disco.
- Que un nodo deje de servir sus capas de RAM, o se quede sin memoria, por ejecutar capas de disco.
- Que los nodos llenen el disco del usuario sin límite.

## 3. Restricciones

- Los modelos y caminos de hoy no cambian ni un bit: los tests actuales siguen verdes sin tocarlos (salvo el cambio de versión de red).
- Una posición da lo mismo sola que en lote (≤ 16 filas fila a fila, `ROWWISE_MAX`), también en capas de disco.
- Versión de red nueva (`0.5.0`): el anuncio cambia de formato; los nodos de la versión anterior no se ven con los nuevos.
- Equipos de la oficina: CPU, 16 GB de RAM, SSD normal (1–3 GB/s), Windows.
- Disco: el presupuesto de disco de hoy (`memory::disk_budget` = 70 % de libre + piezas propias) sigue siendo el límite para todas las piezas de un nodo, de RAM y de disco.

## 4. Enfoques considerados

Dos decisiones; el usuario eligió **A en las dos**.

**Cómo ejecuta un nodo una capa de disco**
- **A) Cargar, calcular y soltar en cada llamada (elegido).** Al llegar una llamada que pasa por esa capa, el nodo lee sus piezas del almacén, construye la capa, calcula y la libera. La caché de disco de Windows guarda solo lo leído hace poco: si al PC le sobra RAM, la siguiente lectura es casi de memoria. Coste: leer y reordenar pesos en cada llamada.
- B) Ficheros mapeados y que el sistema decida qué tener en memoria (como llama.cpp). Descartado: candle necesita los pesos copiados en su propio formato; habría que copiar igual, con más complejidad y sin ganancia.

**Cuándo coge un nodo capas de disco**
- **A) Por sí solo (elegido).** Cuando la red no cubre el modelo en RAM y el nodo ya no puede crecer más en memoria, coge capas que faltan como capas de disco, las anuncia, y el cliente las usa solo para los huecos.
- B) Bajo demanda del cliente. Descartado: la primera pregunta esperaría a que un nodo descargue GB.

## 5. Lo decidido

### 5.1 Qué es una capa de disco

Un nodo tiene, además de lo que tiene cargado (su tramo de tronco y sus tramos de ayudante, como hoy), **como mucho un tramo de disco**: un rango de capas enteras (tronco y todos sus expertos) cuyas piezas guarda en su almacén y que ejecuta leyéndolas en cada llamada.

*Decisión de Claude:* un solo tramo de disco por nodo, de capas seguidas, igual que hay un solo tramo de tronco. Simplifica el anuncio, la elección y la cadena.

**Pegado a su tronco** *(decisión del usuario: «lo sencillo»)*: el tramo de disco de un nodo que tiene tronco en RAM va **justo a continuación de su tronco** (o justo antes, si el hueco está delante), de modo que la cadena pasa **una sola vez** por cada nodo y una llamada recorre las capas de RAM y luego las de disco (o al revés). Un nodo sin tronco en RAM puede coger un tramo de disco en cualquier sitio: para la cadena es una parada más. Consecuencia aceptada: en una red como la de la oficina (0..1, 1..14, 14..25) un solo PC, el que acaba en 25, cogería las 22 capas que faltan (~8,6 GB de disco). Repartirlas entre varios PCs (la cadena visitaría dos veces el mismo nodo) queda fuera.

**Solo capas enteras** *(decisión del usuario)*: el modo disco cubre capas que nadie tiene en RAM, con todos sus expertos. Los expertos sueltos que falten en una capa cuyo tronco sí está en RAM (un ayudante que se fue) siguen como hoy: `Missing` y el cliente no contesta.

### 5.2 Anuncio

`Holdings` gana un tramo de disco (servido y «cogiendo», como los demás) y su propia velocidad por capa. En el texto del anuncio, una letra nueva para el tramo de disco servido y su mayúscula para el que está cogiendo, y un campo de velocidad propio. *Decisión de Claude:* `d`/`D` y `z<micros>`; el constructor puede elegir otras letras si chocan con algo.

La velocidad de disco por capa se mide en las llamadas reales (lectura + construcción + cálculo, por posición), no en el arranque. Mientras no hay medida se anuncia 0 y el cliente usa un valor alto por defecto (*decisión de Claude: 2 s por capa*).

### 5.3 Cuándo coge y suelta un nodo capas de disco (en el nodo automático)

Regla nueva, después de las de RAM (`choose.rs`, reglas 1–3):

- **Coger:** si hay capas que nadie tiene en RAM ni en disco (contando lo que los demás están cogiendo, con el mismo desempate por PeerId que hoy), y el nodo **no ha podido crecer en RAM** durante un rato, coge como tramo de disco las capas que faltan **pegadas a su tronco** (5.1), hasta lo que le permite el disco. Un nodo cuyo tronco no linda con ningún hueco no coge disco (salvo que no tenga tronco). *Decisión de Claude:* «un rato» = el nodo lleva al menos 2 minutos sin cambiar lo que tiene en RAM y la red sigue sin cubrir el modelo; así primero se reparte la RAM y luego el disco.
- **Soltar:** si una capa de su tramo de disco pasa a tenerla alguien en RAM, el nodo la quita de su tramo de disco (re-anuncia). Las piezas quedan en el almacén hasta que el desalojo de siempre (`evict_until`) las necesite.
- **Prioridad de la RAM:** el tramo de disco nunca le quita sitio en disco a las piezas de RAM ni a las que el nodo está cogiendo para RAM.
- **RAM de trabajo:** un nodo que ya no crece en RAM no tiene sitio para una capa entera (~0,9 GB en el GLM), así que **una capa de disco nunca se carga entera**: primero su parte común (pieza de tronco: atención, normas, enrutador y experto compartido; ~20 MB en el GLM) y después los expertos **de uno en uno** (~5 MB cada uno en el GLM), cada uno leído, calculado y soltado antes del siguiente, también al leer el prompt. El nodo reserva en su presupuesto de RAM solo ese hueco: (mayor pieza de tronco + mayor experto) × factor, unos 50–100 MB. Si ni eso cabe, no coge tramo de disco. *(Decisión de Claude, tras la revisión del constructor.)*

### 5.4 Cómo se ejecuta una capa de disco

- Una llamada al nodo puede pasar por su tramo de tronco en RAM, por su tramo de disco, o por los dos si son seguidos (las capas de RAM primero, de memoria; las de disco después, leídas).
- Para cada capa de disco de la llamada: leer del almacén la pieza de tronco de esa capa, construir el bloque, calcular con la caché KV de la sesión y soltar el bloque.
- **Expertos (MoE):** el enrutador está en la pieza de tronco, así que se sabe qué expertos hacen falta antes de tocarlos. *Decisión de Claude:* se leen del almacén **solo los expertos elegidos** en esa llamada (al generar, 4 de 64 más el compartido en el GLM), de uno en uno (5.3), no la capa entera. En la generación token a token esto reduce mucho lo que se lee (aprox. una décima parte de la capa); en la lectura del prompt se leerán casi todos. Es el único truco de velocidad de este diseño porque cambia el orden de magnitud y es natural en el código (`MoeFfn::forward` ya agrupa por experto antes de calcular). Las salidas de los expertos se suman en el mismo orden que hoy (expertos en orden creciente), para que los bits sean los mismos que con la capa en RAM.
- La caché KV de las capas de disco vive en la RAM, en la sesión, como la de las capas cargadas, y cuenta para la memoria de cachés de siempre.
- Las capas de disco se ejecutan de una en una por nodo (una sola capa leída en memoria a la vez), aunque haya varias sesiones; las capas de RAM siguen como hoy.
- Las piezas se verifican (SHA-256) al descargarlas, como hoy. *Decisión de Claude:* al leerlas en cada llamada no se vuelve a calcular el SHA-256 (costaría ~0,2–0,4 s por capa); el constructor puede comprobar solo el tamaño.

### 5.5 El cliente

- `choose_chain` tiene en cuenta los tramos de disco. Una capa entra por disco solo si nadie la tiene en RAM: la elección de cadena trata la capa de disco con su velocidad anunciada (o los 2 s por defecto), así que nunca gana a una de RAM; además, si todas las capas tienen alguien en RAM, los tramos de disco ni se consideran.
- Si el modelo solo se cubre usando disco, el cliente lo dice una vez al empezar: cuántas capas van por disco y que irá lento.
- `Missing` sigue igual para lo que no tenga nadie ni en RAM ni en disco.
- El resto del cliente (MTP, conversación, API) no cambia: para él un nodo de disco es un nodo lento.

### 5.6 Estado y textos

- `iamule status` y el log del nodo muestran el tramo de disco aparte («on disk: layers 25..33, 1.8 s per layer»).
- README, HANDOFF y LEEME: corregir el «unos 3 PCs de 16 GB bastan» (no contaba el factor 2,4), explicar el modo disco y que hace falta disco libre: con GLM-4.7-Flash, las capas de disco que coja cada nodo ocupan ~0,39 GB cada una, y un solo PC puede acabar con todas las que falten (hoy, ~8,6 GB): el LEEME debe pedir unos 15 GB libres.

## 6. Cómo se sabe que funciona

- Tests de la elección (`choose.rs`): una red que no cubre en RAM hace que un nodo sin sitio en RAM coja las capas que faltan en disco, seguidas de su tronco; cuando alguien las coge en RAM, se sueltan; una red que cubre en RAM no coge disco.
- Test de la cadena: con una capa en RAM y en disco, se elige la de RAM; si solo está en disco, se usa.
- Test de igualdad: una capa (densa y MoE, con el modelo diminuto de los tests) ejecutada desde disco da los mismos bits que cargada en RAM, sola y en lote.
- Test de extremo a extremo en local, con modelos diminutos o el GLM recortado: nodos con presupuesto de RAM forzado pequeño (`IAMULE_BUDGET_BYTES`) que no cubren el modelo; `ask` contesta igual que con todo en RAM.
- Prueba a mano en la oficina: los 3 PCs con el exe nuevo; `ask` contesta; anotar tok/s con y sin MTP y cuánto tarda cada capa de disco.

## 7. Lo que queda al constructor

- Nombres, letras del anuncio y estructura de código (dónde vive el tramo de disco en `Held`, cómo se construye un bloque suelto desde el almacén, cómo se mide la velocidad de disco).
- Cómo se hace concreta la regla de «2 minutos sin crecer» con el `Adjuster` y la histéresis de hoy.
- Si conviene un tope de capas de disco por nodo además del límite de disco.
- Si la comprobación al leer es por tamaño u otra barata.
