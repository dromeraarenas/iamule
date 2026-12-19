# Red estable: el modelo más capaz que la red se puede permitir

> Diseño del 2026-11-19, tras la prueba del modo disco en la oficina. Rama de partida: `feat/modo-disco` (commit `ab88b63`).
> Después: «cualquier gráfica» (NVIDIA, AMD, Intel vía Vulkan) y la variante B del factor de memoria.

## 1. Intención y porqué

En la prueba del 2026-11-19 por la tarde (4 PCs, GLM-4.7-Flash, gente usando los PCs con normalidad) la red **no contestó ni una vez**: nunca estuvo cubierta entera a la vez. La memoria libre de los PCs subía y bajaba cada pocos minutos; los nodos crecían y encogían una capa, cada cambio abría un hueco, el modo disco tardaba ≥ 2 minutos en taparlo y a menudo lo dejaba a medias (resultado detallado en `HANDOFF.md`, última sección).

Lo que quiere el usuario: **que la gente use sus PCs con normalidad y la red vaya contestando.** Su regla de oro: **el modelo más capaz que la red se pueda permitir**, no el más capaz a secas. Si en un momento la red no da para el GLM, contesta con uno más pequeño; cuando vuelve a dar, sube.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**
- La red elige sola el modelo más capaz de una escalera (**GLM-4.7-Flash → Qwen3-14B → Qwen3-4B**) que cabe en la **memoria** que ofrecen sus nodos (RAM, y la de las gráficas cuando lleguen). El disco **no** cuenta para elegir.
- Con los PCs en uso normal, la red contesta de forma continuada: con el modelo elegido, y con el disco como puente para los huecos momentáneos.
- Un nodo devuelve memoria a su dueño **sin prisa pero sin que se note**: encoge si la falta dura unos minutos, y al momento si la memoria libre de Windows es crítica.
- El modo disco no se bloquea: un cambio de RAM ajusta los tramos de disco en vez de pararlos; los huecos a los dos lados de un nodo se tapan; el hueco del punto de pegado (aparcado en el diseño del modo disco) queda resuelto.

**No objetivos**
- Gráficas (siguiente proyecto). Este diseño deja sitio para que la memoria de gráfica cuente, sin implementarlo.
- Enrutado por tarea (modelo pequeño para preguntas simples): más adelante.
- Velocidad del modo disco.
- Cambiar de modelo a mitad de una conversación por ganar capacidad: una conversación sigue con su modelo mientras ese modelo siga servido.

**Antiobjetivos**
- Que el PC del dueño vaya mal por el nodo (memoria agotada, el nodo tarda en soltar cuando hace falta de verdad).
- Que la red cambie de modelo cada pocos minutos (cada cambio cuesta descargas y cargas y deja la red sin contestar mientras tanto).
- Que la red quede repartida entre dos modelos sin cubrir ninguno.

## 3. Restricciones

- Los caminos de hoy no cambian ni un bit en lo numérico (mismas salidas para el mismo modelo y la misma cadena).
- Versión de red nueva (`0.6.0`): el anuncio cambia.
- Memoria por modelo en CPU = bytes de piezas × factor (hoy 2,4; 2,5 MoE) + reserva de caché; el GLM necesita ~40 GB, el Qwen3-14B ~22 GB, el Qwen3-4B ~6 GB (cifras a recalcular con los manifiestos).
- PCs de la oficina: Windows, CPU, 16 GB, en uso normal.
- Un cliente sin nodo propio sigue funcionando en la LAN (`join`).

## 4. Enfoques considerados

**Cómo acuerda la red el modelo** — el usuario eligió **A**.
- **A) Cada nodo hace la misma cuenta (elegido).** Cada nodo anuncia cuánta memoria ofrece; todos ven los mismos anuncios y aplican la misma regla: el modelo más capaz de la escalera cuya memoria cabe en la suma ofrecida, con margen. Sin jefe; mismo estilo que el reparto de capas. Coste: durante unos segundos dos nodos pueden ver la red distinta; el margen y la histéresis lo absorben.
- B) Un nodo jefe decide. Descartado: si el jefe se va hay que elegir otro; contrario a la red P2P.
- C) Decide el cliente entre lo que haya. Descartado: reparte la memoria entre modelos y ninguno queda cubierto.

**Cómo tapa el disco los huecos** — el usuario eligió **A**.
- **A) Hasta dos tramos de disco por nodo, uno delante y otro detrás de su tronco (elegido).** Disco + tronco + disco sigue siendo una franja continua: la cadena visita el nodo una vez y el cliente no cambia de modelo de visita.
- B) La cadena visita un nodo dos veces. Descartado: rehacer cachés por sesión en nodo y cliente; mucho más trabajo.

## 5. Lo decidido

### 5.1 Memoria que ofrece un nodo y cuándo cambia (decidido con el usuario: «podemos esperar un poco»)

- **Encoger:** solo si la falta de memoria dura **3 minutos** (hoy 30 s). **Válvula:** si la memoria libre de Windows baja de **500 MB**, encoge al momento, como hoy.
- **Crecer:** solo si la memoria libre lleva **2 minutos** dando para al menos una pieza más (hoy 30 s).
- **Banda muerta:** entre el objetivo y una capa por encima/debajo, el nodo no se mueve. *Decisión de Claude: banda = el tamaño de la mayor pieza de tronco × factor.*
- **Memoria ofrecida:** cada nodo anuncia el presupuesto de piezas que le permite su memoria (el que hoy usa para elegir capas), redondeado a 100 MB para no reanunciar por ruido. Es la cifra con la que se elige el modelo.

### 5.2 La escalera y la elección del modelo (decidido con el usuario)

- **Escalera:** GLM-4.7-Flash → Qwen3-14B → Qwen3-4B. Qwen3-14B entra en el catálogo como modelo nuevo (GGUF Q4_K_M; URL, tamaño y SHA-256 se fijan en el plan; mismo tokenizer y borrador 0.6B que los otros Qwen; necesita descarga, con permiso del usuario).
- **Regla (en cada nodo y en cada cliente, la misma):** suma de memoria ofrecida por los nodos conocidos ≥ memoria que necesita el modelo × **1,15** (margen) → ese modelo; se prueba de arriba abajo.
- **Histéresis de modelo** *(decisión de Claude)*: se **baja** de modelo solo si el actual no cabe durante **5 minutos** seguidos; se **sube** solo si el superior cabe durante **10 minutos** seguidos. Un modelo recién elegido no se abandona en los primeros 10 minutos salvo que la suma baje de la mitad de lo que necesita.
- **Arranque:** un nodo que acaba de arrancar escucha 30 s antes de elegir (para conocer a los demás); si está solo, elige con su propia memoria.
- **Acuerdo entre nodos** *(decisión de Claude, tras la revisión del constructor)*: el modelo «de la red» es el que sirve la mayoría de los nodos (empate → el más capaz). Un nodo que llega, o un cliente recién abierto, **adopta ese modelo** en vez de aplicar la regla desde cero; la regla con su histéresis solo decide **cambiar** el modelo de la red, y cada nodo la cuenta con su propio reloj; un nodo cambia cuando la regla se cumple para él o cuando ya ha cambiado la mitad de los nodos que conoce. Así un recién llegado no parte la red en dos modelos.
- **Unidades** *(decisión de Claude)*: todo se compara en memoria real. Memoria ofrecida por un nodo = su objetivo de hoy (70 % de libre + propia). Memoria que necesita un modelo = bytes de piezas × factor (2,4 denso, 2,5 MoE en CPU); el margen ×1,15 de la regla cubre las cachés. Las cachés en uso **no** restan de lo ofrecido (si no, una red ocupada bajaría de modelo).
- **Al cambiar de modelo:** el nodo suelta las piezas del modelo viejo de la RAM (se quedan en disco mientras quepan) y empieza a coger las del nuevo con las reglas de hoy. **Un nodo sirve un solo modelo a la vez** *(decisión del usuario: acepta que la red pase unos minutos sin contestar en cada cambio; los cambios son raros por la histéresis)*. Durante el cambio, `ask` y la API **esperan** (con su aviso) en vez de fallar. Servir varios modelos a la vez, cada usuario eligiendo el que necesite, queda para cuando la red sea grande, con la interfaz propia.
- **Descargas** *(decisión del usuario)*: el nodo automático pregunta **una vez al arrancar** por los tres modelos de la escalera (~30 GB de disco; `-y` acepta sin preguntar). Si el dueño dice que no, el nodo sirve solo los modelos que ya tiene en disco, y su memoria cuenta solo para esos modelos en la suma.
- **Qué modelo sirven los nodos:** el elegido. `--model-id` explícito en `serve` o en el nodo automático fija el modelo y desactiva la elección (para pruebas).

### 5.3 El cliente (`ask`, la API, `test`)

- Sin `--model-id`, usa el modelo que la red ha elegido (con la misma regla y los mismos anuncios). La API anuncia en `/v1/models` el modelo actual y acepta `"model": "auto"` (por defecto) o el nombre de uno de la escalera.
- **Una conversación sigue con su modelo** mientras alguna cadena lo cubra (en RAM o con disco de puente). Si la red cambia de modelo y el suyo deja de estar cubierto, la siguiente vuelta pasa al modelo nuevo desde cero (se reenvía la conversación) y el cliente lo dice una vez. En la API, la conversación se reconoce como hoy (por prefijo, `conversation.rs`) y el campo `model` de cada respuesta dice qué modelo contestó *(decisión de Claude)*.
- El cliente descarga los extremos (y la MTP o el borrador) del modelo que toque cuando toque.

### 5.4 El disco como puente

- **Hasta dos tramos de disco por nodo:** uno justo delante de su tronco y otro justo detrás; un nodo sin tronco, uno en cualquier sitio. El anuncio lleva los dos. La cadena puede pedir a un nodo disco-delante + tronco + disco-detrás en una sola llamada.
- **Ajustar en vez de parar:** si el tronco crece o encoge, los tramos de disco se recortan o alargan para seguir pegados; una toma en curso no se para ni reinicia la espera: se recalcula lo que falta bajar y lo ya bajado se usa.
- **`DISK_AFTER`** (2 min) cuenta solo desde el arranque del nodo y desde un cambio de **modelo**, no desde cada cambio de RAM.
- **Hueco del punto de pegado** (aparcado en el diseño del modo disco; tres partes, ver `HANDOFF.md`): (a) un tramo de disco servido que la RAM de otro deja despegado se conserva entero mientras su parte despegada no la sirva nadie más en disco; (b) el cliente, solo cuando la elección estricta da `Missing`, deja que un nodo preste su tramo de disco contiguo entero aunque cruce capas que otros tienen en RAM; (c) las capas de disco de otro nodo cuentan como cubiertas solo donde ese nodo puede servirlas en una llamada.
- El disco **no** cuenta para elegir modelo (5.2): es solo puente.

### 5.5 Estado y textos

- `iamule status` muestra el modelo elegido por la red, la memoria ofrecida total y la necesaria, y si hay cambio de modelo pendiente («bajando a Qwen3-14B en 3 min si sigue igual»).
- El log del nodo dice cuándo y por qué cambia de modelo.
- README, HANDOFF y LEEME explican la escalera y la regla de oro.

## 6. Cómo se sabe que funciona

- Tests de la regla de elección: misma entrada → mismo modelo en todos los nodos; histéresis de bajada y subida; arranque con 30 s de escucha; válvula de los 500 MB; banda muerta.
- Tests del puente: dos tramos por nodo; crecer o encoger el tronco ajusta los tramos sin parar la toma; el caso de la prueba (huecos a los dos lados) queda cubierto; el caso del punto de pegado queda cubierto.
- Test de extremo a extremo en local con modelos diminutos: red que baja de modelo al quitarle memoria y vuelve a subir; una conversación sigue con su modelo mientras está cubierto.
- **Prueba en la oficina (criterio de éxito del usuario):** con los PCs en uso normal durante una hora, `ask` (o la API) va contestando, con el modelo que la red se pueda permitir en cada momento. Anotar qué modelo eligió, cuántas veces cambió y cuánto tardó cada respuesta.

## 7. Lo que queda al constructor

- Nombres y formato exacto del anuncio de la memoria ofrecida y de los dos tramos de disco.
- Dónde vive la elección de modelo (módulo nuevo junto a `choose.rs`), y cómo el nodo automático pasa de un modelo a otro reutilizando `auto.rs`.
- Los números concretos marcados como decisión de Claude, si al implementarlos se ve que otros encajan mejor (siempre del mismo orden).
- Cómo se descarga y verifica el Qwen3-14B (pide permiso al usuario).

## 8. Estado

Diseño cerrado con el usuario el 2026-11-19 (revisión de constructor hecha; respuestas del usuario incorporadas en 5.2). Siguiente paso: el plan (`superpowers:writing-plans`), en otra sesión.
