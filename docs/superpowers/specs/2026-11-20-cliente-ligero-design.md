# Cliente ligero: la red genera, el cliente pregunta y espera

> Diseño del 2026-11-20. Rama `feat/gpu-cuda` (después de `44abff5`). Va antes de las Tareas 6 y 7 del plan de GPU (decisión del usuario).

## 1. Intención y porqué

Prueba del 2026-11-20: el portátil (CPU) pregunta a la red, que tiene el Qwen3-4B entero en la 3060 Ti de otro PC (0,5 ms por capa). Resultado: 18,85 tok/s en modo normal y 14,3 con el `ask`. La gráfica solo pone el 40 % del tiempo. El resto se va en tres cosas:
- la red: una vuelta por token, unos 17 ms;
- la entrada y salida del modelo en la CPU del portátil: unos 15 ms;
- el borrador en la CPU del portátil: 214 ms por llamada especulativa.

Lo que quiere el usuario: **un PC pregunta a la red como quien pregunta a la API de Anthropic u OpenAI.** Elige un modelo de los que la red tiene cargados, esté repartido como esté (gráficas, CPUs, discos), y espera la respuesta. La respuesta llega a la velocidad de los nodos que la generan, no a la del PC que pregunta. Varios nodos y clientes pueden preguntarse entre sí así.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**
- El cliente manda la conversación (texto) y el modelo pedido, y recibe el texto en streaming. No carga ni descarga ninguna pieza del modelo: ni la entrada y salida, ni el borrador, ni el tokenizer.
- La generación la hace un **coordinador** dentro de la red, uno de los nodos que tienen el modelo. Tokeniza, calcula la entrada y la salida, genera el borrador (o usa la MTP) y llama a la cadena: a sí mismo y a los demás nodos.
- Con el modelo entero en la gráfica de un nodo, la respuesta va a la velocidad de esa gráfica (en la 3060 Ti, ~47–50 tok/s o más con especulación en gráfica), sin una vuelta de red por token.
- `ask`, `api` y `test` usan este camino. Un editor conectado a `iamule api` en un PC sin gráfica va a la velocidad de la red.

**No objetivos**
- Cifrar el texto frente al coordinador. Ya hoy los nodos ven las activaciones; el coordinador ve también el texto. Queda anotado como límite.
- Varios coordinadores para una misma pregunta.

**Antiobjetivos**
- Que la memoria de un nodo se llene con la entrada y salida y el borrador de varios modelos para coordinar: coordinar ocupa memoria y se cuenta como tal.
- Que una pregunta se quede sin respuesta porque el coordinador se va: el cliente vuelve a pedirla a otro, igual que hoy recompone la cadena.

## 3. Lo decidido

### 3.1 Quién coordina (decisión del usuario: «el cliente elige un modelo cargado, aunque esté en varios nodos, y espera que responda»)
- El cliente elige el **modelo** (el de la red por defecto, o el que pida), no el nodo.
- Coordina uno de los nodos de la cadena de ese modelo. *Decisión de Claude:* el que hace más rápida la respuesta total. La entrada, la salida y el borrador corren donde coordina, así que se prefiere:
  1. un nodo con el modelo entero (todo queda en un PC);
  2. si no hay, el nodo de la cadena con gráfica y sitio para la entrada y salida y el borrador;
  3. si no, el que tenga más sitio.

  El cliente pide; el nodo elegido acepta o dice que no puede (sin memoria, o ya coordina demasiado) y el cliente prueba el siguiente.
- Un nodo solo coordina modelos de los que sirve alguna parte, y carga su entrada y salida y su borrador o MTP la primera vez que coordina. Esa memoria entra en su presupuesto (como caché: se suelta si el PC la necesita).
- Si ningún nodo puede coordinar, el cliente lo hace él, como hoy (camino de reserva).

### 3.2 Protocolo nuevo
- `/iamule/chat/0.1.0`, petición con respuesta en streaming:
  - **Petición:** modelo, mensajes, `max_tokens`, `stop` e id de conversación (para reutilizar la caché entre vueltas).
  - **Respuesta:** trozos de texto según salen, y al final el uso (tokens de la pregunta, de la respuesta y reutilizados) y el motivo de fin.
  - Errores claros: modelo no cubierto, sin sitio o contexto demasiado largo.
- Red `0.9.0`.

### 3.3 El coordinador
- Reutiliza lo que hoy hace el cliente (`ChatClient`, `conversation.rs`, la cadena, `Replaying`), pero dentro del nodo: el bucle de generación pasa del cliente al nodo, sin otro código nuevo.
- Mantiene las conversaciones para reutilizar su caché entre vueltas, igual que hoy el cliente.
- Varias preguntas a la vez se atienden por turnos, como hoy los nodos atienden sesiones; el límite y la cuota por PC son los de la admisión.

### 3.4 El cliente
- `ask`, `api` y `test` mandan la pregunta y reciben el texto. Sin descargas de modelo; solo hace falta estar en la red.
- `test` mide la respuesta de la red frente al modo de hoy (el cliente generando), para ver la ganancia.

### 3.5 Cliente y servidor a la vez
- Todo PC puede preguntar y, a la vez, servir y coordinar para otros. El nodo no deja de servir mientras su dueño pregunta.
- Si el propio PC tiene un nodo con el modelo, su pregunta puede coordinarla su propio nodo, sin red. Se elige igual que cualquier coordinador, por velocidad.
- Las preguntas del dueño y las de los demás comparten el nodo por turnos, con la cuota por PC de la admisión. Ningún PC acapara un coordinador, tampoco el propio.

## 4. Cómo se sabe que funciona
- Los dos PCs preguntan a la vez mientras sirven: los dos reciben respuesta, y ninguno se queda sin servir.
- Portátil + este PC (4B entero en la 3060 Ti): `ask` desde el portátil a ~45–50 tok/s, frente a 14–19 hoy. El portátil no descarga nada.
- Modelo repartido entre los dos: responde, y coordina el nodo con gráfica.
- El coordinador se cae a mitad de respuesta: el cliente repite la pregunta con otro y termina.
- La API con un cliente OpenAI desde el portátil, en streaming.

## 4b. Después (no en este trabajo): una red muy grande
Con millones de PCs, nadie puede estar conectado a todos ni oír todos los anuncios, y una sola escalera para toda la red no tiene sentido. Idea para un diseño futuro:
- **Grupos por cercanía** (latencia), cada uno con sus cadenas y su escalera. Los modelos capaces se replican en muchos grupos.
- **Un directorio por modelo** en la DHT: coordinadores que pueden responderlo, con su zona y su carga. Sustituye al anuncio de todo a todos.
- **El cliente** pide un modelo (o «el mejor disponible»), obtiene unos pocos coordinadores cercanos, mide la latencia y elige por velocidad estimada y carga (p. ej. dos al azar y el menos cargado).
- **Varios modelos a la vez**, según memoria y demanda de cada grupo.

En este trabajo el coordinador se elige entre los nodos conocidos (3.1), igual que la cadena: por velocidad, latencia y carga.

## 5. Lo que queda al constructor
- Formato exacto del protocolo de chat.
- Cómo se reparte el código de `client.rs` entre el nodo (coordinar) y el cliente (pedir).
- Cómo se cuenta la memoria de coordinar en `auto.rs`.

## 6. Estado
Borrador del 2026-11-20. Siguiente paso: el plan.
