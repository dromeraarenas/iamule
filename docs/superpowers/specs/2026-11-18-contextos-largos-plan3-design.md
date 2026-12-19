# Diseño: memoria de caché de los nodos, control de entrada y cupo (contextos largos, plan 3)

Fecha: 2026-11-18. Parte del diseño `2026-11-16-contextos-largos-design.md` (secciones 5.4–5.7 y criterio de éxito 4), que sigue mandando en lo que este documento no cambia. Planes 1 y 2 y la atención f16 ya están en `main` (`806d355`).

## 1. Intención

Que una conversación larga **no tumbe un nodo ni eche a las demás**, y que quien no cabe lo sepa **antes de empezar**. Hoy un nodo guarda todas las cachés que le lleguen hasta que se queda sin memoria (los nodos automáticos llenan la memoria de capas y las cachés usan lo que sobra; los de capas fijas ni siquiera miden), no hay cupo y el cliente toma cualquier error por «cadena rota» y reintenta.

Es también el hueco donde el proyecto de **créditos** («quien más aporta, más recibe») pondrá su regla: el cupo sale de una función que hoy da lo mismo a todos.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**

1. Cada nodo tiene una **memoria de caché** conocida, y no la supera.
2. **Control de entrada** al empezar cada vuelta: si la conversación no cabe, el nodo lo dice con un error con tipo, antes de calcular nada.
3. **Cupo flexible por PC** *(decisión del usuario)*: un PC puede usar toda la memoria de caché libre de un nodo; por encima de su cupo, sus cachés son las primeras en irse cuando otro necesite sitio.
4. El cliente **distingue** «no cabe» de «cadena rota» y actúa en consecuencia.
5. **Diagnóstico**: el nodo dice cuánta caché guarda; cada vuelta dice por qué se recalculó, si se recalculó.

**No objetivos**

- Cupos a prueba de trampas: crear identidades es gratis; el cupo es de buena fe hasta M3 (antiobjetivo 7 del diseño padre).
- Anunciar la memoria libre de cada nodo para que el cliente elija cadena con ella (enfoque C, más abajo): queda para cuando haya muchos nodos.
- Cambiar el muestreo, la especulación o la elección de la cadena más rápida para conversaciones nuevas.
- El presupuesto de 2 GiB del borrador en el cliente (menor aplazado del plan 1).

**Antiobjetivos**

- Que un nodo se quede sin memoria por las cachés.
- Que una conversación dentro de su cupo se pierda para que otra crezca **por encima del suyo**.
- Que una respuesta se corte a la mitad por falta de sitio cuando se podía saber al empezar.
- Que el cliente reintente tres veces algo que va a fallar igual (un «no cabe» por cupo).

## 3. Restricciones y hechos del código (2026-11-18)

- **Identidad que ve un nodo**: la del par de la conexión. Por la pasarela (`gateway.rs`, `lib.rs::on_gateway_request`) el nodo remoto ve **la del nodo del PC del cliente**, que es persistente (`identity.key`). Un cliente sin nodo propio, o que llega directo por la LAN, se ve con su identidad efímera (nueva en cada arranque, `client.rs::start`).
- **Los nodos no conocen `max_tokens`**: solo `offset` y las filas de cada llamada (prefill en trozos de 512, decodificación de 1–9 filas).
- **Errores de etapa**: texto libre en el cable; el único tipo es el prefijo `cache-lost`. El cliente convierte cualquier error en `Broken` y reconstruye hasta 3 veces (`remote.rs`).
- **Memoria**: solo los nodos automáticos (`auto.rs`, `memory.rs`) miden y ajustan; `decide` da a las piezas el presupuesto que dejan las cachés de ahora mismo, sin reserva. Los de capas fijas (`serve --layers/--experts/--helper`) no miden.
- **Sesiones** (`node.rs::Sessions`): mapa `(PeerId, sesión) → caché`, caducidad 30 min, se tiran las más ociosas al encoger; las etapas se atienden **de una en una** en el bucle `work`, sitio natural del control de entrada.
- **`KvCache::bytes`** cuenta lo reservado (búferes que crecen ×1,5 en granos de 256 posiciones, hasta el tope del modelo), no lo ocupado.
- `NETWORK_VERSION` ya es `0.4.0` y no se ha publicado ningún binario con ella: los cambios de protocolo de este trabajo entran en la misma versión.

## 4. Enfoques considerados

| Enfoque | A favor | En contra |
|---|---|---|
| **A. El nodo decide al empezar cada vuelta** *(elegido por el usuario)* | Cumple «se dice antes de empezar» y «el nodo nunca se queda sin memoria», aunque un cliente se porte mal. | Un campo y un error nuevos en el protocolo. |
| B. Comprobar llamada a llamada, sin anunciar tamaño | Casi no toca el protocolo. | Una respuesta puede quedarse sin sitio a mitad (antiobjetivo 3). |
| C. El cliente decide con lo que anuncian los nodos | Evita de entrada a los nodos llenos. | Datos viejos y carreras entre clientes; no protege al nodo. Válido como añadido a A más adelante. |

## 5. Cómo funciona (lo decidido)

### 5.1 Quién es el usuario

**El usuario es el PC** *(decisión del usuario)*: la identidad que el nodo ve en la conexión. Por la pasarela es la del nodo del PC del cliente; un cliente sin nodo propio cuenta con su identidad efímera. No se añade al protocolo ninguna identidad declarada por el cliente. Encaja con créditos: el nodo del PC es quien aporta, y su cupo podrá crecer con lo que aporte.

Para que se cumpla siempre, **un cliente con nodo propio en su PC manda todas sus llamadas de etapa por la pasarela**, también a los nodos con los que tendría conexión directa (LAN o internet) *(decisión de Claude: hoy solo usa la pasarela cuando no hay conexión directa, y entonces esos nodos lo ven con su identidad efímera, un usuario nuevo en cada arranque)*. El salto por la pasarela es local (loopback).

### 5.2 Memoria de caché de cada nodo

1. **Nodos automáticos**: apartan para cachés hasta una fracción de su presupuesto *(decisión de Claude: 25 %)*, pero **manda la cobertura** *(decisión del usuario)*: la reserva sale de lo que sobra una vez que la red cubre el modelo. Un nodo nunca deja de cargar, ni suelta, piezas que hacen falta para que la red cubra el modelo con tal de guardar la reserva; en una red pequeña la reserva puede quedarse en menos del 25 % (o en nada), y crece sola cuando hay más nodos. La memoria de caché del nodo es la reserva **más** lo que sobre del presupuesto de piezas (como hoy, lo sobrante se sigue usando para cachés). Al encoger por falta de RAM en el PC, `auto.rs` sigue tirando cachés antes que capas, con el orden de 5.4. Recuperar la reserva no debe hacer oscilar al nodo entre soltar y cargar piezas (histéresis, como la del ajuste de hoy).
2. **Nodos de capas fijas**: pasan a medir la memoria con el mismo medidor (`memory.rs`). Su memoria de caché es la memoria libre del PC (o de la GPU) menos un margen *(decisión de Claude: 10 % de la memoria total del PC, o de la GPU)*, más lo que ya ocupan sus cachés. Como esa memoria cambia cuando el usuario abre otros programas, **un vigilante periódico** tira cachés (orden de 5.4) cuando lo ocupado pasa de la memoria de caché *(decisión de Claude)*, igual que hace hoy `auto.rs` al encoger.
3. **Qué se cuenta**: la memoria **reservada** de cada caché (`KvCache::bytes`), porque lo que se protege es la RAM. Para una vuelta nueva se estima lo que reservaría la caché al llegar a su posición final, con la misma regla de crecimiento que `LayerKv` (granos de 256, ×1,5, tope del modelo) y el coste por posición de las capas que la etapa ejecuta (cabezas de KV × dimensión × 2 tensores × 2 bytes por capa).

### 5.3 Control de entrada al empezar cada vuelta

1. **Campo nuevo en la petición de etapa**: `until`, la posición hasta la que llegará la conversación en esta vuelta (prompt + respuesta pedida, ya recortado al tope del modelo por `prepare`/`fit`). El cliente lo manda **en la primera llamada de cada vuelta** de cada etapa; en las demás va a 0 («sin anuncio»).
2. **Al recibir una llamada con `until`**, el nodo calcula lo que reservaría esa sesión al llegar a `until` y comprueba:
   - **Memoria**: que quepa en la memoria de caché del nodo, contando lo que liberaría tirando cachés según 5.4. Si no, error `no-room-memory`.
   - **Cupo**: no se rechaza por cupo mientras haya memoria (cupo flexible). El cupo solo decide quién se va primero (5.4). Si para hacer sitio habría que tirar cachés de otros PCs **dentro de su cupo** y quien pide **quedaría** por encima del suyo tras la petición, se rechaza con `no-room-quota` *(decisión de Claude: cuenta cómo quedaría, no cómo está, que es lo que dice la regla dura de 5.4)*.
   - Si cabe, tira lo necesario (5.4), **guarda el sitio de la vuelta** (5.3.5) y sigue. No se guarda nada **entre** vueltas: la siguiente vuelta pasa su propio control.
3. **Llamadas sin anuncio** (decodificación, trozos siguientes de una prefill): no se vuelven a comprobar contra el cupo, pero el nodo nunca reserva memoria que no tiene: si una llamada haría crecer la caché por encima de la memoria de caché del nodo aun tirando lo que 5.4 permite, error `no-room-memory`. En una vuelta anunciada esto no debería pasar; es la red de seguridad para clientes que no anuncian.
4. **Los errores** van como hoy (texto con prefijo, como `cache-lost`): `no-room-memory` y `no-room-quota`, seguidos de una explicación legible (cuánto pedía, cuánto hay). El nodo no calcula nada de la llamada rechazada y no toca la caché que ya tenía esa sesión.
5. **El sitio de una vuelta admitida se guarda mientras dura** *(decisión de Claude: si no, otra conversación podría quitarle la memoria a una que está respondiendo y cortarla a mitad, antiobjetivo 3)*. Al admitirla, el nodo cuenta como comprometido lo que reservaría su caché al llegar a `until`, y nadie más puede usar ese sitio; mientras tanto, su caché no se tira (ni por 5.4 ni al encoger, salvo que el PC se quede de verdad sin memoria, que es lo que ya protege `auto.rs`). El compromiso se suelta cuando la sesión llega a `until`, cuando la misma sesión anuncia otra vuelta, o tras 60 s sin llamadas de esa sesión; después, la caché queda como cualquier otra (ociosa, por dentro o por encima de su cupo).

### 5.4 Qué caché se tira cuando hace falta sitio

Orden, igual para el control de entrada (5.3) y para encoger (`auto.rs`):

1. Las cachés de PCs **por encima de su cupo**, empezando por la más ociosa; nunca la de la propia conversación que pide ni la de una vuelta en curso (5.3.5).
2. Las más ociosas del resto (con las mismas excepciones).

Tras cada caché tirada se recalcula quién está por encima de su cupo *(decisión de Claude)*: cuando un PC baja a su cupo, sus cachés restantes pasan a estar protegidas.

Regla dura: **nunca se tira la caché de un PC dentro de su cupo para que otro PC crezca por encima del suyo** (si hiciera falta, 5.3.2 rechaza con `no-room-quota`). Una conversación tirada recalcula entera su siguiente vuelta (5.3.4 del diseño padre), y ahora el cliente sabe por qué (5.6).

### 5.5 El cupo

- **Por PC y por nodo**: cuánta memoria de caché de este nodo puede ocupar un PC sin pasar a ser «primero en irse».
- **Una función aparte**, consultada por el nodo, con lo que necesita para decidir (el PC y la memoria de caché del nodo). Hoy devuelve lo mismo para todos *(decisión de Claude: la mitad de la memoria de caché del nodo)*. El proyecto de créditos la sustituirá sin tocar el resto.

### 5.6 El cliente

1. **Anuncia `until`** en la primera llamada de cada vuelta a cada etapa (5.3.1).
2. **Distingue tres errores**: `cache-lost` y fallos de red siguen siendo «cadena rota» (reconstruir, como hoy); `no-room-quota` → no reintenta: la vuelta falla con un «no cabe» claro (en la API, un error 400 con el texto de por qué); `no-room-memory` → busca otra cadena **sin ese nodo** y lo intenta una vez más por cada alternativa razonable; si no queda ninguna, «no cabe».
3. **Por qué se recalculó**: cada vuelta que no reutiliza la caché dice la causa (conversación nueva, cadena rota, caducada o tirada por el nodo, no cabía en un nodo), en la línea de la consola de la API y en `ask`/`test` donde ya se informa.

### 5.7 Diagnóstico en el nodo

`status` muestra, para el nodo propio: memoria de caché ocupada y disponible, número de conversaciones guardadas y cuántos PCs están por encima de su cupo.

## 6. Criterios de éxito

1. **Nunca por encima**: un nodo con memoria de caché pequeña (forzada en el test) rechaza con `no-room-memory`, antes de calcular, una vuelta que no cabe, y su memoria de caché ocupada nunca pasa del máximo (test). Un nodo de capas fijas tira cachés cuando su memoria de caché baja por debajo de lo ocupado (test).
1b. **Una vuelta admitida termina**: otra conversación que llega mientras una responde no le quita el sitio ni le tira la caché; la segunda recibe `no-room-memory` si no cabe con el sitio comprometido (test).
2. **Cupo flexible**: un PC solo puede ocupar toda la memoria de caché; cuando llega otro PC dentro de su cupo, se van primero las cachés del que se pasa; y nunca se tira una conversación dentro de su cupo para que otro crezca por encima del suyo (tests de la política, sin red).
3. **El cliente actúa según el error**: `no-room-quota` no se reintenta; `no-room-memory` cambia de cadena evitando ese nodo; `cache-lost` reconstruye como hoy (tests del cliente). Con nodo propio, el cliente llega a todos los nodos por la pasarela (test).
4. **Se dice por qué**: una vuelta recalculada dice la causa; `status` muestra la caché del nodo.
5. **Nada se rompe**: los tests que ya hay siguen en verde; `ask`, `test` y la API funcionan igual cuando todo cabe.

## 7. Qué queda a criterio de quien lo construya

- Cómo se codifica `until` en el cable y cómo se marca «primera llamada de la vuelta» en el cliente.
- Cómo llega la medida de memoria a los nodos de capas fijas y cómo se pasa la memoria de caché al bucle `work` (canal, valor compartido…).
- Cómo sabe un nodo automático qué piezas hacen falta para la cobertura (5.2.1), a partir de lo que ya usa `auto.rs` para elegir piezas, y la histéresis para no oscilar.
- El texto exacto de los errores y del «no cabe» en la API (código HTTP 400 y campos al estilo OpenAI).
- Cuántas cadenas alternativas prueba el cliente ante `no-room-memory`.
- Cómo y dónde se muestra la causa del recálculo.
- Cómo se prueban los tests de memoria sin cargar modelos grandes (modelos de juguete, presupuestos forzados como `IAMULE_BUDGET_BYTES`).
- El orden de construcción.
