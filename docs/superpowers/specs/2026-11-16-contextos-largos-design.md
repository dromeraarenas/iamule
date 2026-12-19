# Diseño: contextos largos y caché KV entre vueltas

> Fecha: 2026-11-16 · Estado: borrador para aprobar · Enfoque elegido: A (cada conversación se queda con su cadena)

## 1. Intención

IAMule va a ser una red abierta: cualquiera en internet la usa para correr modelos grandes «en local» con la ayuda de todos. Se usará de dos formas que importan aquí:

- **Como chat**, desde la interfaz de IAMule (la interfaz es otro proyecto).
- **Como proveedor de modelo para su IDE o agente** (VS Code con Continue o Cline, OpenCode…), apuntando a `iamule api` en su PC.

Las dos mandan, en cada vuelta, **la conversación entera otra vez**, y crece vuelta a vuelta. Un agente de código manda 10–30 mil tokens o más (solo las instrucciones de sistema de Cline o Roo rondan los 10k), y cada vuelta añade un fichero leído o la salida de un comando: 1.000–5.000 tokens.

Hoy IAMule no puede con eso:

- **No cabe**: el contexto está fijado en 8192 tokens (`MAX_POSITIONS`, `iamule-model/src/qwen3.rs:36`), y el mensaje entre nodos tiene un límite de 256 MiB (`MAX_MESSAGE_BYTES`, `iamule-net/src/protocol.rs:40`), que con un prefill de una sola vez corta hacia los 16k tokens con un tamaño oculto de 4096.
- **Se repite todo**: cada petición rehace la conversación entera desde la posición 0 (`ChatClient::complete`, `client.rs`; README: «no KV reuse between turns»). A unos 27 tokens/s de prefill en CPU, 20k tokens son más de 12 minutos *cada vuelta*.
- **La atención construye la matriz N×N** (`causal_mask`, `qwen3.rs`): con 100k+ tokens no cabe en memoria.
- **La caché es f32** y no hay reserva ni cupo: una conversación larga ocupa lo que haga falta hasta que algo falla.

Lo que tiene que demostrar este trabajo: que una conversación larga (decenas o cientos de miles de tokens) **cabe** en la red, y que **cada vuelta normal responde en unos segundos**, porque solo se procesa lo nuevo.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**

1. **Vueltas normales en unos segundos** hasta la primera palabra, con una conversación de ~20k tokens ya mandada antes. La primera vuelta (o una vuelta tras perder la caché) puede tardar más. *(Decisión del usuario.)*
2. **Contexto tan largo como sea posible, sin tope fijo en el código** *(decisión del usuario: «lo ideal sería 1M, apunta a lo más alto posible»)*. El tope de cada conversación es el menor de: lo que admite el modelo y lo que cabe en la memoria de su cadena. Se dice antes de empezar, no fallando a mitad.
3. **Reutilizar la caché entre vueltas**: una petición nueva cuyo principio coincide con una conversación anterior manda solo lo que falta, por la misma cadena (enfoque A, sección 4).
4. **Varias conversaciones a la vez** por cliente: un agente y un chat abiertos, o dos ventanas, cada una con su caché.
5. **Cupo de caché por usuario.** Cada usuario (cliente) tiene un cupo de memoria de caché en la red. Quien pide más de lo que su cupo permite recibe un «no cabe» claro. *(Decisión del usuario.)* El cupo lo decide una pieza aparte (sección 5.6), que en este trabajo da **el mismo cupo a todos**.
6. **Lo de hoy sigue funcionando**: `ask`, `test`, `api`, el chat sin caché previa, y la recuperación cuando un nodo se cae.

**No objetivos**

1. **Créditos («quien más aporta, más recibe»)** *(decisión del usuario)*. Es un proyecto aparte, junto a la confianza (M3). Este diseño deja el hueco donde se enchufa (5.6) sin construirlo.
2. **Compartir prefijos entre usuarios** (enfoque B). Ni siquiera las instrucciones de sistema de los agentes populares. Puede venir después, solo para prefijos públicos y conocidos.
3. **Sobrevivir a la salida de un nodo conservando la caché** (enfoque C). Si un nodo de la cadena se va o tira la caché, la conversación se recalcula entera, como una primera vuelta.
4. **Herramientas en la API** (`tools`, `tool_calls`). Los agentes que describen sus herramientas en el prompt (Aider, Cline/Roo en modo clásico) funcionan sin ello; los que usan llamadas nativas, más adelante.
5. **Imágenes, vídeo y audio.** Otro tipo de modelos, otro proyecto.
6. **La interfaz de chat de IAMule.** Otro proyecto; este le da la base.
7. **Cupos a prueba de trampas.** En una red abierta crear identidades es gratis; mientras no haya confianza (M3), el cupo es de buena fe: frena el abuso por descuido, no al que lo busca.
8. **Correr GLM-5.3** u otra arquitectura nueva (MLA, atención dispersa). Proyecto aparte, después de este; aquí solo se evita cerrarle la puerta (sección 3).

**Antiobjetivos**

1. **Que la respuesta cambie por usar la caché.** Reutilizar no puede alterar lo que se calcula: una vuelta reutilizada da los mismos tokens que la misma vuelta calculada desde cero **con los mismos cortes de lote, en la misma cadena**. *(Decisión de Claude.)* Trocear distinto (o cambiar de cadena, CPU frente a GPU) cambia el redondeo de las sumas y puede cambiar algún token, igual que en cualquier motor con caché de prefijos; exigir igualdad sea cual sea el troceo obligaría a sumas en orden fijo y costaría el rendimiento que pide el objetivo 1. Hoy solo hay igualdad bit a bit con llamadas de 16 filas o menos (`ROWWISE_MAX`, `qwen3.rs:247`, `moe.rs:203`).
2. **Que una conversación de un usuario use la caché de otro**, o que un nodo deje averiguar qué prefijos tiene guardados de otros.
3. **Que una conversación larga tumbe un nodo** (memoria agotada) o eche a las demás sin pasar por el cupo.
4. **Que el texto salga del PC.** Sigue como hoy: tokenizer, entrada, salida y borrador en el cliente; los nodos solo ven activaciones.

## 3. Restricciones conocidas

- **Modelos**: hoy `qwen3-4b` y `qwen3-30b-a3b` (`models.rs`), cuyos GGUF declaran unos 32k de contexto de serie y no traen YaRN. **Este trabajo añade a la red los modelos Qwen3-2507** (256k de serie, sin estirar) *(decisión del usuario, frente a activar YaRN en los actuales)*: como mínimo la variante densa `Qwen3-4B-2507` y la MoE `Qwen3-30B-A3B-2507`, con su manifiesto y sus piezas. Los modelos actuales siguen funcionando con su tope de 32k. El tope y el escalado de RoPE se leen del GGUF; hoy no se leen (`MAX_POSITIONS` es una constante y es también el tamaño de la tabla de rotación).
- **El objetivo final es el modelo de pesos abiertos más capaz** *(decisión del usuario)*: hoy GLM-5.3 (MoE de ~750B, ~40B activos, 1M de contexto de serie, atención latente MLA y atención dispersa DSA). Correrlo en la red es **un proyecto aparte, posterior a este** («familia GLM»). Este diseño no puede atarse a la forma de la caché de Qwen3: el coste de caché por token y la forma de la atención los da el modelo, para que GLM herede la maquinaria y la lleve a 1M.
- **Memoria de caché por token** (toda la cadena, K+V): Qwen3-30B-A3B = 48 capas × 4 cabezas KV × 128 × 2 = 49.152 valores; en f16, ~96 KB/token → 128k ≈ 12 GB, 256k ≈ 24 GB, 1M ≈ 96 GB. Qwen3-4B: 36 × 8 × 128 × 2 = 73.728 valores, ~144 KB/token en f16. Se reparte entre los nodos de la cadena según las capas de cada uno.
- **La caché vive en cada nodo, por sesión**: `Sessions.map: HashMap<(PeerId, u64), (KvCache, Instant, u64)>` (`node.rs:34-40`), clave (cliente, sesión elegida por el cliente). Caduca a los 300 s sin uso (`SESSION_TTL`). Se suelta la más ociosa cuando el nodo tiene que encoger (`drop_idlest`, guiado por `auto.rs`). Se tira si cambian las capas del nodo.
- **Ya se puede seguir desde una posición > 0**: `StageRequest { model, layers, session, offset, hidden }` (`protocol.rs:55-62`); el nodo recorta su caché a `offset` y añade lo nuevo (`node.rs:735-736`). Si `offset` es mayor que lo que tiene, responde `cache-lost` (`protocol.rs:32`).
- **Recuperación**: `Replaying<T>` (`remote.rs:~145-210`) guarda las llamadas desde la última de offset 0 y, si la cadena se rompe, monta otra y las repite (hasta 3 veces). Es un recálculo entero.
- **Decodificación especulativa**: borrador local (`ChatClient.draft`), `AHEAD = 8`; cada llamada lleva 1–9 filas. El borrador tiene su propia caché local, que también hay que reutilizar entre vueltas o el primer token de cada vuelta esperaría al borrador.
- **La API atiende una petición cada vez** (`Mutex<ChatClient>`, `api.rs`) y usa una sola sesión para todo (`client.rs:~184-187`).
- **Prefill en CPU ~27 tokens/s** (README). «Unos segundos» con 1.000–5.000 tokens nuevos por vuelta exige nodos con GPU en la cadena y/o que el prefill de lo nuevo avance por trozos encadenados (mientras el nodo 2 procesa el trozo 1, el nodo 1 ya procesa el trozo 2). Sin GPU el objetivo 1 no se alcanza aunque la caché funcione perfecta; el diseño tiene que dejar que se alcance donde haya GPU.
- **Por internet** (trabajo en curso, `2026-11-16-internet-design.md`): el cliente manda sus peticiones de etapa a través del nodo de su propio PC (pasarela). La caché sigue viviendo en los nodos de la cadena; la pasarela solo reenvía.
- **Orden con el trabajo de internet** *(decisión de Claude)*: este trabajo empieza cuando el de internet esté terminado, y construye sus cambios de protocolo (control de entrada, error de cupo, identidad del usuario a través de la pasarela) sobre él y su `NETWORK_VERSION`.
- **Cursor** (por comprobar): parece mandar las peticiones a modelos propios desde sus servidores, así que no llegaría a un `iamule api` en `localhost`. No es objetivo de este trabajo resolverlo.

## 4. Enfoques considerados

| Enfoque | A favor | En contra |
|---|---|---|
| **A. Cada conversación se queda con su cadena** *(elegido)* | Se apoya en lo que ya existe (sesiones, `offset`, recorte). Nada nuevo sale del PC ni se anuncia a la red. Cumple el objetivo de unos segundos por vuelta. | Cada usuario paga su primera vuelta entera, aunque todos usen el mismo agente con las mismas instrucciones de sistema. |
| B. Prefijos compartidos entre usuarios (árbol de prefijos, como SGLang) | Las instrucciones de sistema comunes se calculan una vez para todos. | Mucho más complejo; choca con el cupo por usuario (¿a quién se cuenta un prefijo compartido?); abre una fuga: preguntar «¿tienes este prefijo?» revela qué mandó otro (antiobjetivo 2). |
| C. Mover o copiar la caché cuando un nodo se va | La conversación sobrevive a salidas de nodos. | Son GB por conversación por conexiones de casa: tarda más que recalcular. |

El usuario eligió **A**. B podría venir después solo para prefijos públicos y conocidos.

## 5. Cómo funciona (lo decidido)

### 5.1 El tope de contexto lo marcan el modelo y la cadena

1. El máximo del modelo sale del GGUF (longitud de contexto y escalado de RoPE, YaRN incluido), no de una constante. La tabla de rotación se dimensiona con él o se calcula sin tabla fija.
2. El tope de **una conversación** es el menor de: el del modelo, el cupo del usuario (5.6) y la memoria de caché libre en los nodos de su cadena.
3. El cliente lo sabe **antes** de mandar: si el prompt más la respuesta pedida no caben, la API responde con un error claro (el formato de error de contexto excedido de OpenAI, para que los agentes compacten), no a mitad de la generación.

### 5.2 Que quepa: caché compacta y atención por bloques

1. **La caché deja de ser f32**: f16 como mínimo *(decisión de Claude: la mitad de memoria sin pérdida apreciable)*. 8 bits queda al constructor si las cuentas de calidad lo permiten (sección 7).
2. **La atención se calcula por bloques**, sin construir la matriz N×N completa, tanto en el prefill como al decodificar con muchas posiciones. Es requisito para pasar de unas decenas de miles de tokens. La caché y la atención se definen por modelo (cuánto ocupa un token, cómo se atiende), de modo que una atención latente o dispersa (GLM) pueda entrar después sin rehacer la reutilización, el cupo ni el control de entrada.
3. **El prefill de lo nuevo va por trozos**: ningún mensaje entre nodos lleva más de un trozo de filas (el límite de 256 MiB deja de ser el tope de contexto). Los trozos avanzan encadenados por la cadena, para que todos los nodos trabajen a la vez.

### 5.3 Reutilizar la caché entre vueltas (enfoque A)

1. **El cliente recuerda sus conversaciones vivas**: para cada una, la lista de tokens que ya mandó (prompt y respuesta generada), su sesión y su cadena.
2. **Al llegar una petición**, el cliente tokeniza la conversación y busca, entre las suyas, la de **prefijo común más largo**. Si ese prefijo es lo bastante largo *(umbral a criterio del constructor)*, la reutiliza: manda por esa misma cadena y esa misma sesión solo los tokens desde el prefijo común (`offset` = longitud del prefijo común). Los nodos recortan lo que sobra. Si no hay ninguna, abre una conversación nueva (sesión y cadena nuevas).
3. **El borrador también reutiliza**: su caché local se recorta y continúa igual que la de la cadena.
4. **Si falla** (un nodo de la cadena se ha ido, tiró la caché por caducidad o cupo, o responde `cache-lost`): se recalcula la conversación entera por una cadena nueva, como una primera vuelta. El usuario solo nota que tarda más.
5. **Antiobjetivo 1**: el resultado de una vuelta reutilizada tiene que ser idéntico token a token al de la misma vuelta calculada desde cero. Es el test principal del trabajo.
6. **Varias conversaciones a la vez**: la API deja de atender una sola petición cada vez para todo; cada conversación tiene su sesión. Cuántas peticiones a la vez puede llevar un mismo cliente queda al constructor.

### 5.4 Que la caché siga ahí en la siguiente vuelta

1. **Caducidad**: 300 s sin uso es poco para alguien que lee la respuesta o para un agente que ejecuta un comando largo. La caducidad se alarga y deja de ser lo que decide en primer lugar: lo decide la memoria (5.5). El valor queda al constructor.
2. **El cliente no cambia de cadena** mientras su conversación viva en ella, aunque aparezca otra más rápida. Elegir la cadena más rápida (lo que hace hoy) solo se aplica a conversaciones nuevas.

### 5.5 Memoria de los nodos

1. **Cada nodo aparta una parte de su memoria para cachés** *(decisión de Claude)*. Hoy `auto.rs` llena la memoria con piezas del modelo y las cachés usan lo que sobra; así una conversación larga nunca tendría sitio. Con la reserva, el nodo carga algo menos de capas (las cadenas se alargan un poco) a cambio de poder guardar conversaciones. La fracción queda al constructor; lo que sobre fuera de la reserva se sigue usando para cachés como hoy.
2. **Control de entrada, no reserva permanente** *(decisión de Claude)*: antes de procesar una vuelta, el nodo comprueba que la caché que le costaría (prompt más respuesta pedida) cabe en el cupo del usuario y en la memoria de caché libre. Si no, responde con un error claro que el cliente convierte en «no cabe» o en buscar otra cadena. No se guarda hueco entre vueltas: si se guardara, quien está leyendo una respuesta bloquearía a quien llega.
3. **Cuando falta memoria**, el nodo tira cachés en este orden: primero las de usuarios por encima de su cupo, luego las más ociosas. Una conversación ociosa dentro de su cupo puede perderse así; su siguiente vuelta se recalcula entera (5.3.4). Nunca se tira una conversación para que otra crezca por encima de su propio cupo.
4. Lo que hoy hace `auto.rs` (encoger el nodo tirando las cachés más ociosas) sigue, dentro de esta regla.

### 5.6 El cupo y su hueco para los créditos

1. **Usuario** = la identidad del cliente que pide la sesión (su `PeerId`). Si el cliente va por la pasarela del nodo de su PC, el usuario sigue siendo el cliente, no el nodo que reenvía. *(La forma de que un nodo lo sepa a través de la pasarela queda al constructor.)*
2. **El cupo es memoria de caché por usuario y por nodo** *(decisión de Claude: cada nodo decide sobre su propia memoria, sin cuenta global)*. Un usuario no puede ocupar en un nodo más que su cupo; el cliente ve un «no cabe» si su conversación no entra en el cupo de algún nodo de la cadena.
3. **El cupo lo da una función aparte**, consultada por el nodo: hoy devuelve el mismo valor para todos (por ejemplo, una fracción de la memoria de caché del nodo). El proyecto de créditos sustituirá esa función sin tocar el resto.

### 5.7 Diagnóstico

- `status` en el nodo: cuánta memoria de caché tiene ocupada y cuántas conversaciones guarda.
- El cliente o la API, por cada vuelta: cuántos tokens reutilizó y cuántos procesó, para ver si la caché funciona. Si una vuelta recalcula entero, por qué (cadena rota, caducada, cupo).

## 6. Criterios de éxito

1. **Mismo resultado**: una conversación de varias vueltas da, en cada vuelta, los mismos tokens con caché reutilizada que calculada desde cero (test en local).
2. **Solo se procesa lo nuevo**: en la segunda vuelta de una conversación, los nodos procesan los tokens nuevos, no la conversación entera (test que cuenta las filas recibidas).
3. **Cabe lo largo**: una conversación del tamaño máximo del modelo de prueba se procesa sin error de mensaje demasiado grande y sin construir la matriz N×N (test con un modelo pequeño y un contexto que hoy fallaría). Y una conversación de más de 32k tokens funciona de verdad con un modelo Qwen3-2507 en la red.
4. **No cabe → se dice**: una conversación que supera el cupo o el contexto recibe un error claro antes de empezar, y un nodo no se queda sin memoria.
5. **Unos segundos por vuelta** en una prueba real con un agente de código (VS Code + Continue o Cline, u OpenCode) contra una red con al menos un nodo con GPU: conversación de ~20k tokens, vueltas normales con primera palabra en pocos segundos. Se apuntan los números en `HANDOFF.md`. *(Decisión de Claude: la prueba se hace con `Qwen3-4B-2507` en GPU, porque la GPU hoy solo sirve modelos densos (commit `16fde1e`); llevar la GPU a los expertos de un MoE es otro proyecto. Con el MoE en CPU se mide y se apunta, sin exigir el objetivo.)*
6. **Nada se rompe**: los tests que ya hay siguen en verde; `ask` y `test` funcionan igual.

## 7. Qué queda a criterio de quien lo construya

- El formato de la caché (f16 u 8 bits) y cómo se mide que 8 bits no cambia las respuestas de forma apreciable.
- El tamaño de bloque de la atención y el tamaño de trozo del prefill, y cómo se encadenan los trozos por la cadena.
- El umbral de prefijo común para reutilizar una conversación, y cuántas conversaciones recuerda el cliente.
- La caducidad de la caché en los nodos.
- Cuántas peticiones a la vez atiende la API de un mismo cliente.
- El valor del cupo igual para todos, y cómo un nodo sabe quién es el usuario cuando la petición llega por la pasarela.
- Los cambios de protocolo necesarios (reserva de memoria, error de cupo) y cómo encajan con la versión de red (`NETWORK_VERSION`, del trabajo de internet).
- Cómo se lee del GGUF el tope de contexto y el escalado de RoPE.
- El orden en que se construye: cada pieza (5.1–5.6) da valor por separado, y «que no se repita» (5.3) es la que más se nota.
