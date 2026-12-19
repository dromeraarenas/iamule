# Diseño: los nodos se encuentran y se conectan por internet

> Fecha: 2026-11-16 · Estado: borrador para aprobar · Enfoque elegido: A (la DHT pública de IPFS como punto de encuentro)

## 1. Intención

Hoy los nodos de IAMule solo se encuentran solos dentro de una red local (mDNS). Por internet hace falta escribir a mano la dirección de otro nodo (`--peer`, `peers.txt`), y ese nodo tiene que tener un puerto abierto en su router o estar en la misma VPN.

Ya no hay PCs en la misma red: los compañeros con los que se prueba están cada uno en su casa, detrás de su propio router, con IPs públicas distintas. El usuario quiere **pasarles el ejecutable y probar**, sin que configuren nada: ni VPN, ni puertos, ni direcciones.

Además, la red será **abierta**: cualquiera que se baje el ejecutable y lo arranque entra en ella. La prueba con compañeros es el primer caso, pero el diseño no es para un grupo cerrado.

Lo que tiene que demostrar este trabajo:

- Un nodo recién arrancado en una casa encuentra a los demás nodos IAMule **sin ninguna dirección escrita a mano** y sin una máquina nuestra encendida.
- Dos nodos detrás de routers distintos **se conectan directamente**, o el que no puede lo sabe y lo dice.
- Con eso, el reparto del modelo y las peticiones (`ask`, `test`, `api`) funcionan entre casas igual que en la oficina.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**

1. **Primer contacto sin máquina propia.** El nodo entra en la DHT pública de IPFS (llamada «Amino») por sus nodos de entrada conocidos, se anuncia con una clave fija que incluye la versión de la red, y busca con la misma clave a los demás nodos IAMule.
2. **Saber si soy alcanzable.** El nodo intenta abrir su puerto en el router con UPnP y pregunta a otros nodos si le llegan (AutoNAT).
3. **Perforar el router.** Un nodo no alcanzable se apunta a uno o dos intermediarios con límite (*circuit relay v2*) y queda localizable por ellos. Quien quiere hablarle llega por el intermediario y los dos intentan abrir una conexión directa (*hole punching*, `dcutr`).
4. **Intermediarios propios además de los de IPFS.** Todo nodo IAMule que sea alcanzable ofrece el servicio de intermediario con límites, para no depender solo de los de IPFS.
5. **Recordar a los nodos vistos** entre arranques, para entrar la próxima vez directamente por ellos, sin pasar por IPFS.
6. **Diagnóstico.** `status` y el informe de `test` (`iamule-report.txt`) dicen: si este nodo es alcanzable y por qué (UPnP, AutoNAT, nada), a qué intermediarios está apuntado, y cómo está conectado a cada nodo IAMule (directo, perforado, solo por intermediario, sin conexión). Sin esto, depurar con compañeros en sus casas es a ciegas.
7. **La red local sigue igual**: mDNS, `--peer` y `peers.txt` funcionan como hoy.

**No objetivos**

1. **Retransmitir el tráfico de quien no pueda conectar** (decisión del usuario). Si ni UPnP ni la perforación funcionan para un nodo (le pasará a una parte; sobre todo con CGNAT), ese nodo se queda fuera y lo dice. Nadie lleva activaciones ajenas por un intermediario.
2. **Confianza.** En una red abierta cualquiera puede servir capas y devolver basura. Se trata más adelante, como estaba previsto (M3). Para la prueba con compañeros no importa.
3. **Privacidad del texto** más allá de lo que ya hay: no cambia nada.
4. **Nodos de entrada propios** (enfoque B). No se construyen ahora; el diseño solo tiene que admitirlos después sin rehacer nada (son direcciones más en la lista de entrada).
5. **Elegir cadenas pensando en la latencia de internet** más allá de lo que ya hace el cliente (ya suma la ida y vuelta por nodo).
6. **Redes grandes** (decisión del usuario). Se diseña para **decenas de nodos**: cada nodo se sigue conectando con todos los nodos IAMule que encuentra, y el cliente sigue viéndolos a todos para elegir la cadena. Crecer más allá (conjunto limitado de vecinos, otra forma de elegir cadenas) queda para después.

**Antiobjetivos** (lo que haría fallar el trabajo aunque funcione)

1. **Que el usuario o sus compañeros tengan que configurar algo** para entrar: abrir puertos, escribir direcciones o instalar otra cosa.
2. **Que el nodo cargue a la red de IPFS**: guardar datos de IPFS para otros, o mantener abiertas cientos de conexiones con nodos de IPFS durante una hora.
3. **Que activaciones o peticiones de etapa viajen por un intermediario**, propio o de IPFS. O conexión directa, o nada.
4. **Que los tests dependan de internet.** La suite tiene que poder correr sin red.
5. **Romper lo que hoy funciona en la red local.**

## 3. Restricciones conocidas

- **libp2p 0.57.1** (el que se usa). Trae las piezas necesarias como *features*: `dns`, `upnp`, `autonat`, `relay`, `dcutr`. Hoy están activadas `tcp`, `quic`, `noise`, `yamux`, `identify`, `ping`, `mdns`, `request-response` y `kad`.
- **rust-libp2p no elige intermediario solo** (no tiene el *AutoRelay* de Go). Hay que escribir la parte que busca entre los nodos conocidos los que ofrecen el servicio de intermediario y se apunta a ellos.
- **Ya hay una DHT propia** (`/iamule/kad/0.1.0`) para que los nodos IAMule se pasen entre ellos quién conocen. La de IPFS (`/ipfs/kad/1.0.0`) es una segunda, distinta. Sus nodos de entrada se dan por nombre de dominio (`/dnsaddr/bootstrap.libp2p.io/...`), así que hace falta el transporte `dns`.
- **Las conexiones inactivas viven una hora** (`IDLE_CONNECTION_TIMEOUT` = 3600 s, en `iamule-net/src/lib.rs`). Con la DHT de IPFS el nodo se conecta a muchos nodos ajenos; con esa vida, se quedarían abiertos (antiobjetivo 2).
- **Lo que anuncia cada nodo hoy son sus direcciones de escucha** (identify), que detrás de un router son las de la red de casa (`192.168.x.x`). Por internet sirven las direcciones externas: la que ve AutoNAT, la del mapeo UPnP, y la del intermediario (`…/p2p-circuit/p2p/<id>`).
- **Las conexiones por intermediario v2 son «limitadas»**: el intermediario las corta al pasar unos pocos KB o un par de minutos. Pero **libp2p 0.57.1 no impide nada por ellas**: identify, kad, ping, anuncios y etapas correrían por ahí como por una directa (comprobado en el código: ni `libp2p-swarm` 0.48 ni request-response ni identify miran si la conexión es por intermediario; solo existe `ConnectedPoint::is_relayed`). Además, request-response reparte las peticiones entre todas las conexiones abiertas con un mismo nodo, así que tras una perforación con éxito parte de las peticiones seguiría yendo por el intermediario. La barrera hay que construirla nosotros (5.4).
- **La perforación funciona en torno a un 70 % de las veces** según las mediciones de libp2p, y mucho peor con CGNAT. Va mejor por UDP (QUIC) que por TCP.
- **El puerto por defecto es fijo: 4664** (`DEFAULT_PORT` en `main.rs`). Ayuda a UPnP y a que el nodo vuelva a estar en la misma dirección tras reiniciar.
- **Los nodos incompatibles no deben encontrarse.** Hoy hay varias versiones dispersas: `PROTOCOL_VERSION` = `/iamule/0.2.0` en identify, el protocolo de anuncios en `0.3.0`, el de etapa, el de expertos, el de la DHT propia.
- **El fichero de nodos conocidos actual** (`<status>.peers`, en `peers.rs`) caduca a los 45 s: sirve para que un cliente encuentre al nodo de su propio PC, no para recordar la red entre arranques.
- **No se puede probar la perforación de verdad en local.** En loopback todo es alcanzable; los tests prueban la mecánica, y la validación real es la prueba con los compañeros.

## 4. Enfoques considerados

| Enfoque | A favor | En contra |
|---|---|---|
| **A. DHT pública de IPFS como punto de encuentro, con intermediarios de IPFS y propios** *(elegido)* | No hace falta ninguna máquina nuestra. Todo es libp2p, que ya se usa. Admite añadir entradas propias después. | Depende de infraestructura ajena para el primer contacto. Hay que escribir la elección de intermediario. Segunda DHT junto a la propia. |
| B. Nodos de entrada propios (el PC del usuario con un puerto abierto, o un VPS) | Lo más simple y fiable. | Si esa máquina se apaga, nadie nuevo entra. Es lo que el usuario quería evitar. |
| C. DHT de BitTorrent («mainline») como punto de encuentro | La red más grande y robusta que hay. | No es libp2p: solo da IP y puerto, sin intermediarios para perforar; toda la coordinación sería a mano. Más trabajo para lo mismo que A. |

El usuario eligió **A** tras ver lo que implicaba: piezas a construir, que la IP de cada nodo queda publicada en una DHT pública, que todos deben llevar la misma versión, que dependemos de los nodos de entrada de IPFS para el primer contacto, y que no todos conectarán.

## 5. Cómo funciona (lo decidido)

### 5.1 Entrada en la red

1. Al arrancar, el nodo marca primero los nodos IAMule que recuerda (5.5), luego `--peer` y `peers.txt` como hoy, y además entra en la DHT de IPFS por sus nodos de entrada públicos.
2. En la DHT de IPFS el nodo es **solo cliente**: pregunta y publica su propio anuncio, pero no guarda registros de otros ni atiende consultas (antiobjetivo 2).
3. **Anuncio**: el nodo publica un registro de proveedor (*provider record*) bajo una clave derivada de `"iamule/" + versión de la red`. Lo repite antes de que caduque mientras esté vivo.
4. **Búsqueda**: el nodo pide los proveedores de esa clave al arrancar y luego cada cierto tiempo. Marca a los que encuentra y no conoce aún. Cuando ya conoce nodos IAMule, la DHT propia hace el resto (como hoy).
5. **Versión de la red** *(decisión de Claude)*: un solo número que se sube cuando cualquier protocolo de cable cambia de forma incompatible. Va en la clave del anuncio, así que dos versiones distintas no se encuentran por IPFS. La forma exacta (constante nueva o derivada de las que hay) queda al constructor (sección 7).
6. Las conexiones con nodos que no son IAMule se cierran pronto: no hay motivo para mantenerlas (antiobjetivo 2). Las conexiones entre nodos IAMule tienen que seguir vivas lo que hoy.
7. **Interruptor para tests** *(decisión de Claude)*: `NodeConfig` lleva una opción para no entrar en IPFS ni usar UPnP. Los tests la usan siempre (antiobjetivo 4). Para el binario, un argumento de línea de órdenes que la apaga también (útil en una red local sin internet o para depurar).

### 5.2 Saber si el nodo es alcanzable

1. **UPnP**: el nodo pide al router que le abra su puerto de escucha (UDP para QUIC y TCP). Si el router acepta, esa dirección externa pasa a anunciarse.
2. **AutoNAT**: el nodo pide a otros nodos (IAMule o de IPFS que ofrezcan el servicio) que intenten llegarle a sus direcciones candidatas. Con eso sabe si es alcanzable y por qué dirección.
3. **Lo que se anuncia a los demás** son solo direcciones que sirven desde fuera: las confirmadas como externas, las del intermediario, y las de la red local (para que mDNS y la red de la oficina sigan funcionando). Las de loopback, como hoy, solo si no hay otras.

### 5.3 Perforar routers

1. Un nodo **no alcanzable** busca entre los nodos que conoce los que ofrecen servicio de intermediario v2 (identify dice qué protocolos habla cada uno), y se apunta a **uno o dos**. Prefiere nodos IAMule; si no hay, de IPFS. Si un intermediario se cae, busca otro.
2. Al apuntarse, el nodo pasa a tener una dirección de intermediario y la anuncia: en la DHT de IPFS, en la propia y por identify.
3. Quien quiere hablar con él marca esa dirección. Por la conexión limitada que se abre, los dos intentan la conexión directa (`dcutr`). Si sale, todo sigue por la directa como con cualquier otro nodo.
4. Si no sale, se quedan sin conexión útil: la limitada por el intermediario no sirve para anuncios ni etapas (5.4, antiobjetivo 3). El nodo lo registra y lo enseña en el diagnóstico.
5. **Todo nodo IAMule alcanzable hace de intermediario** con límites de relé v2 (los de libp2p por defecto o parecidos): pocos KB y pocos minutos por conexión, un número limitado de reservas. Solo sirve para coordinar la perforación. **Solo acepta reservas de nodos IAMule** *(decisión de Claude)*: si no, los nodos de IPFS lo encontrarían y ocuparían sus plazas.

### 5.4 Qué hace la red con un nodo según cómo esté conectado

- **Conexión directa** (sea de entrada, por UPnP o perforada): igual que hoy en la oficina. Anuncios, etapas y expertos.
- **Solo por intermediario**: no se considera conectado para el reparto. No cuenta para la cobertura ni para las cadenas. Sale en el diagnóstico como «sin conexión directa».

**La barrera es nuestra** (libp2p no la pone, sección 3):

- Por una conexión por intermediario solo corren lo que la perforación necesita (`dcutr`, identify y lo imprescindible para ello). Ni anuncios, ni etapas, ni expertos, ni la DHT propia.
- Un nodo con el que solo hay conexión por intermediario no se emite como conectado (`NetEvent::PeerConnected`) ni entra en la tabla de nodos.
- En cuanto hay una conexión directa con un nodo, la del intermediario se cierra, para que ninguna petición se reparta por ella.

### 5.5 Recordar nodos entre arranques *(decisión de Claude)*

- Un fichero en el directorio de datos de IAMule (junto a `identity.key`) guarda las direcciones de los nodos IAMule con los que hubo conexión directa, con la fecha de la última vez.
- Al arrancar se marcan los que no sean muy viejos (unos días). Los que fallan se quedan apuntados un tiempo y luego se olvidan.
- Es distinto del fichero `<status>.peers` actual, que se mantiene como está.

### 5.6 Diagnóstico

`status` (y el informe de `test`) añaden:

- **Este nodo**: alcanzable sí/no; por qué (UPnP con la dirección mapeada, AutoNAT con la dirección confirmada, o «no alcanzable»); a qué intermediarios está apuntado; si entró en la DHT de IPFS y cuántos nodos IAMule ha encontrado por ella.
- **Por cada nodo IAMule**: directo, perforado o solo por intermediario. Para los fallidos, el último error de perforación.

Lo justo para que un compañero copie el informe y se vea por qué no conecta.

## 6. Criterios de éxito

1. **Prueba con compañeros**: el usuario y al menos dos compañeros, cada uno en su casa, descomprimen el zip y arrancan el nodo sin tocar nada. En pocos minutos:
   - el `status` de cada uno muestra a los demás que hayan podido conectar;
   - un `ask` desde una casa (con el nodo de ese PC arrancado) se responde con una cadena que pasa por el nodo de otra casa;
   - quien no conecte ve en `status` por qué (no alcanzable, perforación fallida).
2. **Nada en la red local se rompe**: los tests que ya hay siguen en verde; dos nodos en la misma red se siguen encontrando por mDNS aunque no haya internet.
3. **Tests sin red** que prueban la mecánica en loopback:
   - un nodo apuntado a un intermediario recibe una conexión por la dirección del intermediario y acaba en conexión directa;
   - por la conexión limitada no viajan anuncios ni etapas;
   - un nodo con la opción de 5.1.7 apagada no intenta salir a internet;
   - el fichero de nodos recordados se escribe y se lee.
4. **No cargar a IPFS**: tras unos minutos en marcha, el nodo no tiene abiertas más que unas pocas conexiones con nodos que no son IAMule, y no atiende consultas de la DHT de IPFS.

### 5.7 Quien pregunta va por el nodo de su PC (decisión del usuario, propuesta de Claude)

Hoy `ask`, `test` y `api` arrancan su propio enjambre (`client_config` en `main.rs`), con identidad nueva y puertos al azar, y mandan ellos mismos cada petición de etapa a cada nodo de la cadena (`remote.rs`). Por internet eso obligaría a perforar en cada orden y hacia cada nodo, y los fallos se multiplicarían (tres saltos al 70 % ≈ 34 %).

- **Para usar la red por internet hace falta el nodo arrancado en el mismo PC.** El usuario lo acepta.
- El cliente manda su tráfico (peticiones de etapa y de expertos) **a través del nodo local**, que ya tiene las conexiones directas con los demás. Hace falta un canal nuevo entre cliente y nodo local. La forma queda al constructor (sección 7).
- El texto sigue sin salir del PC: tokenizer, entrada, salida y borrador siguen en el cliente; el nodo local solo reenvía activaciones, como cualquier salto.
- **Sin nodo local**, el cliente funciona como hoy: llega a los nodos que sean alcanzables directamente (red local, `--peer`, nodos con UPnP) y no intenta perforar.
- El informe de `test` describe la conectividad **del nodo de este PC** (5.6), que es la que usa la prueba.

### 5.8 Otras decisiones *(de Claude)*

- **Cortafuegos de Windows**: se cuenta con que cada uno pulse «Permitir» en el aviso de Windows la primera vez, como hoy. Las instrucciones del zip dicen que marquen también «redes públicas», porque la wifi de casa suele estar marcada así y el aviso solo marca «privadas» por defecto. El programa no añade reglas por su cuenta (pediría permisos de administrador). Si el nodo detecta que nadie le llega pese a tener el puerto abierto por UPnP, el diagnóstico apunta al cortafuegos como causa probable.
- **IPv6**: el nodo escucha también en IPv6. Muchas casas lo tienen, y por IPv6 no hay router que perforar.
- **El fichero de nodos recordados** guarda también direcciones de intermediario, no solo directas.

## 7. Qué queda a criterio de quien lo construya

- La forma exacta de la clave del anuncio en la DHT de IPFS (debe ser una clave que los nodos de Amino acepten; probablemente un *multihash* SHA-256 de la cadena).
- Cómo se define la versión de la red y qué constantes actuales sustituye o agrupa.
- Cada cuánto se repite la búsqueda y el anuncio en IPFS.
- Cuánto tiempo viven las conexiones con nodos ajenos, y cómo se mantienen vivas las conexiones entre nodos IAMule si se baja el tiempo de inactividad general.
- Si la DHT propia sigue siempre en modo servidor o solo cuando el nodo es alcanzable o está en una red local.
- Los límites exactos del servicio de intermediario y cuántos intermediarios usa un nodo no alcanzable.
- El formato del fichero de nodos recordados y su caducidad.
- La forma del diagnóstico en `status` y en el informe.
- El canal entre el cliente y el nodo de su PC (5.7): un protocolo de libp2p por loopback que el nodo reenvía, u otra cosa; y cómo se integra con `remote.rs` y el generador especulativo sin cambiar lo que calculan.
- Si hace falta pedir AutoNAT v1 o v2 (libp2p 0.57 trae los dos), según cuál ofrezcan los nodos de IPFS.
