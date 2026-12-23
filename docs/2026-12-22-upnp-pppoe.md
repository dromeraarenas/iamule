# Acta: UPnP en un router PPPoE (Movistar), 2026-12-22

## Punto de partida

IAMule no lograba abrir el 4664 en el router del PC (192.168.1.1), cuyo único
servicio WAN es `WANPPPConnection:1`. La hipótesis era que `igd-next` 0.17.1
(bajo `libp2p-upnp` 0.7.0) manda siempre `WANIPConnection:1` en la cabecera
SOAPAction y en el cuerpo, y el router lo rechaza.

## La hipótesis no se confirma en este router

Contra el router real, solo en el 4999/TCP, borrando cada redirección creada:

| Petición | Resultado |
|---|---|
| `igd-next` 0.17.1 (`WANIPConnection:1`): añadir y borrar | correctos; la redirección se crea de verdad |
| SOAP desde PowerShell con `WANIPConnection:1` | añadir, consultar y borrar correctos |
| SOAP desde PowerShell con `WANPPPConnection:1` | añadir, consultar y borrar correctos |

El router es permisivo con el tipo de servicio.

## Lo que sí falla: la dirección interna

`libp2p-upnp` pide una redirección por cada dirección privada IPv4 en la que el
nodo escucha, con el mismo puerto externo y sin orden fijo. Este PC escucha en
192.168.1.53 (LAN) y en 172.17.96.1 (adaptador virtual). En el router:

| Orden | Resultado |
|---|---|
| primero 172.17.96.1, luego 192.168.1.53 | acepta la virtual; la LAN recibe el error 718 `ConflictInMappingEntry` |
| primero 192.168.1.53, luego 172.17.96.1 | se queda la LAN; la virtual recibe el 718 |
| la misma dirección dos veces | aceptada (una renovación no choca) |

Con `libp2p-upnp` sin parchear escuchando en el 4999 (una ejecución) ganó la LAN
y la virtual recibió el 718. Cuando gana la virtual, el puerto no lleva a ninguna
parte y el nodo lo da por abierto.

**Sin confirmar:** que esto fuera lo que pasó con el 4664. El registro del nodo
no guarda los errores de UPnP, UPnP pudo no estar habilitado entonces en el
router, y ahora hay una redirección manual en el 4664 (por UPnP no se ve
ninguna entrada para ese puerto, y el nodo dice ser alcanzable).

## Arreglo

Copia de `libp2p-upnp` 0.7.0 en `vendor/libp2p-upnp` (MIT), con dos cambios:

1. La redirección apunta siempre a la dirección desde la que el PC llega al
   router (`internal_client` en `src/lib.rs`; se calcula en cada petición, así
   que sigue los cambios de red).
2. `igd-next` 0.18 en vez de 0.17. La 0.18 usa el tipo de servicio que anuncia
   el router. Es preventivo (routers estrictos; no probado con ninguno).

Alternativas:

- **Subir la versión sin copia**: no se puede. `libp2p-upnp` 0.7.0 (la última
  publicada) exige `igd-next` 0.17. Su rama `master` ya usa la 0.18, como
  `libp2p-upnp` 0.8.0 sin publicar y ligada a un libp2p más nuevo.
- **Copia parcheada de `igd-next` 0.17.1**: habría que reescribir lo que la 0.18
  ya trae, y no arreglaría la dirección interna.
- **Filtrar en IAMule las direcciones que ve UPnP**: evitaría tocar la
  dirección, pero exige envolver el `NetworkBehaviour` entero, y la copia hace
  falta igualmente para la 0.18.

Cuando salga `libp2p-upnp` con `igd-next` 0.18 habrá que volver a aplicar el
primer cambio (o proponerlo a rust-libp2p) antes de quitar la copia.

Límite conocido, que ya tenía el original: si desaparece una de las direcciones
en las que se escucha (por ejemplo, se apaga el adaptador virtual), se retira la
redirección de ese puerto aunque la LAN siga escuchando.

## Pruebas

`crates/iamule-net/tests/upnp.rs`, sin router:

- Router falso en loopback con solo `WANPPPConnection`. Con `igd-next` 0.17.1
  falla (la cabecera dice `WANIPConnection`); con 0.18 pasa.
- La dirección interna es la que llega al router. Falla si se devuelve la de
  escucha; pasa con el arreglo.
- Solo hay un `igd-next` en `Cargo.lock`, para que la prueba cubra el que usa
  `libp2p-upnp`.

## Después: «UPnP: no router answered» (mismo día)

La sospecha era un cambio en `search_gateway` de `igd-next` 0.18. **Descartada**:
contra el router, en el mismo momento y desde el mismo ejecutable,

| Búsqueda | Resultado |
|---|---|
| 0.17.1, socket en `0.0.0.0` | sin respuesta en 10 s |
| 0.18.0, socket en `0.0.0.0` | sin respuesta en 10 s |
| 0.18.0, socket en 192.168.1.53 | router encontrado en menos de 100 ms |

El `iamule.exe` 0.12.2 ya publicado (0.17.1 sin parche) falló igual.

**Causa:** la búsqueda (multicast SSDP a 239.255.255.250) sale por la interfaz que
Windows elige para multicast, que en este PC era la de WSL (172.27.80.1), aunque
su métrica sea peor que la de la Wi-Fi. Depende del estado de los adaptadores, no
de la compilación; eso explica que unas veces funcionara y otras no.

**Arreglo** (tercer cambio de `vendor/libp2p-upnp`): se busca primero desde la
dirección de la ruta por defecto (si es IPv4 privada) y, si no contesta nadie,
desde `0.0.0.0` como antes. Si no hay router, el aviso tarda ahora 20 s en vez de
10 s.

Pruebas: `cargo test --release -p libp2p-upnp` (la copia no es miembro del
espacio de trabajo y `cargo test` a secas no las ejecuta).

**Verificado en el router:** con el nodo arreglado y sin `--port`, 4664 TCP y UDP
quedan hacia 192.168.1.53 (`GetSpecificPortMappingEntry`). El registro del nodo
sigue nombrando las direcciones virtuales («successfully mapped … 172.27.80.1»)
porque muestra la dirección de escucha, no la que recibe el router. Las
redirecciones de prueba se borraron.
