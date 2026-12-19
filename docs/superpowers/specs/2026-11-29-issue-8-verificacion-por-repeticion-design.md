# Verificación por repetición (issue #8)

## Contexto

Un nodo puede devolver activaciones incorrectas sin violar el protocolo de cable. Esta verificación detecta discrepancias obvias recomputando una muestra en otro nodo.

## Decisión

- Sin cambios de protocolo ni de versión: no se toca `/iamule/stage/0.3.0` ni `NETWORK_VERSION` (`0.11.0`). No hay cabeceras nuevas.
- Al abrir una conversación se elige al azar un hop y un verificador entre nodos que anuncian el mismo modelo y capas, conectados, no enfriados y con `RTT ≤ RTT del hop + 20 ms`. La elección se hace una vez por conversación y se aplica mientras la auditoría siga activa, no en un único `check`. Si no hay verificador, no hay auditoría.
- El hop se identifica por su posición en la cadena, no solo por su `PeerId`: un nodo visitado dos veces (tronco y parada detached) se audita en una sola visita, la que tiene verificador. Un hop sin RTT medido también entra, con el RTT que la cadena le supone (`UNKNOWN_RTT`).
- El verificador recibe en paralelo, en su propia sesión, las mismas peticiones del hop (`layers`, `offset`, `until`, `hidden`), con `visit = 0` porque tiene esas capas como tronco.
- Se comparan los `Vec<f32>` de las `Activations` en CPU, sin tensores: misma forma, todos los valores finitos y `gap < 0.12`, donde `gap` es la mayor diferencia absoluta dividida por el mayor valor absoluto de ambos lados (no la escala de `iamule_model::testing::relative_gap`, que solo mira un lado).
- Un fallo del hop se devuelve en cuanto llega, sin esperar al verificador.
- Si coinciden, se usa la respuesta del hop. Si discrepan, la primera vez se registra `warn!` con ambos `PeerId` y se enfría el hop sospechoso con `Cooling::FOR` (60 s); en esa y en las siguientes llamadas de la conversación se usa la respuesta del verificador, sin repetir aviso ni prorrogar el enfriamiento.
- Cualquier error del verificador (de red, `CACHE_LOST`, `no-room-*`, respuesta malformada) apaga la auditoría de esa conversación sin penalizar a nadie.
- `Replaying::rebuild` descarta la auditoría porque la cadena cambia.
- `IAMULE_AUDIT=0` desactiva la auditoría por completo: cero llamadas extra.

## Coste estimado

| Coste | Cifra |
| --- | ---: |
| Cómputo | Un hop extra por conversación: ~1/n_hops (4B en 6 saltos ≈17 %). |
| Red | 10 KB ida+vuelta/token (2560 f32); 5,2 MB por lado en un prefill de 512. |
| Latencia | `max(sospechoso, verificador)`: en paralelo, no suma. |
| RAM | Una sesión KV extra en el verificador, admitida con el `until` real. |

## Riesgo residual

Un verificador puede acusar en falso. Además, ante una discrepancia su respuesta sustituye a la del hop, así que un verificador mentiroso inyecta activaciones y no solo acusa. El umbral es sobre el máximo de ambos lados: alterar un f32 en menos del 12 % del valor mayor no se detecta. Esta capa es una muestra barata de detección; M3/reputación ponderará evidencia acumulada antes de tomar decisiones más fuertes.
