# Panel de estado y conexiones (issue #17)

Documento del panel local `iamule ui` recuperado en `d8344a7` y ajustado en esta entrega.

## Arranque

```powershell
.\target\release\iamule.exe --identity <tmp.key> ui
```

- Panel: `http://127.0.0.1:4666` (loopback obligatorio; otra dirección se rechaza con error claro antes de escuchar).
- API arrancada por el panel: `http://127.0.0.1:4667/v1`, con la misma identidad.
- El panel no arranca nada al abrirse. **Start** crea nodo+API; **Stop** cierra solo esos dos PID. Nunca se usa `taskkill /IM`.

## Modo de red

- **Local** (por defecto): pasa `--no-internet` al nodo y a la API. mDNS/LAN sí; sin DHT pública, UPnP ni relays.
- **Internet**: requiere confirmación explícita al cambiar desde Local, se guarda en `iamule-ui-mode.txt` junto a la identidad y es reversible.
- Cada sesión vuelve a pedir confirmación antes del primer arranque cuando el modo guardado es Internet. Volver a Local y regresar a Internet también exige confirmación.
- Si el cambio de modo ocurre con procesos en marcha, el panel los para y los rearranca con el modo nuevo.

## Contrato UI

Rutas servidas en loopback por el panel:

- `GET /` — página HTML.
- `GET /ui/status` — estado para sondeo.
- `POST /ui/mode` — cambia modo. Cuerpo: `{ "mode": "local"|"internet", "confirm": bool }`.
- `POST /ui/node` — arranca/para. Cuerpo: `{ "action": "start"|"stop", "confirm": bool }`.

Las rutas `POST` exigen que la cabecera `Origin` sea exactamente el origen del panel y que `x-iamule-local` lleve el token local de la instalación (`local.token` en la carpeta de configuración; el panel lo pone en la página que sirve, en `<meta name="iamule-local">`). Un origen distinto, o sin el token, devuelve `403`.

Respuesta de estado (`/ui/status` y respuestas de `POST`):

- `mode`: `local` o `internet`.
- `confirmation_pending`: falta confirmar Internet en esta sesión.
- `running`: hay nodo+API arrancados por el panel.
- `api`: URL base de la API.
- `node`: contenido de `identity.status.json` del nodo, o `null` si no hay estado fresco.
- `clients`: clientes OpenAI recientes desde `identity.clients`.

Campos de `node`: `updated`, `panel` (PID del panel que arrancó el nodo, o `null`), `node`, `reach`, `public_dht` (`connected`, `found`), `relays`, `model`, `network`, `serving`, `caches`, `peers[]`. Por par: `id`, `addrs`, `link` (`direct`, `hole-punched`, `relay-only`), `rtt` en ms o `null`, `holdings`.

No se exponen secretos, claves ni rutas personales. El panel no se acopla a `/api/status` de #16: su fuente son `identity.status.json` y `identity.clients`.

## Persistencia y atomicidad

- `identity.status.json` se escribe con temporal + `rename`; un lector nunca ve JSON a medias. `peers::read_status_json` rechaza estados más antiguos que 45 s como nodo parado.
- `POST /ui/node` con `start` (y el rearranque al cambiar de modo) responde 409 si hay un estado fresco cuyo `panel` no es el PID de este panel.
- `identity.clients` usa escritura atómica y descarta clientes sin actividad en 5 minutos.
- El modo se guarda en `iamule-ui-mode.txt`; contenido desconocido vuelve a `local`.

## Prueba manual

Sin tocar nodos ajenos. Si hay un nodo del usuario abierto, no pulsar **Start**.

1. `cargo build --release`
2. `target\release\iamule.exe --identity <tmp.key> ui`
3. Abrir `http://127.0.0.1:4666`.
4. Comprobar radios Local/Internet, diálogo de confirmación al pasar a Internet, y tablas de red/clientes.
5. Cerrar con Ctrl+C en el panel.

Los tests con modelos reales, si se ejecutaran, van siempre con `-- --ignored --test-threads=1`.
