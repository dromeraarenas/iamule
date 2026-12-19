# IAMule escritorio: app nativa con Slint — diseño

Fecha: 2026-12-04. Estado: pendiente de aprobación del usuario (revisión de constructor hecha). Maquetas: lienzo
«IAMule escritorio — enfoques de interfaz» (claude.ai, privado del usuario):
pantallas *A · Slint oscuro*, *Inicio* y *Ajustes*.

## Intención y porqué

IAMule necesita una **app de escritorio de verdad** (ventana propia, icono,
bandeja) para Windows, Linux y macOS, igual para **todo el que esté en la red**,
como aMule: todos ven la misma interfaz y todos los datos. El panel web actual
(`iamule ui --open`, una página en el navegador) se percibe como «cosa web
cutre». La referencia de aspecto es LM Studio / Orca (orca.dev): oscuro,
moderno, con chats y agentes en la pantalla principal.

Éxito: alguien instala IAMule, abre la app, ve la red y los modelos, chatea, y
conecta sus agentes (OpenCode, VS Code…) a los modelos de la red sin tocar la
terminal ni un navegador.

## Objetivos

1. App de escritorio con **Slint**, tema **oscuro por defecto**, conmutable a
   claro o al del sistema en Ajustes.
2. **Barra lateral izquierda de iconos** (como la maqueta *A · Slint oscuro*):
   Inicio, Red, Modelos en la red, Descargas, Créditos y, abajo, Ajustes.
3. **Inicio estilo Orca**: segunda columna con *Chats* (conversaciones con
   IAMule) y *Agentes conectados* (cada uno con estado: trabajando N min, en
   cola, sin uso; modelo; tiempo). Centro: el chat con selector
   «Modelo: Auto ▾» que muestra el modelo que se está usando de verdad, y uso de
   contexto. Pie de la columna: **un único interruptor «Conectar a internet»**
   (apagado = solo nodos locales) y el resumen del nodo (pares, créditos, GPU).
4. **Modelos en la red**: lista de modelos que hay en toda la red con nodos,
   capas cubiertas (barra), estado (listo / cargando / faltan capas) y
   velocidad; al abrir uno, mapa de capas con qué nodo sirve cada tramo y quién
   lo está cargando; votos de la escalera (memoria ofrecida y para qué modelo).
5. **Red**: pares conectados (hardware, tramo que sirven, latencia, directa o
   por relé), tráfico, créditos.
6. **Agentes**: cada agente tiene **su propia clave**; la app sabe quién pide
   qué, permite quitar el acceso a uno sin tocar a los demás, guarda la
   actividad (hora, modelo usado, tokens, velocidad, nodos) y deja elegir su
   modelo: **Auto** o **fijo**. Lo que llega sin clave aparece como
   «desconocida» (con el tipo deducido del User-Agent) y un botón para añadirla.
   Conexión visible y copiable: dirección OpenAI-compatible, clave, nombre de
   modelo `iamule/auto`; «Copiar configuración» para OpenCode, Continue y
   genérico; «Configurar OpenCode por mí» escribe su fichero de configuración,
   con confirmación.
7. **Auto por petición** (como el Auto de Cursor): para cada petición, elegir
   entre los modelos **listos** en la red (todas sus capas cubiertas) el que más
   conviene: contexto largo, herramientas o código (un agente trabajando) → el
   más capaz; autocompletado o pregunta corta → el más rápido; si el elegido
   está saturado → el siguiente listo, en vez de esperar en cola. La respuesta
   dice qué modelo atendió (campo `model` de OpenAI y cabecera
   `x-iamule-model`), y la app lo muestra.
   **Alcance decidido por el usuario: (a) ahora** — elige solo entre los
   modelos que la red tenga completos a la vez, sin tocar escalera ni motor
   (hoy casi siempre es uno; el enrutador queda listo para cuando haya más).
   **(b) después**, como issue aparte al final: que la escalera mantenga dos
   modelos a la vez (uno capaz y uno rápido), medido antes de fusionar.
8. **Ajustes**: «Conectar a internet» (el mismo interruptor), «Compartir mi GPU
   y memoria» (apagado = el nodo se une sin servir, como `iamule join`),
   «Seguir en la bandeja al cerrar», tema, carpeta de modelos.

## No objetivos

- No se toca el motor de inferencia ni el reparto de capas.
- No se borra el panel web `iamule ui`: sigue para quien lo use sin escritorio.
- No se muestra el **contenido** de las conversaciones de agentes externos,
  solo su actividad (privacidad y tamaño).
- Sin cuentas ni login: todo es local a la máquina.
- Sin apps móviles.

## Anti-objetivos (fallaría aunque funcionara)

- Que parezca una web metida en una ventana (Tauri/Electron, webview).
- Que el modo Internet se active sin que el usuario lo confirme.
- Que la app mate un `iamule.exe` que no ha arrancado ella (nunca por nombre,
  solo por PID, como hace hoy el panel).
- Que una persona normal tenga que abrir la terminal para usarla.

## Lo que ya existe (en `main`, tras la #59)

- `iamule ui` (`crates/iamule/src/ui.rs`): panel en 127.0.0.1:4666 que arranca y
  para **dos hijos** (nodo y API) por PID; guarda el modo en
  `iamule-ui-mode.txt`. Modo `Local` (= `--no-internet`: mDNS/LAN, sin DHT
  pública, UPnP ni relés) por defecto; pasar a `Internet` exige confirmación y
  se vuelve a pedir en cada sesión. Elección de modelo (`iamule-ui-model.txt`,
  vacío = seguir a la red, es decir, Auto de la escalera) y del borrador.
- API en 127.0.0.1:4667 (`api.rs`): `/v1/models`, `/v1/chat/completions`
  (OpenAI, con streaming) y `/api/status`, `/api/models`, `/api/model`,
  `/api/download`, compartidas por panel y terminal (decisión de la #48).
- `ui_status::Status`: modelo elegido y escalera, nodos (local y pares, RAM,
  GPU, cachés, capas), modelos y piezas, descargas, contribución, créditos,
  clientes, carpeta de modelos.
- `clients.rs`: la API anota cada cliente (tipo por User-Agent: IAMule,
  OpenCode, VS Code, otro; IP; última vez) en un fichero junto a la identidad;
  se olvida a los 5 min.
- Escalera (`ladder.rs`): la red sirve **el escalón más capaz que cabe** en la
  memoria ofrecida; un nodo que llega se une al modelo que sirven más nodos.
- Holdings de cada par (`iamule-net/src/holdings.rs`): modelo, tramos de capas y
  expertos, lo que está cargando, µs por capa, memoria y RAM ofrecidas.

## Enfoques considerados

| Enfoque | A favor | En contra |
|---|---|---|
| **Slint** (elegido) | Todo Rust, un binario, igual en los 3 SO; estilos Fluent/Cupertino o propio; tablas y pestañas; tema oscuro/claro desde el mismo código | Controles que imitan, no los del SO; licencia royalty-free pide atribución («Acerca de» con `AboutSlint`); bandeja con otra crate |
| wxWidgets (wxDragon) | Controles reales de cada SO, aspecto aMule/Orca | Enlaces Rust jóvenes, C++/CMake en 3 SO, complica instalador y compilación; aspecto anticuado (el usuario lo vio en maqueta y eligió Slint) |
| Tauri/Electron | Rápido de hacer, parecido a LM Studio | Es web en una ventana: el usuario lo descarta |
| egui / iced | Rust puro | egui parece herramienta de juego; iced flojo en tablas |

El usuario eligió **Slint, oscuro por defecto y conmutable**.

## Decisiones tomadas

- **Usuario:** Slint; oscuro por defecto con cambio a claro/sistema; barra
  lateral de iconos; Inicio con chats y agentes tipo Orca; un solo interruptor
  «Conectar a internet» (apagado = solo nodos locales) en Inicio y en Ajustes;
  pantalla «Modelos en la red» con lo que hay cargado en toda la red; una sola
  interfaz para todos; Auto que detecte el modelo que más conviene; orden de
  trabajo de abajo.
- **Mías (corregibles):**
  - La app es un **binario aparte**, `iamule-app` (crate `crates/iamule-desktop`),
    con `windows_subsystem = "windows"` para que no salga consola. Arranca y
    para los mismos dos hijos que el panel (`iamule serve|join` y `iamule api`)
    por PID y habla con la API por HTTP en 127.0.0.1:4667. La lógica de hijos,
    modo y modelo elegido que hoy vive en `ui.rs` se **saca a un módulo
    compartido** para que panel web y app no la dupliquen.
  - Con «Conectar a internet» encendido los nodos locales siguen entrando
    (Internet incluye la LAN, como hoy). Cambiar el interruptor reinicia los
    hijos con el modo nuevo; la confirmación de Internet por sesión se mantiene.
  - «Compartir mi GPU y memoria» apagado = hijo `iamule join` en vez de `serve`.
  - «Seguir en la bandeja al cerrar» **encendido por defecto**, como aMule.
  - Claves de agente: `Authorization: Bearer iam-<nombre>-<aleatorio>`; la API
    sigue solo en loopback; sin clave se atiende igual (compatibilidad) y se
    muestra como desconocida. Si el agente tiene un modelo **fijo** en la app,
    ese manda sobre el `model` de la petición.
  - Actividad de agentes en un fichero junto a la identidad, como
    `clients.rs`, con las últimas 500 peticiones.
  - «Todos ven todos los datos» se refiere a la **red** (pares, modelos,
    holdings). Agentes, su actividad y los chats son **solo de esta máquina**:
    no se difunden por la red.
  - Quitar el acceso a un agente: su clave pasa a revocada y la API responde
    **401** a claves revocadas o desconocidas. Sin clave se sigue atendiendo
    (loopback, compatibilidad), salvo que en Ajustes se encienda «Solo agentes
    con clave» (apagado por defecto); entonces sin clave también es 401.
  - Agente con modelo fijo que la red no sirve: se atiende con Auto y la
    actividad lo marca («pedido X, no disponible: atendido por Y»).
  - «Saturado» es una señal **local** de esta API: peticiones en curso por
    modelo y tiempo hasta el primer token. Sin cambios en el protocolo.
  - Procesos ya arrancados fuera de la app: hijos de la app y del panel web
    comparten un fichero de PIDs junto a la identidad. Si hay un nodo o API que
    no es de la app ni del panel (p. ej. `iamule serve` en una terminal), la app
    **se engancha en modo lectura**: muestra el estado y deshabilita los
    interruptores de internet y compartir, con un aviso. Panel web y app pueden
    estar abiertos a la vez y gobiernan los mismos hijos.
  - Con «Seguir en la bandeja» encendido, cerrar la ventana deja todo vivo;
    «Salir» (menú de la bandeja o de la app) para los hijos, como aMule. Con la
    bandeja apagada, cerrar la ventana es «Salir». Arrancar con el sistema queda
    fuera de esta versión.

## Orden de trabajo (una issue cada uno)

1. **App Slint base:** ventana, barra lateral, tema oscuro/claro/sistema,
   bandeja, Acerca de, arranque/parada de hijos (módulo compartido con `ui.rs`),
   pantallas **Red** y **Modelos en la red** sobre `/api/status` (ampliando
   `Status` con lo que falte de los holdings de los pares). Entra en el zip y en
   el instalador (#48).
2. **Agentes:** claves por agente, registro de actividad, detección de los sin
   clave, modelo por agente (Auto/fijo), copiar configuración y configurar
   OpenCode. Endpoints nuevos bajo `/api/agents…`.
3. **Inicio:** chats (con historial local) y agentes, selector de modelo,
   interruptor de internet y resumen del nodo.
4. **Auto por petición:** el enrutador y la cabecera `x-iamule-model`.
5. **Ajustes:** interruptores sobre los modos existentes (Local/Internet,
   serve/join, bandeja, «Solo agentes con clave») y carpeta de modelos.
6. **Escalera con dos modelos (b):** la red mantiene a la vez un modelo capaz y
   uno rápido para que el Auto reparta de verdad. Cambia `ladder.rs`; se mide
   el coste en memoria y velocidad del modelo grande antes de fusionar. Va la
   última y no bloquea las demás.

## Restricciones

- Rust 2024, licencia del proyecto Apache-2.0; Slint con su licencia
  royalty-free (atribución en «Acerca de»).
- Puertos actuales: panel 4666, API 4667, ambos solo loopback.
- Reglas de calidad de `CLAUDE.md`: `cargo test --release -- --skip
  models::tests`, `cargo clippy --all-targets --release` sin avisos,
  `cargo fmt --check`, y `/simplify` + revisión al terminar.
- Aquí solo se compila y prueba en Windows; Linux y macOS deben compilar,
  pero aquí no se pueden verificar.
- Nunca matar procesos por nombre; solo por PID de los hijos propios.
- Las decisiones de este documento se copian al cuerpo de cada issue
  y a su plan, o no se respetan.

## Lo que queda al constructor

- Versión exacta de Slint (última 1.x estable), estilo base (Fluent oscuro
  personalizado o estilo propio) y la crate de bandeja (`tray-icon` o la que
  Slint integre mejor).
- Cada cuánto consulta la app `/api/status` y cómo se refresca sin parpadeos.
- Formato de los ficheros de actividad y de claves.
- Heurística concreta de «petición ligera / pesada» del Auto, siempre que
  cumpla el objetivo 7 y se pueda probar sin modelos reales.
- Cómo se prueba la interfaz (backend de pruebas de Slint y lógica en Rust
  separada de la vista).
