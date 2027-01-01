<p align="center">
  <img src="assets/icon/png/iamule-128.png" width="112" height="112" alt="IAMule">
</p>

<h1 align="center">IAMule</h1>

<p align="center">
  <b>Ejecuta grandes LLM de pesos abiertos entre todos, de igual a igual, por internet.</b><br>
  Tu ordenador se une a una red que sirve modelos que no caben en ninguna máquina sola.
</p>

<p align="center">
  <a href="https://github.com/dromeraarenas/iamule/releases/latest"><img alt="Última versión" src="https://img.shields.io/github/v/release/dromeraarenas/iamule?include_prereleases&sort=semver"></a>
  <a href="https://github.com/dromeraarenas/iamule/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/dromeraarenas/iamule/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Licencia: AGPL-3.0-only" src="https://img.shields.io/badge/license-AGPL--3.0--only-blue"></a>
  <img alt="Plataformas" src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-informational">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Español</b>
</p>

<p align="center">
  <a href="#descargar-e-instalar">Descargar</a> ·
  <a href="#primeros-pasos">Primeros pasos</a> ·
  <a href="#úsalo-desde-tu-editor-o-tu-agente">Editores y agentes</a> ·
  <a href="#compilar-desde-el-código">Compilar</a> ·
  <a href="docs/design.md">Guía técnica</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/app-light.png">
    <img src="docs/img/app-dark.png" width="760" alt="La app de escritorio de IAMule">
  </picture>
</p>

## Por qué IAMule

- 🌍 **Modelos más grandes que tu PC.** Las capas y los expertos de un modelo se reparten entre muchos ordenadores; cada uno descarga y guarda solo su parte.
- ⚡ **Pensado para la latencia de internet.** La decodificación especulativa y las cadenas elegidas por latencia ocultan los viajes de ida y vuelta entre nodos.
- 🪜 **El mejor modelo que la red se puede permitir.** Los nodos eligen juntos el modelo más capaz que pueden ejecutar (de Qwen3.6-35B-A3B a Qwen3-4B, todos con formato de herramientas para agentes) y suben de nivel a medida que se unen más.
- 🖥️ **Cualquier hardware.** GPU NVIDIA con CUDA, otras GPU con Vulkan o la CPU, elegido automáticamente.
- 🔌 **API compatible con OpenAI.** Conecta OpenCode, VS Code/Continue, Open WebUI o tus propios agentes.
- 🔒 **Sabes quién puede leer tus chats.** Se guardan en tu ordenador, pero los ordenadores que responden pueden leerlos: no escribas contraseñas ni datos privados. Solo se descargan modelos si lo permites: la app lo trae marcado de inicio al conectar por Internet, y puedes quitarlo. La búsqueda web del chat (encendida de inicio con Internet, y puedes quitarla) envía solo sus búsquedas al buscador que elijas.

> **Estado: temprano.** Los nodos se conectan, reparten los modelos y generan entre varios, pero todavía no hay una red pública grande: habrá pocos nodos. Se agradecen comentarios e issues.

## Descargar e instalar

Descarga la última versión desde **[GitHub Releases](https://github.com/dromeraarenas/iamule/releases/latest)**. Cada archivo trae el nodo de línea de comandos (`iamule`), la app de escritorio (`iamule-app`) y un instalador. La instalación es por usuario, no necesita permisos de administrador y no descarga nada más: los modelos se bajan después, y solo si aceptas.

| Sistema | Descarga | Instalación |
|---|---|---|
| **Windows** x64 | `iamule-<versión>-windows-x64-setup.exe` | Haz doble clic: *Siguiente, Siguiente*, eligiendo las carpetas del programa y de los modelos. La app queda en el menú Inicio como *IAMule*. O bien baja `iamule-<versión>-windows-x64.zip`, descomprímelo y haz doble clic en `install.cmd` dentro de la carpeta **ya extraída** (no funciona desde dentro del zip). |
| **Linux** x86-64 | `iamule-<versión>-linux-x86_64.tar.gz` | `mkdir iamule && tar xzf iamule-*-linux-x86_64.tar.gz -C iamule && cd iamule && sh install.sh`. Un asistente en la terminal pregunta las carpetas; después abre una terminal nueva. La app queda en tu menú como *IAMule*. |
| **macOS** Apple Silicon *(experimental)* | `IAMule-<versión>-macos-arm64.dmg` | Abre el `.dmg` y arrastra *IAMule* a Aplicaciones. La app no está notarizada: si macOS no la abre, clic derecho y *Abrir*. |
| **Linux** ARM64 *(experimental)* | `iamule-<versión>-linux-aarch64.tar.gz` | Igual que Linux x86-64. |
| **Windows** ARM64 *(experimental)* | `iamule-<versión>-windows-arm64.zip` | Igual que Windows x64 (solo CPU; `…-windows-arm64-setup.exe` o el zip). |

Los archivos *experimentales* se compilan automáticamente pero aún no se han probado en un equipo real: se agradecen los informes. Comprueba cada descarga con `SHA256SUMS` de la misma versión. En Windows la versión usa una GPU NVIDIA (CUDA) u otra GPU (Vulkan) si la encuentra, y la CPU si no; no hay que configurar nada.

**Arranque con el sistema.** Una vez instalado, IAMule arranca al iniciar sesión, en segundo plano (con su icono en la bandeja), salvo que digas que no en el instalador (`-NoAutostart` en `install.ps1`, `--no-autostart` en `install.sh`). Para quitarlo: en Windows, *Administrador de tareas → Aplicaciones de arranque → IAMule → Deshabilitar*; en Linux, borra `~/.config/autostart/iamule.desktop`; en macOS, borra `~/Library/LaunchAgents/org.iamule.app.plist`. Las actualizaciones no lo vuelven a activar.

**Los instaladores.** `setup.exe` instala para tu usuario sin administrador; lo único que lo pide es su casilla marcada *Permitir que otros nodos se conecten*, que crea una regla en el cortafuegos de Windows para IAMule (si la deniegas, IAMule se instala igual). No está firmado, así que Windows avisará de «editor desconocido». Si lo ejecutas sobre una instalación, la actualiza donde está y solo ofrece las casillas (cortafuegos, arranque con Windows) que aún no estén decididas. Desinstalar solo quita lo que IAMule puso en sus carpetas. El asistente de la terminal (`install.cmd` del zip, `sh install.sh`) pregunta lo mismo y solo aparece cuando lo ejecutas tú en una terminal y sin opciones; desde un script, o en Linux con `--models-dir CARPETA` / `--install-dir CARPETA`, no pregunta nada.

**Desinstalar:** en Windows, *Configuración → Aplicaciones → Aplicaciones instaladas → IAMule*; en Linux, `sh uninstall.sh` en la carpeta de instalación. Tus modelos y tu configuración se conservan salvo que añadas `-PurgeModels` / `--purge-models`.

## Primeros pasos

1. **Abre la app** (*IAMule* en tu menú, o `iamule-app`). Arranca un nodo en este equipo, se une a la red y muestra el chat, la red, los modelos y las descargas. La app habla inglés y español: arranca en el idioma del sistema, y *Ajustes → General → Idioma* lo cambia al momento (y lo recuerda). El botón ⚙ *Ajustes* está abajo de la barra lateral; el tema y el idioma se eligen ahí.

   La primera vez pregunta cómo conectar antes de arrancar nada: **Internet** (nodos de todo el mundo; verán tu dirección IP y la app intenta abrir un puerto en el router) o **Solo local** (tu red). Una casilla deja que el nodo descargue por su cuenta el modelo que recomiende la red y lo comparta (hasta unos 20 GB, según el PC y la red, sin pasar del 70 % del espacio libre en disco). Más adelante, antes de pasar a un modelo mayor, la app pregunta. Viene marcada de inicio para **Internet**; con **Solo local** no se descarga nada salvo que la marques tú. Se quita cuando quieras en *Ajustes → Modelos → Descargar trozos de modelos*.
2. **Chatea.** Escribe en el cuadro del chat. La respuesta la calcula la red: la conversación se guarda en este ordenador, y quien responda puede leerla (mira [Privacidad y seguridad](#privacidad-y-seguridad)). *Ajustes → Privacidad → Buscar en internet desde el chat* (**encendido de inicio con Internet**; con Solo local, solo si lo enciendes tú) deja que el modelo consulte algo: la app busca en DuckDuckGo (o en tu propia instancia SearXNG, que se indica en la misma página), le da al modelo unos pocos resultados recortados y la respuesta cita sus fuentes bajo una fila plegable *Buscado: …*. El buscador recibe solo las búsquedas, no el resto del chat. Quien responde recibe el chat entero, con los resultados de la búsqueda. Medido con Qwen3-4B (el fondo de la escalera): pidió la búsqueda en 4 de 4 preguntas de actualidad y citó las fuentes siempre, y no buscó en una pregunta corriente; Qwen3-14B y GLM-4.7-Flash aún no están medidos. Un modelo pequeño puede citar mal una fuente: comprueba el enlace.

   **Ficheros.** El clip bajo el cuadro del chat adjunta ficheros de texto y código (UTF-8, hasta 4 MB cada uno) y PDF (hasta 32 MB, con un máximo de 4 MB de texto; de un PDF con texto solo se lee el texto, sin las fotos que lleve; las páginas sin texto propio, como las de un escaneo, se leen en tu PC con un reconocedor de texto (PP-OCRv6; la primera vez baja unos 6 MB) y van como texto, que puede tener erratas, así que también le sirven a un modelo que no entienda imágenes; si el modelo las entiende, una página con poco texto o que es sobre todo foto o gráfico va además como imagen, las que quepan entre las 8 imágenes de una pregunta, y si no se puede cargar el reconocedor, las páginas van solo como imágenes; uno que pide contraseña se rechaza); van con tu pregunta y viajan con la conversación, y su texto se guarda con el chat en tu disco. También puedes arrastrar ficheros desde el explorador y soltarlos sobre la ventana con el chat en pantalla: se adjuntan al chat abierto con los mismos límites, y una carpeta se rechaza con un aviso. En Linux solo funciona con X11; en una sesión Wayland soltar ficheros no hace nada, así que usa el clip. También adjunta imágenes (PNG, JPEG, WebP), audio (WAV, MP3, M4A, OGG, Opus) y vídeo (MP4, MOV). El audio, y el sonido de un vídeo, se pasa a texto en tu PC (la primera vez baja lo necesario, alrededor de 1 GB); el sonido no sale nunca de tu PC, solo su texto. Las imágenes y los fotogramas de vídeo son experimentales, de momento solo en Windows x64 y solo con un modelo que entienda imágenes, y los recibe el ordenador que coordina la respuesta; con un modelo que no las entiende, de un vídeo va solo el sonido. Cada bloque de código de una respuesta se puede guardar en un fichero, y la respuesta entera como Markdown o como PDF (con los tipos de letra de tu PC; las negritas y los enlaces salen como texto normal, y los caracteres que tus tipos de letra no tengan, como los emoji, no se ven); los bloques HTML y SVG se pueden además abrir en el navegador, dentro de un marco cerrado que no carga nada de internet y que no ejecuta los scripts de la página. Un fichero guardado es exactamente lo que escribió el modelo, sin esa protección: revísalo antes de abrirlo. Una respuesta en la que el modelo empieza a repetir lo mismo una y otra vez se corta ahí, con un aviso que lo dice.
3. **Compartir o no.** En *Ajustes*, *Compartir mi GPU y memoria* decide si este equipo sirve modelos a los demás, y *Conectar a internet* si se une a la red pública o solo a los nodos de tu red local.
4. **Modelos más grandes.** La primera vez, el nodo toma el modelo que la red pueda permitirse. Más adelante, cuando la red podría con uno más capaz y las descargas están permitidas (ver arriba), la app pregunta antes (*La red puede usar …*: *Descargar* / *Ahora no*) y sigue sirviendo el actual hasta que respondas. Tras *Ahora no* vuelve a preguntar cuando se reinicie la app. La descarga usa como mucho el 70 % del espacio libre en disco, y las capas del modelo nuevo no se sirven hasta que terminan de descargarse. La bajada sigue siendo automática, igual que el paso a un modelo del que ya tienes piezas en disco. La línea de comandos y el panel web no preguntan. *Ajustes → Modelos → Descargar trozos de modelos* quita las descargas, y entonces el nodo sirve solo lo que ya hay en disco. Cada nodo responde por su cuenta, así que unos pueden subir mientras otros siguen en el modelo anterior.
5. **Memoria.** *Ajustes → Este PC* fija cuánto puede tomar el nodo: *RAM para IAMule* (30–90 %, 70 % por defecto) y *Memoria de la GPU para IAMule* (50–95 %, 90 % por defecto), cada una una parte de la memoria libre más la que IAMule ya usa. Al guardar se reinicia el nodo. Desde un terminal: `iamule serve --ram-share 60 --gpu-share 85`, o las variables `IAMULE_RAM_SHARE` / `IAMULE_GPU_SHARE`; ambas ganan al ajuste de la app, que se guarda en `memory-share.txt` en la carpeta de configuración (si la propia app arranca con una de esas variables, el ajuste que fija lo avisa).
6. **Modelos.** La primera vez que vaya a servir un modelo, IAMule dice cuánto descargaría y pregunta una vez. Los modelos se guardan en una carpeta que puedes ver y cambiar en *Ajustes → Modelos → Carpeta de modelos*.

Desde una terminal, el mismo nodo es `iamule`:

```bash
iamule                      # arranca un nodo (pregunta antes de descargar nada)
iamule status               # el modelo de la red, tus nodos vecinos y qué sirve cada uno (--verbose: todos los detalles)
iamule models               # los modelos de este PC (--all: todo el catálogo)
iamule ask "¿Por qué el cielo es azul?"
iamule --help               # todas las órdenes y opciones
```

### Úsalo desde tu editor o tu agente

IAMule habla la API de OpenAI. En la app, abre *Inicio → + Agente* para obtener una configuración lista (con su propia clave) para OpenCode, VS Code/Continue y otros clientes. Desde una terminal, `iamule api` sirve la misma API en `http://127.0.0.1:4665/v1`: usa cualquier clave y el modelo `auto`.

Todos los clientes necesitan los mismos tres valores:

| | La app | `iamule api` |
|---|---|---|
| URL base | `http://127.0.0.1:4667/v1` | `http://127.0.0.1:4665/v1` |
| Clave de API | la clave del agente (`iam-<nombre>-…`) | cualquier texto |
| Modelo | `auto` (o `iamule/auto`), o un id de modelo de `/v1/models` como `qwen3-4b` | lo mismo |

`auto` deja que la red elija el mejor modelo que puede ejecutar; un id fijo pide ese. A un agente creado en la app también se le puede dar un modelo fijo (*Modelo* en su página), que manda sobre lo que pida el cliente.

**Qué hace *+ Agente*.** Crea un agente con su propia clave: sus peticiones aparecen en su página, *Quitar acceso* revoca la clave (el agente sigue en la lista como «Sin acceso»), *Renombrar* cambia su nombre (la clave no cambia) y *Borrar* quita el agente y su clave de la lista, con confirmación, de modo que su nombre se puede volver a usar (sus peticiones pasadas siguen en los totales). La página del agente muestra la dirección, la clave y el modelo, y *Copiar configuración* los copia en tres formatos: *OpenCode* (el JSON de abajo), *Continue* (el YAML de abajo) y *Genérico* (los tres valores como texto). *Configurar OpenCode por mí* escribe el JSON de OpenCode en la configuración global de OpenCode (`$XDG_CONFIG_HOME/opencode/opencode.json`, si no `~/.config/opencode/opencode.json`): añade el proveedor `iamule` y conserva todo lo demás, hace de IAMule el modelo por defecto solo si no había ninguno, guarda una copia del fichero original como `opencode.json.iamule.bak` y no escribe nada si el fichero no es JSON simple (comentarios, o un `opencode.jsonc` al lado).

#### Clientes

| Cliente | Estado | Notas |
|---|---|---|
| `curl` / cualquier SDK de OpenAI | ✅ probado | Chat, streaming y `tools` |
| [OpenCode](https://opencode.ai) 2.6.6 | ✅ probado | Escribió `hola.py` y un `todo.html` que funciona con Qwen3-4B |
| VS Code + [Continue](https://continue.dev) | ✅ probado | El chat respondió con `auto` |
| [Orca](https://github.com/stablyai/orca) 1.4.0 | ✅ probado | Su OpenCode integrado lee el `opencode.json` del proyecto; escribió `todo2.html` |
| [Cline](https://cline.bot) / [Roo Code](https://roocode.com) | ⬜ sin probar | Receta de su documentación |
| Copilot Chat de VS Code | ⬜ sin probar | Receta de la documentación de VS Code |
| [Aider](https://aider.chat) | ⬜ sin probar | Receta de su documentación |
| [Open WebUI](https://openwebui.com) | ⬜ sin probar | Receta abajo |
| Google Antigravity (`agy`) | ❌ no es posible | Su app, su IDE y su CLI solo aceptan los modelos Gemini de Google, no un endpoint compatible con OpenAI |

**OpenCode.** Pon esto en `opencode.json` en la raíz del proyecto (afecta solo a ese proyecto) o deja que la app lo escriba en el fichero global. Es lo que da *Copiar configuración → OpenCode*:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "iamule": {
      "name": "IAMule",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:4667/v1", "apiKey": "iam-opencode-…" },
      "models": {
        "auto": { "name": "IAMule Auto", "limit": { "context": 32768, "output": 1024 } }
      }
    }
  },
  "model": "iamule/auto",
  "small_model": "iamule/auto"
}
```

Después, `opencode` (u `opencode run "…"`) en esa carpeta. Dos claves importan: `small_model` es el modelo con el que OpenCode pone título a los chats, y sin él OpenCode pide el modelo pequeño de sus otros proveedores (uno en la nube, que puede fallar con «quota exceeded»); `limit` evita que OpenCode pida 32k tokens de respuesta, cuya caché (unos 6 GB para Qwen3-4B) no cabe en una GPU de 8 GB. Otro modelo es una entrada más bajo `models` (por ejemplo `"qwen3-4b": { "name": "Qwen3 4B", "limit": { … } }`) e `iamule/qwen3-4b` en el selector de modelos de OpenCode. Si `opencode run` espera para siempre sin llegar a la API, su servicio en segundo plano se ha quedado colgado: ciérralo (o termina el proceso `opencode serve`) y vuelve a intentarlo.

<p align="center"><img src="docs/img/clients/opencode-todo.png" width="640" alt="OpenCode escribiendo todo.html con IAMule Auto"></p>

**VS Code + Continue.** En el `config.yaml` de Continue (icono del engranaje → *Open configuration*), añade el modelo bajo `models:`; un fichero nuevo necesita además `name: …`, `version: 1.0.0` y `schema: v1` al principio. Es lo que da *Copiar configuración → Continue*:

```yaml
models:
  - name: IAMule Auto
    provider: openai
    model: iamule/auto
    apiBase: http://127.0.0.1:4667/v1
    apiKey: iam-continue-…
    roles: [chat, edit, apply]
    capabilities: [tool_use]
    defaultCompletionOptions:
      contextLength: 32768
      maxTokens: 1024
```

`capabilities: [tool_use]` permite que el modo *Agent* de Continue ofrezca sus herramientas a un modelo que no conoce; `maxTokens` evita que Continue pida 4096 tokens de respuesta por defecto, cuya caché, sumada al prompt largo del modo *Agent*, no cabe en una GPU de 8 GB (el nodo responde `no-room-memory`).

<p align="center"><img src="docs/img/clients/continue.png" width="640" alt="Continue en VS Code respondiendo con IAMule Auto"></p>

**Orca.** [Orca](https://github.com/stablyai/orca) lleva OpenCode dentro (*OpenCode 2 Chat*): abre la carpeta del proyecto con el `opencode.json` de arriba y elige *IAMule / IAMule Auto* en la lista de modelos.

<p align="center"><img src="docs/img/clients/orca-models.png" width="640" alt="La lista de modelos de Orca con los modelos de IAMule"> <img src="docs/img/clients/orca-todo.png" width="640" alt="Orca escribiendo todo2.html con Qwen3 4B a través de IAMule"></p>

**Cline / Roo Code.** Ajustes → *API Provider*: **OpenAI Compatible**. *Base URL* `http://127.0.0.1:4667/v1`, *API Key* la clave del agente, *Model* `auto`; en *Model Configuration*, *Context Window* 32768 y *Max Output Tokens* 1024. Roo Code necesita llamadas a herramientas nativas, que la API tiene.

**Copilot Chat de VS Code.** Selector de modelos → *Manage Language Models* → *Add Models* → *Custom Endpoint*, tipo de API *Chat Completions*. En el `chatLanguageModels.json` que abre, da al modelo `"id": "auto"`, `"url": "http://127.0.0.1:4667/v1/chat/completions"`, `"toolCalling": true` (el modo agente oculta los modelos sin él), `"maxInputTokens": 32768` y `"maxOutputTokens": 1024`, y la clave del agente como `apiKey`. Los planes Business y Enterprise necesitan que un administrador permita modelos con clave propia; las sugerencias en el editor siguen usando las de GitHub.

**Aider.** `OPENAI_API_BASE=http://127.0.0.1:4667/v1`, `OPENAI_API_KEY=<la clave>`, y después `aider --model openai/auto`.

**Open WebUI.** *Admin Panel → Settings → Connections → OpenAI API*: URL `http://127.0.0.1:4667/v1` y la clave (o las variables `OPENAI_API_BASE_URL` y `OPENAI_API_KEY`). En Docker, `127.0.0.1` es el propio contenedor: usa `http://host.docker.internal:4667/v1`, o `--network=host` en Linux.

**Google Antigravity.** Hoy no es posible: la app de Antigravity solo acepta una clave de la API de Gemini contra el endpoint de Google, y la CLI `agy` solo Gemini o un endpoint compatible con Gemini (`GOOGLE_GEMINI_BASE_URL`), no la API de OpenAI.

#### Antes de que tu agente ejecute algo: IAMule te pregunta

La respuesta a tu agente puede calcularse en el ordenador de un desconocido, y el agente ejecuta lo que le pida. Por eso IAMule te pregunta antes de entregar a tu agente una orden que no reconoce como lectura. No puede saber si una respuesta es honrada: te enseña la orden y decides tú.

- **Qué pasa sin preguntar:** las llamadas a herramientas conocidas de lectura de ficheros, con una ruta relativa que no sube por encima de donde empieza el agente o un fichero de una carpeta que hayas permitido, la lista de tareas propia de OpenCode, y `skill`, `question`, `read_skill` y `request_rule`. En una ruta relativa no se comprueban los enlaces que ya existan en el proyecto. IAMule no sabe en qué carpeta está trabajando el agente. Buscar en el texto de los ficheros se pregunta, salvo el `grep` de OpenCode sobre un único fichero que exista. Se pregunta toda orden de terminal, también `ls` o `git status`, y además escribir y borrar fuera de una carpeta permitida, internet, las extensiones y todo lo desconocido. Los sitios habituales de secretos (`.env`, `.ssh`, claves…) se preguntan incluso dentro de una carpeta permitida, y también escribir lo que otros programas obedecen: ajustes e instrucciones de agentes y editores (`AGENTS.md`, `CLAUDE.md`…), `.github/`, `package.json` y similares. Esa lista no es completa. También se pregunta por un nombre que empiece o acabe en espacio o que lleve caracteres que no se ven.
- **Dónde pregunta:** con la app abierta (o en la bandeja), en una ventana pequeña y encima de las demás, con el agente y cada llamada que necesita permiso (las demás solo se cuentan): *Denegar*, *Permitir una vez* o, si el agente tiene clave y una misma carpeta las cubre todas, *Permitir siempre en esta carpeta*. Las llamadas demasiado largas para enseñarlas enteras se recortan: un cambio de fichero enseña su ruta, el principio y el final; una orden de terminal o una herramienta desconocida solo se puede entonces denegar. Sin la app, `iamule api` pregunta en su terminal si se ejecuta en primer plano en una terminal interactiva. Sin ninguna de las dos, o tras 3 minutos sin respuesta desde que se enseña (10 minutos en total si espera detrás de otras), se deniega y se le dice al agente.
- **Carpetas:** «siempre» deja que ese agente cree, modifique y elimine ficheros en la carpeta y sus subcarpetas, con las herramientas de ficheros que IAMule conoce, hasta que la quites en la página del agente. No se pueden dar discos enteros, tu carpeta personal ni las principales del sistema y de ajustes de programas. Otros programas (el editor, git, un servidor en marcha) pueden ejecutar lo escrito sin que IAMule pregunte. Las escrituras con ruta relativa se preguntan siempre, y eso incluye los cambios de ficheros de Continue. Un script o un servicio sin nadie a quien preguntar puede arrancar con `iamule api --allow-folder <CARPETA>` (repetible), para todos los agentes.
- **Apagarlo:** *Preguntar antes de órdenes peligrosas*, en la página del agente. IAMule deja entonces de revisar las órdenes de ese agente.
- **Límites:** solo ve las llamadas a herramientas, no a los agentes que aplican el texto de la respuesta. Si permites cambios en una carpeta y además permites ejecutar algo allí, como las pruebas, se ejecuta código que la respuesta puede haber escrito.

#### Herramientas y límites

También funcionan los agentes que llaman a herramientas (OpenCode y otros agentes de programación): la API acepta `tools` y `tool_choice` de OpenAI, escribe las herramientas en el formato de chat propio de cada modelo y devuelve las llamadas del modelo como `tool_calls` (en streaming o no). `tool_choice: "none"` deja fuera las herramientas; `"required"` fuerza una llamada: la respuesta empieza dentro del formato de llamada propio del modelo, así que vuelve como `tool_calls`; una función concreta (`{"type": "function", "function": {"name": "…"}}`) fija además cuál. Cualquiera de las dos sin `tools`, o con una función que no se ofrece, es un error 400. Una respuesta forzada cortada por `max_tokens` antes de acabar la llamada vuelve como texto. Agentes como OpenCode envían `auto` por defecto. Las llamadas a herramientas funcionan con los modelos Qwen3, Qwen3.5/3.6/3.8, Qwen4, GLM (4.5, 4.7, 5.3), Nemotron (3.5 Lightning, Cascade 3), SenseNova, Maxwell, Raon, Muse Glimmer y MiniCPM5 (con Muse Glimmer, `tool_choice: "required"` no puede forzar una llamada: su formato nombra la herramienta antes de llamar, así que solo se fuerza una función concreta); `auto` envía una petición con herramientas solo a uno de ellos. Gemma 4, Nemotron Bolt, gpt-oss, Hy3, Flint, Inkling y Nanbeige aún no admiten herramientas: una petición que nombre uno de ellos con `tools` recibe un error 400.

- **Modelos pequeños y herramientas.** El prompt de sistema de un agente de programación es largo (el de OpenCode, unos 6000 tokens). Con él, Qwen3-4B sigue peticiones cortas y concretas («crea todo.html con una lista de tareas en menos de 30 líneas») y llama a `write`, pero con peticiones abiertas («crea una app») a veces escribe el código como texto en el chat en vez de crear el fichero; `tool_choice: "required"` lo evita (10 de 10 peticiones cortas «crea una app» volvieron como llamada a `write`, frente a 0 de 10 con `auto`). Los modelos más grandes (Qwen3.5/3.6, GLM) deberían seguir mejor las herramientas; aún no se han medido con OpenCode.
- **Contexto y longitud de la respuesta.** La API no anuncia una longitud de contexto: indica al cliente 32768 tokens. Deja el límite de respuesta en unos 1024 tokens en una GPU de 8 GB, porque el nodo reserva caché para toda la respuesta; una conversación que ya no cabe recibe el error `context_length_exceeded` de OpenAI, que los agentes usan para acortarla.
- **Velocidad.** Medida con OpenCode en una RTX 3060 Ti con Qwen3-4B: 16,5 tokens/s, con el 97 % del prompt reutilizado de la caché entre turnos.

## Actualizaciones

La app busca versiones nuevas por sí sola: al arrancar, y como mucho una vez al día, pregunta a GitHub por la última versión publicada (`api.github.com`, sin cuenta ni token). **Al preguntar, GitHub ve tu dirección IP.** Apágalo en Ajustes → General → «Buscar actualizaciones» y la app no hace ninguna petición por sí sola; «Buscar ahora», al lado, sí pregunta cuando lo pulsas. Cuando encuentra una versión nueva, la app pregunta si actualizar (por su cuenta, una sola vez por versión; si dices que no, queda el icono). Un nodo de la red que anuncia una versión más nueva solo hace que la app pregunte antes a GitHub (como mucho una vez cada seis horas): nunca se descarga nada de otro nodo.

Cuando hay una versión nueva, Ajustes → General muestra **Actualizar a X.Y.Z**. Al confirmarlo, la app descarga el archivo de tu sistema con `SHA256SUMS` y `SHA256SUMS.sig`, solo de las versiones de este proyecto en GitHub, y comprueba que `SHA256SUMS.sig` es una firma válida de [minisign](https://jedisct1.github.io/minisign/) (SLH-DSA, poscuántica) hecha con la clave de las versiones que lleva la app para esa misma versión, y que el SHA-256 del archivo es el de la lista. Si algo no coincide, no instala nada y dice por qué. Si todo cuadra, detiene el nodo, se cierra, ejecuta el instalador en modo actualización (solo sustituye el programa: tus modelos y tus ajustes se quedan) y se vuelve a abrir; si la instalación falla, se queda la versión actual. En macOS la actualización instala como lo hace `install.sh`, no dentro de un `IAMule.app` copiado del `.dmg`.

Desde un terminal, `iamule update` hace lo mismo, e `iamule update --check` solo dice si hay una versión nueva. Las versiones van firmadas a partir de la 0.12.0. Para comprobar una descarga a mano:

```bash
minisign -Vm SHA256SUMS -x SHA256SUMS.sig -P U0w6RS5NoyB1L/SjXdXMAt2ti49P7QhkSYtxm5b5Tmk3y2cXYd5neitQ
sha256sum -c SHA256SUMS --ignore-missing
```

## Privacidad y seguridad

- **Quién ve qué.** Quien calcula tu pregunta puede leerla. La pregunta va, con el contenido de los ficheros que adjuntes, los resultados de la web y, si lo activaste, la línea con el hardware de tu PC, a un nodo *coordinador* de la red, que lee el texto para escribir la respuesta; si uno falla o está ocupado se pregunta a otro, así que puede recibirla más de uno. Los nodos que calculan las capas del modelo reciben números intermedios (activaciones) en vez de palabras, pero eso no esconde el texto: el nodo que calcula las primeras capas puede recuperarlo exacto. Los nodos con los que conecta tu PC ven además tu dirección IP. No envíes nada que no le darías a un desconocido: contraseñas, claves, datos personales o de tu empresa.
- **Solo local** (`--no-internet`) hace que tu nodo hable solo con tu propia red y con las direcciones que tú apuntes (`--peer`, `peers.txt`; un rango de VPN como el `100.64/10` de Tailscale hay que apuntarlo), y que no use relés. Los equipos de tu red con direcciones públicas o `100.64/10` no se encuentran solos: apúntalos también. Un PC de tu red que tenga internet encendido sí puede sacar el cálculo fuera, así que pon igual todos los que participen.
- **El panel web** es una página en el navegador para ver y manejar tu nodo. Ábrelo desde IAMule, con `iamule ui --open` o con su acceso directo: ese enlace vale una sola vez. Un marcador o una pestaña nueva solo muestran el estado.
- **La búsqueda web** del chat viene encendida con Internet, y apagada con Solo local hasta que la enciendas tú; se cambia en *Ajustes → Privacidad*. Encendida, tus búsquedas van a DuckDuckGo (o a tu SearXNG); los resultados llegan al modelo como texto no fiable, y la app nunca abre enlaces ni ejecuta nada por su cuenta.
- **La API local** solo responde en este equipo por defecto. Si la sirves en otra dirección (`--http`), las demás máquinas solo tienen las rutas de OpenAI (`/v1/…`) y necesitan la clave de un agente: crea un agente en la app (o con `POST /api/agents` en este PC, con `Origin: http://127.0.0.1:4666` y el token `x-iamule-local` del fichero `local.token` de la carpeta de configuración de IAMule) y usa su clave como clave de la API. Gestionar modelos, descargas y claves de agentes se queda en este PC. Esa conexión no va cifrada, claves incluidas: sírvela solo en una red de confianza.
- **«Solo agentes con clave»** pide clave también a los clientes de este PC (editores, agentes, páginas web); las demás máquinas la necesitan aunque esté apagado. No protege de los programas que se ejecutan con tu usuario. La app y el panel hablan con la API local con un token propio de cada instalación, guardado en tu carpeta de configuración (`local.token`, junto a `identity.key`); cualquier programa que se ejecute como tú puede leer ese fichero.
- **¿Has encontrado un fallo de seguridad?** Avísalo en privado, como explica [SECURITY.md](SECURITY.md).

### Elegir quién recibe tus preguntas

De serie puede contestarte toda la red. Para limitarlo, activa *Solo mis grupos* en *Ajustes → Privacidad*: contestan este PC y los grupos encendidos y, con todos los grupos apagados, solo este PC. Mientras esté puesto, la pantalla de inicio lo dice debajo del interruptor de internet.

| Nivel | Tu pregunta, y lo que se calcula a partir de ella, solo va a |
|---|---|
| **Solo este PC** (`this_pc`) | el nodo de este PC |
| **Solo mis grupos** (`my_pcs`) | este PC y los equipos de los grupos encendidos |
| apagado (`network`) | cualquier nodo de la red |

- **Tus grupos.** En *Ajustes → Privacidad*, pulsa *Copiar código* en un grupo de un equipo y añade ese código a un grupo del otro: cada uno queda apuntado en el otro. El código vale una sola vez, durante 10 minutos. Un PC solo responde estas preguntas a un PC de uno de sus grupos, encendido o apagado: apagar un grupo impide que tus preguntas vayan a sus equipos, no que te lleguen las suyas; para eso, quítalos. Caben 16 grupos y 31 equipos en total.
- **Si lo cambias mientras se escribe una respuesta.** Apagar un grupo, o pasar de toda la red a tus grupos, corta la respuesta que podría estar llegando a un equipo que ya no está permitido, y el chat dice por qué.
- **Qué garantizan los dos niveles limitados.** Una pregunta conserva el nivel que tenías al escribirla, también mientras espera en la cola: ampliar el nivel después no la amplía (si la vuelves a lanzar a mano, vale el nivel que tengas entonces). La pregunta solo la reciben, coordinan, calculan y comprueban esos equipos, y cada uno respeta el mismo límite. Si no pueden responder, sale un error que dice por qué: nunca se envía al resto de la red. El chat avisa antes de enviar cuando no tienen el modelo entero o no pueden leer sus imágenes. La búsqueda en internet del chat queda apagada.
- **Qué no hacen.** Las descargas de modelos siguen usando la red. Tu PC sigue conectado, puede seguir ayudando a otros y los demás pueden ver qué modelo usa. Un programa conectado, como OpenCode, puede enviar datos por su cuenta. La garantía depende de que tus equipos ejecuten IAMule sin modificar: uno tuyo que haya sido manipulado puede leer la conversación y reenviarla.
- **Actualiza todos tus equipos a la vez.** Las versiones que difieren en esto ya no pueden preguntarse entre sí ni repartirse el trabajo de responder, también con el interruptor apagado.
- **API.** `/v1/chat/completions` admite `"iamule_scope": "this_pc" | "my_pcs" | "network"`; sin él vale el nivel guardado. Un agente puede estrechar ese nivel, nunca ampliarlo. Errores: 400 `unknown_scope`; 403 `scope_not_allowed` cuando pide un nivel más amplio; `no_allowed_pcs` (HTTP 503, o una línea `data:` a mitad del flujo) con `cause` (`no_node`, `empty_list`, `not_listed`, `not_covered`, `unreachable`, `local_api`), `level` y, con `not_listed`, `peers`. `iamule ask` sigue también el nivel guardado, y `--local` se rechaza si no es toda la red.

## Compilar desde el código

Necesitas **Rust 1.96 o posterior** (la CI y las versiones usan 1.100.0) de [rustup.rs](https://rustup.rs), y además:

- **Windows:** Visual Studio Build Tools con la carga de trabajo *Desarrollo para el escritorio con C++* (MSVC x64).
- **Linux:** las bibliotecas de la interfaz:
  ```bash
  sudo apt-get install -y libfontconfig1-dev libxkbcommon-dev libwayland-dev libxcb1-dev \
    libx11-dev libxkbcommon-x11-dev libgl1-mesa-dev
  ```
- **macOS:** las Xcode Command Line Tools (`xcode-select --install`).

```bash
git clone https://github.com/dromeraarenas/iamule.git
cd iamule
cargo build --release
./target/release/iamule-app      # la app de escritorio
./target/release/iamule          # el nodo, desde una terminal
```

Esta compilación calcula con la CPU. Para una **GPU NVIDIA**, añade el CUDA Toolkit 12.8 y ejecuta `build-cuda.bat` (Windows) o `build-cuda.sh` (Linux); para generar los mismos archivos que una versión publicada, con CUDA y Vulkan, ejecuta `release.bat` o `release.sh`. Detalles en la [guía técnica](docs/design.md#nvidia-gpu) (en inglés).

## Más información

- [Guía técnica](docs/design.md) (en inglés): la escalera de modelos, cómo se reparte un modelo entre nodos, el panel y la API locales, plataformas y GPU, pruebas, el planificador, las ideas de diseño y la hoja de ruta.
- [ARCHITECTURE.md](ARCHITECTURE.md): los crates y módulos.
- [CONTRIBUTING.md](CONTRIBUTING.md): cómo contribuir, pasar las pruebas y publicar una versión.
- [CHANGELOG.md](CHANGELOG.md): qué cambia en cada versión.

## Licencia

AGPL-3.0-only. © 2026 David Romera Arenas. Consulta [LICENSE](LICENSE), [NOTICE](NOTICE) y [CONTRIBUTING.md](CONTRIBUTING.md) (las contribuciones se aceptan bajo el [CLA](CLA.md)).
