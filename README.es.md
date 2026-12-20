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
- 🪜 **El mejor modelo que la red se puede permitir.** Los nodos eligen juntos el modelo más capaz que pueden ejecutar (GLM-4.7-Flash, Qwen3-14B o Qwen3-4B) y suben de nivel a medida que se unen más.
- 🖥️ **Cualquier hardware.** GPU NVIDIA con CUDA, otras GPU con Vulkan o la CPU, elegido automáticamente.
- 🔌 **API compatible con OpenAI.** Conecta OpenCode, VS Code/Continue, Open WebUI o tus propios agentes.
- 🔒 **Tus chats se quedan en tu ordenador**, y no se descarga nada sin preguntar.

> **Estado: temprano.** Los nodos se conectan, reparten los modelos y generan entre varios, pero todavía no hay una red pública grande: habrá pocos nodos. Se agradecen comentarios e issues.

## Descargar e instalar

Descarga la última versión desde **[GitHub Releases](https://github.com/dromeraarenas/iamule/releases/latest)**. Cada archivo trae el nodo de línea de comandos (`iamule`), la app de escritorio (`iamule-app`) y un instalador. La instalación es por usuario, no necesita permisos de administrador y no descarga nada más: los modelos se bajan después, y solo si aceptas.

| Sistema | Descarga | Instalación |
|---|---|---|
| **Windows** x64 | `iamule-<versión>-windows-x64.zip` | Descomprime el zip y haz doble clic en `install.cmd` dentro de la carpeta **ya extraída** (no funciona desde dentro del zip). Al terminar se abre la app, que queda en el menú Inicio como *IAMule*. |
| **Linux** x86-64 | `iamule-<versión>-linux-x86_64.tar.gz` | `mkdir iamule && tar xzf iamule-*-linux-x86_64.tar.gz -C iamule && cd iamule && sh install.sh` y abre una terminal nueva. La app queda en tu menú como *IAMule*. |
| **macOS** Apple Silicon *(experimental)* | `IAMule-<versión>-macos-arm64.dmg` | Abre el `.dmg` y arrastra *IAMule* a Aplicaciones. La app no está notarizada: si macOS no la abre, clic derecho y *Abrir*. |
| **Linux** ARM64 *(experimental)* | `iamule-<versión>-linux-aarch64.tar.gz` | Igual que Linux x86-64. |
| **Windows** ARM64 *(experimental)* | `iamule-<versión>-windows-arm64.zip` | Igual que Windows x64 (solo CPU). |

Los archivos *experimentales* se compilan automáticamente pero aún no se han probado en un equipo real: se agradecen los informes. Comprueba cada descarga con `SHA256SUMS` de la misma versión. En Windows la versión usa una GPU NVIDIA (CUDA) u otra GPU (Vulkan) si la encuentra, y la CPU si no; no hay que configurar nada.

**Desinstalar:** en Windows, *Configuración → Aplicaciones → Aplicaciones instaladas → IAMule*; en Linux, `sh uninstall.sh` en la carpeta de instalación. Tus modelos y tu configuración se conservan salvo que añadas `-PurgeModels` / `--purge-models`.

## Primeros pasos

1. **Abre la app** (*IAMule* en tu menú, o `iamule-app`). Arranca un nodo en este equipo, se une a la red y muestra el chat, la red, los modelos y las descargas. El interruptor de tema y el botón ⚙ *Ajustes* están abajo en la barra lateral.
2. **Chatea.** Escribe en el cuadro del chat. La respuesta la calcula la red; la conversación se queda en este ordenador.
3. **Compartir o no.** En *Ajustes*, *Compartir mi GPU y memoria* decide si este equipo sirve modelos a los demás, y *Conectar a internet* si se une a la red pública o solo a los nodos de tu red local.
4. **Modelos.** La primera vez que vaya a servir un modelo, IAMule dice cuánto descargaría y pregunta una vez. Los modelos se guardan en una carpeta que puedes ver y cambiar en *Ajustes → Carpeta de modelos*.

Desde una terminal, el mismo nodo es `iamule`:

```bash
iamule                      # arranca un nodo (pregunta antes de descargar nada)
iamule status               # el modelo de la red, tus nodos vecinos y qué sirve cada uno
iamule ask "¿Por qué el cielo es azul?"
iamule --help               # todas las órdenes y opciones
```

### Úsalo desde tu editor o tu agente

IAMule habla la API de OpenAI. En la app, abre *Inicio → + Agente* para obtener una configuración lista (con su propia clave) para OpenCode, VS Code/Continue y otros clientes. Desde una terminal, `iamule api` sirve la misma API en `http://127.0.0.1:4665/v1`: usa cualquier clave y el modelo `auto`.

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
