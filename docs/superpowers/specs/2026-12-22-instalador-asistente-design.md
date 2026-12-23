# Instalador con asistente

## Intención

Instalar IAMule como cualquier programa, «Siguiente, Siguiente», pudiendo elegir dónde van el programa y los modelos. En Linux, lo mismo desde la terminal y con buen aspecto. Va aparte, después del selector del chat y la pantalla Descargas.

## Windows: `setup.exe` con Inno Setup

- Pasos: bienvenida, carpeta del programa, carpeta de modelos (con el espacio libre), cortafuegos, resumen, instalar, «Abrir IAMule».
- Cortafuegos: casilla marcada «Permitir que otros nodos se conecten». Crea la regla para redes privadas y públicas; pide administrador solo para eso. Si se deniega, se instala igual y la app avisa.
- Al desinstalar se quita la regla y se conservan modelos y ajustes.
- El instalador, al actualizar, no pregunta nada. La app sí: botón «Buscar ahora» en Ajustes y, si hay versión nueva, «¿Actualizar a X?»; al aceptar descarga, instala y reabre (se hace ya, junto al selector).
- El modo Internet o Solo local se pregunta en la app, no aquí.

## Linux: asistente en la terminal

`install.sh`, si hay una persona delante, abre un asistente del propio programa (`iamule setup`) con colores, flechas para elegir y marcas de paso hecho:

```text
┌  IAMule · instalación
│
◇  Carpeta del programa
│  ~/.local/share/iamule/bin
│
◆  Carpeta de los modelos   (libre: 212 GB)
│  ● ~/.local/share/iamule/models
│  ○ Otra carpeta…
└
```

Sin terminal interactiva (actualización, scripts) no pregunta nada.

## Caminos considerados

| Camino | A favor | En contra |
|---|---|---|
| **`iamule setup` en Rust (propuesto)** | Flechas y aspecto cuidado, probado con tests, sirve luego en macOS | Una librería más en el programa |
| Solo `sh` con colores | Sin dependencias | Menús por número; las flechas son frágiles |

## Decisiones mías (revisables)

- La librería sería `cliclack` o similar, pequeña; se confirma al construirlo.
- macOS se queda como está.

## Sin comprobar

Sin firmar el `setup.exe`, Windows avisará de «editor desconocido».
