# Pantalla de arranque con fases reales

## Para qué

Al abrir la app, Inicio solo pone «Auto» y no hay modelos mientras el nodo conecta y carga. No se sabe qué pasa ni cuánto falta. Se quiere enseñar lo que se está cargando y entrar con todo listo.

## Alternativas

| Alternativa | A favor | En contra | |
|---|---|---|---|
| Pantalla de carga con fases reales | Dice qué se carga; se entra con todo listo | Hay que tocar el nodo y la app | **Elegida** |
| Pantalla sencilla, solo en la app | Rápida | No dice qué está cargando | |
| Sin pantalla, avisos en Inicio | No bloquea nada | No se entra «con todo listo» | |

## Qué se ve

Pantalla a ventana completa con una lista. Cada paso está pendiente, en curso o hecho:

1. **Arrancando** — hasta que el nodo da señales de vida.
2. **Buscando nodos** — hasta que la API responde y la app tiene la lista de modelos.
3. **Cargando el modelo** — con el nombre del modelo.
4. **Preparándolo** — la primera pasada de calentamiento.

Cuando todo está hecho, la app entra sola.

Si este PC no va a cargar nada (no hay sitio, sin permiso para descargar, o la red ya lo cubre), los pasos 3 y 4 se marcan como que no hacen falta, con el motivo en una línea.

## Cuándo sale y cuándo no

- Sale al abrir la app, si es ella quien arranca el nodo, y al responder la pregunta del primer arranque.
- No sale si el nodo ya estaba en marcha, ni al parar y arrancar a mano, cambiar de modelo o tocar el interruptor de internet (propuesta: ahí el usuario ya está dentro).
- **Las descargas no la retienen.** Si el nodo tiene que descargar, se entra en cuanto haya lista de modelos; el progreso se sigue en Descargas.

## Salida de emergencia

- Botón **Entrar de todos modos** cuando un proceso falla (con el motivo) o cuando pasan 60 s sin avanzar de paso.

## Cómo

- El nodo escribe su fase en un fichero pequeño junto a su identidad (`identity.startup.json`): `starting`, `downloading`, `loading` (con el modelo), `warming`, `ready`, `nothing` (con el motivo). No se reutiliza `identity.status.json`, que solo se publica cuando ya hay carga y del que dependen otras lecturas.
- El nodo marca la fase donde de verdad carga: el modo automático (la primera toma de capas) y el de capas fijas.
- Al lanzar el nodo, la app escribe `starting`: así no se lee el de un arranque anterior ni se entra antes de que el nodo pueda escribir (tarda mientras prepara los motores).
- La app lo lee junto al estado que ya consulta. La decisión de qué pasos enseñar y cuándo entrar va en una función pura, con pruebas, fuera de la ventana.
- Un fichero ilegible no retiene la pantalla: se entra en cuanto responde la API. App y nodo van siempre en la misma versión.
- El modelo se escribe con su nombre legible (`Qwen3-4B`).
- Un nodo que solo usa el disco dice `downloading` mientras baja su tramo y `ready` cuando lo tiene.

## No entra

- Porcentaje dentro de la carga del modelo.
- Cambiar qué carga el nodo, o en qué orden.
- La versión web.

## A decidir por quien lo implemente

- Dibujo concreto de la lista, siguiendo el tema y los textos traducidos que ya hay.
