# Preguntar el modo de red al arrancar

## Intención

Quien abre IAMule por primera vez hoy queda en «Solo local» sin saberlo: no se abre el puerto, no se ven nodos y, sin modelos en disco, nadie le contesta. La app debe preguntar, y recordar la respuesta.

Comprobado el 22-12 en el router de casa: en modo Internet, el paquete 0.12.2 abre el 4664 solo (UPnP) y queda accesible desde fuera, sin regla manual.

## Qué hace

- Al abrir la app de escritorio, si no hay un modo guardado (`iamule-ui-mode.txt`), muestra una pantalla de bienvenida antes de arrancar el nodo.
- Dos botones, «Internet» (destacado) y «Solo local», cada uno con una línea:
  - **Internet:** «Conecta con nodos de todo el mundo. Otros nodos verán tu dirección IP y la app intentará abrir un puerto en tu router.»
  - **Solo local:** «Solo habla con los equipos de tu red. Necesitarás un modelo descargado aquí o en otro equipo tuyo.»
- Al elegir, guarda el modo y arranca el nodo en ese modo. No vuelve a preguntar.
- Si se cierra la app sin elegir, no se guarda nada, no arranca ningún nodo y se pregunta la próxima vez.
- Elegir «Internet» aquí vale como consentimiento: no sale además el diálogo de confirmación actual.
- El modo se sigue cambiando donde se cambia ahora.

## No entra

- La línea de órdenes y el panel web.
- La regla del cortafuegos, el aviso de «no se te puede conectar» y los otros puntos de `docs/2026-12-22-plan-primera-experiencia.md`.
- Cambiar el modo por defecto de `read_mode`: sin fichero sigue siendo local.

## Caminos considerados

| Camino | A favor | En contra |
|---|---|---|
| **Pantalla antes de arrancar (elegido)** | Nada sale a internet sin permiso; no se puede pasar por alto | Un clic antes de usar la app |
| Aviso dentro de Inicio | Molesta menos | Se ignora y todo queda como hoy |
| Preguntar al instalar | Una sola vez | No hay instalador: es un zip |

## Decisiones mías (revisables)

- Quien ya usa la app y nunca cambió de modo también verá la pregunta una vez.
- Textos en inglés como `msgid`, con su traducción en el `.po` español.

## Lo que decide quien lo construya

Diseño concreto de la pantalla y si reutiliza el diálogo de confirmación de internet que ya existe.
