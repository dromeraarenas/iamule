# Plan: experiencia inicial de IAMule

Rama nueva desde `origin/main`, en la 0.12.2. Sin commits hasta que los pidas.

## 1. Preguntar el modo al arrancar (diseño ya aprobado)
- Pantalla con «Internet» (destacado) y «Solo local»; se guarda y no vuelve a salir.
- El interruptor de internet de la app sigue como hasta ahora.
- En la misma pantalla, casilla marcada: «Descargar ya el modelo recomendado y compartirlo», para que el nodo no arranque sin servir nada.
- Recomendado = el que marque «Auto» en la red. Si no cabe entero en este PC, se baja solo la parte de capas que pueda servir.
- Si no hay red (modo local, o aún no ha encontrado nodos): el mayor que quepa en este PC.
- El tamaño se ve antes de empezar a bajar; el chat muestra el progreso y puede responder por la red mientras tanto.
- Si desmarcas la casilla no se baja nada, y el chat lo ofrece al elegir un modelo.

## 2. Selector de modelo en el chat: menos texto, más visual
- Cerrado muestra lo elegido igual que una fila: barrita, «Auto · modelo» e icono de dónde se está sirviendo ahora.
- Cada fila: nombre, barrita verde (se puede elegir) o roja (no) y un icono: este PC, red o ambos.
- El icono y su ayuda al pasar el ratón evitan depender solo del color.
- «Cabe en este PC» pasa a usar la misma cuenta de memoria que el nodo; hoy promete de más.
- Roja: ni el PC ni la red pueden; se ve, pero no se puede elegir.
- Verde por la red pero aún sin repartir las capas: el chat dice en una frase qué falta.

## 3. Elegir un modelo que no tienes en disco
- Pregunta «¿Descargar?» con el tamaño y el progreso real en la propia pantalla del chat.
- Solo si la red cubre todas las capas: ofrecer también «Solo preguntar por la red», que baja únicamente lo imprescindible para preguntar, con su tamaño.

## 4. Una sola pantalla: Descargas
- Quitar «Modelos en la red» del menú.
- En Descargas: lo que se baja, lo que hay en disco, su tamaño y «Borrar».
- La tabla de votos y el reparto de modelos pasan a «Red»; no se pierde nada.

## 5. OpenCode y otros programas
- Ya piden el modelo por su nombre, aparte del chat (salvo que tengan uno fijado en la app).
- Límite: este PC carga un modelo a la vez; otro distinto solo responde si la red lo sirve.

## 6. Arreglos del plan anterior que siguen haciendo falta
- Servir en modo local el modelo que ya está en disco.
- Porcentaje de descarga real, decir siempre «nodo» y avisar si no se te puede conectar (incluido el cortafuegos).

## Orden y comprobación
- 1 y 6, luego 2 y 3, y al final 4.
- Maqueta del selector y de Descargas: aprobada.
- Al final: pruebas, avisos y formato en verde, y prueba real como usuario nuevo en este PC.
