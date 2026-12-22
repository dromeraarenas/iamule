# #229 — Recibos por trozos de modelo y por la pasarela

Fecha: 22-12-2026. Plan: sección «#229» de `2026-12-22-plan-228-230.md` (decisiones aprobadas). Se apoya en #230 (`is_the_work`).

## Recibos de piezas

- Unidades: bytes, en un segundo ledger (`identity.pieces.ledger`), con el mismo formato que el de capas-token.
- Quien sirve anota los bytes al entregarlos. Quien recibe los anota solo cuando la pieza pasa el SHA-256 (`PeerPieces::accepted`); una pieza mala nunca se firma.
- Al acabar la descarga se envía un recibo a cada nodo que dio algo, por el mismo protocolo `/iamule/receipt/0.1.0`, con otra etiqueta firmada (`iamule-piece-receipt/1`), total acumulado y sesión 0.
- Un nodo sin este cambio responde «not a receipt» y lo descarta; tampoco contaba esos bytes.
- No dan prioridad (decisión 5): solo contabilidad y pantalla.

## Pasarela

- Firma el nodo del PC, que es quien el servidor vio pedir. Cuenta cada llamada que reenvía (con la misma comprobación de forma que #230) y firma al ver pasar el aviso de fin de turno.
- El protocolo de pasarela no cambia. El recibo propio del cliente sigue rechazándose.

## Qué se ve

- Estado: `ledger.pieces` (`served`, `confirmed`, `received`, `peers`).
- Pantalla de créditos: piezas entregadas, confirmadas y recibidas, y una nota de que los créditos recibidos incluyen lo pedido por los clientes del PC a través del nodo.

## Límites

- Si el que sirve se va antes de que acabe la descarga, sus bytes los cubre el recibo de la siguiente. No hay temporizador.
- Una descarga hecha por un proceso corto (`iamule ask`) puede salir antes de enviar el recibo.
- Si el cliente se cierra sin avisar del fin de turno, el nodo del PC lo firma con el siguiente turno que acabe con ese servidor.
- Las preguntas por chat siguen llegando con identidad efímera y sin prioridad (decisión 6).
- **Pendiente:** abrir la issue para dar identidad acreditable a los clientes de chat (un aval firmado por el nodo del PC).
