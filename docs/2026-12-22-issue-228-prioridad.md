# #228 — Prioridad en la cola según lo aportado

Fecha: 22-12-2026. Plan: sección «#228» de `2026-12-22-plan-228-230.md` (decisiones aprobadas).

## Regla

- Crédito de P en el nodo S = `receipted[P]` del ledger de S: capas-token que P ejecutó para S y por las que S firmó recibo. `confirmed` no cuenta, porque firmar lo consumido es gratis.
- Peso: 1 sin historial; ×2 desde 100 000; ×3 desde 1 000 000; ×4 desde 10 000 000.
- Cola de etapas (`backlog::Fair`): 3 de cada 4 llamadas van al par en espera con más peso (empates por turno); 1 de cada 4 va por turno, como suelo compartido. Con pesos iguales se comporta como antes. Las barreras (cambios de modelo, memoria, etc.) no se adelantan.
- Cuota de caché (`admission::share`): 50 %, 62,5 %, 75 % y 87,5 % según el peso. Al desalojar salen primero los PCs por encima de su cuota, luego las otras cachés del que pide, luego los que ocupan más de la mitad (solo posible con peso) y al final los que no la pasan; dentro de cada grupo, antes el de menor peso y, entre iguales, el más ocioso.
- Suelo de caché: el peso solo vale sobre memoria libre y sobre lo que otros ocupan por encima de la mitad. Un turno anunciado que necesite desalojar a otro PC que ocupa la mitad o menos, y deje al que pide por encima de la otra mitad, se rechaza por cuota (`no-room-quota`), pese lo que pese. Las llamadas sin anunciar nunca se rechazan por cuota (como antes), y un turno en curso no se desaloja.
- Turnos del coordinador: sin cambio (las preguntas por chat llegan con identidad efímera). Las llamadas de etapa que el coordinador hace por ellas sí llevan el peso de su nodo.

## Qué se ve

- Estado (`ledger.peers[]`): `priority_here` (lo que pesa el par aquí) y `priority_there` (estimación de lo que pesa este nodo allí, por lo que el par firmó).
- Pantalla de créditos: fila «Prioridad» con la regla y, por par, «prioridad aquí ×N · allí ×N».

## Límites

- Es política local: no cambia el protocolo ni `NETWORK_VERSION`, y no toca el formato del fichero ledger.
- Lo aportado a un nodo solo da ventaja en ese nodo (créditos bilaterales).
- Los recibos de la pasarela se siguen perdiendo hasta #229; el límite de preguntas por PC del coordinador no mira créditos.
