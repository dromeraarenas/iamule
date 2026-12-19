# Cliente ligero: plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** un PC pregunta a la red un modelo y recibe el texto en streaming; un nodo coordinador de ese modelo hace toda la generación (tokenizer, entrada y salida, borrador o MTP, cadena). El cliente no carga nada del modelo. Un PC puede preguntar y servir a la vez.

**Architecture:** protocolo nuevo `/iamule/chat/0.1.0` (petición + respuesta en streaming) en `iamule-net`; en el nodo, un servicio de coordinación que reutiliza `ChatClient`/`conversation.rs`/`Replaying` (el bucle de hoy pasa del cliente al nodo); en el cliente, `ask`/`api`/`test` eligen coordinador y piden; de reserva, el camino de hoy.

**Spec:** `docs/superpowers/specs/2026-11-20-cliente-ligero-design.md`

## Global Constraints
- Numérica: la generación en el coordinador da los mismos tokens que el cliente de hoy con la misma cadena y el mismo modelo (el bucle es el mismo código).
- Red `0.9.0` (versión de red, protocolo de anuncios; el protocolo de etapa no cambia salvo que haga falta).
- La memoria de coordinar (entrada y salida, borrador o MTP, tokenizer, cachés de conversación) cuenta en el presupuesto del nodo como caché: se suelta si el PC la necesita.
- El camino de hoy (el cliente genera) se queda como reserva cuando nadie puede coordinar, y con una opción explícita (`--local`) para medir.
- Código en inglés, al estilo de alrededor; SOLID práctico. Sin cambios de git (lo decide el usuario). Cada tarea: `cargo fmt --check`, `cargo clippy --all-targets --release` sin avisos, suite de CPU verde. Nunca `taskkill /IM iamule.exe`; sin tests `--ignored` salvo los de gráfica indicados.

## Review Focus
1. Un PC que pregunta y sirve a la vez: su nodo sigue atendiendo a otros (Tarea 2–3).
2. Coordinador que se cae a mitad: el cliente repite con otro y termina (Tarea 3).
3. La memoria de coordinar no echa capas del nodo sin necesidad, y se suelta bajo presión (Tarea 2).
4. El cliente no descarga nada del modelo (Tarea 3).

### Task 1: El protocolo de chat (`iamule-net`)
**Files:** Create: `crates/iamule-net/src/chat.rs`. Modify: `lib.rs` (behaviour, `NodeHandle::chat(peer, request) -> stream`, `NetEvent::ChatRequest { request, reply: stream sender }`), versiones a 0.9.0.
- `ChatRequest { model: String, messages: Vec<(role, content)>, max_tokens: Option<u32>, stop: Vec<String>, conversation: Option<u64> }`; respuesta como secuencia de `ChatChunk::{Text(String), Done { prompt_tokens, completion_tokens, cached_tokens, finish }, Error { kind, message }}`. Límites de tamaño como el resto de protocolos. Transporte en streaming: un stream libp2p por petición (como el de etapa si es streaming; si no, un protocolo propio con `libp2p-stream` o request/response por trozos — elegir lo más simple que dé trozos en cuanto salen).
- [ ] Tests: codec ida y vuelta, límites, dos nodos en loopback intercambian una petición y varios trozos.

### Task 2: El nodo coordina (`coordinate.rs`, `client.rs`, `node.rs`, `auto.rs`)
**Files:** Create: `crates/iamule/src/coordinate.rs`. Modify: `client.rs` (separar «generar con una cadena» de «ser un proceso cliente»), `node.rs`/`run_node` (atender `ChatRequest`), `auto.rs` (memoria de coordinar).
- Un `Coordinator` por nodo: carga bajo demanda, por modelo, las piezas que hoy carga el cliente (tokenizer, entrada y salida, borrador/MTP) desde su almacén de piezas (bajándolas si faltan y el nodo tiene permiso de descarga), con su `ChainFinder` sobre la `PeerTable` del nodo y su pool de conversaciones; genera con el mismo bucle que `ChatClient::complete` y manda los trozos.
- Acepta solo modelos de los que sirve alguna parte; rechaza con error claro si no puede (sin memoria, demasiadas peticiones). Atiende por turnos; cuota por PC.
- La cadena del coordinador puede incluirse a sí mismo: llamadas a su propio nodo sin red cuando sea posible (si es complejo, por loopback de libp2p en esta tarea y optimizar después).
- Memoria: lo que carga para coordinar cuenta como caché del nodo (se suelta con la válvula/encogimiento antes que capas).
- [ ] Tests: nodo diminuto en loopback coordina una pregunta y la respuesta es idéntica a la del cliente de hoy con la misma cadena; dos preguntas a la vez de dos PCs; rechazo por modelo que no sirve.

### Task 3: El cliente pide (`ask`, `api`, `test`)
**Files:** Modify: `client.rs`, `ask.rs`, `api.rs`, `selftest.rs`, `follow.rs`, `main.rs`.
- Elegir coordinador entre los nodos conocidos que sirven el modelo: primero quien lo tiene entero (más rápido por capa, menor latencia), si no el nodo de la cadena más rápida con gráfica/sitio; probar el siguiente si rechaza o falla. Un PC con nodo propio puede usarlo como coordinador (se elige igual).
- `ask`/`api`: sin descargas de modelo; streaming de los trozos; `--local` usa el camino de hoy. La API mantiene su formato OpenAI y el `model` real.
- Coordinador que cae a mitad: repetir la pregunta con otro (la respuesta empieza de nuevo; si ya salió texto en la API en streaming, error claro).
- `test`: mide la respuesta por la red (coordinada) frente al camino de hoy (`--local`).
- [ ] Tests: cliente sin piezas del modelo obtiene la respuesta; coordinador que muere → otro termina; API en streaming por el coordinador.

### Task 4: Textos y prueba real
- README (cliente ligero, `--local`, red 0.9.0, la idea de la red grande como futuro), HANDOFF.
- Prueba: portátil + este PC (4B entero en la 3060 Ti): `ask` desde el portátil, tok/s (esperado ~45–50); los dos preguntan a la vez mientras sirven; matar el nodo coordinador a mitad.
