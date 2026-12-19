# Piezas pedidas a otros nodos (issue #6) — diseño

Plan: `docs/superpowers/plans/2026-11-29-issue-6.md` (en el clon de apoyo). La parte (a), ModelScope, está en `2026-11-24-dos-fuentes-design.md`.

## Qué hace

Un nodo que baja piezas de un modelo usa, además de Hugging Face y ModelScope, **los nodos de la red como tercera fuente de la misma cola** (`PieceStore::fetch_all`). Lo que un nodo anuncia solo sirve para decidir a quién preguntar: nunca para dar una pieza por buena ni para dejar de tener otra fuente.

## Protocolo `/iamule/pieces/0.1.0` (`iamule-net/src/pieces.rs`)

Petición/respuesta binaria little-endian, solo conexiones directas (`DirectOnly`):

```text
petición:  model_len u16 | model | key_len u8 | key | offset u64 | len u32
respuesta: 0u8 | len u32 | bytes            (bien)
           1u8 | len u32 | mensaje utf-8    (error: piece-not-stored, pieces-busy, petición inválida)
```

`key` es la clave textual (`t12`, `x12.37`); `len` en `1..=MAX_PIECE_CHUNK` (16 MiB); el que pide usa trozos de 4 MiB; espera de 60 s. Sin subir `NETWORK_VERSION`: un nodo anterior responde «protocolo no soportado», que es un fallo más de ese nodo.

## Quién sirve (`iamule/src/pieces.rs`, `PieceLane`)

Busca el almacén del modelo, solo sirve troncos y expertos, admite 2 peticiones a la vez (`pieces-busy` si no), lee el rango con `read_trusted` en `spawn_blocking` y no comprueba el SHA (lo hace quien recibe). Un nodo de capas fijas no tiene almacenes y responde «no la tengo». `info` «serving pieces» cada 30 s.

## Quién pide

- `store.rs`: trait `PeerPieces { offers, fetch, rejected }`. `fetch_all(ids, cancel, peers)`; con `Some`, la cola tiene una fuente más (etiqueta `peers`, hilo `fetch-peers`). `Queue::reaches` generaliza el prefijo de fuentes HTTP; el hilo de nodos solo coge piezas libres (no carrera), espera si de momento nada le alcanza (`Queue::next`) y las fuentes HTTP sí pueden repetir la pieza que baja un nodo lento. Los bytes de un nodo pasan por `verify_and_store`, igual que los de HTTP. Una pieza falla la llamada solo si fallan todas las HTTP que la tienen y los nodos ya no la ofrecen (o fallaron `GIVE_UP` veces).
- `pieces.rs`, `NetPieces`: elige entre los pares que anuncian la pieza (`announces`: tramos servidos y capas en disco; **`taking` no cuenta**) al de menor RTT; la pide entera por trozos; si falla (red, espera, no la tiene, SHA malo) aparta al nodo el resto de la llamada (`pieces-busy` no lo aparta). No mantiene cerrojos durante la red. Solo se llama desde el hilo `fetch-peers` (usa `Handle::block_on`).
- `auto.rs`: el `Adjuster` construye un `NetPieces` por descarga (`load` y `take_disk`). Sin permiso del dueño (`download`) no se pide nada. `IAMULE_PEER_PIECES=0` pasa `None`.

## Registro

`warn` «peer … announced piece … and did not serve it: …; set aside»; `warn` «peer … sent piece … with a wrong SHA-256; set aside»; `info` «fetched from peer» (piezas, MB, MB/s) al acabar la llamada y la línea por fuente existente con `source = "peers"`.

## No objetivos

Cabeceras GGUF, `ends` y MTP (solo HTTP); varios nodos a la vez; nodos de capas fijas sirviendo; límite de subida por par.

## Cómo quedó

- Sin desviaciones del diseño, salvo dos que salieron de la revisión: el hilo de nodos espera piezas en vez de salir si al empezar nadie anuncia nada, y los fallos de nodos que no apartan al nodo (disco, etc.) cuentan hasta `GIVE_UP` para no colgar la llamada.
- `MAX_PIECE_CHUNK` se queda en 16 MiB: cruza por TCP y QUIC en `a_piece_of_the_largest_chunk_crosses`.
- Tests: códec (`pieces.rs` de `iamule-net`), cuatro entre dos nodos (`two_nodes.rs`), once de la cola con un doble sin red (`store::tests`), nueve de `iamule/src/pieces.rs` (con nodos en loopback) y tres de dos nodos automáticos en `auto.rs`.
- **No ejecutada la prueba real con dos nodos y el 4B (paso 8 del plan):** no hay cifras de MB/s ni de si servir frena la inferencia (`MAX_SERVING = 2` sin medir).
