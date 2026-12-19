# Atención que lee la caché f16 al decodificar (diseño corto)

Fecha: 2026-11-18. Rama: `feat/contextos-largos` (sale junto al plan 2 de contextos largos).

## Por qué

Decodificar con contexto largo en CPU es lento: ~3,4 s por token con 4.300 posiciones (prueba del 17-nov). Medido con un microbench a las formas de Qwen3-4B (32 cabezas sobre 8 de KV, head_dim 128):

| Posiciones | `attend` por capa | de ello, convertir K y V a f32 | ×36 capas |
|---|---|---|---|
| 1.024 | 10 ms | 7 ms | 0,36 s |
| 4.096 | 36 ms | 29 ms | 1,3 s |
| 4.096, 5 filas | 56 ms | 27 ms | 2,0 s |
| 16.384 | 125 ms | 88 ms | 4,5 s |

Causa: con hasta 16 filas (`ROWWISE_MAX`), `attention::attend` copia **toda** la caché f16 de la capa a f32 en cada llamada (`to_dtype` de candle: elemento a elemento, sin F16C, ~3,5 ns por elemento) y después lee esa copia una vez por fila. El borrador (28 capas, misma forma de caché) paga lo mismo por cada token que redacta.

## Objetivo

- Al decodificar en CPU, leer la caché f16 **una sola vez por llamada**, para todas las filas y cabezas, sin copia en f32: acercarse al límite que pone la memoria (~1–2 ms por capa con 4.096 posiciones, frente a 36).
- Vale igual para los nodos y para el borrador del cliente (mismo código).

## Fuera de alcance

- La prefill (más de 16 filas): sigue por bloques con el matmul de candle, que con muchas filas es mucho más rápido que un cálculo propio.
- GPU: sigue el camino actual (allí convertir es barato).
- Caché de 8 bits, plan 3, GLM.

## Restricciones (decididas con el usuario)

- **Entre máquinas distintas no hace falta que los bits coincidan**: basta con un resultado numéricamente equivalente. Un nodo con GPU ya da bits distintos que uno con CPU. Consecuencia anotada para M3: verificar el trabajo de otro nodo exigirá comparar con tolerancia.
- **En una misma máquina, sí**: una fila da los mismos bits sola que en un lote de hasta 16, y con cualquier número de hilos. De eso depende que la especulativa saque el mismo texto que la normal (`a_position_is_computed_the_same_however_tokens_are_batched`, `a_row_is_the_same_alone_or_in_a_short_batch`).
- Cambia los bits de la decodificación respecto a hoy. Como el plan 2 ya los cambió (caché f16) y no está publicado, sale en la misma versión: al publicar, `NETWORK_VERSION` pasa a `0.4.0`.

## Enfoques considerados

1. **Convertir más rápido** (la rutina SIMD de `half` en vez de `to_dtype`): ~5× en la conversión, ~3× en la atención, sin cambiar un bit. Sigue escribiendo y leyendo una copia f32 entera y lee las claves una vez por fila. Descartado por el usuario: se queda lejos del límite.
2. **Cálculo propio sobre la f16** *(elegido por el usuario)*: lee cada clave una vez, la convierte en un búfer pequeño que cabe en caché del procesador y la usa para todas las filas y las cabezas que la comparten. Más código y cambia los bits.
3. Caché en f32: sin conversión, pero el doble de memoria; contradice el plan 2.

## Cómo (decidido)

- Vive en `crates/iamule-model/src/attention.rs`. `attend` lo usa cuando hay ≤ `ROWWISE_MAX` filas, el dispositivo es CPU y K/V son f16 (la caché); en otro caso, el camino actual.
- Lee el búfer f16 de `LayerKv` tal cual (vista con hueco libre: cada cabeza es un tramo contiguo de `len × head_dim`).
- Las claves se reparten en **trozos de tamaño fijo**, que empiezan en la clave 0: cada tarea es (cabeza KV, trozo), calcula para todas las filas y las cabezas del grupo un softmax parcial (máximo, suma de exponenciales, suma ponderada de valores), y los trozos se juntan en orden fijo. Así el resultado no depende de cuántos hilos haya ni de con qué filas venga cada fila; cada fila solo usa las claves que ve (causal).
- Hilos: `rayon` (ya está en el árbol por candle). SIMD: el que tenga la máquina, elegido en tiempo de ejecución; en una misma máquina, siempre el mismo.
- f16→f32 con `half` (exacto).

## Queda al constructor

- Tamaño del trozo de claves y del búfer de conversión, cómo se vectorizan los productos escalares y cómo se elige el SIMD.
- Cómo se sacan los datos del tensor de candle y se devuelve el resultado.
- Si el test de medición (`measure_decoding_attention`, `#[ignore]`) se queda como bench o se quita.

## Cómo se comprueba

- Igual al cálculo ingenuo dentro de tolerancia (como `blocks_give_what_the_whole_matrix_gives`), con y sin hueco libre en el búfer y con varios tamaños de grupo.
- Mismos bits: una fila sola frente a lotes de 2–16; con 1 hilo frente a muchos.
- Los tests `--ignored` con el modelo real (`--test-threads=1`) siguen pasando.
- Microbench antes/después; y de punta a punta, la conversación de 4.300 tokens del 17-nov (hoy ~3,4 s por token en la 2ª vuelta).
