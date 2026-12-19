# Velocidad de decodificación en CPU — diseño corto (2026-11-23)

## Por qué

En el portátil (Ryzen 7 5700U, AVX2, sin AVX-512), Qwen3-4B Q4_K_M genera a
~7 tok/s; llama.cpp, a 13. Hoy no hay PC con GPU: se mejora lo que se mide en
la CPU, antes de probar la red con los compañeros por internet.

## Lo medido (por token, 30 posiciones de conversación, 36 capas)

| Parte | ms |
|---|---|
| Multiplicaciones de la atención (q, k, v, o) | 27 |
| Parte de abajo (gate, up, down) | 74–76 |
| Atender | 11,3 |
| Cabeza (Q6_K, 151.936 × 2.560) | 23–25 |
| Normas, RoPE, caché, sumas | ~4 |
| **Total** | **~141 → 7,0 tok/s** |

Causas encontradas:

1. **Q6_K en formato expandido.** candle, con 2 o más filas, multiplica Q6_K
   con unos pesos reempaquetados más grandes (`repack_x86`, «expanded tiles»);
   con 1 fila, con los compactos (`vec_dot_q6k_q8k`). Las dos rutinas redondean
   distinto, y `Linear` (`pad_single`) manda una fila sola como dos copias para
   que la igualdad entre lotes se cumpla. Así, generando token a token, siempre
   se lee la copia expandida: ffn_down 0,61 → 0,97 ms; cabeza 9,9 → 14 ms.
2. **Atención corta repartida entre hilos.** Con pocas posiciones, `attend_cached`
   reparte un trabajo diminuto con rayon mientras los hilos de candle siguen
   girando (`CANDLE_BARRIER_POOL_SPIN_LIMIT`, 25.000 vueltas) tras cada
   multiplicación: chocan.

Prueba hecha (con interruptores de diagnóstico, ya retirados): Q6_K compacto
hasta 16 filas sin fila duplicada y atención corta en un solo hilo dan
**118 ms → 8,5 tok/s (+21 %)**; cabeza 24 → 9,5 ms; atender 11,3 → 7,5 ms.
Pega: con varias filas (verificar especulación), la rutina compacta, fila a
fila, es ~2× más lenta que la expandida (ffn_down 5 filas 1,1 → 2,1 ms;
cabeza 5 filas 21 → 37 ms).

## Qué se hace (las tres cosas, elegidas por el usuario)

1. **Q6_K compacto hasta `ROWWISE_MAX` (16) filas en CPU x86.** En
   `repack_x86::select`, Q6_K solo se reempaqueta con más de 16 filas (un
   prefill, que comparten todas las maneras de generar). `Linear` deja de
   duplicar la fila en la CPU; **en la GPU se mantiene** (de 1 a 8 filas va por
   otra rutina, MMVQ, y hoy no hay tarjeta para comprobar que los bits coinciden).
2. **Rutina Q6_K × Q8_K de varias filas, AVX2**, con los mismos bits que
   `vec_dot_q6k_q8k` fila a fila: desempaqueta cada bloque de pesos una vez y,
   para cada fila, hace exactamente las mismas operaciones en el mismo orden
   (la parte entera es exacta; el `fmadd` por bloque y la suma horizontal
   final, idénticos). `k_quants::matmul`, con m > 1, la usa para Q6_K por
   mosaicos de filas (hasta 16) y grupos de columnas. Test: igualdad de bits
   con la rutina de una fila, para 1..=16 filas y varios k. Meta: 5 filas de
   ffn_down en ≤ 1,2 ms (la expandida daba 1,1).
3. **Atención corta en un solo hilo** (por debajo de un umbral de trabajo,
   medido; ahora mismo `n < 512` posiciones) e **investigar los 7,5 ms que
   quedan** al atender con 30 posiciones (debería ser < 1 ms): copia de q a
   `Vec`, reservas por llamada, vistas de la caché… Medir, arreglar lo que
   cueste, sin cambiar bits (el orden de los trozos se mantiene).

Los bits de Q6_K con ≤ 16 filas cambian (rutina compacta en lugar de la
expandida): **subir la versión de la red a 0.10.0** (todos los nodos deben
redondear igual).

## Qué no se hace aquí

- Igualar las multiplicaciones Q4_K con llama.cpp (~22 → ~30 GB/s en el
  modelo): investigación aparte.
- Nada de GPU (CUDA graphs, núcleos fusionados): cuando esté el PC de la gráfica.
- La copia expandida de Q6_K se sigue creando la primera vez que hay un
  prefill de más de 16 filas, y convive con la compacta (más RAM de la que
  cuenta el nodo). Anotado para después.

## Cómo se comprueba

- Tests de igualdad de bits entre una fila y un lote (los que ya hay en
  `stage.rs`, `moe.rs`, `attention.rs`, `cached_attention.rs`) en verde.
- `diag_matmul` (ejemplo temporal) antes y después de cada paso; se borra al
  final.
- `iamule bench` con y sin especulación en el portátil.
- Puertas de calidad del proyecto (tests, clippy sin avisos, fmt).
