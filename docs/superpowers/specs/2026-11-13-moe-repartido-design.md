# Diseño: un modelo de expertos repartido entre nodos que se organizan solos

> Fecha: 2026-11-13 · Estado: borrador para aprobar · Modelo de esta fase: Qwen3-30B-A3B · Meta final: GLM-5.3

## 1. Intención

IAMule existe para ejecutar modelos que ningún PC normal puede cargar solo. La meta es **GLM-5.3** (Z.ai, agosto de 2026): unos 750 000 millones de parámetros, de los que solo se usan unos 40 000 millones por token. A 4 bits ocupa unos 420 GB, así que harían falta entre 30 y 40 PCs de 16 GB o unas pocas máquinas grandes.

Esta fase no ejecuta GLM. Construye **la maquinaria que GLM necesitará** y la demuestra con un modelo de la misma clase que sí podemos probar en la oficina: **Qwen3-30B-A3B**. Es un modelo de expertos (MoE) que ocupa 18,6 GB a 4 bits, así que no cabe en un PC de 16 GB. Usa unos 3000 millones de parámetros por token, por lo que en CPU debería ir a una velocidad parecida a la del 4B actual y no a 0,5–1 tok/s.

Lo que tiene que demostrar la fase:

- Varios nodos se reparten un modelo **sin que nadie les diga qué parte coge cada uno**.
- Cada nodo **descarga solo su parte** del fichero de Hugging Face y la comprueba antes de usarla.
- El reparto entiende de **expertos**, no solo de capas, porque GLM lo necesita: su peso está casi entero (más del 95 %) en los expertos.
- Cada nodo **respeta la memoria del PC que lo aloja** mientras está abierto.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos**

1. El modelo por defecto de la red pasa a ser Qwen3-30B-A3B Q4_K_M.
2. La unidad de reparto es la **pieza**, en dos clases:
   - **tronco de la capa L**: atención, normas y enrutador;
   - **experto e de la capa L**.

   La entrada y la salida del modelo (la tabla de tokens, la norma final y la cabeza) siguen en el cliente.
3. Un nodo anuncia qué piezas sirve, las descarga por rangos HTTP del GGUF oficial y verifica cada pieza contra un hash fijado en el programa.
4. Cada nodo elige solo qué piezas coge:
   - primero cubre lo que nadie tiene;
   - prefiere capas enteras y contiguas (tronco con todos sus expertos);
   - solo parte los expertos de una capa cuando no le cabe entera.
5. Un nodo que tiene el tronco de una capa pero no todos sus expertos pide los que le faltan a **nodos ayudantes**, en paralelo, y combina los resultados.
6. Presupuesto de memoria: como mucho el **70 % de la RAM libre en cada momento**, contando lo que ya ocupa el propio nodo. Se reajusta mientras el nodo está abierto. De disco, como mucho el 70 % del espacio libre.
7. Si el PC del tester necesita la memoria, **manda el PC**: el nodo suelta piezas aunque sea el único que las tiene y la red quede incompleta durante un rato.
   - **Solo se gestiona la RAM** (decisión del usuario: es lo que más se nota). La CPU y la descarga se quedan como hoy: el nodo usa todos los núcleos, sigue sin el freno de segundo plano de Windows (`power.rs`) y descarga sin límite de velocidad.
8. El cliente sigue sin enseñar el texto: tokenizer, entrada, salida y borrador (Qwen3-0.6B, mismo tokenizer) quedan en su máquina.

**No objetivos de esta fase**

- Ejecutar GLM, su atención comprimida y dispersa (MLA + DSA) o su capa de predicción adelantada (MTP).
- GPU, internet, NAT y nodos que devuelven basura.
- Ampliar el simulador `iamule plan` a expertos. La elección real es la de cada nodo y la del cliente; el simulador se queda como está.
- Que la red aguante sin cortes la salida de un nodo. Si se va el único que tenía una pieza, la red espera a que otro la recoja.

**Antiobjetivos** (aunque funcione, sería un fracaso si…)

- …un nodo carga bytes sin verificar.
- …IAMule hace que el PC del tester vaya pesado.
- …en una misma máquina, la respuesta cambia según cómo se hayan repartido las piezas: en un solo nodo, por capas o con expertos en ayudantes. Entre máquinas distintas, ver el punto 5 de la sección 6.
- …la maquinaria solo sirve para Qwen y GLM obliga a rehacerla.

## 3. Restricciones conocidas

- **Fichero**: `Qwen/Qwen3-30B-A3B-GGUF`, `Qwen3-30B-A3B-Q4_K_M.gguf`, 18 556 685 824 bytes, SHA-256 `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`. Hugging Face admite peticiones por rangos (se ha comprobado una respuesta `206 Partial Content`). **Todavía no hay copia local**: el primer paso del plan es descargarlo entero en la máquina de desarrollo (18,6 GB) y verificarlo, porque de él salen el manifiesto y los tests con modelo real.
- **Forma del modelo**: 48 capas, todas MoE; 128 expertos por capa, 8 por token, sin experto compartido; dimensión 2048 e intermedia de experto 768. Un experto ocupa unos 2,9 MB a 4 bits; una capa con todos sus expertos, unos 0,38 GB; un tronco, unos 11 MB. La entrada y la salida ocupan unos 0,35 GB cuantizadas.
- **Expertos en el GGUF**: cada capa guarda sus expertos en tres tensores de tres dimensiones (`ffn_{gate,up,down}_exps`, con el experto como dimensión exterior). Por eso los bytes de un experto son contiguos dentro de cada tensor y se pueden pedir por rango.
- **candle 0.11.1** trae `quantized_qwen3_moe` y `FusedMoeGGUF`, pero cargan los tensores de expertos enteros. Hay que cargar expertos sueltos. La atención de Qwen3-MoE es la misma que la del Qwen3 denso que ya tenemos.
- **Determinismo**: ya hubo un fallo porque el resultado dependía del tamaño del lote (2026-11-10). En un MoE el número de filas que ve cada experto depende del enrutado, así que el riesgo se multiplica.
- **Red medida**: entre 30 y 80 ms por llamada en la LAN de la oficina, con topología en estrella.
- **Oficina**: 4 PCs solo con CPU, con 16 o 32 GB de RAM. Con el 70 % de la RAM libre, un PC de 16 GB aportará unos 4–5 GB, así que el 30B se repartirá entre 3 y 5 nodos.

## 4. Enfoques considerados

1. **Solo por capas** (como hoy): cada nodo tiene capas enteras con todos sus expertos.
   - A favor: es lo más simple y lo más rápido para el 30B.
   - En contra: para GLM serían 30–40 nodos en fila, cada uno con expertos que casi nunca se usan. No escala hacia la meta.
2. **Solo por expertos**: un nodo tronco hace la atención y el enrutado de todas las capas, y los expertos se reparten entre muchos nodos que trabajan en paralelo.
   - A favor: encaja con la forma de GLM.
   - En contra: paga una vuelta de red por capa (48 en el 30B y 75 en GLM) incluso cuando no hace falta.
3. **Mixto** (elegido): la unidad es la pieza. Un nodo con sitio se queda capas enteras y no paga vueltas extra; los expertos que no caben van a ayudantes.
   - A favor: rinde como el 1 cuando hay memoria y es el 2 cuando no la hay.
   - En contra: es lo más trabajoso.

**Elección del usuario: el 3**, porque la 1 no llega a GLM y la 2 penaliza el caso que hoy podemos probar.

## 5. Cómo funciona (lo decidido)

### 5.1 Piezas, manifiesto y verificación

- Cada modelo conocido tiene un **manifiesto** incluido en el binario con:
  - tamaño y hash de la cabecera del GGUF;
  - para cada pieza, los rangos de bytes de sus tensores dentro del fichero;
  - un SHA-256 por pieza.
- El manifiesto se genera una vez desde una copia completa del fichero, verificada contra el SHA-256 publicado por Qwen, con un subcomando de mantenimiento.
- El manifiesto admite que un modelo esté **repartido en varios ficheros**: los GGUF de GLM-5.3 vienen en varios trozos.
- Una pieza descargada que no coincide con su hash se descarta, igual que hoy pasa con los ficheros enteros. Da igual de dónde vengan los bytes, y eso deja la puerta abierta a descargar piezas de otros peers más adelante.
- En el disco se guardan las piezas descargadas, no el GGUF entero. Siguen ahí aunque se suelten de memoria, dentro del 70 % del disco libre; si no caben, se borran primero las que lleven más tiempo sin usarse.

### 5.2 Qué anuncia un nodo

- Un nodo anuncia el modelo y lo que tiene, como **tramos**: capas `a..b`, si tiene sus troncos, y qué expertos tiene de esas capas (un rango de identificadores, igual para todo el tramo). Ejemplos:
  - un nodo con capas enteras: tramo `0..12`, con tronco, expertos `0..128`;
  - un ayudante: tramo `12..24`, sin tronco, expertos `64..128`.
- El anuncio se renueva en cuanto cambia lo que sirve.

### 5.3 Cómo elige cada nodo

- El nodo calcula su presupuesto: 70 % de la RAM libre más lo que ya ocupa él. Mira qué cubre la red según los anuncios.
- Elige así, por orden:
  1. lo que nadie cubre;
  2. capas enteras y contiguas, empezando por donde termina la cobertura actual;
  3. si no le cabe ni una capa entera, se hace ayudante y coge los expertos que falten de un tramo cuyo tronco ya tiene otro.

  Solo cuando todo está cubierto duplica, y entonces empieza por lo menos replicado.
- Para que dos nodos que arrancan a la vez no cojan lo mismo, cada uno espera un tiempo aleatorio breve antes de elegir y vuelve a mirar los anuncios. Si aun así coinciden, cede el que tenga el identificador de peer mayor.
- **Modo forzado de pruebas**: una opción que limita a un nodo a ser ayudante, o a quedarse con troncos sin todos sus expertos. Sirve para probar el reparto por expertos en la oficina, donde de forma natural casi siempre caben capas enteras.

### 5.4 Ejecución de una petición

- El cliente busca una cadena de nodos **con tronco** cuyos tramos cubran las 48 capas, igual que hoy con `choose_chain`, y les manda los estados ocultos como ahora.
- En cada capa, el nodo con el tronco enruta cada posición a sus 8 expertos.
  - Los expertos que tiene los calcula él.
  - Los que no, los pide **en paralelo** a ayudantes por un protocolo nuevo de expertos. La petición lleva capa, expertos y filas; la respuesta, las salidas.
  - Los ayudantes no tienen caché ni sesión: atienden peticiones de cualquier tronco.
- **La combinación es determinista**: los pesos del enrutador los aplica el tronco, y la suma se hace siempre en orden creciente de identificador de experto, se haya calculado donde se haya calculado.
- **El protocolo de expertos no depende del modelo**: un experto recibe filas y devuelve filas. Es lo que GLM necesita, porque sus expertos también son SwiGLU, aunque su enrutador (sigmoide con corrección de sesgo) y su experto compartido sean distintos. Ambos irían en el tronco.

### 5.5 Varias conversaciones a la vez (decisión del usuario, propuesta de Claude)

- **Todos los nodos** atienden varias conversaciones a la vez: tienen una caché KV por sesión y dejan de responder «ocupado». Desaparecen `admit` / `SESSION_IDLE` tal como existen hoy, y el reintento por «busy» del cliente.
- Las llamadas de distintas sesiones se ponen en cola y se calculan **una tras otra**, no juntas en un mismo lote. Como cada llamada es corta, todas avanzan intercaladas: con dos conversaciones, cada una va más o menos a la mitad de velocidad. Calcularlas juntas en un lote apenas ahorra en CPU y queda para cuando haya GPU.
- **Las cachés cuentan dentro del 70 %.** Cuando falta memoria, el nodo suelta primero las cachés de las sesiones que lleven más tiempo paradas y solo después piezas del modelo. Una caché que lleve unos 5 minutos sin uso se libera. El número exacto lo decide quien lo construya.
- **Caché perdida**: si una llamada llega con un desplazamiento mayor que lo que el nodo tiene guardado de esa sesión, el nodo responde con un error reconocible y el cliente reenvía la conversación desde el principio. Es el mismo camino que cuando cambia la cadena (5.4) y el texto no cambia.
- El nodo propio de un tester sigue sirviendo a los demás mientras ese tester pregunta.
- Los ayudantes de expertos no guardan estado y no se ven afectados.
- No entra en esta fase, aunque queda preparado: que la API reutilice la caché entre los turnos de una conversación.

### 5.6 Memoria en vivo

- Cada pocos segundos el nodo compara lo que ocupa con su presupuesto. Solo cambia cuando la diferencia supera el 10 % durante unos 30 s, para no soltar y recoger piezas por una pestaña del navegador.
- **Encoger** (manda el PC del tester): el nodo libera memoria en este orden:
  1. cachés de las sesiones que lleven más tiempo paradas (5.5);
  2. piezas más replicadas en la red;
  3. piezas que tiene como ayudante;
  4. troncos de los extremos de su tramo, para que siga siendo contiguo.

  Avisa a la red, libera la memoria y anuncia lo que sirve ahora. No espera a que otro nodo recoja lo que suelta.
- **Crecer**: si sobra presupuesto, coge piezas según la regla de 5.3. Si las tiene en disco, solo las carga; si no, las descarga.
- **Una respuesta en curso cuando cambia la cadena**:
  - el cliente recompone la cadena con otros nodos;
  - vuelve a mandar el prompt y los tokens ya confirmados;
  - sigue generando.

  El texto no cambia, solo tarda más.

- **Si falta una pieza en toda la red** *(decisión de Claude)*:
  - antes de empezar, el cliente espera como mucho unos 2 minutos a que algún nodo la cubra y avisa por consola o en el log de la API;
  - si pasado ese tiempo sigue faltando, falla con un error claro;
  - si la cadena se rompe a mitad de una respuesta en streaming, se aplica la misma espera; si no se resuelve, se envía un evento de error como hoy y se cierra con `[DONE]`.

### 5.7 Modelos densos y compatibilidad *(decisión de Claude)*

- **Hay un solo camino de código.** Una capa densa es un tronco con una FFN fija («siempre activa») y sin expertos. El 4B pasa al sistema de piezas.
- Esa misma FFN fija es la que necesita GLM: sus 3 primeras capas son densas y cada capa MoE tiene un experto compartido. Así el tronco tiene desde el principio una FFN fija opcional y un enrutador que depende del modelo.
- **Sin compatibilidad con el zip actual.** Se sube la versión de los protocolos (anuncio y etapa) y todos los nodos tienen que actualizarse, como ya pasa hoy.

### 5.8 Cliente

- La entrada y la salida del modelo se quedan **cuantizadas**: se descuantiza fila a fila al buscar cada token. Hoy la tabla de tokens se convierte entera a f32, lo que con el 30B serían cientos de MB más en el cliente.
- El borrador es Qwen3-0.6B, como ahora. Hay que comprobar que su tokenizer coincide con el del 30B.
- `ask`, `api` y `test` usan el modelo por defecto nuevo. El 4B queda disponible como opción para pruebas.

## 6. Criterios de éxito

1. **Tests unitarios**:
   - cálculo de rangos de cada pieza a partir de la cabecera;
   - verificación de piezas;
   - algoritmo de elección: cubre antes de duplicar, prefiere capas enteras, desempata sin coincidencias;
   - margen del presupuesto;
   - ida y vuelta del anuncio;
   - protocolo de expertos;
   - varias sesiones intercaladas en una etapa dan lo mismo que cada una por separado, y una caché perdida provoca el reenvío.
2. **Tests con el modelo real** (ignorados por defecto, como los actuales):
   - una etapa MoE propia genera lo mismo que la referencia de candle en N tokens greedy;
   - un experto da el mismo resultado bit a bit calcule una fila o un lote de filas;
   - una capa con expertos repartidos entre «local» y «ayudante» da el mismo resultado bit a bit que con todos los expertos en local.
3. **En la oficina**:
   - 3 o más nodos se reparten el 30B sin parámetros;
   - `ask` y `api` responden a través de ellos;
   - dos testers preguntan a la vez y los dos reciben respuesta mientras sus nodos siguen sirviendo a los demás;
   - con el modo forzado, la respuesta es idéntica a la del reparto natural;
   - en un nodo se abre un programa pesado y el nodo suelta piezas en menos de un minuto; cuando otro nodo las recoge, la red vuelve a responder.
4. `iamule test` informa de la velocidad del 30B por la red. **No hay objetivo de velocidad**: se mide y se apunta.
5. **Mismo resultado** *(decisión de Claude)*:
   - **En una misma máquina**, el resultado tiene que ser idéntico bit a bit, se reparta como se reparta. Lo comprueban los tests.
   - **Entre máquinas distintas** (AMD frente a Intel), candle puede elegir rutas de cálculo distintas. Se mide en la oficina comparando las respuestas de los dos modos, y una diferencia se apunta pero no bloquea la fase. Escribir núcleos de cálculo deterministas propios queda fuera.
6. **Prueba en seco con GLM** *(decisión de Claude)*: se lee por rangos solo la cabecera de un GGUF público de GLM-5.3, unos pocos MB. Con ella se comprueba que el manifiesto y las piezas describen ese modelo:
   - los varios ficheros;
   - las capas densas iniciales;
   - el experto compartido;
   - el sesgo del enrutador.

   Es la prueba de que la maquinaria no habrá que rehacerla.

## 7. Qué queda a criterio de quien lo construya

- El formato exacto del anuncio. Si no cabe bien en `agent_version` de identify, se puede usar un protocolo propio de información.
- La organización en disco de las piezas y el formato del manifiesto.
- Los detalles del algoritmo de elección y del orden para soltar piezas, siempre que se cumplan las reglas de 5.3 y 5.6.
- Cómo cargar un experto suelto como tensor cuantizado en candle.
- Cómo medir la RAM libre en Windows y en otros sistemas.
- Los intervalos exactos de vigilancia (los números de 5.6 son orientativos).

## 8. Lo que GLM pide además *(resultado de la prueba en seco, 2026-11-13)*

Se leyeron por rangos solo las cabeceras de los 17 ficheros de `unsloth/GLM-5.3-GGUF` (Q8_0, 746 GB en total) y `Layout::from_headers` las describe **sin cambiar la clasificación**: 19 536 piezas, ningún tensor sin clasificar y ningún rango solapado (test `glm_5_3_headers_describe_as_pieces`).

- **79 capas, no 78**: el bloque 78 es la capa de predicción adelantada (MTP, tensores `nextn.*`). Queda como un tronco más; al ejecutar habrá que saltarla.
- **256 expertos** en las capas 3–78; las capas 0–2 son densas (`leading_dense_block_count = 3`) y salen como troncos con FFN fija y sin piezas de experto.
- El **enrutador** (`ffn_gate_inp`), su **sesgo** (`exp_probs_b.bias`) y el **experto compartido** (`ffn_*_shexp`) caen en el tronco, como se quería.
- Un experto ocupa unos 40 MB en Q8_0 (3 tensores de 2048 × 6144), unos 20 MB a 4 bits: siete veces más que uno del 30B.

Lo que falta para ejecutarlo, todo en el tronco (el protocolo de expertos y el reparto no cambian):

1. Arquitectura `glm-dsa`: hoy `Qwen3Config` solo acepta `qwen3` y `qwen3moe`.
2. Atención comprimida (MLA: `attn_q_a/b`, `attn_kv_a_mqa`, `attn_k_b`, `attn_v_b`) y dispersa (el `indexer`, que elige 2048 posiciones).
3. Enrutador sigmoide (`expert_gating_func = 2`) con sesgo, pesos normalizados y escala 2,5; experto compartido sumado siempre.
4. `Qwen3Config::is_moe_layer` tiene que leer `leading_dense_block_count`.
5. Un tokenizer y un modelo borrador propios (vocabulario de 154 880).
