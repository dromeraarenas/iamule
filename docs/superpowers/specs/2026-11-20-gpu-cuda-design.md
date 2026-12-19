# GPU NVIDIA en la red (parte A): diseño

> Diseño del 2026-11-20. Rama `feat/gpu-cuda`, que sale de `main` en `8548e24` (red estable).
> Después: parte B, cualquier gráfica vía Vulkan (AMD e Intel, también las integradas).

## 1. Intención y porqué

Hoy la gráfica solo se usa en un caso estrecho: binario aparte (`build-cuda.bat`, `target-cuda`), modelo denso y `--model-id` fijo. Con el 4B entero en la 3060 Ti se sacan 58–65 tok/s; en CPU, 8–9. La escalera de la red estable y el GLM corren solo en CPU.

El usuario quiere que **la red use la gráfica siempre que pueda**. Empieza por NVIDIA porque es la única gráfica que tiene ahora mismo (la de este PC) y candle ya la soporta. Los portátiles con gráfica integrada esperan a la parte B.

## 2. Objetivos, no objetivos y antiobjetivos

**Objetivos** (los cuatro elegidos por el usuario):
1. **Un solo binario.** El mismo `iamule.exe` usa la NVIDIA si la hay y funciona igual sin ella. Desaparecen `build-cuda.bat` y `target-cuda`.
2. **La escalera cuenta la memoria de la gráfica.** Un nodo con NVIDIA ofrece su VRAM y la red puede permitirse un modelo mayor.
3. **Nodo mixto.** Un nodo pone en la gráfica las capas que le caben y sigue en RAM con más, en una sola parada de la cadena.
4. **GLM en la gráfica.** Tronco, enrutador y expertos de una capa del GLM en CUDA.

**No objetivos**
- AMD, Intel y Vulkan: parte B.
- Igualdad bit a bit en GPU (decisión del usuario: se acepta y se documenta, ver 5.6).
- Modo disco en GPU: las capas de disco siguen en CPU.
- Varias gráficas en un PC.

**Antiobjetivos**
- Que un PC sin NVIDIA descargue algo de CUDA o vaya más lento que hoy.
- Que el nodo ocupe tanta VRAM que el PC (juegos, vídeo, navegador) se resienta: la gráfica, como la RAM, es primero de su dueño.
- Que cambie la numérica de los caminos en CPU.

## 3. Restricciones

- candle 0.11.1 y cudarc 0.19.10. candle pide a cudarc `dynamic-linking`: el `.exe` importa las DLL de CUDA al arrancar y no arranca sin ellas. cudarc no admite `dynamic-linking` y `dynamic-loading` a la vez.
- El controlador de NVIDIA trae `nvcuda.dll`. cuBLAS, cuBLASLt, cuRAND y NVRTC (unos 600–800 MB) vienen del CUDA Toolkit; NVIDIA permite redistribuirlas.
- Compilar con CUDA necesita el CUDA Toolkit (13.4 en este PC; la 13.5 no la soporta cudarc 0.19) y `CL=/Zc:preprocessor`. Solo hace falta en la máquina que compila.
- Factor de memoria: en CPU, 2,4 (denso) y 2,5 (MoE) bytes reales por byte de pieza; en GPU, 1,2 (medido 1,03 con el 4B).
- Versión de red nueva (`0.7.0`): el anuncio cambia (5.2).

## 4. Enfoques considerados

**Un solo binario**
- **A) Copia propia de candle-core con `dynamic-loading` (elegido).** `[patch.crates-io]` a una copia de candle-core 0.11.1 que solo cambia la feature de cudarc. cudarc carga las DLL al primer uso. Coste: mantener la copia al subir de versión de candle (un diff de una línea).
- B) Dos binarios, como hoy. Descartado: el usuario quiere uno.
- C) Esperar a que candle lo ofrezca. Descartado: no hay fecha.

**Las DLL de CUDA** — el usuario eligió **A**.
- **A) Descargarlas si hay NVIDIA (elegido).** Si el nodo ve una NVIDIA y faltan las DLL, pregunta (como con los modelos; `-y` acepta) y las baja de los paquetes redistribuibles de NVIDIA, fijadas por tamaño y SHA-256. Sin NVIDIA no baja nada.
- B) Meterlas en el zip: ~700 MB para todos. Descartado.
- C) Que cada uno instale el Toolkit (~3 GB). Descartado.

**Unidad de la oferta**
- **A) Bytes de pieza (elegido, decisión de Claude).** Cada nodo anuncia cuántos bytes de pieza puede tener: lo que le cabe en VRAM (÷ factor GPU) más lo que le cabe en RAM (÷ factor CPU). Un modelo necesita sus bytes de pieza × 1,15. Así RAM y VRAM suman en la misma unidad.
- B) Memoria real, como hoy, con el factor dentro de la necesidad. Descartado: la necesidad cambiaría según qué nodos tengan gráfica.

## 5. Lo decidido

### 5.1 Un solo binario y las DLL
- Copia de candle-core en `vendor/candle-core` con `dynamic-loading`. La feature `cuda` del workspace pasa a estar activa en el build normal. Si `candle-kernels` (los PTX, compilados con `nvcc`) obliga a tener el Toolkit en toda máquina que compile, el build de los testers sigue haciéndose aquí. Los demás pueden compilar sin `cuda` y sale el mismo binario de hoy, solo CPU.
- **Detección al arrancar:**
  1. ¿Se carga `nvcuda.dll` y hay al menos una gráfica? Si no, solo CPU, en silencio.
  2. Si hay NVIDIA: ¿están las DLL junto al ejecutable o en una carpeta `cuda` suya? Si no, pregunta una vez («IAMule can use your NVIDIA GeForce RTX 3060 Ti; it needs 700 MB of NVIDIA's CUDA libraries. Download now? [Y/n]»).
  3. Si el dueño dice que no, o falla algo, solo CPU y lo dice una vez.
- Las DLL se fijan en `models.rs` (o en un `cuda.rs`) por URL, tamaño y SHA-256. Se bajan de los archivos redistribuibles de NVIDIA (`developer.download.nvidia.com/compute/cuda/redist/…`), que son zips: se extrae solo la DLL que hace falta y se verifica.
- `IAMULE_DEVICE=cpu` sigue impidiendo la gráfica.

### 5.2 La escalera cuenta la VRAM
- `Holdings.offer` pasa a ser **bytes de pieza** (unidades de 100 MB) y `need` pasa a ser bytes de pieza del modelo, sin factor. Red `0.7.0`.
- Oferta de un nodo = presupuesto de piezas en VRAM + presupuesto de piezas en RAM. Cada parte sale de su propia memoria (`memory::Gpu` para la VRAM, `memory::System` para la RAM), con las mismas reglas de la red estable: 70 %, histéresis 3 min / 2 min y válvula. La válvula de la VRAM salta cuando quedan menos de 500 MB libres de gráfica.
- Se quita la restricción «modo escalera = solo CPU».

### 5.3 Nodo mixto
- Un nodo con NVIDIA elige su tramo como hoy. Pone en la gráfica las primeras capas del tramo que quepan y el resto en RAM: **una sola parada, dos etapas internas** (`Held` con un tronco en GPU y otro en CPU, contiguos). Con expertos son tres etapas (ver 5.4).
- Encoger y crecer: cada memoria se sigue por separado. Si la VRAM encoge, las últimas capas en gráfica pasan a RAM si caben; si no, se sueltan como hoy.
- Velocidad anunciada: una sola cifra por capa (media ponderada de las dos partes), para no cambiar el coste de cadena del cliente. *(Decisión de Claude, revisable en el plan si se ve que engaña al cliente.)*
- Las activaciones pasan de GPU a CPU entre las dos partes dentro del nodo (copia de una fila por posición; despreciable frente a la red).

### 5.4 GLM en la gráfica
- Una capa del GLM en la gráfica lleva su tronco (atención MLA y lo compartido), su enrutador y sus expertos, todo en CUDA. Nada de capas con la mitad de los expertos en la gráfica y la otra mitad en CPU.
- Los expertos en GPU usan el camino de candle para MoE cuantizado en CUDA, si da los mismos resultados que el cálculo experto a experto (dentro de la tolerancia de 5.6); si no, experto a experto con matmul cuantizado en CUDA.
- Los ayudantes (expertos sueltos sin tronco) siguen en CPU.
- La MTP del cliente puede ir en la gráfica del cliente, como el borrador de hoy.

> **Cambiado el 2026-11-21:** ya no se exige que una capa vaya a la gráfica con **todos** sus expertos (el primer guion de esta sección queda así derogado). `iamule_model::off_gpu` suelta el turno de la gráfica mientras se piden los expertos que no están en ella (sus filas se copian a la CPU antes), así que un tronco puede correr en la VRAM con sus expertos en la RAM o en otro nodo sin parar la gráfica ni bloquear el carril de expertos: dos nodos en una gráfica pueden pedirse expertos entre sí. El reparto (`Placement`) tiene tres tramos contiguos —capas con sus expertos en la gráfica, capas con el tronco en la gráfica y los expertos en RAM (`Held::extra`), y capas en RAM—, y se decide por el mayor de un trozo de tronco y los expertos de una capa, no por la capa entera. La memoria se cuenta donde va de verdad: la RAM solo lo que tiene en RAM, la VRAM solo lo que tiene en VRAM (`apart` vuelve a decidir con lo que la gráfica no puede tomar), sin planes que sumen hueco inexistente. Medido en este PC con las 4 primeras capas de Qwen3-30B-A3B (32 tokens): 43,7 tok/s todo en CPU, 106,9 todo en gráfica (4.014 MiB), 71,7 con la atención de todas las capas en gráfica y todos los expertos en RAM (2.494 MiB), 78,7 con la mitad de los expertos en RAM (3.262 MiB): 1,64× la CPU con un tercio menos de VRAM. Ver [el plan de capas MoE partidas](../plans/2026-11-21-capas-moe-partidas.md).

### 5.5 Clientes
- Un cliente con NVIDIA pone en la gráfica sus extremos y su borrador o MTP (como hoy con el binario CUDA), con las mismas DLL bajo demanda.

### 5.6 Igualdad en GPU (decisión del usuario: aceptar y documentar)
- En CPU todo sigue igual bit a bit, y sus tests no cambian.
- En GPU no se promete igualdad solo frente a lote, ni GPU frente a CPU. Los tests de GPU comprueban que las salidas se parecen (diferencia máxima de logits acotada y mismo token más probable en una secuencia corta) y que la especulación sigue dando un texto coherente.
- El README lo explica: con gráficas en la cadena, dos ejecuciones de la misma pregunta pueden dar textos algo distintos.

## 6. Cómo se sabe que funciona
- Un solo `.exe`: arranca y sirve en un PC sin NVIDIA (el portátil) sin bajar nada; en este PC baja las DLL una vez y usa la 3060 Ti.
- Escalera: con el portátil y este PC, la oferta sube con los 8 GB de la 3060 Ti. Ver si la red pasa al 14B (unos 9 GB de piezas: 6–7 en VRAM + RAM de los dos).
- Nodo mixto: el 14B en este PC con parte en la 3060 Ti y parte en RAM, medido con `iamule test` frente a solo CPU.
- GLM: capas del GLM en la gráfica, medidas con `bench` frente a CPU.
- Tests de la suite con la feature `cuda` en este PC (`-- --test-threads=1` para los que cargan modelos), además de la suite de CPU de siempre.

## 7. Lo que queda al constructor
- Qué archivos redistribuibles de NVIDIA exactamente, para CUDA 13.x y Windows x64, con sus SHA-256.
- Si `candle-kernels` obliga al Toolkit al compilar y cómo afecta al build normal (5.1).
- Cómo se reparten encoger y crecer entre VRAM y RAM en `auto.rs` reutilizando `decide`.
- El camino MoE en CUDA de candle (`indexed_moe_forward` o equivalente) y su tolerancia.

## 8. Estado
Borrador del 2026-11-20 tras las respuestas del usuario: los cuatro objetivos, aceptar la falta de igualdad en GPU, `main` fusionado, DLL bajo demanda. Falta que el usuario lo lea; después, el plan.
