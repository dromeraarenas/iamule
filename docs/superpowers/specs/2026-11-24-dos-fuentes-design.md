# Dos fuentes de descarga: Hugging Face y ModelScope a la vez

> 2026-11-24. Diseño corto (cambio pequeño). Primera parte de «entrar en la red rápido y fiable».

## Por qué

Un PC que entra en la red tarda en servir porque baja el modelo solo de Hugging Face. En la prueba del 23-nov una descarga atascada dejó a la red sin capas. Aunque los cuelgues sin error ya están arreglados (esperas por lectura, trozos de 16 MB, reintentos), depender de una sola fuente deja al nodo parado cuando esa fuente limita o falla.

## Qué se ha comprobado (24-nov)

- ModelScope tiene **exactamente nuestros ficheros**: los 9 que bajamos (GGUF de Qwen3 4B, 0.6B, 14B, 30B-A3B; GLM-4.7-Flash de unsloth; la capa MTP `model-00048-of-00048.safetensors` y los tokenizers; los 2507 de unsloth) dan el mismo SHA-256 (`X-Linked-Etag`, y la ruta del CDN es el propio hash).
- URL: `https://www.modelscope.cn/models/<dueño>/<repo>/resolve/master/<fichero>`; redirige a `cdn-lfs-cn-1.modelscope.cn` y responde **206** a peticiones con `Range`. Los dueños son los mismos que en Hugging Face salvo `zai-org` → `ZhipuAI`.
- La API de listados de ModelScope corta con «demasiadas peticiones» enseguida: no se usa.
- Velocidad medida desde este PC (200 MB del 14B): Hugging Face 42 MB/s, ModelScope 11 MB/s.
- Seguridad: cada pieza y cada cabecera se comprueba contra un SHA-256 compilado en el ejecutable (manifiestos con `include_str!`), y cada fichero entero contra el SHA fijado en `models.rs`. Una fuente maliciosa o rota solo hace perder ancho de banda. ModelScope no añade riesgo.

## Objetivos

- Bajar de las dos fuentes a la vez: más rápido cuando Hugging Face limita, y sin pararse si una falla o se atasca.
- Ningún byte aceptado sin su SHA-256, como hoy.

## No objetivos

- Piezas pedidas a otros nodos (parte (b), aparte).
- Copias locales de GGUF (parte (c), aparte).
- Varias conexiones a la misma fuente.
- Elegir fuentes por configuración (sin opción nueva para el usuario; si hace falta para tests, una variable de entorno).

## Antiobjetivos

- Que una fuente lenta frene a la rápida (p. ej. esperar a que acabe su pieza para terminar la descarga, si la otra ya está libre y podría repetirla).
- Aceptar bytes sin comprobar, o mezclar en una pieza bytes de dos fuentes sin poder decir cuál falló.

## Enfoques considerados

- **A. Solo de reserva:** Hugging Face y, si falla, ModelScope. Sencillo, pero nunca más rápido.
- **B. Las dos a la vez, pieza a pieza (elegido por el usuario).** Una cola común de piezas y un trabajador por fuente; cada uno coge la siguiente pieza al quedar libre, así la rápida baja más. Cada pieza viene entera de una fuente: si falla su SHA, se sabe cuál falló.
- **C. Trozo a trozo dentro de cada pieza.** Aprovecha algo mejor una pieza grande, pero un SHA fallido no dice qué fuente lo dio. Más complejo por poca ganancia.

## Cómo (lo decidido)

1. **Espejos de una URL:** una función que, dada la URL de Hugging Face de un fichero del manifiesto o de `models.rs`, da la lista de fuentes `[Hugging Face, ModelScope]` (la de ModelScope derivada: `huggingface.co/<d>/<r>/resolve/main/<f>` → `modelscope.cn/models/<d'>/<r>/resolve/master/<f>`, con `zai-org` → `ZhipuAI`). Las URL que no siguen ese patrón (p. ej. las de las bibliotecas CUDA) se quedan con una sola fuente.
2. **Piezas (`fetch_missing` en `auto.rs`, `PieceStore::fetch` en `store.rs`):** las piezas que faltan van a una cola; hay un trabajador por fuente, cada uno coge la siguiente pieza y la baja entera de su fuente (con los reintentos por trozo de hoy). Si la pieza falla (red o SHA), vuelve a la cola marcada para que la coja **la otra** fuente; la fuente que falló queda apartada un rato (backoff) y vuelve después. La descarga acaba cuando no quedan piezas; falla solo si una pieza ha fallado en todas las fuentes.
3. **Al final, la rápida no espera a la lenta:** cuando la cola está vacía y la fuente rápida queda libre mientras la lenta aún baja la última pieza, la rápida puede pedir esa misma pieza; gana la primera que la guarda verificada (el almacén ya admite descargas concurrentes de la misma pieza: cada una escribe su `.part` y renombra).
4. **Cabeceras y ficheros enteros** (`PieceStore::header`, `models::download`: el borrador 0.6B, los tokenizers): se piden a la primera fuente y, si fallan tras sus reintentos, a la siguiente. `download` mantiene su reanudación del `.part` (los bytes son los mismos en las dos fuentes, así que puede seguir desde otra).
5. **`cancel`** sigue parando la descarga entre piezas, como hoy.
6. **Registro:** el log dice qué fuente bajó cada lote (bytes y velocidad por fuente) y cuándo una fuente queda apartada y por qué.

## Cómo quedó (24-nov, tras las revisiones)

- `PieceStore::fetch` (una pieza suelta: los extremos y el MTP del cliente) prueba las fuentes una tras otra, no a la vez: desviación aceptada, una pieza suelta no gana con dos hilos.
- Al cancelar (`cancel`), las piezas en curso tienen 5 s de margen para terminar; después la llamada vuelve sin esperar a los hilos, y lo que bajen tarde no se guarda (la comprobación y el renombrado van bajo el mismo cerrojo con el que `wait` marca el final). Tras cancelar no hay reintentos ni descansos.
- Una fuente que falla 3 piezas seguidas descansa 60 s entre piezas en vez de los 5–10 s, pero no sale de la descarga.
- Un fichero entero que otra fuente dejó a medias y que no pasa el SHA se baja una vez más desde cero.

## Lo que queda al constructor

- La forma concreta de la cola y los trabajadores (hilos, pues la descarga es síncrona hoy con `ureq`), el backoff de una fuente apartada y los nombres.
- Los tests: con el servidor de pruebas local de `store.rs`/`models.rs`, dos fuentes, una que falla, una que da bytes malos, una lenta; la descarga acaba con todas las piezas verificadas y la mala no entra.
