# Un solo ejecutable que elige su variante — diseño corto (2026-11-23)

## Por qué

Hoy hay dos ejecutables: el de CPU (`cargo build --release`) y el de GPU
(`build-cuda.bat`), y quien lo recibe tiene que saber cuál le toca. En la
primera prueba por internet, un compañero con una RTX 4050 ejecutó el de GPU
(compilado con CUDA 13.4) con el driver 571.96 y el nodo calculó en la CPU
sin decir por qué: CUDA 13 pide un driver ≥ 580. Se quiere lo que hace Ollama
para el usuario: **se descarga una sola cosa, se ejecuta, y el programa detecta
la gráfica (de cualquier marca) y usa lo que le corresponde**, avisando cuando
no puede.

## Objetivos

- El usuario arranca siempre `iamule.exe`; nunca elige variante.
- Detecta la gráfica de cualquier fabricante (NVIDIA, AMD, Intel) al arrancar.
- Si no puede usar la gráfica, lo dice y por qué (driver viejo, sin backend
  para esa marca todavía…), y sigue en la CPU.
- Variante y puerta de entrada son siempre de la misma compilación (misma
  versión de red): la variante va fijada por tamaño y SHA-256, como las piezas
  de los modelos y las DLL de NVIDIA.
- Mientras el repositorio sea privado, funciona con las dos piezas en el zip;
  cuando sea público, la puerta de entrada se baja la variante de la release de
  GitHub.

## No objetivos

- Arquitectura de núcleo + backends como librerías (modelo Ollama por dentro):
  descartada por ahora, pide sacar candle de 13 ficheros de `iamule` detrás de
  una interfaz estrecha.
- Vulkan: llegará como una variante más; aquí solo se deja el sitio en la tabla.
- Actualizaciones automáticas: una versión nueva es un zip nuevo.
- Linux/macOS: la detección y el relevo son para Windows; en el resto, sin
  cambios (la puerta de entrada no releva). Actualizado el 2026-11-29: el relevo
  también existe en Linux x86-64 y las demás plataformas tienen su backend; ver
  `2026-11-29-plataformas-design.md`.

## Enfoques considerados

1. **Núcleo + backends como librerías** (Ollama, llama.cpp `GGML_BACKEND_DL`):
   lo más limpio por dentro, pero es una reestructuración de días/semanas.
2. **La puerta de entrada es el ejecutable de CPU y releva en la variante**
   (elegido): mismo resultado para el usuario, cambio pequeño; por dentro hay
   un ejecutable por variante.
3. Un lanzador aparte, distinto de los dos ejecutables: un tercer binario sin
   ventaja sobre el 2.

## Qué se hace

### Detección (en el ejecutable de CPU)

- Gráficas por la lista de Windows (DXGI, `EnumAdapters1`): fabricante por
  `VendorId` (0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel), nombre y memoria
  dedicada; se ignora el adaptador por software (Microsoft Basic Render).
  No necesita librerías de ningún fabricante.
- Con una NVIDIA: carga `nvcuda.dll` y pide `cuDriverGetVersion`; hace falta
  ≥ 12080 (CUDA 12.8, driver ≥ 570).

| Lo que hay | Qué hace |
|---|---|
| NVIDIA, driver ≥ 570 | relevo en `iamule-cuda12.exe` (la variante comprueba ella misma la capacidad ≥ 8.6 y las DLL, como hoy; si no, CPU con su aviso) |
| NVIDIA, driver < 570 o `nvcuda.dll` no carga | aviso «la <nombre> necesita un driver de NVIDIA ≥ 570 (tienes <versión>); calculando en la CPU» y sigue en CPU |
| AMD, Intel | aviso «todavía no hay backend para la <nombre>; calculando en la CPU» y sigue en CPU |
| nada | CPU, sin aviso |

Con varias gráficas, manda la primera NVIDIA usable.
`IAMULE_DEVICE=cpu` salta la detección (CPU sin avisos).

### Relevo

- Windows no tiene `exec`: la puerta de entrada lanza la variante con los mismos
  argumentos y la misma consola (entrada/salida heredadas), ignora Ctrl+C
  mientras espera (la consola se lo manda también a la variante, que es quien
  para) y sale con su código de salida.
- La variante (compilada con `cuda`) nunca releva: el código de relevo solo
  existe sin la feature `cuda`.
- Releva solo en las órdenes que calculan (las mismas que hoy preparan la GPU:
  `serve`, sin orden, `test`, `bench`, y `ask`/`api` con `--local`); `status`,
  `plan`, `join`, `help`… no detectan nada ni piden descargar la variante.
  (Cambiado al escribir el plan: antes decía «todas salvo `help`».)

### De dónde sale la variante

- Junto al ejecutable: `iamule-cuda12.exe`. Si está y su tamaño y SHA-256
  coinciden con los fijados, se usa.
- Si no está (o no coincide): se descarga de la release de GitHub de esta
  versión (URL fijada al compilar), preguntando antes salvo `-y`, con la misma
  rutina que las DLL de NVIDIA. Mientras el repositorio es privado, la descarga
  falla: aviso «no encuentro la variante de GPU (<motivo>); calculando en la
  CPU» y sigue en CPU.
- Tamaño y SHA-256 de la variante se fijan al compilar la puerta de entrada
  (variables de entorno leídas con `option_env!`). Sin ellas (un
  `cargo build --release` normal) no hay relevo: el comportamiento de hoy.

### Compilar y repartir

- `release.bat` (nuevo): compila la variante con `build-cuda.bat` (CUDA 12.8),
  la copia como `iamule-cuda12.exe`, calcula su tamaño y SHA-256, compila la
  puerta de entrada con esos valores y deja `iamule-<versión>-windows.zip` con
  los dos ejecutables.
- La variante sigue bajándose sus DLL de NVIDIA en la carpeta `cuda` junto al
  ejecutable, como hoy.

## Cómo se comprueba

- Tests de la tabla de decisión con gráficas y versiones de driver simuladas
  (sin tocar DXGI ni `nvcuda`).
- Test de que una variante con un byte cambiado no se usa.
- En el portátil (sin NVIDIA): el zip arranca en CPU sin avisos; con la
  variante borrada, igual.
- En el PC del compañero (RTX 4050, driver 571.96): releva en la variante y
  calcula en la gráfica; con un driver < 570 simulado, avisa.
- Puertas de calidad del proyecto (tests, clippy sin avisos, fmt).

## Lo que queda al implementador

- Cómo llamar a DXGI (crate `windows` o `windows-sys`, la que ya esté en el
  árbol) y a `cuDriverGetVersion` (`libloading`, ya en el árbol).
- Texto exacto de los avisos, en inglés como el resto de mensajes del programa.
