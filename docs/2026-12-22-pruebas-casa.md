# Pruebas en casa para la 0.12.2 (RTX 3060 Ti 8 GB)

Fecha: 2026-12-22. Todo lo que no necesita GPU ya está hecho y en verde en el PC del trabajo: #201, #213, #228, #230 y #229.

## 1. Compilar

```powershell
git fetch origin
git switch main
build-cuda.bat
cargo fmt --check
cargo clippy --all-targets --release
cargo test --release -- --skip models::tests
```

Esperado: sin avisos y sin fallos. Si hay un nodo abierto, pararlo antes (Windows bloquea el ejecutable). No matar `iamule.exe` por nombre.

## 2. Modelos nuevos

Los comandos, resultados esperados y el orden de sospecha si algo falla están en la sección 5 de [el plan de #201 y #213](2026-12-22-plan-201-213.md) (sin el `git switch issue-213`: ya está en `main`). En resumen:

1. Descargar `nemotron-cascade-3-30b-a3b` (18,9 GB) y `muse-glimmer-1.5-30b` (15,7 GB).
2. Tests `--ignored` de cabeceras, marcas y recortes. `IAMULE_TEST_MODEL` tiene que apuntar a **un fichero** de la carpeta de modelos, no a la carpeta: se usa su carpeta padre.
3. Paridad con llama.cpp b12835 en CPU y GPU.
4. Uso real y una vuelta de herramientas. En Glimmer, mirar además que el modelo elige destinatario solo (la respuesta llega sin marcas, y las llamadas se reconocen): no se ha ejecutado nunca.
5. Velocidad frente a `llama-bench`.

El recorte de Glimmer no conserva `final_logit_softcapping`: ese ajuste solo lo comprueba el modelo entero.

## 3. Créditos entre los dos PC

Con la 0.12.2 compilada en los dos:

1. Hacer varias preguntas desde un PC que se sirvan en parte en el otro. En «Créditos» de ambos aparecen capas-token dadas, recibidas y confirmadas, y la prioridad por par.
2. Descargar en un PC un modelo que el otro ya tenga: aparecen las filas de trozos de modelo (dados, confirmados, recibidos).
3. Comprobar que la pantalla «Créditos» no da errores con un nodo recién arrancado.

## 4. Después, la escalera

Propuesta pendiente de las pruebas: Qwen4-35B-A3B como peldaño más alto y Muse Glimmer entre GLM-4.7-Flash y Qwen3-14B. Cambia la versión de red, así que se hace una sola vez y antes de publicar. DeepSeek V4.x no está implementado.
