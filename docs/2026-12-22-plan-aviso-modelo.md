# Aviso antes de subir a un modelo más potente

Aprobado el 2026-12-22. La app de escritorio pregunta «La red puede con X. Cambiar y descargar / Ahora no».

## Comportamiento

- Sin respuesta: sigue sirviendo el modelo actual, sin límite de tiempo.
- La bajada sigue siendo automática.
- Si el modelo mayor ya tiene alguna pieza de nodo en disco, sube sin preguntar.
- El primer arranque (sin nada en disco ni aceptado) elige libremente; ese peldaño queda como tope.
- «Ahora no»: se guarda el id; vuelve a preguntar si el candidato es otro o pasados 7 días. Persiste entre reinicios.
- «Sí»: persistente (fichero y, después, piezas en disco).
- Línea de comandos, panel web y cliente que coordina: sin cambios.
- Se acepta que unos nodos suban y otros se queden en el modelo anterior.

## Idea

El consentimiento es la máscara `accepts` que el nodo ya anuncia: un peldaño no aceptado queda fuera de ella. `Choice::step_within` no cambia y no hay protocolo nuevo.

## Cambios

- `iamule-control/src/mode.rs`: `UPGRADE_FILE = "iamule-ui-upgrade.txt"` (id del modelo más potente aceptado; se lee con `read_selected`).
- `iamule-control/src/supervisor.rs`: `Spec.ask_upgrade` (= `owner == Owner::App`); `child_args` añade `--ask-upgrade` al nodo.
- `iamule/src/main.rs`: flag `--ask-upgrade`; `ladder_auto` calcula el tope inicial = menor índice entre los peldaños con alguna pieza de nodo en disco (`manifest.node_pieces()` + `store.has`, no `disk_bytes()`) y el del fichero; `usize::MAX` si no hay ninguno; sondeo cada 2 s (como `changed_choice`) con `fetch_min` sobre un `Arc<AtomicUsize>`.
- `iamule/src/auto.rs`: `AutoLadder.ceiling: Option<Arc<AtomicUsize>>` (`None` = como hoy); máscara efectiva `accepts & (ALL_RUNGS << tope)` (entera si tope ≥ 8), usada en `climb()` (oferta propia y `step_within`) y en `announcement()`; si `before.is_none()`, `fetch_min(rung)`; `announce_offer()` reanuncia también cuando cambia la máscara.
- `iamule/src/ladder.rs`: método puro `affordable_if_all_accept` (como `affordable`, con `ALL_RUNGS` en las ofertas con máscara distinta de 0).
- `iamule/src/ui_status.rs`: `ModelState.upgrade: Option<String>` (`serde(default)`): el más potente entre `affordable_if_all_accept` y `network_rung` de los votos, solo si supera al servido, el nodo propio no lo acepta y su máscara no es 0.
- `iamule-desktop`: campo en `status.rs`; función pura «¿mostrar?» (declinado y fecha en `iamule-ui-upgrade-asked.txt`, y descargas permitidas); banda en `ui/app.slint` como la de `reach-notice`, con dos botones; traducciones.
- `README.md` y `README.es.md`.
- Opcional: `network_fit` usa el mismo cálculo hipotético para peldaños por encima del propio, para que las barritas no contradigan el aviso.

## Pruebas

- `ladder.rs`: el cálculo hipotético ve el peldaño que `affordable` no ve.
- `auto.rs` (arnés con `rungs.accepts`): con tope se queda y sigue sirviendo; al aceptar reanuncia y sube tras `up_after`; no sigue a la mayoría hasta aceptar; la bajada no se bloquea; la primera elección fija el tope; `ceiling: None` como hoy.
- `main.rs`: tope inicial desde disco y fichero.
- `supervisor.rs`: la app lleva `--ask-upgrade`, el panel no.
- `ui_status.rs` y escritorio: presencia del aviso, «¿mostrar?», banda y traducciones.
