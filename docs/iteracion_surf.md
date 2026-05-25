# Iteración 1 — Detección de surfistas (trabajo previo y lecciones aprendidas)

> Esta sección documenta la **primera iteración** del proyecto, centrada en la detección
> de surfistas. No alcanzó la fiabilidad necesaria por una limitación física del problema,
> y motivó el **pivote** al escenario actual (detección de bañistas y zonas peligrosas en
> playa). Se conserva porque la mayor parte de la infraestructura desarrollada se reutiliza,
> y porque el proceso de diagnóstico y decisión forma parte del valor del proyecto.

## Objetivo inicial

Detectar y contar **surfistas** en cámaras de surf emitidas en directo por YouTube
(*Surfline rotating cam*, *Banzai Pipeline*) y mostrarlo en un panel en tiempo real.

- **Detección**: YOLOv8 (ultralytics).
- **Seguimiento**: ByteTrack a través de la librería *supervision*.
- **Interfaz**: dashboard FastAPI + WebSocket con vídeo y estadísticas en vivo.
- **Modelo**: `surf_multi.pt`, multi-clase, con las clases `{0: surfable_wave, 1: surfer}`.

## El problema raíz (diagnóstico)

En las cámaras disponibles los surfistas ocupaban apenas **~8-12 píxeles** de ancho, muy
cerca del **suelo de detección** de un detector YOLO. El modelo llegaba a verlos, pero con
una confianza muy baja (0,1-0,3), de modo que se le escapaban con frecuencia y, a la vez,
producía **falsos positivos** (un espigón y unos postes se confundían con surfistas). La
clase `surfable_wave` (olas) tenía una detección especialmente débil e intermitente.

La conclusión del diagnóstico es que se trataba de un **límite físico** (el tamaño del
objeto en píxeles), no de un error de programación.

## Mediciones de recall

Pruebas reales sobre un mismo fotograma, variando la resolución de inferencia (`imgsz`) y
el umbral de confianza (`conf`):

| Configuración            | Surfistas detectados |
|--------------------------|----------------------|
| imgsz 1280 · conf 0,15   | 1                    |
| imgsz 1536 · conf 0,15   | 3                    |
| imgsz 1536 · conf 0,10   | 5                    |

Subir la resolución de inferencia **casi duplica** el recall, pero el techo se mantiene bajo:
un objeto de 8 px nunca será detectable de forma fiable al 100 %.

## Ingeniería aplicada

Para exprimir al máximo el modelo sin reentrenar se probaron varias técnicas:

- **Inferencia a alta resolución** (`imgsz 1536` frente a 1280): casi duplica el recall.
- **SAHI** (*Slicing Aided Hyper Inference*) con *slices* pequeños de 256 px, que hacen un
  "zoom" efectivo sobre los objetos diminutos.
- **Despliegue en GPU en la nube (RunPod)** con una NVIDIA RTX PRO 4000 *Blackwell* (sm_120).
  Requirió instalar PyTorch con CUDA 12.8 (`torch 2.11.0+cu128`), porque la versión
  preinstalada (cu124) no soportaba esa arquitectura y fallaba con *"no kernel image"*.
- **Streaming MJPEG** (`multipart/x-mixed-replace`) en lugar de descargar un JPEG por
  fotograma, para eliminar el retardo del vídeo en el panel remoto.
- **Corrección de la sincronía** entre las cajas de detección y el vídeo: se cambió el
  consumo del *buffer* de fotogramas, de coger el más antiguo (FIFO) a coger el **más
  reciente descartando el atasco**, de modo que las cajas no quedaran segundos por detrás
  del surfista.
- Se grabaron además varios *loops* de demostración (Surfline, Hawaii/Pipeline) para
  disponer de material variado.

## Resultados y conclusión

Tras las mejoras se pasó de detectar 1-2 surfistas a 3-4, con la GPU Blackwell en torno al
65 % de uso y **sin coste de entrenamiento**. Sin embargo, el recall siguió siendo
insuficiente e inconsistente, en especial para la clase de olas.

La conclusión es que la limitación es **física** (el objeto es demasiado pequeño en la
imagen) y que reentrenar con la misma distribución de surfistas diminutos no lo resolvería.

## Decisión de pivote

Se decidió cambiar el escenario a **detectar bañistas/personas en una webcam de playa que
se vea bien** (objetos de 40 px o más, donde la clase `person` de COCO funciona de fábrica)
y construir un sistema de **detección de zonas peligrosas** que avisa cuando hay mucha gente
concentrada o cuando hay olas.

Es el **mismo proyecto y casi la misma infraestructura** (zonas, reglas, acciones,
seguimiento, histórico, panel) re-enfocada hacia un problema tratable. El modo surf no se
elimina: queda como una **configuración/escenario conmutable** del sistema, lo que de paso
refuerza el carácter configurable y multi-modelo de la solución.
