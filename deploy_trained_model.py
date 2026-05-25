"""Copia un .pt entrenado al directorio models/ del proyecto y verifica que carga.

Uso:
    # Default (modelo actual surf-spotting):
    python deploy_trained_model.py ~/Downloads/best.pt

    # Custom destino (surf-check de Roboflow Universe):
    python deploy_trained_model.py ~/Downloads/surf-check.pt --dest models/surf-check.pt

    # Fine-tune nuevo:
    python deploy_trained_model.py ~/Downloads/best.pt --dest models/surfer_finetuned.pt
"""
import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src", help="Ruta del .pt descargado")
    p.add_argument(
        "--dest",
        default="models/surfer_yolov8m.pt",
        help="Ruta destino relativa al proyecto (default: models/surfer_yolov8m.pt)",
    )
    args = p.parse_args()

    src = Path(args.src).expanduser().resolve()
    if not src.exists():
        sys.exit(f"No existe: {src}")

    # Resolver destino. Si es relativo, se ancla al proyecto.
    dest_arg = Path(args.dest).expanduser()
    dest = dest_arg if dest_arg.is_absolute() else (PROJECT_ROOT / dest_arg)
    dest.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src, dest)
    print(f"Copiado a: {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")

    print("\nVerificando que carga…")
    from ultralytics import YOLO

    model = YOLO(str(dest))
    print(f"  classes:    {list(model.names.values())}")
    print(f"  imgsz pref: {getattr(model, 'overrides', {}).get('imgsz', 'n/a')}")
    print(f"  device:     {model.device}")
    print("\nListo. Si el server está corriendo, reinícialo o usa el selector de modelos en el dashboard.")


if __name__ == "__main__":
    main()
