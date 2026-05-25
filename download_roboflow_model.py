"""Descarga un modelo de Roboflow Universe usando el SDK y lo copia a models/.

Uso:
    python download_roboflow_model.py \\
        --api-key TU_API_KEY \\
        --workspace ethanswrokspace \\
        --project surf-check \\
        --version 1 \\
        --dest models/surf-check.pt
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api-key", required=True, help="Roboflow private API key")
    p.add_argument("--workspace", required=True, help="ej: ethanswrokspace")
    p.add_argument("--project", required=True, help="ej: surf-check")
    p.add_argument("--version", type=int, required=True, help="ej: 1")
    p.add_argument("--dest", default="models/surf-check.pt", help="destino dentro del proyecto")
    args = p.parse_args()

    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("Falta el paquete 'roboflow'. Instala: ./venv/bin/pip install roboflow")

    print(f"Conectando a Roboflow Universe…")
    rf = Roboflow(api_key=args.api_key)
    project = rf.workspace(args.workspace).project(args.project)
    version = project.version(args.version)

    print(f"Descargando modelo {args.workspace}/{args.project} v{args.version}…")
    # El SDK descarga las weights al instanciar el modelo
    model = version.model
    print(f"Modelo: {model}")

    # Buscar el .pt descargado. El SDK lo deja en el cwd actual o cache de Roboflow.
    candidates = [
        PROJECT_ROOT / f"{args.project}-{args.version}/weights/best.pt",
        PROJECT_ROOT / f"{args.project}/weights/best.pt",
        Path.cwd() / f"{args.project}-{args.version}/weights/best.pt",
        Path.cwd() / f"{args.project}/weights/best.pt",
        Path.home() / ".roboflow" / "cache" / args.workspace / args.project / str(args.version) / "weights" / "best.pt",
    ]
    # Búsqueda recursiva si no encontramos
    if not any(c.exists() for c in candidates):
        for root in (PROJECT_ROOT, Path.cwd(), Path.home() / ".roboflow"):
            if root.exists():
                for pt in root.rglob("*.pt"):
                    if args.project in str(pt).lower() or "weights" in str(pt):
                        candidates.append(pt)

    found = None
    for c in candidates:
        if c.exists():
            found = c
            print(f"Encontrado .pt en: {c}  ({c.stat().st_size / 1e6:.1f} MB)")
            break

    if found is None:
        print("\n⚠️ No encuentro automáticamente el .pt descargado.")
        print("Busca manualmente con: find ~ ~/code -name 'best.pt' -path '*surf-check*' 2>/dev/null")
        print(f"Y muévelo a: {args.dest}")
        return

    dest = Path(args.dest)
    if not dest.is_absolute():
        dest = PROJECT_ROOT / dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(found, dest)
    print(f"\n✅ Copiado a: {dest}")
    print(f"\nVerificando que carga…")
    from ultralytics import YOLO
    m = YOLO(str(dest))
    print(f"  classes:    {list(m.names.values())}")
    print(f"  imgsz pref: {getattr(m, 'overrides', {}).get('imgsz', 'n/a')}")
    print(f"\nListo. Cambia al modelo en el dashboard usando el selector.")


if __name__ == "__main__":
    main()
