"""Renombra las clases del dataset surf-check-1 para alinearlas con tu convención.

Mapeo:
    0 breaking-wave    → DROP (no es surfeable)
    1 nonbreaking-wave → DROP (no es surfeable)
    2 pocket           → 1 surfable_wave
    3 surfer           → 0 surfer
    4 surfer-riding    → 0 surfer

Output:
    Crea un nuevo dataset en datasets/surf-check-clean/ con la misma estructura
    (train/valid/test) pero solo con las 2 clases finales: surfer, surfable_wave.

Uso:
    python remap_surfcheck_labels.py
"""
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
SRC = PROJECT_ROOT / "datasets" / "surf-check-1"
DST = PROJECT_ROOT / "datasets" / "surf-check-clean"

# class_id viejo → class_id nuevo. None = drop esa anotación.
REMAP = {
    0: None,   # breaking-wave
    1: None,   # nonbreaking-wave
    2: 1,      # pocket → surfable_wave
    3: 0,      # surfer → surfer
    4: 0,      # surfer-riding → surfer
}
NEW_CLASS_NAMES = ["surfer", "surfable_wave"]


def remap_label_file(src: Path, dst: Path) -> tuple[int, int]:
    """Returns (kept, dropped) annotation counts."""
    if not src.exists():
        return 0, 0
    kept = 0
    dropped = 0
    new_lines: list[str] = []
    for line in src.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        old_cid = int(parts[0])
        new_cid = REMAP.get(old_cid)
        if new_cid is None:
            dropped += 1
            continue
        new_lines.append(f"{new_cid} " + " ".join(parts[1:]))
        kept += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
    return kept, dropped


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"No existe {SRC}")
    if DST.exists():
        print(f"Limpiando destino previo: {DST}")
        shutil.rmtree(DST)

    total_kept = 0
    total_dropped = 0
    images_kept = 0
    images_with_no_labels = 0

    for split in ("train", "valid", "test"):
        src_imgs = SRC / split / "images"
        src_lbls = SRC / split / "labels"
        if not src_imgs.exists():
            continue
        dst_imgs = DST / split / "images"
        dst_lbls = DST / split / "labels"
        dst_imgs.mkdir(parents=True, exist_ok=True)
        dst_lbls.mkdir(parents=True, exist_ok=True)

        for img in src_imgs.iterdir():
            if not img.is_file():
                continue
            lbl = src_lbls / (img.stem + ".txt")
            # Copia la imagen
            shutil.copy2(img, dst_imgs / img.name)
            # Remap labels
            kept, dropped = remap_label_file(lbl, dst_lbls / (img.stem + ".txt"))
            total_kept += kept
            total_dropped += dropped
            if kept == 0:
                images_with_no_labels += 1
            else:
                images_kept += 1

        print(f"  [{split}] OK")

    # Nuevo data.yaml
    yaml_text = (
        "names:\n"
        + "\n".join(f"- {n}" for n in NEW_CLASS_NAMES)
        + f"\nnc: {len(NEW_CLASS_NAMES)}\n"
        "train: ../train/images\n"
        "val: ../valid/images\n"
        "test: ../test/images\n"
    )
    (DST / "data.yaml").write_text(yaml_text)

    # README explicativo
    (DST / "README.md").write_text(
        f"# surf-check (clean)\n\n"
        f"Dataset surf-check-1 remapeado a 2 clases para SurfVision.\n\n"
        f"## Clases\n"
        f"- 0: surfer (mergea surfer + surfer-riding)\n"
        f"- 1: surfable_wave (renombrado de pocket)\n\n"
        f"## Eliminadas\n"
        f"- breaking-wave\n- nonbreaking-wave\n\n"
        f"## Stats\n"
        f"- Anotaciones conservadas: {total_kept}\n"
        f"- Anotaciones descartadas: {total_dropped}\n"
        f"- Imágenes con labels: {images_kept}\n"
        f"- Imágenes sin labels (negativos): {images_with_no_labels}\n"
    )

    print(f"\n=== Resumen ===")
    print(f"  Destino:                {DST}")
    print(f"  Imágenes con labels:    {images_kept}")
    print(f"  Imágenes sin labels:    {images_with_no_labels} (útiles como negativos)")
    print(f"  Anotaciones conservadas: {total_kept}")
    print(f"  Anotaciones descartadas: {total_dropped}")
    print(f"  Clases finales:         {NEW_CLASS_NAMES}")
    print(f"\nListo. Sube {DST.relative_to(PROJECT_ROOT)} a Roboflow.")


if __name__ == "__main__":
    main()
