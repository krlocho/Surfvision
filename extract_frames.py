"""Extrae N frames diversos de un stream de YouTube/HLS para etiquetar.

Uso:
    python extract_frames.py <youtube-url> <output-dir> [--count N] [--interval SEC] [--prefix NAME]

Ejemplos:
    # 200 frames de explore.org cada 30 segundos (~1.5h de stream)
    python extract_frames.py https://www.youtube.com/watch?v=iHw4jLNvUJA frames/explore --count 200 --interval 30

    # 150 frames de Surfline cada 45 segundos (cubre varios spots por la rotación)
    python extract_frames.py https://www.youtube.com/watch?v=hm9iAviOZ20 frames/surfline --count 150 --interval 45 --prefix sl
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2


def find_ytdlp() -> str:
    venv_ytdlp = os.path.join(os.path.dirname(sys.executable), "yt-dlp")
    if os.path.exists(venv_ytdlp):
        return venv_ytdlp
    sys_ytdlp = shutil.which("yt-dlp")
    if sys_ytdlp:
        return sys_ytdlp
    sys.exit("yt-dlp no encontrado. Instala con: pip install yt-dlp")


def resolve_stream(url: str) -> str:
    ytdlp = find_ytdlp()
    print(f"Resolviendo stream: {url}")
    result = subprocess.run(
        [ytdlp, "-f", "best[height<=1080]/best", "--get-url", "--no-warnings", url],
        capture_output=True, text=True, timeout=90,
    )
    if result.returncode != 0:
        sys.exit(f"yt-dlp error: {result.stderr}")
    return result.stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url", help="URL de YouTube/HLS")
    p.add_argument("output_dir", help="Carpeta de salida")
    p.add_argument("--count", type=int, default=200, help="Número de frames a guardar (default 200)")
    p.add_argument("--interval", type=float, default=30, help="Segundos entre frames (default 30)")
    p.add_argument("--prefix", type=str, default="frame", help="Prefijo de nombres (default frame)")
    p.add_argument("--quality", type=int, default=92, help="Calidad JPEG 1-100 (default 92)")
    args = p.parse_args()

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stream_url = resolve_stream(args.url)
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir el stream: {stream_url}")
    print(f"Stream abierto. Capturando {args.count} frames cada {args.interval}s en {out_dir}")
    print(f"Tiempo estimado: ~{(args.count * args.interval) / 60:.1f} min\n")

    saved = 0
    last_save = 0.0
    started = time.time()
    last_print = started

    while saved < args.count:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Frame perdido, reabriendo capture…")
            cap.release()
            time.sleep(2)
            cap = cv2.VideoCapture(stream_url)
            continue

        now = time.time()
        if (now - last_save) >= args.interval:
            ts = int(now)
            fname = out_dir / f"{args.prefix}_{ts}_{saved:04d}.jpg"
            cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            saved += 1
            last_save = now
            print(f"  [{saved:>4}/{args.count}] {fname.name}  ({frame.shape[1]}x{frame.shape[0]})")

        if (now - last_print) > 30:
            elapsed = (now - started) / 60
            remaining = ((args.count - saved) * args.interval) / 60
            print(f"  ... {elapsed:.1f}min transcurridos, ~{remaining:.1f}min restantes")
            last_print = now

    cap.release()
    print(f"\nDone! {saved} frames en {out_dir}")
    print(f"Súbelos a Roboflow: https://app.roboflow.com")


if __name__ == "__main__":
    main()
