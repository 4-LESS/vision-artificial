"""Genera un marcador ArUco DICT_4X4_50 imprimible a escala real (0.10 m)."""

import argparse
from pathlib import Path
import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generar marcador ArUco DICT_4X4_50.")
    parser.add_argument("--id", type=int, default=0, help="ID del marcador (0-49).")
    parser.add_argument("--size-px", type=int, default=1181, help="Tamano en px (1181px @ 300DPI = 10cm).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(aruco_dict, args.id, args.size_px)

    border = int(args.size_px * 0.15)
    canvas = np.full((args.size_px + 2 * border, args.size_px + 2 * border), 255, dtype=np.uint8)
    canvas[border : border + args.size_px, border : border + args.size_px] = marker

    out_path = out_dir / f"aruco_4x4_50_id{args.id}_10cm_300dpi.png"
    cv2.imwrite(str(out_path), canvas)
    print(f"[OK] Marcador generado en: {out_path} (imprimir sin escalar al 100% a 300 DPI)")


if __name__ == "__main__":
    main()
