"""Exporta YOLO11n / YOLO11s a ONNX hacia dist/models/ (y assets/models/ para 320)."""

import argparse
from pathlib import Path
import shutil
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Exportar YOLO11 a ONNX.")
    parser.add_argument("--model", default="yolo11n.pt", help="Modelo base (yolo11n.pt, yolo11s.pt).")
    parser.add_argument("--imgsz", type=int, default=320, help="Tamano de entrada cuadrado (320, 640).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    dist_models = repo_root / "dist" / "models"
    dist_models.mkdir(parents=True, exist_ok=True)

    stem = Path(args.model).stem
    target_dist = dist_models / f"{stem}_{args.imgsz}.onnx"

    model = YOLO(args.model)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            simplify=True,
            opset=17,
            dynamic=False,
        )
    )
    shutil.move(str(exported_path), str(target_dist))
    print(f"[OK] {stem} ({args.imgsz}) exportado en: {target_dist}")


if __name__ == "__main__":
    main()
