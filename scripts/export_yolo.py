"""Exporta YOLO11n a ONNX (320x320) para detección de personas en core/."""

from pathlib import Path
import shutil
from ultralytics import YOLO


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "platforms" / "android" / "app" / "src" / "main" / "assets" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    target_onnx = out_dir / "yolo_person.onnx"

    model = YOLO("yolo11n.pt")
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=320,
            simplify=True,
            opset=17,
            dynamic=False,
        )
    )
    shutil.move(str(exported_path), str(target_onnx))
    print(f"[OK] YOLO11n exportado en: {target_onnx}")


if __name__ == "__main__":
    main()
