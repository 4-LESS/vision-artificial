"""Exporta Depth Anything V2 Small en FP32 (multiplo de 14) y cuantizacion INT8 selectiva."""

import argparse
from pathlib import Path
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from transformers import AutoModelForDepthEstimation


def export_fp32(size: int, out_path: Path) -> None:
    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    model = AutoModelForDepthEstimation.from_pretrained(model_id).eval()
    dummy_input = torch.randn(1, 3, size, size, dtype=torch.float32)

    class DepthWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).predicted_depth

    wrapper = DepthWrapper(model).eval()
    torch.onnx.export(
        wrapper,
        (dummy_input,),
        str(out_path),
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        opset_version=17,
        do_constant_folding=True,
    )
    loaded = onnx.load(str(out_path), load_external_data=True)
    onnx.save(loaded, str(out_path), save_as_external_data=False)
    data_file = out_path.with_suffix(".onnx.data")
    if data_file.exists():
        data_file.unlink()
    print(f"[OK] FP32 exportado en: {out_path}")


def quantize_int8_selective(fp32_path: Path, int8_path: Path) -> None:
    model = onnx.load(str(fp32_path))
    exclude_nodes = []
    for node in model.graph.node:
        if node.op_type in ("LayerNormalization", "Softmax"):
            if node.name:
                exclude_nodes.append(node.name)
        if any("head" in out_name.lower() or "predicted_depth" in out_name.lower() for out_name in node.output):
            if node.name:
                exclude_nodes.append(node.name)

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=list(set(exclude_nodes)),
    )
    print(f"[OK] INT8 selectivo exportado en: {int8_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exportar Depth Anything V2 Small (FP32 / INT8).")
    parser.add_argument("--size", type=int, default=224, help="Tamano cuadrado multiplo de 14 (196, 224, 252).")
    parser.add_argument("--quantize", choices=["fp32", "int8", "both"], default="both")
    args = parser.parse_args()

    if args.size <= 0 or args.size % 14 != 0:
        raise ValueError(f"--size debe ser multiplo de 14 (ej. 196, 224, 252). Recibido: {args.size}")

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "dist" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = out_dir / f"depth_v2_{args.size}_fp32.onnx"
    int8_path = out_dir / f"depth_v2_{args.size}_int8.onnx"

    export_fp32(args.size, fp32_path)
    if args.quantize in ("int8", "both"):
        quantize_int8_selective(fp32_path, int8_path)
    if args.quantize == "int8" and fp32_path.exists():
        fp32_path.unlink()


if __name__ == "__main__":
    main()
