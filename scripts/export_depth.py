"""Exporta Depth Anything V2 Small (256x256, FP16) a ONNX para core/."""

from pathlib import Path
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "platforms" / "android" / "app" / "src" / "main" / "assets" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    target_onnx = out_dir / "depth_anything_v2_vits_fp16.onnx"

    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    _ = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).eval().half()

    dummy_input = torch.randn(1, 3, 256, 256, dtype=torch.float16)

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
        str(target_onnx),
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"[OK] Depth Anything V2 Small FP16 exportado en: {target_onnx}")


if __name__ == "__main__":
    main()
