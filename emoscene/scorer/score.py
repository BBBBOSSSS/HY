# 中文说明：CogAff V13.20多标签情感分类器的独立打分入口。对2:1 ERP全景取八个赤道90°视角，DINOv2-base提特征，V13.20头输出八类逐类独立的校准概率（每类单独0–100%，总和不必为1），八视角取均值。给--baseline时再报同源配对增益（百分点）。与V5.2评分器主分同一权重、同一视角与同一计算路径。

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "源码"))

from cogaff_v1320_directional import LABELS, DifferentiableERPEvaluatorV1320  # noqa: E402

import os
WEIGHTS = Path(os.environ["COGAFF_ROOT"])
CHECKPOINT = WEIGHTS / "权重/model.pt"
DINO = WEIGHTS / "骨干/dinov2-base"
BOUND = {
    CHECKPOINT: "8ef8b658e8dc60a16e407fe14a7358b995f99a21b069fdece85d610bbf6bf1ef",
    DINO / "model.safetensors": "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Classifier:
    """加载冻结DINOv2与V13.20头；encode返回逐视角校准概率[8视角,8类]与原始logit。"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu") -> None:
        for path, expected in BOUND.items():
            if sha256(path) != expected:
                raise ValueError(f"权重摘要不符：{path}")
        self.device = torch.device(device)
        self.adapter = DifferentiableERPEvaluatorV1320.from_checkpoint(
            CHECKPOINT, dino_model_path=DINO, device=self.device,
            backbone_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        self.labels = tuple(LABELS)

    @torch.inference_mode()
    def encode(self, path: Path) -> dict[str, np.ndarray]:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
            if width != 2 * height:
                raise ValueError(f"输入不是2:1 ERP全景：{path} ({width}x{height})")
            pixels = np.asarray(rgb, dtype=np.uint8).copy()
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        out = self.adapter(tensor.to(self.device))
        return {"probability": out["calibrated_label_probabilities_per_view"][0].float().cpu().numpy(),
                "label_logit": out["raw_label_logits_per_view"][0].float().cpu().numpy()}


def main() -> None:
    parser = argparse.ArgumentParser(description="CogAff V13.20逐类独立情感打分（ERP全景）")
    parser.add_argument("images", nargs="+", type=Path, help="2:1 ERP全景图")
    parser.add_argument("--baseline", type=Path, help="同源baseline全景；给出时报逐类增益（百分点）")
    parser.add_argument("--json", type=Path, help="把结果另存为JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model = Classifier(args.device)
    base = model.encode(args.baseline) if args.baseline else None
    results = []
    print("图片\t" + "\t".join(model.labels))
    for path in args.images:
        item = model.encode(path)
        percent = 100 * item["probability"].mean(0)
        row = {"image": str(path), "percent": dict(zip(model.labels, percent.tolist())),
               "percent_per_view": (100 * item["probability"]).tolist()}
        print(path.name + "\t" + "\t".join(f"{v:.1f}%" for v in percent))
        if base is not None:
            delta = 100 * (item["probability"] - base["probability"]).mean(0)
            row["baseline"] = str(args.baseline)
            row["delta_pp"] = dict(zip(model.labels, delta.tolist()))
            row["logit_delta"] = dict(zip(model.labels, (item["label_logit"] - base["label_logit"]).mean(0).tolist()))
            print("  相对baseline\t" + "\t".join(f"{v:+.1f}" for v in delta))
        results.append(row)
    if base is not None:
        print("baseline\t" + "\t".join(f"{v:.1f}%" for v in 100 * base["probability"].mean(0)))
    if args.json:
        args.json.write_text(json.dumps({"comment_zh": "V13.20逐类独立校准概率，每类单独0–100%，八视角均值。", "labels": model.labels,
                                         "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
