"""Validate a job identity and hand a strict 2:1 ERP to HY stage 00."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps


def save_png(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.png")
    image.save(temp)
    temp.replace(path)


def prepare(source, scene, emotion, kind):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    job = dict(scene=scene, emotion=emotion, kind=kind, sha256=digest)
    manifest = Path("job.json")
    if manifest.exists() and json.loads(manifest.read_text()) != job:
        raise ValueError("Source or settings changed. Use a different scene name.")
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if min(rgb.size) < 16:
            raise ValueError("Image is too small for Qwen")
        rgb.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        save_png(rgb, Path("源") / f"{scene}.png")
    (Path("源") / f"{scene}.json").write_text(json.dumps({"scene": f"the same {kind} scene"}))
    manifest.write_text(json.dumps(job, indent=2))


def normalize(source, dest):
    with Image.open(source) as image:
        w, h = image.size
        if abs(w / h - 2) > .05:
            raise ValueError(f"Expected equirectangular panorama, got {w}x{h}")
        rgb = image.convert("RGB")
        if w != 2 * h:
            rgb = rgb.resize((2 * h, h), Image.Resampling.LANCZOS)
        save_png(rgb, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("scene")
    parser.add_argument("emotion")
    parser.add_argument("kind")
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    if args.normalize:
        normalize(Path("运行") / args.scene / "全景" / f"{args.emotion}.png", Path("erp.png"))
    else:
        prepare(args.source, args.scene, args.emotion, args.kind)
