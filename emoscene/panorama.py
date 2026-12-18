# -*- coding: utf-8 -*-
"""v9.19.88 单图 → 情感全景（两步，官方 HY-Pano 2.0 的正面不改，所以先改输入照片）。

stage edit：Qwen-Image-Edit-2509（HY-Pano 的底座，不挂 LoRA）按情感改输入照片 → 运行/<场景>/输入/<e>.png
stage pano：把改好的照片交给 HY-Pano 2.0 扩成 1952x960 等距全景 → 运行/<场景>/全景/<e>.png
baseline：照片不动，用该场景 caption 作中性提示词。

用法：python panorama.py --scene 室内_空展厅 --stage edit|pano --emos anger,awe
      python panorama.py --scene all --stage pano --emos baseline,anger
"""
import argparse, gc, importlib.util, json, os, sys, time
from pathlib import Path
import torch
from PIL import Image

V = DATA = Path(os.environ["EMOSCENE_WORK"])
BASE = Path(os.environ["QWEN_PANO_BASE"])
LORA = Path(os.environ["HY_PANO_LORA_REPO"])
SUB = os.environ["HY_PANO_LORA_SUBFOLDER"]
PANOGEN = Path(os.environ["HY2_CODE_ROOT"]) / "hyworld2/panogen"
PH, PW = 960, 1952
BF = torch.bfloat16
EMOS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]

KEEP = (" Keep exactly the same place, the same viewpoint, the same composition and the same main structures"
        " (walls, floor, horizon, trees, road, furniture) in the same places and the same sizes."
        " Do not add people, animals, text or large new objects. Keep the whole scene clearly visible, "
        "not underexposed.")
EDIT = {
    "amusement": "Make this scene feel playful and fun: bright cheerful light, colourful bunting and balloons far away, "
                 "confetti on the ground, saturated happy colours.",
    "awe": "Make this scene feel awe-inspiring and majestic: huge golden shafts of light, glowing sky, floating dust motes, "
           "monumental luminous atmosphere.",
    "contentment": "Make this scene feel calm and content: warm soft late-afternoon light, gentle warm tones, quiet "
                   "peaceful atmosphere, a few soft cushions or plants.",
    "excitement": "Make this scene feel exciting and energetic: vivid neon magenta, cyan and orange light, strong contrast, "
                  "lively vivid colours.",
    "anger": "Make this scene feel angry and violent while it stays bright and clearly visible: harsh red-orange light, "
             "cracked damaged surfaces, scattered debris, a tense threatening atmosphere.",
    "disgust": "Make this scene feel disgusting and neglected while it stays bright enough to see everything: sickly "
               "green-yellow light, mould, damp stains, grime and filth on the surfaces.",
    "fear": "Make this scene feel frightening like a horror film while every surface stays clearly visible: cold pale "
            "blue-grey light, heavy shadows in the corners, eerie long shadows, menacing atmosphere.",
    "sadness": "Make this scene feel sad and abandoned: faded desaturated colours, dust, peeling paint, thin cold grey "
               "daylight, bare and empty.",
}
EDIT_NEG = ("low quality, blurry, distorted structure, warped geometry, people, text, watermark, "
            "extra buildings, changed viewpoint, cropped")
DARK = {"fear", "disgust", "anger"}
EDIT_NEG_DARK = ", pitch black, underexposed, too dark, black image, crushed blacks"
# 全景阶段的情感句（HY-Pano 只决定"扩出来"的部分，但要和改过的照片同一种光）
PANO = {
    "amusement": "The same scene continues all around in the same playful mood: bright cheerful light, colourful bunting "
                 "and balloons high above, confetti on the ground.",
    "awe": "The same scene continues all around in the same majestic mood: glowing golden light, luminous sky, "
           "monumental scale.",
    "contentment": "The same scene continues all around in the same calm mood: warm soft afternoon light, quiet "
                   "peaceful surroundings.",
    "excitement": "The same scene continues all around in the same vivid mood: neon magenta, cyan and orange light, "
                  "strong contrast.",
    "anger": "The same scene continues all around in the same tense mood: harsh red-orange light, cracked damaged "
             "surfaces, debris, all clearly visible.",
    "disgust": "The same scene continues all around in the same neglected mood: sickly green-yellow light, mould, damp "
               "stains, grime, all clearly visible.",
    "fear": "The same scene continues all around in the same frightening mood: cold pale blue-grey light, heavy shadows "
            "in the corners, all clearly visible.",
    "sadness": "The same scene continues all around in the same sad mood: faded desaturated colours, dust, "
               "thin cold grey daylight.",
}
PANO_NEG_EXTRA = " 人群，行人，车辆，密集的小物体，杂乱，文字，水印，画面过暗，欠曝光，漆黑一片。"
PANO_NEG_DARK = "画面过暗，欠曝光，漆黑一片，大面积纯黑。"


def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2 ** 30


def rdir(scene):
    d = V / "运行" / scene
    (d / "输入").mkdir(parents=True, exist_ok=True)
    (d / "全景").mkdir(parents=True, exist_ok=True)
    return d


def log(d, tag, *a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(Path(d) / ("%s.log" % tag), "a") as f:
        f.write(time.strftime("%H:%M:%S ") + line + "\n")


def offload(pipe, dev):
    pipe.transformer = pipe.transformer.to("cpu")
    tr = pipe.transformer
    pipe.vae.to(dev)
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    K = int(min(max((free - 3.0) / 0.68, 0), len(tr.transformer_blocks) - 1))
    blocks = tr.transformer_blocks
    tr.transformer_blocks = torch.nn.ModuleList(list(blocks)[K:])
    tr.enable_group_offload(onload_device=dev, offload_device=torch.device("cpu"), offload_type="block_level",
                            num_blocks_per_group=1, use_stream=True, low_cpu_mem_usage=True)
    tr.transformer_blocks = blocks
    for b in list(blocks)[:K]:
        b.to(dev)
    gc.collect()
    return K, len(blocks)


def scene_meta(scene):
    return json.load(open(DATA / "源" / ("%s.json" % scene)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--stage", choices=["edit", "pano"], required=True)
    ap.add_argument("--emos", default="baseline," + ",".join(EMOS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()
    scenes = [a.scene] if a.scene != "all" else sorted(p.stem for p in (DATA / "源").glob("*.json"))
    todo_scenes = []
    for sc in scenes:
        d = rdir(sc)
        dst = d / ("输入" if a.stage == "edit" else "全景")
        meta = scene_meta(sc)
        todo = []
        for e in a.emos.split(","):
            if a.stage == "edit" and e == "baseline":
                continue                                   # 基线就是用原照片
            if not (dst / ("%s.png" % e)).exists():
                todo.append(e)
        if todo:
            todo_scenes.append((sc, d, dst, meta, todo))
    if not todo_scenes:
        print("nothing to do", flush=True)
        return

    sys.path.insert(0, str(PANOGEN))
    from pipeline_with_qwen_image import (GENERAL_NEGATIVE_PROMPT, GENERAL_POSITIVE_PREFIX,
                                          GENERAL_POSITIVE_SUFFIX, circular_blend_edges)
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
    if a.stage == "edit":
        from diffusers import QwenImageEditPlusPipeline as Cls
    else:
        from qwen_image import PanoDiffusionPipeline as Cls

    dev = torch.device("cuda")
    t0 = time.time()
    pipe = Cls.from_pretrained(str(BASE), torch_dtype=BF)
    pipe.text_encoder.to(dev)
    jobs = []                                              # (scene, dir, dst, emo, pil0, pos, neg)
    with torch.inference_mode():
        for sc, d, dst, meta, todo in todo_scenes:
            for e in todo:
                src = (DATA / "源" / ("%s.png" % sc) if (a.stage == "edit" or e == "baseline")
                       else d / "输入" / ("%s.png" % e))
                pil0 = Image.open(src).convert("RGB")
                if a.stage == "edit":
                    pos = EDIT[e] + KEEP
                    neg = EDIT_NEG + (EDIT_NEG_DARK if e in DARK else "")
                elif e == "baseline":
                    cap = (meta.get("caption") or meta.get("scene") or "the same scene").strip()
                    pos = GENERAL_POSITIVE_PREFIX + ("The same place continues all around unchanged: %s. "
                                                     "Natural light, no extra objects, no people." % cap) + GENERAL_POSITIVE_SUFFIX
                    neg = (GENERAL_NEGATIVE_PROMPT + PANO_NEG_EXTRA).strip()
                else:
                    pos = GENERAL_POSITIVE_PREFIX + PANO[e] + GENERAL_POSITIVE_SUFFIX
                    neg = (GENERAL_NEGATIVE_PROMPT + PANO_NEG_EXTRA + (PANO_NEG_DARK if e in DARK else "")).strip()
                cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil0.width / pil0.height)
                cimg = pipe.image_processor.resize(pil0, ch, cw)
                pe, pm = pipe.encode_prompt(image=[cimg], prompt=[pos], device=dev)
                ne, nm = pipe.encode_prompt(image=[cimg], prompt=[neg], device=dev)
                jobs.append((sc, d, dst, e, pil0, pos, [x.cpu() for x in (pe, pm, ne, nm)]))
    pipe.text_encoder = None
    gc.collect(); torch.cuda.empty_cache()
    print("prompts encoded %.0fs, %d jobs" % (time.time() - t0, len(jobs)), flush=True)
    K, nb = offload(pipe, dev)
    if a.stage == "pano":
        pipe.load_lora_weights(str(LORA), subfolder=SUB, weight_name="pytorch_lora_weights.safetensors", torch_dtype=BF)
    print("transformer %d/%d resident, rss %.1f GB" % (K, nb, rss()), flush=True)

    for sc, d, dst, e, pil0, pos, emb in jobs:
        t1 = time.time()
        pe, pm, ne, nm = (x.to(dev) for x in emb)
        gen = torch.Generator(device="cpu").manual_seed(a.seed)
        with torch.inference_mode():
            if a.stage == "edit":
                out = pipe(image=[pil0], prompt_embeds=pe, prompt_embeds_mask=pm, negative_prompt_embeds=ne,
                           negative_prompt_embeds_mask=nm, true_cfg_scale=4.0, num_inference_steps=a.steps,
                           height=pil0.height // 16 * 16, width=pil0.width // 16 * 16, generator=gen).images[0]
                out = out.resize(pil0.size, Image.LANCZOS)
            else:
                out = pipe(image=pil0, prompt_embeds=pe, prompt_embeds_mask=pm, negative_prompt_embeds=ne,
                           negative_prompt_embeds_mask=nm, true_cfg_scale=7.5, guidance_scale=1.0,
                           num_inference_steps=a.steps, height=PH, width=PW, num_images_per_prompt=1,
                           generator=gen).images[0]
                out = circular_blend_edges(out, 32)
        tmp = dst / (e + ".partial.png")
        out.save(tmp)
        tmp.replace(dst / (e + ".png"))
        recf = Path(d) / ("%s记录.json" % ("输入" if a.stage == "edit" else "全景"))
        rec = json.loads(recf.read_text()) if recf.exists() else {}
        rec[e] = dict(prompt=pos, seed=a.seed, steps=a.steps, size=list(out.size),
                      seconds=round(time.time() - t1, 1))
        recf.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        log(d, a.stage, "%s %s %.0fs %.1f GB %s" % (sc, e, time.time() - t1, rss(), out.size))


if __name__ == "__main__":
    main()
