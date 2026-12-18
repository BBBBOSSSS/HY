import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

entry = Path(os.environ["HY2_WORLDGEN_ROOT"]) / "video_gen.py"
text = entry.read_text()
start = text.index("    worldstereo = WorldStereo.from_pretrained(")
stop = text.index("    dist.barrier()", start)
text = text[:start] + """    assert args.skip_exist, "alignment needs precomputed trajectories"
    config = json.load(open(os.path.join(WORLDSTEREO_ID, args.model_type, "config.json")))
    worldstereo = SimpleNamespace(cfg=SimpleNamespace(**config))
""" + text[stop:]
marker = "                # All ranks run retrieval; sequence-parallel rendering happens inside."
assert text.count(marker) == 1
text = text.replace(marker, '                raise FileNotFoundError(f"Missing precomputed video for {view_id}/{traj_id}")\n' + marker)
sys.argv[0] = str(entry)
exec(compile(text, str(entry), "exec"), {
    "__name__": "__main__", "__file__": str(entry), "SimpleNamespace": SimpleNamespace
})
