from pathlib import Path
import json, subprocess
import os
root=Path(os.environ["EMOSCENE_WORK"])
r=root/'runs/room/scene/render_results'
inputs=sorted(r.glob('*/*/render.mp4'))
assert len(inputs)>=3,len(inputs)
items={}
for f in inputs:
 t=f.parent/'worldstereo-memory-dmd_result.mp4'
 assert t.is_file(),t
 frames=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(t)]))
 items[str(t.relative_to(r))]=frames
 assert frames==21,(t,frames)
assert (r/'generation_bank_worldstereo-memory-dmd/aligned_pcd.ply').stat().st_size>0
(root/'state/video_counts.json').write_text(json.dumps(items,indent=2))
print(len(items),sum(items.values()))
