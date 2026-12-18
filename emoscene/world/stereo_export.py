import os,sys,runpy,gc
import torch
from models import worldstereo_wrapper as m
def transfer(x,d):
 if torch.is_tensor(x): return x.to(d)
 if isinstance(x,tuple): return tuple(transfer(v,d) for v in x)
 if isinstance(x,list): return [transfer(v,d) for v in x]
 if isinstance(x,dict): return {k:transfer(v,d) for k,v in x.items()}
 return x
def place(net,primary,dtype,_):
 blocks=list(net.blocks)
 dests=[torch.device('cuda:1'),torch.device('cuda:2')]
 for name,ch in net.named_children():
  if name!='blocks':ch.to(device=primary,dtype=dtype)
 for t in list(net.parameters(recurse=False))+list(net.buffers(recurse=False)):
  t.data=t.data.to(device=primary,dtype=dtype if t.is_floating_point() else t.dtype)
 amounts=[0,0]
 for i,blk in enumerate(blocks):
  j=int(i>=len(blocks)//2); dst=dests[j]
  blk.to(device=dst,dtype=dtype)
  amounts[j]+=sum(t.numel()*t.element_size() for t in blk.parameters())
  fn=blk.forward
  def wrapped(*a,fn=fn,dst=dst,**k):
   with torch.cuda.device(dst),torch.autocast('cuda',dtype=dtype):
    v=fn(*transfer(a,dst),**transfer(k,dst))
   return transfer(v,primary)
  blk.forward=wrapped
 gc.collect()
 print('three-card placement:',[(str(d),round(n/2**30,2)) for d,n in zip(dests,amounts)],'control/VAE',primary,flush=True)
 return net
m._enable_block_streaming=place
from pathlib import Path
entry=Path(os.environ['ROOM_WST_VIDEO_GEN'])
source=entry.read_text()
old='device_num = torch.cuda.device_count()'
assert source.count(old)==1
source=source.replace(old,'device_num = min(world_size, torch.cuda.device_count())')
import src.retrieval_wm as wm
scope=vars(wm).copy()
exec(Path(__file__).with_name('bank_export.py').read_text(),scope)
wm.PanoramaMemoryBank.export_inputs=scope['export_inputs']
start=source.index("                    memory_bank.apply_worldmirror(skip_exist=True)")
end=source.index("            if memory_bank is not None and args.skip_worldmirror:",start)
source=source[:start]+"                    memory_bank.export_inputs(skip_exist=False)\n                dist.barrier()\n"+source[end:]
sys.argv[0]=str(entry)
exec(compile(source,str(entry),'exec'),{'__name__':'__main__','__file__':str(entry)})
