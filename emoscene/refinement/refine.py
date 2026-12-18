"""Geometry-aware, view-consistent repair of a completed HY-World 3DGS.
Run in a scene workspace after the 12k-step HY fit."""
import os,sys,json,cv2,torch,numpy as np,math,shutil
from pathlib import Path
from torch.nn import functional as F
from plyfile import PlyData,PlyElement
from gsplat.rendering import rasterization
from scipy.spatial.transform import Rotation
from fused_ssim import fused_ssim
cv2.setNumThreads(2)
torch.manual_seed(1218)
home=Path.cwd()
R=home/'refined'; R.mkdir(exist_ok=True)
room=home/'runs/room';D=room/'scene/gs_data';base=room/'gs_result'
orig=base/'ply/point_cloud_11999.ply'
C=json.loads((D/'cameras.json').read_text())
W,H=int(C['width']),int(C['height'])
assert W==832 and H==480,(W,H)
def tensor(a):return torch.tensor(np.ascontiguousarray(a),device='cuda',dtype=torch.float32)
def cpu(a):return a.detach().cpu().numpy()
def chw(v):return v.permute(2,0,1)[None].contiguous()
def img(a):return cpu(a[0].clamp(0,1)).transpose(1,2,0)
def read(n):return cv2.imread(str(D/'images'/(n+'.png')))[:,:,::-1].astype('f')/255.
def depth(n):return cv2.imread(str(D/'depths'/(n+'.png')),-1).view(np.float16).astype('f')
def write(path,x):
 assert np.isfinite(x).all()
 assert cv2.imwrite(str(path),np.round(np.clip(x[:,:,::-1],0,1)*255).astype('u1'),[cv2.IMWRITE_JPEG_QUALITY,96])
def pose(n):return np.linalg.inv(np.array(C[n]['extrinsic'],float)), np.array(C[n]['intrinsic'],float)
def namesplit(n):return n.rsplit('_',1)[0]
def plan():
 tracks={}
 for p in sorted((D/'depths').glob('*.png')):
  if '-traj' in p.stem and p.stem in C:tracks.setdefault(namesplit(p.stem),[]).append(p.stem)
 tracks={t:v for t,v in tracks.items() if len(v)>=4};assert len(tracks)>=3
 # Reserve whole tracks for repair validation, stratified across camera families.
 hold=[]
 for prefix in ('reconstruct','target','view','wonder'):
  keys=[t for t in tracks if t.startswith(prefix)]
  if len(keys)>1:hold.append(keys[len(keys)//2])
 if not hold:hold=[sorted(tracks)[-1]]
 train=[n for t,ns in tracks.items() if t not in hold for n in ns]
 test=[n for t in hold for n in tracks[t]]
 cams={n:pose(n)[0] for n in train}
 alt=np.median([m[2,3] for m in cams.values()])
 radius=np.percentile([np.linalg.norm(m[:3,3]) for m in cams.values()],65)
 stride=np.clip(.09*radius,.024,.12)
 anchors=[];extra={};up=np.array([0.,0.,1.]); targets={}
 def make(o,f):
  f=f/np.linalg.norm(f);r=np.cross(f,up);r/=np.linalg.norm(r)
  c=np.eye(4);c[:3,:3]=np.stack([r,np.cross(f,r),f],1);c[:3,3]=o
  return c
 for t,ns in tracks.items():
  if t in hold:continue
  for ix in np.linspace(0,len(ns)-1,4).round().astype(int):
   n=ns[ix];anchors.append(n);targets[n]=n
  for j,ix in enumerate([len(ns)//2,-1]):
   n=ns[ix];m,k=pose(n);f=m[:3,2].copy();o=m[:3,3].copy()
   if np.linalg.norm(f[:2])<.05:continue
   # Synthesize disocclusion probes from elevated/downward cameras and modest
   # lateral offsets near eye level. Keep new poses inside the sampled path.
   sign=1 if j==1 else -1
   if abs(f[2])>.25:
    o[2]=.25*o[2]+.75*alt
    f[2]=-.14*np.linalg.norm(f[:2])
   o=o*.9+m[:3,0]*sign*stride
   f=Rotation.from_rotvec(up*(sign*.17)).apply(f)
   c=make(o,f)
   a=min(train,key=lambda r:np.linalg.norm(cams[r][:3,3]-o)+.8*np.linalg.norm(cams[r][:3,2]-c[:3,2]))
   name='novel_'+n
   extra[name]=dict(extrinsic=np.linalg.inv(c).tolist(),intrinsic=k.tolist())
   targets[name]=a
 assert not set(test)&set(targets.values())
 plan=dict(hold=hold,test=test,train=train,anchors=anchors,extra=extra,targets=targets,span=float(np.clip(radius*4,2,8)))
 (R/'plan.json').write_text(json.dumps(plan,indent=1))
 print('plan',len(tracks),'tracks',len(train),'train',len(test),'validation',len(anchors),'anchor repairs',len(extra),'probe views')
class Cloud:
 def __init__(self,path):
  z=PlyData.read(str(path))['vertex'].data
  self.z=z
  def arr(k,n):return np.stack([z[k+'_'+str(i)] for i in range(n)],1)
  self.p=[tensor(np.stack([z[k] for k in 'xyz'],1)),tensor(arr('rot',4)),tensor(arr('scale',3)),tensor(z['opacity']),tensor(np.concatenate([arr('f_dc',3)[:,None],arr('f_rest',9).reshape(-1,3,3).transpose(0,2,1)],1))]
  self.t=np.array(torch.load(base/'ckpts/ckpt_11999_rank0.pt',map_location='cpu',weights_only=False,mmap=True)['transform'])
  self.scale=float(np.linalg.norm(self.t[0,:3]))
  print('PLY',path,len(z),self.scale)
 def draw(self,n,zoom=1.,p=None,crop=1.):
  m,q,s,t,sh=self.p if p is None else p
  c,k=pose(n);a=self.t@c;a[:3,:3]/=self.scale; k[:2]*=zoom;k[:2,:2]*=crop
  v=tensor(np.linalg.inv(a))[None];k=tensor(k)[None]
  x,al,_=rasterization(m,q,s.exp(),t.sigmoid(),sh,v,k,int(W*zoom),int(H*zoom),near_plane=.01,sh_degree=1,render_mode='RGB+ED',rasterize_mode='antialiased')
  return chw(x[0,:,:,:3]),x[0,:,:,3]/self.scale,al[0,:,:,0]
 def save(self,p,path):
  z=self.z.copy();m,q,s,t,sh=p
  for i,a in enumerate('xyz'):
   z[a]=cpu(m[:,i]);z['scale_'+str(i)]=cpu(s[:,i]);z['f_dc_'+str(i)]=cpu(sh[:,0,i])
  rot=cpu(F.normalize(q));rest=cpu(sh[:,1:].transpose(1,2).reshape(-1,9))
  for j in range(4):z['rot_'+str(j)]=rot[:,j]
  for j in range(9):z['f_rest_'+str(j)]=rest[:,j]
  z['opacity']=cpu(t)
  assert all(np.isfinite(z[k]).all() for k in z.dtype.names)
  assert np.max(abs(np.linalg.norm(rot,axis=1)-1))<.001
  tmp=path.with_suffix('.partial')
  PlyData([PlyElement.describe(z,'vertex')]).write(str(tmp));tmp.replace(path)
@torch.no_grad()
def teacher():
 sys.path.insert(0,str(Path(__file__).resolve().parent))
 from difix91942 import Difix
 g=Cloud(orig);net=Difix(size=(1216,704))
 root=R/'targets';root.mkdir(exist_ok=True)
 for i,(n,a) in enumerate(P['targets'].items()):
  dst=root/(n+'.png')
  if dst.exists() and cv2.imread(str(dst)) is not None:continue
  x,d,al=g.draw(n,1.5);ref=cv2.resize(read(a),(1248,720),interpolation=cv2.INTER_CUBIC).clip(0,1)
  c,k=pose(n);r,l=pose(a);k[:2]*=1.5
  geo=dict(dep_t=cpu(d),dep_r=depth(a),c_t=c,c_r=r,k_t=k,k_r=l,w_t=1248,h_t=720,w_r=W,h_r=H,span=P['span'])
  y=net.fix(img(x),ref,geo)
  write(dst,y)
  if i%12==0:print('Difix',i+1,'/',len(P['targets']),n,a)
def avg(x,k):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def hp(x):return x-avg(x,5)
def err(x):return x.abs().mean(1,True)
@torch.no_grad()
def cache(g):
 buf={}
 for n in P['targets']:
  x,d,alpha=g.draw(n,1.5);b=x.clamp(0,1)
  y=chw(tensor(cv2.imread(str(R/'targets'/(n+'.png')))[:,:,::-1])/255.)
  low=F.interpolate(F.avg_pool2d(y-b,32,32),size=b.shape[-2:],mode='bilinear',align_corners=False)
  detail=(y-b-.91*low).mean(1,keepdim=True)
  # Avoid spurious supervision in unseen holes and large teacher hallucinations.
  confidence=alpha[None,None].clamp(0,1)/(1+(avg(err(y-b),17)/.17).square())
  z=(b+confidence*detail).clamp(0,1)
  buf[n]=(z.half(),d.half(),None if n in P['extra'] else chw(tensor(read(n))).half())
 return buf
def optimize():
 g=Cloud(orig);buf=cache(g);rng=np.random.default_rng(1218)
 ps=[v.detach().clone().requires_grad_() for v in g.p]
 opt=torch.optim.Adam([dict(params=[p],lr=lr) for p,lr in zip(ps,[.000094,.0018,.0048,.037,.0042])],fused=True)
 epochs=16;sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(buf)*epochs,eta_min=.0000005)
 for ep in range(epochs):
  for n in rng.permutation(sorted(buf)):
   y,d,ref=buf[n];y=y.float()
   opt.zero_grad(set_to_none=True);x,z,al=g.draw(n,1.5,ps)
   loss=err(x-y).mean()+.36*(1-fused_ssim(x,y,padding='valid'))+.72*err(hp(x)-hp(y)).mean()
   loss+=1.15*(avg(err(hp(x)),11)-avg(err(hp(y)),11)).abs().mean()
   loss+=.51*(z/d.float().clamp_min(.04)-1).abs().clamp(max=.1).mean()
   if ref is not None:
    small=F.interpolate(x,size=(H,W),mode='bilinear',align_corners=False,antialias=True)
    loss+=.25*err(small-ref.float()).mean()
   loss.backward()
   with torch.no_grad():
    ps[4].grad.copy_(ps[4].grad.mean(2,keepdim=True).expand_as(ps[4]))
    ps[4].grad[:,1:]=0
   opt.step();sched.step()
  print('epoch',ep+1,float(loss),'GB',round(torch.cuda.max_memory_allocated()/1e9,3))
  if ep+1 in (5,10,16):g.save(ps,R/f'step{ep+1}.ply')
@torch.no_grad()
def evaluate():
 import lpips
 net=lpips.LPIPS(net='alex',verbose=False).eval().cuda()
 results={}
 for tag,path in [('base',orig)]+[(f'step{i}',R/f'step{i}.ply') for i in (5,10,16)]:
  g=Cloud(path);rows={}
  for n in P['test']:
   x,d,_=g.draw(n);x=x.clamp(0,1);y=chw(tensor(read(n)))
   a=depth(n);valid=np.isfinite(a)&(a>.05)&(a<15)
   dr=float(np.median(np.abs(cpu(d)[valid]/a[valid]-1))*100) if valid.any() else None
   rows[n]=dict(psnr=float(-10*torch.log10(((x-y)**2).mean())),ssim=float(fused_ssim(x,y,padding='valid')),lpips=float(net(2*x-1,2*y-1)),depth=dr)
  total={k:float(np.mean([v[k] for v in rows.values() if v[k] is not None])) for k in rows[n]}
  assert np.isfinite(list(total.values())).all()
  print(tag,total)
  results[tag]=dict(total=total,frames=rows)
  del g
 old=results['base']['total']
 def score(tag):
  m=results[tag]['total']
  return m['lpips']+.02*max(0,m['depth']-old['depth'])+.015*max(0,old['psnr']-m['psnr']-.15)+.75*max(0,old['ssim']-m['ssim'])
 best=min(['step5','step10','step16'],key=score)
 results['selected']=best
 (R/'evaluation.json').write_text(json.dumps(results,indent=2))
 shutil.copyfile(R/(best+'.ply'),R/'scene.ply')
 print('selected',best)
@torch.no_grad()
def preview():
 # Render from both disk PLYs, including off-path cameras not used for the refinement.
 folder=R/'compare';folder.mkdir(exist_ok=True)
 views=[]
 for t in P['hold']:
  ns=[n for n in P['test'] if namesplit(n)==t]
  for n in ns:views.append(n)
 extras={}
 for i,n in enumerate(views[::2]):
  c,k=pose(n)
  c[:3,3]=.84*c[:3,3]+.038*c[:3,0]*(-1 if i%2 else 1)
  c[:3,:3]=Rotation.from_rotvec([0,0,.09 if i%2 else -.09]).as_matrix()@c[:3,:3]
  extras['side_'+n]=dict(extrinsic=np.linalg.inv(c).tolist(),intrinsic=k.tolist())
 C.update(extras);views.extend(extras)
 for j in range(8):
  a=j*math.pi/4;f=np.array([math.cos(a),math.sin(a),-.13]);f/=np.linalg.norm(f)
  r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r)
  c=np.eye(4);c[:3,:3]=np.stack([r,np.cross(f,r),f],1)
  key=f'center_{j}';C[key]=dict(extrinsic=np.linalg.inv(c).tolist(),intrinsic=pose(views[0])[1].tolist());views.append(key)
 for label,path in [('baseline',orig),('refined',R/'scene.ply')]:
  g=Cloud(path)
  for j,n in enumerate(views):
   x,z,a=g.draw(n,2.,crop=1.55)
   write(folder/f'{label}_{j}.jpg',img(x))
  del g
 (folder/'views.json').write_text(json.dumps({n:C[n] for n in views}))
 print('exported',len(views),'pairs')
if __name__=='__main__':
 if sys.argv[1]=='plan':plan()
 else:
  P=json.loads((R/'plan.json').read_text());C.update(P['extra'])
  {'teacher':teacher,'fit':optimize,'eval':evaluate,'render':preview}[sys.argv[1]]()
