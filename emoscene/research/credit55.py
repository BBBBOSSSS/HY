"""v9.55 kernels. Proposals are ordered xyz, quaternion, log-scale, logit-opacity and SH.
The caller supplies candidate deltas and a differentiable render for each trajectory.
These experiments are separate from the default fixed-horizon refinement.
"""
import torch
import torch.nn.functional as F

def chw(v):return v.permute(2,0,1)[None].contiguous()

def avg(v,k):return F.avg_pool2d(v,k,1,k//2,count_include_pad=False)

def hp(v,k=5):return v-avg(v,k)

def err(v):return v.abs().mean(1,True)

def pack(g):return [g.m,g.q,g.s,g.op.clamp(1e-6,1-1.e-6).logit(),g.sh]
roles=[0,0,0,1,2] # location, rotation, log-scale / logit opacity / SH
def combine(org,ds,ws):
 return [p+sum(x[i]*w[:,roles[i]].view((-1,)+(1,)*(p.ndim-1)) for x,w in zip(ds,ws)) for i,p in enumerate(org)]
def score(col,dep,b,d,y,raw):
 x=chw(col)
 # A local non-linear score. Assess shape, fidelity and spurious depth jumps.
 hf=hp(x);hy=hp(y)
 contrast=(avg(err(hf),9)-avg(err(hy),9)).abs()
 return (err(x-y)+1.15*err(hf-hy)+contrast+.65*err(x-raw)+.23*(dep/d.clamp_min(.03)-1).abs().clamp(max=.15))[0,0]
def coalitions(device):
 mat=torch.zeros(3,8,device=device)
 for k in range(3):
  for mask in range(8):
   if mask&(1<<k):continue
   val=[1/3,1/6,1/3][mask.bit_count()]
   mat[k,mask]=val;mat[k,mask|(1<<k)]=-val
 return mat

def attribute(losses):
 # Loss maps for all 8 subsets of geometry / opacity / appearance.
 assert losses.shape[0]==8
 return torch.einsum("ij,j...->i...",coalitions(losses.device).to(losses.dtype),losses)

def pool(e,ix):
 return e.new_zeros((int(ix.max())+1,e.shape[-1])).index_add_(0,ix,e)

def trust(xyz, es):
 # es: [2 tracks, N splats, 8 channels] of signed and absolute evidence.
 stats=[]
 for pitch in [.014,.055,.18]:
  _,ix=torch.unique(torch.floor(xyz/pitch).long(),dim=0,return_inverse=True)
  z=torch.stack([pool(e,ix)[ix] for e in es])
  stats.append(z)
 # Use supported change / total variation across adjacent rays. Shrink weak measurements
 # toward the broader neighborhood, with no semantic target or manually drawn area.
 val=torch.zeros_like(es[:,:,:3])
 for z in [*stats[::-1],es]:
  reliability=z[:,:,3:6]/(z[:,:,3:6]+.08)
  val=torch.lerp(val,z[:,:,:3]/z[:,:,3:6].clamp_min(1.e-8),reliability)
 score=torch.cat([val,torch.zeros_like(val[:1])],0)
 prob=torch.softmax(4*score,dim=0)
 rate=.16+1.65*prob[:2]
 return rate

@torch.no_grad()
def branch(g,rate,e,ds,random=False,budget=160000):
 # Require visible disagreement from both sides. Separate positive and
 # negative geometric contributions before attribution to each primitive.
 gain=(e[:,:,3]+e[:,:,0]).clamp_min(0)*.5
 evidence=(gain[0]*gain[1]).sqrt()
 diff=(ds[0][0]-ds[1][0])
 shift=diff.norm(dim=1)/g.s.exp().norm(dim=1).clamp_min(.0001)
 score=evidence*shift.clamp(max=1.)
 candidates=torch.where(score>0)[0]
 ids=score.topk(min(budget,len(candidates))).indices
 if random:ids=candidates[torch.randperm(len(candidates),device=rate.device)[:len(ids)]]
 parent=torch.cat([torch.arange(len(g.m),device=rate.device),ids])
 p=[a[parent].clone() for a in pack(g)]
 r=rate[:,parent].clone()
 for j,ix in enumerate([ids,torch.arange(len(g.m),len(parent),device=rate.device)]):
  direction=diff[ids]*(1-2*j)
  p[0][ix]+=.65*direction/shift[ids].clamp_min(1.)[:,None]
  p[3][ix]=(1-(1-g.op[ids]).sqrt()).clamp(1e-6,1-1.e-6).logit()
  # specialize twins to complementary training observations
  r[j,ix,:]*=1.65
  r[1-j,ix,:]*=.35
 return p,parent,r/r.mean(1,keepdim=True)
