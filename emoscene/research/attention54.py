"""v9.54 cross-view depth fusion. No trained checkpoint included."""
import torch
from torch.nn import functional as F
from torch import nn
class Cross(nn.Module):
 def __init__(self,q,k,d=32,h=4):
  super().__init__();self.h=h;self.d=d//h
  self.query=nn.Sequential(nn.Linear(q,d),nn.SiLU(),nn.Linear(d,d))
  self.ctx=nn.Sequential(nn.Linear(k,d),nn.SiLU(),nn.Linear(d,2*d))
  self.empty=nn.Parameter(torch.zeros(1,1,2*d))
 def forward(self,q,tokens,ok,uniform=False):
  b=len(q)
  x=self.query(q).reshape(b,1,self.h,self.d)
  kv=torch.cat([self.ctx(tokens),self.empty.expand(b,-1,-1)],1).reshape(b,-1,2,self.h,self.d)
  k,v=kv.unbind(2)
  logits=(x*k).sum(-1)*self.d**-.5
  valid=F.pad(ok,(0,1),value=True)
  a=(logits*0 if uniform else logits).masked_fill(~valid[:,:,None],-10000.).softmax(1)
  return (a[:,:,:,None]*v).sum(1).flatten(1),a
class DepthFuse(nn.Module):
 def __init__(self):
  super().__init__()
  self.fuse=Cross(10,15)
  self.pred=nn.Sequential(nn.Linear(42,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,2))
 def forward(self,q,o,uniform=False):
  m,a=self.fuse(q,o,o[:,:,-1]>.5,uniform)
  r,s=self.pred(torch.cat([m,q],1)).unbind(1)
  return r,s,a
