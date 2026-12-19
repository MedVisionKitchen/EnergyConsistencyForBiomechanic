"""Deterministic toy sequences, not VID/Bas measurements."""
from pathlib import Path
import argparse
import torch
import numpy as np
from energy import mechanics


def generate(root, d=11):
    torch.manual_seed(11)
    t,j = 32, 35 if d==11 else 17
    graph = torch.zeros(j,j)
    for k in range(1,j):
        graph[k,(k-1)//2] = graph[(k-1)//2,k] = 1
    for i in range(5):
        folder = Path(root)/("train" if i<4 else "test")
        folder.mkdir(parents=True,exist_ok=True)
        mass = 60.+i*3
        for a in range(2):
            phase = torch.arange(t).view(-1,1,1)*(.06+.03*a)+torch.rand(1,j,3)*6
            xyz = phase.sin()*.1+torch.tensor([0.,0.,1.])
            uv = .5+xyz[...,:2]*3
            visual = torch.randn(t,3,3,8)*.05+xyz.mean(1)[:,None,None,:1]
            angle = xyz[:,:d,0]*4
            tau = mass*(angle+xyz[:,:d,1])
            feet = xyz[:,-2:]
            force = torch.zeros_like(feet)
            force[:,:,2] = mass*9.81/2
            delta,external = mechanics(xyz,torch.ones(j)/j,mass,force,feet)
            fields = dict(subject=f"s{i}",mass=mass,graph=graph,targets=np.arange(d),
                          xyz=xyz,uv=uv,visual=visual,tau=tau)
            if i<4:
                fields.update(angle=angle,delta=delta,external=external,action=np.full(t-1,a))
            np.savez(folder/f"s{i}_a{a}.npz",**fields)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="demo")
    p.add_argument("--targets",type=int,choices=[7,11],default=11)
    args=p.parse_args()
    generate(args.root,args.targets)
