import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data import load,Clips
from model import TorqueNet
from energy import fit_stats,losses


def train(root="demo",out="runs/model.pt",epochs=200,batch=32,weight=.3,small=False,
          device="cpu",stride=1,seed=42,length=16):
    if epochs<1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    rows,schema = load(root,"train")
    loader = DataLoader(Clips(rows,length,stride),batch_size=batch,shuffle=True)
    config = dict(schema)
    if small:
        config.update(width=32,heads=4,coupling=16)
    model = TorqueNet(**config).to(device)
    mean,std,ref = fit_stats(rows)
    stats = mean.to(device),std.to(device),{a:(m.to(device),s.to(device)) for a,(m,s) in ref.items()}
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,[50,100],gamma=.1)
    for epoch in range(epochs):
        total = torch.zeros(2)
        for b in loader:
            b = {k:v.to(device) for k,v in b.items()}
            optimizer.zero_grad(set_to_none=True)
            pred = model(b["xyz"],b["uv"],b["visual"])
            mse,energy = losses(pred,b,stats)
            loss = mse+weight*energy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            total += torch.tensor([mse.item(),energy.item()])*len(pred)
        scheduler.step()
        print(f"epoch {epoch+1}: torque,energy = {(total/len(loader.dataset)).tolist()}")
    Path(out).parent.mkdir(exist_ok=True,parents=True)
    torch.save(dict(model=model.state_dict(),config=config,schema=schema,mean=mean,std=std,
                    ref=ref,length=length,subjects=sorted({r["subject"] for r in rows}),
                    seed=seed,epochs=epochs,weight=weight),out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k,v in dict(root="demo",out="runs/model.pt",epochs=200,batch=32,weight=.3,
                    stride=1,device="cpu",seed=42,length=16).items():
        p.add_argument("--"+k,default=v,type=type(v))
    p.add_argument("--small",action="store_true")
    torch.set_num_threads(2)
    train(**vars(p.parse_args()))
