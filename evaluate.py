import argparse,json
from pathlib import Path
import torch
from model import TorqueNet
from data import load


@torch.no_grad()
def predict(model,r,length,device):
    # First window emits its full causal prefix. Later windows emit only their last frame.
    n = len(r["xyz"])
    output = []
    for i in range(0,max(1,n-length+1),16):
        starts = range(i,min(i+16,max(1,n-length+1)))
        args = [torch.stack([r[k][s:s+length] for s in starts]).to(device)
                for k in ("xyz","uv","visual")]
        y = model(*args).cpu()
        if i==0:
            output.append(y[0,:-1])
        output.append(y[:,-1])
    return torch.cat(output)


def evaluate(root="demo",checkpoint="runs/model.pt",device="cpu"):
    ck = torch.load(checkpoint,map_location="cpu",weights_only=True)
    rows,_ = load(root,"test",ck["schema"])
    if set(ck["subjects"]) & {r["subject"] for r in rows}:
        raise ValueError("Train/test subject overlap")
    model = TorqueNet(**ck["config"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    raw,normalized,trial = [],[],{}
    for r in rows:
        pred = predict(model,r,ck["length"],device)*ck["std"]+ck["mean"]
        error = (pred-r["tau"]).abs()
        raw.append(error)
        normalized.append(error/r["mass"])
        trial[r["trial"]] = normalized[-1].mean().item()
    e = torch.cat(normalized)
    return dict(frames=len(e),mPJE=e.mean().item(),targets=ck["schema"]["targets"],
                per_joint=e.mean(0).tolist(),per_trial=trial,
                outlier_percent_Nm={str(k):100*(torch.cat(raw)>k).float().mean().item()
                                    for k in (5,10,20)})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="demo")
    p.add_argument("--checkpoint",default="runs/model.pt")
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",default="metrics.json")
    a=p.parse_args()
    torch.set_num_threads(2)
    result=json.dumps(evaluate(a.root,a.checkpoint,a.device),indent=2,allow_nan=False)
    Path(a.output).write_text(result,encoding="utf8")
    print(result)
