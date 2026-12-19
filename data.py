from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def load(root, split, schema=None):
    rows = []
    for path in sorted((Path(root)/split).glob("*.npz")):
        with np.load(path,allow_pickle=False) as f:
            subject = str(f["subject"].item())
            targets = f["targets"].tolist()
            graph = f["graph"]
            t,j,_ = f["xyz"].shape
            d = len(targets)
            _,h,w,c = f["visual"].shape
            cfg = dict(graph=graph.tolist(),targets=targets,features=c)
            if schema is None:
                schema = cfg
            shapes = dict(xyz=(t,j,3),uv=(t,j,2),visual=(t,h,w,c),tau=(t,d),mass=())
            if split == "train":
                shapes.update(angle=(t,d),action=(t-1,),external=(t-1,),delta=(t-1,))
                if f["action"].dtype.kind not in "iu":
                    raise ValueError("action must be integer")
            if (cfg != schema or graph.shape!=(j,j) or not np.allclose(graph,graph.T)
                or not (graph>=0).all() or not np.isfinite(graph).all() or not d
                or len(set(targets))!=d or min(targets)<0 or max(targets)>=j
                or f["targets"].dtype.kind not in "iu" or t<2 or f["mass"].item()<=0):
                raise ValueError(f"Invalid or inconsistent metadata: {path}")
            r = dict(subject=subject,trial=path.stem)
            for key,shape in shapes.items():
                x = f[key]
                if x.shape!=shape or not np.isfinite(x).all():
                    raise ValueError(f"{path}: {key} expected {shape}, got {x.shape}")
                r[key] = torch.tensor(x,dtype=torch.long if key=="action" else torch.float32)
            rows.append(r)
    if not rows:
        raise ValueError(f"No trials: {root}/{split}")
    return rows,schema


class Clips(Dataset):
    def __init__(self, rows, length=16, stride=1):
        self.rows,self.length = rows,length
        if length<2 or stride<1 or any(len(r["tau"])<length for r in rows):
            raise ValueError("Require stride >= 1 and 2 <= clip length <= each trial length")
        self.index = [(i,s) for i,r in enumerate(rows)
                      for s in range(0,len(r["tau"])-length+1,stride)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self,i):
        idx,s = self.index[i]
        r = self.rows[idx]
        return {k:r[k][s:s+self.length-int(k in ("external","delta","action"))]
                for k in ("xyz","uv","visual","tau","angle","external","delta","action")}
