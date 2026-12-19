"""Cached image tokens and joint trajectories -> standardized torques."""
import torch
from torch import nn
from torch.nn import functional as F


class TCF(nn.Module):
    def __init__(self, width, joints, coupling):
        super().__init__()
        self.query = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2*width)
        self.gamma = nn.Parameter(torch.zeros(joints, 1))
        self.pose_norm = nn.LayerNorm(width)
        self.visual_norm = nn.LayerNorm(width)
        self.fuse = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.pair = nn.Linear(width, 2*coupling)
        self.message = nn.Linear(width, width)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, q, p, distance, graph):
        k, v = self.kv(p).chunk(2, -1)
        score = self.query(q) @ k.transpose(-1, -2) / q.size(-1)**0.5
        visual = (score - F.softplus(self.gamma)*distance).softmax(-1) @ v
        f = q + self.fuse(torch.cat([self.pose_norm(q), self.visual_norm(visual)], -1))
        z = self.norm(f)
        left, right = self.pair(z).chunk(2, -1)
        affinity = left @ right.transpose(-1, -2) / left.size(-1)**0.5
        return f + F.gelu((graph + self.alpha*affinity.softmax(-1)) @ self.message(z))


class MHR(nn.Module):
    def __init__(self, width, heads, window):
        super().__init__()
        assert width % heads == 0 and window > 0
        self.bias = nn.Parameter(torch.zeros(heads, window))
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3*width))
        self.mix = nn.Linear(width*2, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4*width),
                                nn.GELU(), nn.Linear(4*width, width))

    def forward(self, x):
        b, t, j, c = x.shape
        h, window = self.bias.shape
        # B,J,H,T,C/H. Each joint attends only to its own past.
        q, k, v = self.project(x).reshape(b,t,j,3,h,c//h).permute(3,0,2,4,1,5)
        time = torch.arange(t, device=x.device)
        lag = time[:, None] - time[None, :]
        score = q @ k.transpose(-1,-2) / (c//h)**0.5
        score = score + self.bias[:, lag.clamp(0,window-1)]
        a = score.masked_fill((lag < 0) | (lag >= window), -torch.inf).softmax(-1)
        state = a @ v
        # Sum a(t,s)*(v_t-v_s)/(t-s), skipping lag zero.
        w = a * (lag > 0) / lag.clamp_min(1)
        diff = w.sum(-1, keepdim=True)*v - w @ v
        z = torch.cat([state,diff], -1).permute(0,3,1,2,4).reshape(b,t,j,2*c)
        y = x + self.mix(z)
        return y + self.ff(y)


class TorqueNet(nn.Module):
    def __init__(self, features, graph, targets, width=256, heads=8, window=12,
                 blocks=3, coupling=128):
        super().__init__()
        a = torch.tensor(graph, dtype=torch.float32)
        a.fill_diagonal_(1)
        d = a.sum(-1).rsqrt()
        self.register_buffer("graph", d[:,None]*a*d[None,:])
        self.register_buffer("targets", torch.tensor(targets, dtype=torch.long))
        self.pose = nn.Linear(3, width)
        self.image = nn.Linear(features, width)
        self.layers = nn.ModuleList([nn.ModuleList([TCF(width,len(a),coupling),
                                     MHR(width,heads,window)]) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Linear(width,width), nn.GELU(), nn.Linear(width,1))

    def forward(self, xyz, uv, visual):
        b,t,h,w,f = visual.shape
        y,x = torch.meshgrid((torch.arange(h,device=xyz.device)+.5)/h,
                             (torch.arange(w,device=xyz.device)+.5)/w,indexing="ij")
        grid = torch.stack([x,y],-1).reshape(h*w,2)
        distance = (uv.unsqueeze(-2)-grid).square().sum(-1)
        q,p = self.pose(xyz), self.image(visual.reshape(b,t,h*w,f))
        for spatial, temporal in self.layers:
            q = temporal(spatial(q,p,distance,self.graph))
        return self.head(q.index_select(2,self.targets)).squeeze(-1)
