import torch
from torch.nn import functional as F


def mechanics(centers, fractions, mass, force, feet, dt=.01):
    """One trial, SI units, vertical axis z. Centers [T,S,3], force [T,K,3]."""
    velocity = torch.gradient(centers, spacing=dt, dim=0)[0]
    energy = mass*((velocity.square().sum(-1)*.5+9.81*centers[...,2])*fractions).sum(-1)
    external = (force[:-1]*feet.diff(dim=0)).sum((-1,-2))
    return energy.diff(), external


def residual(torque, batch):
    # Left endpoint torque times angular displacement, radians.
    work = (torque[..., :-1,:]*batch["angle"].diff(dim=-2)).sum(-1)
    de, ext = batch["delta"], batch["external"]
    return (de-work-ext)/(de.abs()+work.abs()+ext.abs()+1e-6)


def fit_stats(trials):
    tau = torch.cat([r["tau"] for r in trials])
    grouped = {}
    for r in trials:
        values = residual(r["tau"],r)
        for a in r["action"].unique():
            grouped.setdefault(int(a),[]).append(values[r["action"]==a])
    robust = {}
    for a,parts in grouped.items():
        v = torch.cat(parts)
        mu = v.quantile(.5)
        robust[a] = (mu, (1.4826*(v-mu).abs().quantile(.5)).clamp_min(1e-4))
    return tau.mean(0),tau.std(0,unbiased=False).clamp_min(1e-6),robust


def losses(pred, batch, stats):
    mean,std,ref = stats
    mse = F.mse_loss(pred,(batch["tau"]-mean)/std)
    r = residual(pred*std+mean,batch)
    z = torch.zeros_like(r)
    for a,(mu,s) in ref.items():
        z = torch.where(batch["action"]==a,(r-mu)/(s+1e-6),z)
    return mse,F.huber_loss(z,torch.zeros_like(z),delta=1.0)
