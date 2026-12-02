"""Derivative-loss ablation. Colab: python ybe_h_ablation.py --steps 5000
Repulsion here is derivative-free, against the scalar-P family; it is not the
paper's Hamiltonian-based repulsion, which would still require differentiation.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.func import jvp
from torch.utils.benchmark import Timer
import matplotlib.pyplot as plt
from ybe_review_run import Problem, Net, sample, sync, evaluate


def losses(p, model, u, v, mode, weight=.1, scale=.01):
    if mode == 'full':
        total, ly, lr, lh = p.losses(model, u, v)
        return total, ly, lr, lh
    delta, _, _ = p.residual(model, u, v)
    ly = delta.abs().sum((1, 2)).mean()
    z = torch.zeros(1, 1, device=p.device)
    lr = (model(z)[0]-p.p).abs().sum()
    rep = torch.zeros((), device=p.device)
    if mode == 'repulsion':
        anchors = torch.tensor([-.8, -.4, .4, .8], device=p.device)[:, None]
        r = model(anchors)
        projection = (p.p.conj()*r).sum((1, 2))/4
        # Removes scalar freedom before repelling from the trivial permutation.
        distance2 = ((r-projection[:, None, None]*p.p).abs().square().sum((1, 2))/r.abs().square().sum((1, 2)).clamp_min(1e-12)).mean()
        rep = weight*torch.exp(-distance2/scale)
    return ly+lr+rep, ly, lr, rep


def extra_metrics(p, model):
    z = torch.zeros(1, 1, device=p.device)
    _, dr = jvp(model, (z,), (torch.ones_like(z),))
    h = p.p@dr[0]
    # If H=cP+dI, this extracts c; fixed target has c=1,d=-1.
    q = p.p-.5*p.i4
    c = (q.conj()*h).sum()/3
    d = (torch.trace(h)-c*torch.trace(p.p))/4
    with torch.no_grad():
        x = torch.linspace(-.8, .8, 401, device=p.device)[:, None]
        r = model(x)
        a = (p.p.conj()*r).sum((1, 2))/4
        dist = torch.linalg.matrix_norm(r-a[:, None, None]*p.p)/torch.linalg.matrix_norm(r).clamp_min(1e-12)
        # Compare with the rational class at the learned complex spectral scale.
        target = c*x[:, :, None]*p.i4+p.p
        alpha = (r.conj()*target).sum((1, 2))/r.abs().square().sum((1, 2)).clamp_min(1e-12)
        err = torch.linalg.matrix_norm(alpha[:, None, None]*r-target)/torch.linalg.matrix_norm(target).clamp_min(1e-12)
    return dict(c_real=float(c.real.detach()), c_imag=float(c.imag.detach()), shift_real=float(d.real.detach()), shift_imag=float(d.imag.detach()), scalar_P_distance_mean=float(dist.mean()), learned_scale_projective_error=float(err.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--seeds', nargs='+', type=int, default=[42,43,44])
    ap.add_argument('--out', type=Path, default=Path('h_ablation'))
    ap.add_argument('--rep-weight', type=float, default=.1)
    ap.add_argument('--rep-scale', type=float, default=.01)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); p=Problem(device)
    vu,vv=sample(1024,torch.Generator().manual_seed(987));vu,vv=vu.to(device),vv.to(device)
    # Same initialized network and fixed inputs: isolate computational cost.
    timing=[]
    for sym in [False,True]:
        torch.manual_seed(42); model=Net(p,sym).to(device)
        u,v=sample(64,torch.Generator().manual_seed(10));u,v=u.to(device),v.to(device)
        for mode in ['full','no_h','repulsion']:
            def step():
                model.zero_grad(set_to_none=True)
                losses(p,model,u,v,mode,args.rep_weight,args.rep_scale)[0].backward()
            for _ in range(5):step()
            ms=Timer('step()',globals={'step':step},num_threads=1).blocked_autorange(min_run_time=.7).median*1000
            timing.append(dict(model='basis' if sym else 'dense',mode=mode,loss_forward_backward_ms=ms))
    (args.out/'timing.json').write_text(json.dumps(timing,indent=2))
    print('TIMING',timing,flush=True)
    modes=['full','no_h','repulsion'];rows=[];traces={}
    for index,seed in enumerate(args.seeds):
        order=modes[index%3:]+modes[:index%3]
        for mode in order:
            torch.manual_seed(seed)
            model=Net(p,True).to(device)
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=150,min_lr=1e-6)
            gen=torch.Generator().manual_seed(seed+10000)
            u,v=sample(64,torch.Generator().manual_seed(22));u,v=u.to(device),v.to(device)
            losses(p,model,u,v,mode,args.rep_weight,args.rep_scale)[0].backward()
            opt.zero_grad(set_to_none=True);sync(device);start=time.perf_counter();hist=[]
            for step in range(1,args.steps+1):
                u,v=sample(64,gen);u,v=u.to(device),v.to(device)
                opt.zero_grad(set_to_none=True)
                ls=losses(p,model,u,v,mode,args.rep_weight,args.rep_scale)
                ls[0].backward();opt.step()
                values=[float(a.detach()) for a in ls];sched.step(values[0]);hist.append(values)
                if step%1000==0:print(seed,mode,step,values,flush=True)
            sync(device);elapsed=time.perf_counter()-start
            met,_,_,_=evaluate(p,model,vu,vv)
            row=dict(seed=seed,mode=mode,steps=args.steps,seconds=elapsed,**met,**extra_metrics(p,model))
            rows.append(row);traces[f'{seed}_{mode}']=hist
            torch.save(model.state_dict(),args.out/f'{seed}_{mode}.pt')
            (args.out/'metrics.json').write_text(json.dumps(rows,indent=2))
            print('RESULT',row,flush=True)
    with (args.out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (args.out/'traces.json').write_text(json.dumps(traces))
    (args.out/'config.json').write_text(json.dumps(dict(steps=args.steps,seeds=args.seeds,rep_weight=args.rep_weight,rep_scale=args.rep_scale,device=str(device),torch=torch.__version__,threads=1),indent=2))
    fig,axs=plt.subplots(1,3,figsize=(15,4))
    for mode,color in zip(modes,['#4c72b0','#c44e52','#55a868']):
        histories=np.array([traces[f'{s}_{mode}'] for s in args.seeds])
        axs[0].plot(np.median(histories[:,:,1],axis=0),label=mode,color=color)
        sub=[r for r in rows if r['mode']==mode]
        axs[1].scatter([r['seconds'] for r in sub],[100*r['projective_error_mean'] for r in sub],label=mode,color=color)
        axs[2].scatter([r['c_real'] for r in sub],[r['c_imag'] for r in sub],label=mode,color=color)
    axs[0].set(yscale='log',xlabel='Optimizer step',ylabel='Training YBE loss',title='Median over seeds')
    axs[1].set(xlabel='Training seconds',ylabel='Target XXX projective error (%)',title='Final accuracy and cost')
    axs[2].scatter([1],[0],marker='*',s=150,color='black',label='target c=1')
    axs[2].set(xlabel='Re(c)',ylabel='Im(c)',title='Learned spectral scale')
    for ax in axs:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(args.out/'ablation.png',dpi=180)


if __name__=='__main__':main()
