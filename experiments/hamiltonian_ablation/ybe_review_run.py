"""YBE benchmark. Colab: pip install torch matplotlib numpy
Run: python ybe_review_run.py --steps 1000 --seeds 42 43 44
Both models share hidden layers; this is NOT a faithful R-mAtrIx Net reproduction.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.func import jvp


def kron(a, b):
    return torch.einsum('bij,bkl->bikjl', a, b).reshape(a.shape[0], a.shape[1]*b.shape[1], a.shape[2]*b.shape[2])


class Problem:
    def __init__(self, device):
        self.device = device
        self.i2 = torch.eye(2, dtype=torch.complex64, device=device)
        self.i4 = torch.eye(4, dtype=torch.complex64, device=device)
        self.p = self.i4[[0, 2, 1, 3]]
        self.p23 = torch.kron(self.i2, self.p)
        self.h = self.p-self.i4

    def exact(self, u):
        x = u.to(torch.complex64).reshape(-1, 1, 1)
        return (x*self.i4+self.p)/(1+x)

    def residual(self, model, u, v):
        eye = self.i2.expand(len(u), -1, -1)
        a = kron(model(u-v), eye)
        b = self.p23 @ kron(model(u), eye) @ self.p23
        c = kron(eye, model(v))
        lhs, rhs = a@b@c, c@b@a
        return lhs-rhs, lhs, rhs

    def losses(self, model, u, v):
        delta, _, _ = self.residual(model, u, v)
        ly = delta.abs().sum((1, 2)).mean()
        z = torch.zeros(1, 1, device=self.device)
        r, dr = jvp(model, (z,), (torch.ones_like(z),))
        lr = (r[0]-self.p).abs().sum()
        lh = (self.p@dr[0]-self.h).abs().sum()
        return ly+lr+lh, ly, lr, lh


class Net(nn.Module):
    def __init__(self, problem, symmetry):
        super().__init__()
        self.problem, self.symmetry = problem, symmetry
        self.net = nn.Sequential(nn.Linear(1, 50), nn.SiLU(), nn.Linear(50, 50), nn.SiLU(), nn.Linear(50, 4 if symmetry else 32))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, u):
        a = self.net(u)
        if self.symmetry:
            x = torch.complex(a[:, 0], a[:, 1])[:, None, None]
            y = torch.complex(a[:, 2], a[:, 3])[:, None, None]
            return x*self.problem.i4+y*self.problem.p
        return torch.complex(a[:, :16].reshape(-1, 4, 4), a[:, 16:].reshape(-1, 4, 4))


def sample(n, generator):
    # Uniform rejection sampling on |u|,|v|,|u-v| < .8; exact batch size.
    us, vs, count = [], [], 0
    while count < n:
        x = torch.rand((max(2*(n-count), 32), 2), generator=generator)*1.6-.8
        x = x[(x[:, 0]-x[:, 1]).abs() < .8]
        us.append(x[:, :1]); vs.append(x[:, 1:]); count += len(x)
    return torch.cat(us)[:n], torch.cat(vs)[:n]


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def evaluate(problem, model, u, v):
    model.eval()
    losses = problem.losses(model, u, v)
    with torch.no_grad():
        d, lhs, rhs = problem.residual(model, u, v)
        point_res = torch.linalg.matrix_norm(d)/(torch.linalg.matrix_norm(lhs)+torch.linalg.matrix_norm(rhs)).clamp_min(1e-12)
        grid = torch.linspace(-.8, .8, 401, device=problem.device)[:, None]
        pred, truth = model(grid), problem.exact(grid)
        # Projective comparison avoids choosing a potentially zero matrix entry.
        alpha = (pred.conj()*truth).sum((1, 2))/(pred.abs().square().sum((1, 2))).clamp_min(1e-12)
        errors = torch.linalg.matrix_norm(alpha[:, None, None]*pred-truth)/torch.linalg.matrix_norm(truth)
        denom = pred[:, 0, 0].abs()
        valid = denom > 1e-6
        ratio_error = None
        if valid.all():
            normalized = pred/pred[:, 0:1, 0:1]
            ratio_error = float((torch.linalg.vector_norm(normalized-truth)/torch.linalg.vector_norm(truth)).item())
    extra = {}
    with torch.no_grad():
        for name, lo, hi in [('left_outer', -.98, -.8), ('left_near_pole', -.999, -.98), ('right_outer', .8, 1.)]:
            x = torch.linspace(lo, hi, 200, device=problem.device)[:, None]
            rp, rt = model(x), problem.exact(x)
            alpha = (rp.conj()*rt).sum((1, 2))/rp.abs().square().sum((1, 2)).clamp_min(1e-12)
            er = torch.linalg.matrix_norm(alpha[:, None, None]*rp-rt)/torch.linalg.matrix_norm(rt)
            extra[name+'_projective_mean'] = float(er.mean())
            extra[name+'_projective_max'] = float(er.max())
            # Exact inverse component ratio equals 1+u, and stays finite near -1.
            safe = rp[:, 1, 2].abs() > 1e-6
            extra[name+'_inverse_ratio_valid_fraction'] = float(safe.float().mean())
            extra[name+'_inverse_ratio_mae'] = float((rp[safe, 0, 0]/rp[safe, 1, 2]-(1+x[safe, 0])).abs().mean()) if safe.any() else None
    return dict(validation_total=float(losses[0].detach()), validation_ybe=float(losses[1].detach()),
                regularity=float(losses[2].detach()), hamiltonian=float(losses[3].detach()),
                relative_ybe_mean=float(point_res.mean()), relative_ybe_max=float(point_res.max()),
                projective_error_mean=float(errors.mean()), projective_error_max=float(errors.max()),
                ratio_relative_error=ratio_error, minimum_R00=float(denom.min()), **extra), grid, pred, truth


def checks(problem):
    g = torch.Generator().manual_seed(917)
    u, v = sample(64, g); u, v = u.to(problem.device), v.to(problem.device)
    result = problem.losses(problem.exact, u, v)
    assert float(result[0]) < .005, [float(x) for x in result]
    # Verify the batch Kronecker helper against torch.kron for arbitrary matrices.
    a = torch.randn(3, 4, 4); b = torch.randn(3, 2, 2)
    assert torch.allclose(kron(a, b), torch.stack([torch.kron(x, y) for x, y in zip(a, b)]))
    m = Net(problem, True).to(problem.device)
    z = torch.zeros(1, 1, device=problem.device)
    _, _, _, lh = problem.losses(m, u, v)
    lh.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    print('Checks passed: exact YBE, regularity, Hamiltonian, batch kron, derivative-loss parameter gradients.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    ap.add_argument('--out', type=Path, default=Path('ybe_results'))
    ap.add_argument('--threads', type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    problem = Problem(device)
    checks(problem)
    vg = torch.Generator().manual_seed(8080)
    vu, vv = sample(1024, vg); vu, vv = vu.to(device), vv.to(device)
    rows, traces, examples = [], {}, {}
    for seed in args.seeds:
        # Alternate order to reduce systematic warmup/order effects.
        for sym in ([False, True] if seed % 2 == 0 else [True, False]):
            torch.manual_seed(seed)
            if device.type == 'cuda': torch.cuda.manual_seed_all(seed)
            model = Net(problem, sym).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=150, min_lr=1e-6)
            gen = torch.Generator().manual_seed(seed+10000)
            # Warm up differentiation outside the timed region without updating weights.
            wu, wv = sample(64, torch.Generator().manual_seed(4))
            problem.losses(model, wu.to(device), wv.to(device))[0].backward()
            opt.zero_grad(set_to_none=True)
            hist = []; sync(device); start = time.perf_counter()
            for step in range(1, args.steps+1):
                u, v = sample(64, gen); u, v = u.to(device), v.to(device)
                opt.zero_grad(set_to_none=True)
                ls = problem.losses(model, u, v)
                ls[0].backward(); opt.step()
                vals = [float(x.detach()) for x in ls]
                sched.step(vals[0]); hist.append(vals)
                if step == 1 or step % 250 == 0:
                    print(seed, 'basis' if sym else 'dense', step, vals, flush=True)
            sync(device); elapsed = time.perf_counter()-start
            metrics, grid, pred, truth = evaluate(problem, model, vu, vv)
            label = 'basis' if sym else 'dense'
            row = dict(seed=seed, model=label, steps=args.steps, params=sum(p.numel() for p in model.parameters()), seconds=elapsed, **metrics)
            rows.append(row); traces[f'{seed}_{label}'] = hist
            torch.save(model.state_dict(), args.out/f'{seed}_{label}.pt')
            if seed == args.seeds[0]: examples[label] = pred.detach().cpu()
            (args.out/'metrics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    with (args.out/'metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    (args.out/'traces.json').write_text(json.dumps(traces), encoding='utf-8')
    (args.out/'environment.json').write_text(json.dumps(dict(torch=torch.__version__, device=str(device), threads=args.threads, seeds=args.seeds, steps=args.steps), indent=2), encoding='utf-8')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, color in [('dense', '#c44e52'), ('basis', '#4c72b0')]:
        a = np.array([traces[f'{seed}_{label}'] for seed in args.seeds])[:, :, 1]
        axes[0].plot(np.median(a, axis=0), label=label, color=color)
        axes[0].fill_between(np.arange(args.steps), a.min(0), a.max(0), color=color, alpha=.15)
        p = examples[label]
        mask = p[:, 0, 0].abs() > 1e-6
        axes[1].plot(grid.cpu().numpy()[mask, 0], (p[mask, 1, 2]/p[mask, 0, 0]).real.numpy(), label=label, color=color)
    axes[0].set(xlabel='Optimizer step', ylabel='Training YBE L1 sum', yscale='log', title='Median and seed range')
    axes[1].plot(grid.cpu().numpy()[:, 0], truth[:, 1, 2].real.cpu().numpy(), 'k--', label='exact')
    axes[1].set(xlabel='u (training interval)', ylabel='Re(R[1,2]/R[0,0])', title=f'Example seed {args.seeds[0]}')
    for ax in axes: ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(args.out/'comparison.png', dpi=200)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
