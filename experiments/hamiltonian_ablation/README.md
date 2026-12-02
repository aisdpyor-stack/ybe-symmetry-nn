# Hamiltonian-loss ablation

Supporting experiment used in the seminar slides. **Research question and proposed ablation: Yu Zhou. Python implementation, local execution, and diagnostic analysis: Codex, an AI coding assistant, working with Yu Zhou.** This is separate from the user-supplied Colab comparison notebook. It was executed locally on CPU; its results are not Colab GPU measurements.

## Files and reproduction

- `ybe_h_ablation.py`: training, timing, held-out evaluation, checkpoint saving, and plotting.
- `ybe_review_run.py`: shared model, tensor operations, and evaluation helpers.
- `summarize_h_ablation.py`: regenerates the median/range summary from saved metrics.
- `results/`: nine checkpoints, metrics in CSV/JSON, 5,000-step loss traces for every run, configuration, timing measurements, summary, and figure.
- `notes.txt`: original experimental notes and checks.
- `environment.freeze.txt`: packages recorded from the local Python environment.
- `manifest.json`: checksums of the experiment files.

From the repository root, install `requirements.txt`, then:

```bash
cd experiments/hamiltonian_ablation
python ybe_h_ablation.py --steps 5000 --seeds 42 43 44 --out reproduced_results
python summarize_h_ablation.py reproduced_results
```

Use a new output directory to keep the archived results unchanged. The script selects CUDA when available, otherwise CPU. Archived runs used Python 3.13.17, PyTorch 2.15.0, CPU, and one PyTorch thread. Timings depend on hardware and software.

## Controlled comparison

All three modes use the same SU(2)-invariant model, $R(u)=a(u)I+b(u)P$, with a `1-50-50-4` MLP, SiLU activations, and 2,854 trainable parameters. For each of seeds 42, 43, and 44, initialization and the training-point stream are matched across modes. Each run uses 5,000 Adam optimizer steps, batch size 64, initial learning rate 0.001, and the same plateau-scheduler policy. The mode order rotates across seeds.

| Mode | Training loss |
| --- | --- |
| `full` | YBE + regularity + target Hamiltonian |
| `no_h` | YBE + regularity |
| `repulsion` | YBE + regularity + derivative-free repulsion |

Regularity is $R(0)=P$. The full model uses target $H=PR'(0)=P-I$. Training points satisfy $|u|,|v|,|u-v|<0.8$. Evaluation uses 1,024 independent YBE pairs and a 401-point grid on $[-0.8,0.8]$.

The derivative-free repulsion is $0.1\exp(-D^2/0.01)$, where $D^2$ is the mean normalized squared Frobenius distance from the scalar-$P$ family at $u=-0.8,-0.4,0.4,0.8$. Each prediction is projected onto the line spanned by $P$ before its distance is computed. This penalizes $f(u)P$, rather than just the constant matrix $P$. It is a specific exploratory penalty, not the paper's Hamiltonian-based repulsion. Its weight and scale were not tuned.

`no_h` and `repulsion` do not call JVP during training. Derivatives are still calculated after training for diagnostic evaluation, outside the reported training time.

## Archived results

Values below are medians over three seeds. Matrix errors are means over the evaluation grid after pointwise complex scalar alignment, expressed as percentages.

| Mode | Training seconds | Absolute held-out YBE residual | Error against fixed XXX target | Error against its own learned-scale rational form |
| --- | ---: | ---: | ---: | ---: |
| `full` | 42.98 | 0.009063 | 0.095% | 0.095% |
| `no_h` | 24.49 | 0.001416 | 34.65% | 0.054% |
| `repulsion` | 31.45 | 0.002687 | 41.19% | 0.082% |

Deleting the derivative constraint reduced median training time by about 43%; adding derivative-free repulsion reduced it by about 27% relative to `full`. These modes optimize different objectives. Lower YBE residuals do not imply recovery of the original target Hamiltonian.

SU(2) invariance implies $H=cP+dI$, but does not fix $c=1,d=-1$. Both derivative-free modes learned different, generally complex coefficients. The learned-scale diagnostic compares with $P+cuI$, up to a pointwise scalar factor; it does not mean the network recovered the fixed target or satisfied Hermiticity. Repulsion increased separation from the scalar-$P$ family but did not fix the target scale.

Mean residuals also hide localized errors: the `repulsion` run for seed 42 has a maximum relative held-out YBE residual of approximately 49%. The full per-seed metrics include maximum as well as mean errors.

![Hamiltonian-loss ablation](results/ablation.png)

## Reading the metrics

- `projective_error_mean`: error against the original fixed XXX target after scalar alignment; different from the original notebook's global $R_{00}$-normalized error.
- `learned_scale_projective_error`: error against the rational form at each run's learned complex scale.
- `hamiltonian`: diagnostic error against $P-I$, including for modes that did not train it.
- `validation_total`: the original three-term diagnostic sum, including Hamiltonian error for every mode. It is **not** the derivative-free modes' training objective.
- `relative_ybe_mean` / `relative_ybe_max`: YBE residual normalized by the sizes of the two matrix products.
- `timing.json`: fixed-input loss-forward/backward microbenchmarks for both dense and basis models. The nine complete training runs above use the basis model only.

## Checks and next experiment

Checks passed for the exact solution, batch Kronecker products, and propagation of derivative-loss gradients. Both derivative-free losses also backpropagated with JVP disabled. The exact solution gives extracted coefficients $c=1,d=-1$; $R=P$ receives repulsion 0.1, and $R=0$ receives regularity penalty 4.

A possible follow-up is the hard-constraint parameterization

$$R(u)=P+u(I-P)+u^2[A(u)I+B(u)P].$$

It enforces regularity and the specified Hamiltonian without a derivative loss during training. **This architecture was proposed but not tested in the archived experiment.**
