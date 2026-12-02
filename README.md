# Symmetry-Adapted Neural Networks for the Yang–Baxter Equation

**M.Sc. Thesis Project · University of Amsterdam · Yu Zhou · In progress**

This project studies whether a symmetry-adapted parameterization can improve neural-network learning of solutions to the Yang–Baxter equation (YBE). The current experiment compares a full-matrix MLP with an SU(2)-invariant basis MLP for the spin-1/2 XXX model.

## Project materials

| File | Contents |
| --- | --- |
| [Comparison notebook](notebooks/minimal_ybe_mlp_vs_symmetry_adapted.ipynb) | Executed Colab notebook: two models, training logs, and comparison plots. |
| [Seminar slides](slides/Using%20Group%20Symmetry%20to%20Help%20Neural%20Networks%20Solve%20the%20Yang-Baxter%20Equation.pptx) | 26-slide presentation for 3 December 2026, including two backup slides. |
| [Initial proposal](docs/Utilize%20ENN%20to%20solve%20YBE.pdf) | Original two-page research proposal, *Utilize the idea of ENN to solve YBE*. |
| [The R-mAtrIx Net](references/The%20R-mAtrIx%20Net.pdf) | Reference paper by Shailesh Lal, Suvajit Majumder, and Evgeny Sobko, arXiv:2304.07247v1. |
| [Materials manifest](docs/materials_manifest.json) | Original filenames, sizes, and checksums of the four supplied artifacts. |

Materials were organized on 2 December 2026. The four artifacts are preserved byte-for-byte; the notebook and PDF filenames were standardized for the repository. The proposal is an early plan; the notebook records the current implementation.

## Core idea

For a known group action, invariant matrices can be expanded in a fixed basis:

$$R(u)=\sum_i a_i(u)B_i.$$

The MLP predicts coefficient functions rather than every matrix entry. For two fundamental SU(2) spins,

$$R(u)=a(u)I+b(u)P,$$

where $P$ swaps the two spins. Two complex coefficients require four real outputs, compared with 32 real outputs for a general complex $4\times4$ matrix.

The current notebook uses a shared `1 → 50 → 50` hidden backbone for both models. It is inspired by [The R-mAtrIx Net](https://arxiv.org/abs/2304.07247); it is not an exact reproduction of that paper's separate networks for individual components.

## Current experiment

- **Target:** $H=P-I$, with reference solution $R(u)=(uI+P)/(1+u)$.
- **Training objective:** YBE residual, regularity $R(0)=P$, and Hamiltonian constraint $PR'(0)=H$.
- **Architecture:** SiLU hidden activations; 32 real outputs for the dense model or four for the invariant-basis model.
- **Parameters:** 4,282 versus 2,854.
- **Run:** seed 42, Adam, batch size 64, and 5,000 optimizer steps per model.
- **Sampling:** $u$, $v$, and $u-v$ are restricted to $(-0.8,0.8)$.
- **Evaluation:** a 200-point grid on $[-0.8,0.8]$, after normalizing by the $(0,0)$ entry to remove scalar freedom.

The notebook preserves the original run outputs and plot. The plotted interval extends beyond the training region and includes $u=-1$, where the chosen analytic normalization is singular. Near-boundary extrapolation should therefore be evaluated separately from the reported in-domain error.

The slides also summarize a separate three-seed CPU ablation of the Hamiltonian loss. The [experiment folder](experiments/hamiltonian_ablation/README.md) contains its AI-assisted implementation, reproduction commands, raw results, training traces, and nine checkpoints. See the [update reports](docs/updates/2026-12-02.md) for upload history and validation.

## Run the notebook

Open the notebook in Google Colab, or install the dependencies locally:

```bash
python -m pip install -r requirements.txt
```

Use a Python 3 Jupyter kernel and run the code cell. The notebook automatically selects CUDA when available and otherwise uses CPU. It trains both models and writes `ybe_comparison_results.png` into the working directory. Saved outputs document the supplied run; rerunning uses the installed package versions and available hardware.

## Reproduce the Hamiltonian-loss ablation

```bash
cd experiments/hamiltonian_ablation
python ybe_h_ablation.py --steps 5000 --seeds 42 43 44 --out reproduced_results
python summarize_h_ablation.py reproduced_results
```

The archived results were generated on CPU with one PyTorch thread. Their projective-error definition differs from the original notebook metric. See the experiment README for the exact losses and interpretation.

## Next steps

1. Extend comparisons across seeds and measure wall-clock time to a common validation threshold.
2. Evaluate extrapolation on explicit held-out intervals away from singular points.
3. Test hard constraints for regularity and the target Hamiltonian.
4. Investigate larger local dimensions and other invariant bases.
5. Develop controlled tests of gauge-equivalence identification using known low-symmetry solutions.

## Reference

Shailesh Lal, Suvajit Majumder, and Evgeny Sobko, **The R-mAtrIx Net**, arXiv:2304.07247v1 (2023). [Paper and version history](https://arxiv.org/abs/2304.07247).

## Notes for Contributors & Future AI Assistants

- Keep project documentation concise, factual, and free of boilerplate disclaimers.
- Record baseline comparisons, exact group/representation assumptions, and random seeds alongside saved checkpoints.
- Distinguish output-function counts from total parameter counts, and optimizer steps from elapsed training time.
