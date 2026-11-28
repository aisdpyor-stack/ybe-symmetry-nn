# Symmetry-Adapted Neural Networks for the Yang–Baxter Equation

**M.Sc. Thesis Project · University of Amsterdam · Yu Zhou · In progress**

> Placeholder repository for an ongoing M.Sc. thesis project. Code, experiments, and benchmarks will be added as each milestone is completed.

## Overview & Motivation
The Yang–Baxter Equation (YBE), written compactly as $M_{\text{YBE}}(R) = 0$, is a central matrix equation in integrable systems whose solutions ($R$-matrices) are often difficult to obtain analytically in higher dimensions.

Prior work ([arXiv:2304.07247](https://arxiv.org/abs/2304.07247)) showed that an MLP can learn non-trivial $R$-matrix solutions from the YBE residual, but predicting all $n^2$ entries of an $n \times n$ $R$-matrix directly suffers from the curse of dimensionality as $n$ grows.

## Core Idea: Symmetry-Adapted Basis
Many physical systems admit a known symmetry group $G$ (such as $\mathrm{SU}(N)$ or a quantum group) under which the $R$-matrix is invariant ($R = g \cdot R$). Inspired by equivariant neural networks, we can decompose $R$ into a symmetry-adapted invariant basis $\{B_i\}$:

$$R(x) = \sum_i a_i(x)\, B_i$$

Instead of predicting all $n^2$ matrix entries, an MLP takes the spectral parameter $x$ as input and predicts only the smaller set of basis coefficients $a_i$:

$$\text{Input: } x \;\longrightarrow\; \text{MLP} \;\longrightarrow\; \text{Output: } \{a_i\}$$

The network is trained against the YBE residual loss $\text{Loss} = \|M_{\text{YBE}}(R)\|$ (together with standard non-triviality terms from the literature).

## Planned Stages
1. **Baseline reproduction:** Reimplement the full-matrix MLP solver from [arXiv:2304.07247](https://arxiv.org/abs/2304.07247) as a reference benchmark.
2. **Low-dimensional $\mathrm{SU}(N)$-invariant YBE:** Build the symmetry-adapted basis solver for the smallest non-trivial dimension, verify recovered solutions against known analytical $R$-matrices, and compare convergence speed and accuracy against the baseline.
3. **Higher dimensions & quantum groups:** Extend the basis decomposition to higher-dimensional $\mathrm{SU}(N)$-invariant systems and quantum-group-invariant $R$-matrices to search for new solutions and study their physical interpretation.

## Notes for Contributors & Future AI Assistants
- Keep project documentation concise, factual, and free of boilerplate disclaimers.
- Record baseline comparisons, exact group/representation assumptions, and random seeds alongside saved checkpoints once experiments begin.
