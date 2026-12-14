# Physics-Informed Neural Networks for a 1-D Bar

[![tests](https://github.com/yingzixu233/PINN-1D-Bar/actions/workflows/ci.yml/badge.svg)](https://github.com/yingzixu233/PINN-1D-Bar/actions/workflows/ci.yml)

PyTorch implementation of **physics-informed neural networks (PINNs)** for an elastic bar under axial load. The bar equation is

$$\frac{d}{dx}\Big(EA(x)\,\frac{du}{dx}\Big) + p(x) = 0, \qquad 0 \le x \le L$$

where $u$ is the displacement, $EA$ the axial stiffness and $p$ the distributed load. Two directions are covered:

- **Forward:** given $EA$, $p$ and boundary conditions, a network learns $u(x)$ with no solution data, only the equation and the boundary conditions.
- **Inverse:** given $p$ and measured displacements at 20 points, a network identifies the unknown stiffness $EA(x)$.

The repository also contains the course's warm-up exercises: automatic differentiation for strain and stress, and linear and polynomial regression with gradient descent written from scratch.

![Forward and inverse PINN results with training curves](docs/figures/pinn_overview.png)

| Problem | Network | Training | Relative L2 error |
|---|---|---|---|
| Forward, $EA = 1$, $u = \sin 2\pi x$, $u(0)=u(1)=0$ | 1 → 40 → 1, tanh | Adam, 6 000 epochs | ≈ 2 × 10⁻³ (u) |
| Forward, tapered bar $A = x^2+1$, $u = 1-\cos 3\pi x$, $u(0)=u'(0)=0$ | 1 → 40 → 1, tanh | Adam 6 000 + L-BFGS 600 | ≈ 1.4 × 10⁻² (u) |
| Inverse, $p = \sin x$, true $EA = \sqrt{2x\sin 1 - 2\sin x + 1}$ | (x, u) → 20 → 1, tanh | Adam 10 000 + L-BFGS 500 | ≈ 2 × 10⁻⁴ (EA) |

All three runs together take about 30 s on a CPU. Errors are measured on 200 test points against the analytic solutions; they vary slightly between machines because float32 arithmetic differs. The numbers from the latest CI run are in [`docs/figures/results.json`](docs/figures/results.json).

## How it works

**Forward PINN** (`pinn_bar/forward.py`). The network $u_\theta(x)$ is evaluated at 20 collocation points. PyTorch autograd gives $u'$ and $(EA\,u')'$, and the loss is

$$\mathcal{L} = \sum_i \Big[\big(EA\,u_\theta'\big)'(x_i) + p(x_i)\Big]^2 + \sum_{\text{BC}} \Big(u_\theta^{(k)}(x_b) - \bar u_b\Big)^2$$

Boundary conditions are given as `[value, derivative order, grid index]`: for example `[0, 0, 0]` means $u(0)=0$ and `[1, 1, -1]` means $u'(L)=1$.

**Inverse PINN** (`pinn_bar/inverse.py`). The network $EA_\theta(x, u)$ takes position and measured displacement. The displacements are data, so only the equation residual $\big(EA_\theta\,u'\big)' + p$ is minimised; the boundary conditions are already contained in the data.

**Optimisers.** Adam first, then L-BFGS for the harder cases. The loss curves show L-BFGS removing the last two orders of magnitude.

> Note: with strain prescribed at both ends (pure Neumann conditions), the displacement is only defined up to a constant. The original lecture script used that setup; the example here fixes both ends instead.

## Repository layout

```
├── pinn_bar/                  # the PINN package
│   ├── forward.py             # PhysicsInformedBarModel        (learns u)
│   ├── inverse.py             # InversePhysicsInformedBarModel (learns EA)
│   └── utilities.py           # grid, n-th derivative via autograd, plots
├── examples/
│   ├── forward_bar.py         # --case lecture | tapered, --save DIR
│   └── inverse_bar.py
├── basics/                    # warm-up exercises
│   ├── autograd/              # strain/stress fields from shape functions and perceptrons (plane stress)
│   └── regression/            # linear and polynomial (+ L2) regression, gradient descent from scratch
├── tests/                     # 15 unit tests (pytest / unittest)
├── scripts/make_figures.py    # trains all three PINNs with fixed seeds, writes the figure above
├── docs/figures/
└── .github/workflows/ci.yml   # tests, runs every script, trains the PINNs
```

## Run it

```bash
pip install -r requirements.txt        # torch, numpy, matplotlib, pytest

python -m pytest                       # 15 unit tests
python examples/forward_bar.py         # forward PINN, opens plots
python examples/forward_bar.py --case tapered --save results/
python examples/inverse_bar.py
python scripts/make_figures.py         # regenerates docs/figures/
```

A CPU-only PyTorch is enough: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Warm-up scripts: `python basics/autograd/plane_stress_quad_element.py`, `python basics/regression/example_polynomial.py`, and the others in `basics/`.

**Tested:** Python 3.12, PyTorch 2 (CPU), Ubuntu. CI runs the tests, every script, and the full training on each push. To refresh the README figure from CI, push a commit whose message contains `[update-figures]`.

## Background

Built from course exercises on machine learning for engineering. PINNs follow Raissi, Perdikaris & Karniadakis, *Physics-informed neural networks*, J. Comput. Phys. 378 (2019) 686–707.
