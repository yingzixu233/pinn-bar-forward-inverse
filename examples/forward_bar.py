"""Forward problem: a PINN learns the displacement u(x) of a bar from the governing equation alone.

    python examples/forward_bar.py                    # lecture case, opens plot windows
    python examples/forward_bar.py --case tapered     # bar with varying cross-section
    python examples/forward_bar.py --save results/    # write PNGs instead of opening windows

Governing equation:  d/dx( E A du/dx ) + p(x) = 0  on 0 <= x <= L.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pinn_bar import PhysicsInformedBarModel, utilities  # noqa: E402

CASES = {
    # Lecture problem: EA = 1, u = sin(2 pi x), both ends fixed.
    # (With prescribed strain at both ends instead, u is only defined up to a constant.)
    "lecture": dict(
        E=lambda x: 1., A=lambda x: 1., L=1.,
        uB=[[0, 0, 0], [0, 0, -1]],                                  # u(0) = 0, u(1) = 0
        dist_load=lambda x: 4 * np.pi ** 2 * torch.sin(2 * np.pi * x),
        u_analytic=lambda x: np.sin(2 * np.pi * x),
        stages=[("Adam", 6000, dict(lr=5e-3))],
    ),
    # Tapered bar: A = x^2 + 1, u = 1 - cos(3 pi x), fixed and strain-free at x = 0.
    "tapered": dict(
        E=lambda x: 1., A=lambda x: x ** 2 + 1., L=1.5,
        uB=[[0, 0, 0], [0, 1, 0]],                                   # u(0) = 0, u'(0) = 0
        dist_load=lambda x: -6 * x * np.pi * torch.sin(3 * np.pi * x)
                            - 9 * (x ** 2 + 1) * np.pi ** 2 * torch.cos(3 * np.pi * x),
        u_analytic=lambda x: 1. - np.cos(3. * np.pi * x),
        stages=[("Adam", 6000, dict(lr=5e-3)), ("LBFGS", 600, dict(lr=1e-2))],
    ),
}


def run(case="lecture", seed=0, save=None):
    """Train the PINN for one case; return (model, x_test, u_pred, relative L2 error)."""
    torch.manual_seed(seed)
    c = CASES[case]
    model = PhysicsInformedBarModel(c["E"], c["A"], c["L"], c["uB"], dist_load=c["dist_load"])
    for optimizer, epochs, kwargs in c["stages"]:
        model.train(epochs=epochs, optimizer=optimizer, **kwargs)

    x_test = utilities.generateGrid1d(c["L"], 100)
    u_pred = model.getDisplacements(x_test).detach().numpy().ravel()
    u_true = c["u_analytic"](x_test.detach().numpy().ravel())
    rel_err = float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))
    print(f"\n[{case}] relative L2 error of u: {rel_err:.2e}")

    if save:
        os.makedirs(save, exist_ok=True)
    utilities.plotDisplacementsBar(x_test, model.getDisplacements(x_test), c["u_analytic"],
                                   save=save and os.path.join(save, f"forward_{case}_displacement.png"))
    model.plotTrainingHistory(save=save and os.path.join(save, f"forward_{case}_history.png"))
    return model, x_test, u_pred, rel_err


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=sorted(CASES), default="lecture")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", metavar="DIR", help="save figures to DIR instead of showing them")
    args = parser.parse_args()
    run(args.case, args.seed, args.save)
