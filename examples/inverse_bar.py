"""Inverse problem: a PINN identifies the unknown axial stiffness EA(x) from measured displacements u(x).

    python examples/inverse_bar.py                 # opens plot windows
    python examples/inverse_bar.py --save results/ # write PNGs instead

The network takes (x, u) and predicts EA; training minimises the residual of
d/dx( EA du/dx ) + p = 0 at 20 sample points where u is known.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pinn_bar import InversePhysicsInformedBarModel, utilities  # noqa: E402

# Manufactured problem with p = sin(x) on a bar of length 1
L = 1
EA_analytic = lambda x: np.sqrt(2 * math.sin(1) * x - 2 * np.sin(x) + 1)
u_analytic = lambda x: 1 - torch.sqrt(2 * math.sin(1) * x - 2 * torch.sin(x) + 1)
dist_load = lambda x: torch.sin(x)


def run(seed=0, save=None, adam_epochs=10000, lbfgs_epochs=500):
    """Train the inverse PINN; return (model, x_test, EA_pred, relative L2 error)."""
    torch.manual_seed(seed)
    x = utilities.generateGrid1d(L, 20)
    u = u_analytic(x)                                    # "measured" displacements

    model = InversePhysicsInformedBarModel(L, dist_load)
    model.train(x, u, epochs=adam_epochs, optimizer='Adam', lr=1e-2)
    if lbfgs_epochs:
        model.train(x, u, epochs=lbfgs_epochs, optimizer='LBFGS', lr=5e-2)

    x_test = utilities.generateGrid1d(L, 100)
    EA_pred = model.predict(x_test, u_analytic(x_test))
    EA_true = EA_analytic(x_test.detach().numpy().ravel())
    rel_err = float(np.linalg.norm(EA_pred.detach().numpy().ravel() - EA_true) / np.linalg.norm(EA_true))
    print(f"\n[inverse] relative L2 error of EA: {rel_err:.2e}")

    if save:
        os.makedirs(save, exist_ok=True)
    utilities.plotStiffnessBar(x_test, EA_pred, EA_analytic, save=save and os.path.join(save, "inverse_stiffness.png"))
    model.plotTrainingHistory(save=save and os.path.join(save, "inverse_history.png"))
    return model, x_test, EA_pred.detach().numpy().ravel(), rel_err


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", metavar="DIR", help="save figures to DIR instead of showing them")
    args = parser.parse_args()
    run(args.seed, args.save)
