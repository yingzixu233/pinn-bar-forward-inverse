"""Train the forward (two cases) and inverse PINNs with fixed seeds; write the README figure and errors.

    python scripts/make_figures.py [output_dir]      (default: docs/figures)

Takes about 1-2 minutes on a laptop CPU.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "examples"))
from pinn_bar import PhysicsInformedBarModel, InversePhysicsInformedBarModel, utilities  # noqa: E402
import forward_bar  # noqa: E402
import inverse_bar  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "figures")
os.makedirs(out, exist_ok=True)
results = {}

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

# ---- forward problems ----
for col, case in enumerate(["lecture", "tapered"]):
    torch.manual_seed(0)
    c = forward_bar.CASES[case]
    model = PhysicsInformedBarModel(c["E"], c["A"], c["L"], c["uB"], dist_load=c["dist_load"])
    history = []
    for optimizer, epochs, kwargs in c["stages"]:
        model.train(epochs=epochs, optimizer=optimizer, **kwargs)
        history.append((optimizer, model.total_cost_history.copy()))

    x = utilities.generateGrid1d(c["L"], 200)
    xs = x.detach().numpy().ravel()
    u_pred = model.getDisplacements(x).detach().numpy().ravel()
    u_true = c["u_analytic"](xs)
    err = float(np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true))
    results[f"forward_{case}"] = {"relative_L2_error_u": err, "epochs": [[o, len(h)] for o, h in history]}

    ax = axes[0, col]
    ax.plot(xs, u_true, lw=2, label="analytic")
    ax.plot(xs, u_pred, "k:", lw=3, label="PINN")
    xs_train = utilities.generateGrid1d(c["L"]).detach().numpy().ravel()
    ax.plot(xs_train, np.zeros_like(xs_train), "|", color="tab:red", ms=10, label="20 collocation points")
    title = {"lecture": "Forward, EA = 1, u(0) = u(1) = 0",
             "tapered": "Forward, A = x² + 1, u(0) = u'(0) = 0"}[case]
    ax.set_title(f"{title}\nrelative L2 error {err:.1e}")
    ax.set_xlabel("x"); ax.set_ylabel("u(x)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, col]
    start = 0
    for optimizer, h in history:
        ax.plot(np.arange(start, start + len(h)), h, label=optimizer)
        start += len(h)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("loss (PDE + BC)")
    ax.set_title("Training loss"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ---- inverse problem ----
torch.manual_seed(0)
x = utilities.generateGrid1d(inverse_bar.L, 20)
u = inverse_bar.u_analytic(x)
model = InversePhysicsInformedBarModel(inverse_bar.L, inverse_bar.dist_load)
history = []
for optimizer, epochs, kwargs in [("Adam", 10000, dict(lr=1e-2)), ("LBFGS", 500, dict(lr=5e-2))]:
    model.train(x, u, epochs=epochs, optimizer=optimizer, **kwargs)
    history.append((optimizer, model.total_cost_history.copy()))

xt = utilities.generateGrid1d(inverse_bar.L, 200)
xs = xt.detach().numpy().ravel()
EA_pred = model.predict(xt, inverse_bar.u_analytic(xt)).detach().numpy().ravel()
EA_true = inverse_bar.EA_analytic(xs)
err = float(np.linalg.norm(EA_pred - EA_true) / np.linalg.norm(EA_true))
results["inverse"] = {"relative_L2_error_EA": err, "epochs": [[o, len(h)] for o, h in history]}

ax = axes[0, 2]
ax.plot(xs, EA_true, lw=2, label="true EA(x)")
ax.plot(xs, EA_pred, "k:", lw=3, label="identified by PINN")
ax.set_title(f"Inverse: stiffness from 20 displacement samples\nrelative L2 error {err:.1e}")
ax.set_xlabel("x"); ax.set_ylabel("EA(x)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax = axes[1, 2]
start = 0
for optimizer, h in history:
    ax.plot(np.arange(start, start + len(h)), h, label=optimizer)
    start += len(h)
ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("loss (PDE residual)")
ax.set_title("Training loss"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(out, "pinn_overview.png"), dpi=120)
with open(os.path.join(out, "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
