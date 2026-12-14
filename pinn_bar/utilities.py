"""Shared helpers: sampling grid, automatic differentiation, plots."""
import matplotlib.pyplot as plt
import torch
from torch.autograd import grad

dtype = torch.float
device = torch.device("cpu")


def generateGrid1d(length, samples=20, initial_coordinate=0.0):
    """Generate an evenly spaced column of `samples` points on [initial_coordinate, initial_coordinate + length]."""

    x = torch.linspace(initial_coordinate, initial_coordinate + length, samples, requires_grad=True)
    return x.view(samples, 1)


def getDerivative(y, x, n):
    """Compute the n-th order derivative of y = f(x) with respect to x by automatic differentiation."""

    if n == 0:
        return y
    dy_dx = grad(y, x, torch.ones(x.size()[0], 1, device=device), create_graph=True, retain_graph=True)[0]
    return getDerivative(dy_dx, x, n - 1)


def _finish(fig, ax, save):
    ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=130)
        plt.close(fig)
    else:
        plt.show()


def plotDisplacementsBar(x, u, u_analytic=None, save=None):
    """Plot predicted (and optionally analytic) displacements. `save`: file path instead of a window."""

    fig, ax = plt.subplots()
    ax.set_title("Displacements")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x)$")
    if u_analytic is not None:
        ax.plot(x.detach().numpy(), u_analytic(x.detach().numpy()), label=r"$u_{\mathrm{analytic}}$")
    ax.plot(x.detach().numpy(), u.detach().numpy(), color='k', linestyle=':', linewidth=3,
            label=r"$u_{\mathrm{pred}}$")
    _finish(fig, ax, save)


def plotStiffnessBar(x, EA, EA_analytic=None, save=None):
    """Plot predicted (and optionally analytic) axial stiffness EA(x). `save`: file path instead of a window."""

    fig, ax = plt.subplots()
    ax.set_title("Stiffness")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$EA$")
    if EA_analytic is not None:
        ax.plot(x.detach().numpy(), EA_analytic(x.detach().numpy()), label=r"$EA_{\mathrm{analytic}}$")
    ax.plot(x.detach().numpy(), EA.detach().numpy(), color='k', linestyle=':', linewidth=3,
            label=r"$EA_{\mathrm{pred}}$")
    _finish(fig, ax, save)
