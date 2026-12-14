"""Physics-informed neural networks for the 1-D bar equation  d/dx( EA(x) du/dx ) + p(x) = 0."""
from .forward import PhysicsInformedBarModel
from .inverse import InversePhysicsInformedBarModel
from . import utilities

__all__ = ["PhysicsInformedBarModel", "InversePhysicsInformedBarModel", "utilities"]
