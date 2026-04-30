"""
functions.py — Loss landscape definitions for SGD Visualiser.

Coordinate convention
---------------------
  Input  : (X, Z)   — horizontal plane
  Output : Y_raw = f(X, Z) — raw mathematical value (may be huge)
  Render : Y_render = log_y(Y_raw) = log1p(|f(X,Z)|) — compressed for display

All 4 bundled functions are non-negative (sum of squares), so log1p(f) >= 0.
The log_y transform is the canonical height mapping – every module that
needs a rendered Y coordinate must call this function.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Universal log-scale height mapping  (THE SINGLE SOURCE OF TRUTH)
# ---------------------------------------------------------------------------

def log_y(raw_y):
    """
    Y_render = log(1 + |f(X,Z)|)

    Compresses unbounded surfaces to a finite, visually pleasing height range.
    Uses np.log1p for numerical stability near zero (log1p(0) == 0 exactly).
    Safe for arrays and scalars alike.
    """
    return np.log1p(np.abs(raw_y))


# ---------------------------------------------------------------------------
# Individual loss functions and their gradients
# ---------------------------------------------------------------------------

def _himmelblau(x, z):
    return (x**2 + z - 11)**2 + (x + z**2 - 7)**2

def _himmelblau_grad(x, z):
    dfdx = 4*x*(x**2 + z - 11) + 2*(x + z**2 - 7)
    dfdz = 2*(x**2 + z - 11) + 4*z*(x + z**2 - 7)
    return dfdx, dfdz


def _rosenbrock(x, z):
    return (1 - x)**2 + 100*(z - x**2)**2

def _rosenbrock_grad(x, z):
    dfdx = -2*(1 - x) - 400*x*(z - x**2)
    dfdz =  200*(z - x**2)
    return dfdx, dfdz


def _booth(x, z):
    return (x + 2*z - 7)**2 + (2*x + z - 5)**2

def _booth_grad(x, z):
    dfdx = 2*(x + 2*z - 7) + 4*(2*x + z - 5)
    dfdz = 4*(x + 2*z - 7) + 2*(2*x + z - 5)
    return dfdx, dfdz


def _quadratic(x, z):
    return x**2 + z**2

def _quadratic_grad(x, z):
    return 2*x, 2*z


# ---------------------------------------------------------------------------
# Function registry
# ---------------------------------------------------------------------------

FUNCTIONS = {
    "Himmelblau": {
        "name":       "Himmelblau",
        "fn":         _himmelblau,
        "grad_fn":    _himmelblau_grad,
        "x_range":    (-4.0, 4.0),
        "z_range":    (-4.0, 4.0),
        "resolution": 80,
    },
    "Rosenbrock": {
        "name":       "Rosenbrock",
        "fn":         _rosenbrock,
        "grad_fn":    _rosenbrock_grad,
        "x_range":    (-2.0, 2.0),
        "z_range":    (-0.5, 3.0),
        "resolution": 80,
    },
    "Booth": {
        "name":       "Booth",
        "fn":         _booth,
        "grad_fn":    _booth_grad,
        "x_range":    (-5.0, 5.0),
        "z_range":    (-5.0, 5.0),
        "resolution": 80,
    },
    "Quadratic": {
        "name":       "Quadratic",
        "fn":         _quadratic,
        "grad_fn":    _quadratic_grad,
        "x_range":    (-3.0, 3.0),
        "z_range":    (-3.0, 3.0),
        "resolution": 80,
    },
}

FUNCTION_NAMES = list(FUNCTIONS.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_y_range(fn, x_range, z_range, resolution=40):
    """
    Sample the function on a coarse grid.
    Returns (y_raw_min, y_raw_max) — the RAW (unscaled) function value range.
    """
    xs = np.linspace(x_range[0], x_range[1], resolution)
    zs = np.linspace(z_range[0], z_range[1], resolution)
    X, Z = np.meshgrid(xs, zs)
    Y = fn(X, Z)
    return float(np.nanmin(Y)), float(np.nanmax(Y))
