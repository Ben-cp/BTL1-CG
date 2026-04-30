"""
optimizer.py — Optimisation algorithms for SGD Visualiser.

Coordinate convention
---------------------
  Position state : (x, z)  — horizontal plane
  Height         : y = fn(x, z)  — computed on demand
  3-D point      : (x, fn(x,z), z)

All optimizers share a common base class `Optimizer`.
Concrete subclasses implement the `_update(fn_config)` method.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class Optimizer:
    """
    Abstract base for all gradient-descent variants.

    Subclasses must implement `_update(fn_config)` which performs one
    parameter update and returns the new (x, z) position.

    Parameters
    ----------
    x0, z0          : starting horizontal position
    learning_rate   : step-size η
    fn_config       : dict from functions.FUNCTIONS (holds fn and grad_fn)
    max_steps       : hard stop threshold (checked by `converged()`)
    """

    def __init__(self, x0: float, z0: float,
                 learning_rate: float,
                 fn_config: dict,
                 max_steps: int = 2000):
        self.lr         = float(learning_rate)
        self.fn_config  = fn_config
        self.max_steps  = int(max_steps)

        self._x0 = float(x0)
        self._z0 = float(z0)
        self.x   = self._x0
        self.z   = self._z0
        self.n_steps = 0

        # History stores (x, y, z) triples for trajectory rendering
        y0 = float(fn_config["fn"](self.x, self.z))
        self.history: list[tuple[float, float, float]] = [(self.x, y0, self.z)]

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    # Clamping bounds: 2× the display range keeps the optimizer from escaping
    # to ±infinity when the learning rate is too large.
    def _clamp(self, x, z):
        xlo, xhi = self.fn_config["x_range"]
        zlo, zhi = self.fn_config["z_range"]
        margin = 2.0
        x = float(np.clip(x, xlo * margin, xhi * margin))
        z = float(np.clip(z, zlo * margin, zhi * margin))
        return x, z

    def step(self):
        """Advance one iteration. Returns new (x, y, z) 3-D position."""
        x_new, z_new = self._update()
        # Guard against NaN / Inf from exploding gradients
        if not (np.isfinite(x_new) and np.isfinite(z_new)):
            x_new, z_new = self.x, self.z   # freeze in place
        self.x, self.z = self._clamp(x_new, z_new)
        try:
            y_new = float(self.fn_config["fn"](self.x, self.z))
        except (OverflowError, ValueError):
            y_new = 0.0
        if not np.isfinite(y_new):
            y_new = 0.0
        self.n_steps += 1
        self.history.append((self.x, y_new, self.z))
        return self.x, y_new, self.z

    def current_position(self):
        """Return current (x, y, z) without advancing."""
        try:
            y = float(self.fn_config["fn"](self.x, self.z))
        except (OverflowError, ValueError):
            y = 0.0
        if not np.isfinite(y):
            y = 0.0
        return self.x, y, self.z

    def converged(self) -> bool:
        """True when max_steps exceeded, values are non-finite, or gradient ≈ 0."""
        if self.n_steps >= self.max_steps:
            return True
        if not (np.isfinite(self.x) and np.isfinite(self.z)):
            return True   # diverged — treat as done
        try:
            gx, gz = self.fn_config["grad_fn"](self.x, self.z)
            norm = float(np.hypot(gx, gz))
        except (OverflowError, ValueError):
            return True
        if not np.isfinite(norm):
            return True
        return norm < 1e-7

    def reset(self, x0=None, z0=None, fn_config=None, max_steps=None):
        """
        Reset to a new or the original starting position.
        Optionally update fn_config and max_steps.
        """
        if fn_config is not None:
            self.fn_config = fn_config
        if max_steps is not None:
            self.max_steps = int(max_steps)
        self._x0 = float(x0) if x0 is not None else self._x0
        self._z0 = float(z0) if z0 is not None else self._z0

        self.x = self._x0
        self.z = self._z0
        self.n_steps = 0
        self._reset_state()

        try:
            y0 = float(self.fn_config["fn"](self.x, self.z))
        except (OverflowError, ValueError):
            y0 = 0.0
        if not np.isfinite(y0):
            y0 = 0.0
        self.history = [(self.x, y0, self.z)]

    def path_as_array(self) -> np.ndarray:
        """Return path as (N, 3) float32 array of (x, y, z) rows."""
        return np.array(self.history, dtype=np.float32)

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def _update(self):
        """Perform one update step. Return new (x, z)."""
        raise NotImplementedError

    def _reset_state(self):
        """Reset any algorithm-specific state (momentum buffers, etc.)."""
        pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _grad(self, x=None, z=None):
        """Compute gradient at (x, z), defaulting to current position."""
        if x is None:
            x = self.x
        if z is None:
            z = self.z
        try:
            gx, gz = self.fn_config["grad_fn"](float(x), float(z))
            gx, gz = float(gx), float(gz)
        except (OverflowError, ValueError):
            return 0.0, 0.0
        if not (np.isfinite(gx) and np.isfinite(gz)):
            return 0.0, 0.0
        return gx, gz


# ---------------------------------------------------------------------------
# Concrete optimizers
# ---------------------------------------------------------------------------

class BatchGD(Optimizer):
    """
    Full-batch Gradient Descent (deterministic).

    Update rule:
        x ← x − η · ∂f/∂x
        z ← z − η · ∂f/∂z
    """
    COLOR = (1.0, 0.2, 0.2)   # Red
    LABEL = "Batch GD"

    def _update(self):
        gx, gz = self._grad()
        return self.x - self.lr * gx, self.z - self.lr * gz


class SGD(Optimizer):
    """
    Stochastic GD with Gaussian noise (simulates single-sample stochasticity).

    Update rule:
        ε ~ N(0, noise_scale)
        x ← x − η · (∂f/∂x + εx)
        z ← z − η · (∂f/∂z + εz)
    """
    COLOR = (0.2, 0.9, 0.2)   # Green
    LABEL = "SGD"

    def __init__(self, *args, noise_scale: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.noise_scale = float(noise_scale)

    def _update(self):
        gx, gz  = self._grad()
        noise_x = np.random.normal(0.0, self.noise_scale)
        noise_z = np.random.normal(0.0, self.noise_scale)
        return (self.x - self.lr * (gx + noise_x),
                self.z - self.lr * (gz + noise_z))


class MiniBatchSGD(Optimizer):
    """
    Mini-batch SGD.

    Simulates a mini-batch of size N by drawing N independent Gaussian
    noise perturbations, adding each to the true gradient (proxy for
    N noisy single-sample gradients), averaging, then stepping.

    Update rule:
        For i = 1..batch_size:
            gx_i = ∂f/∂x + N(0, noise_scale)
            gz_i = ∂f/∂z + N(0, noise_scale)
        x ← x − η · mean(gx_i)
        z ← z − η · mean(gz_i)
    """
    COLOR = (0.2, 0.4, 1.0)   # Blue
    LABEL = "Mini-Batch SGD"

    def __init__(self, *args, batch_size: int = 8,
                 noise_scale: float = 0.3, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size  = max(1, int(batch_size))
        self.noise_scale = float(noise_scale)

    def _update(self):
        gx, gz = self._grad()
        # N noisy gradient estimates — average of (true_grad + noise_i)
        noise_x = np.random.normal(0.0, self.noise_scale, self.batch_size)
        noise_z = np.random.normal(0.0, self.noise_scale, self.batch_size)
        avg_gx  = gx + float(noise_x.mean())
        avg_gz  = gz + float(noise_z.mean())
        return self.x - self.lr * avg_gx, self.z - self.lr * avg_gz


class MomentumGD(Optimizer):
    """
    Gradient Descent with classical momentum.

    Update rule:
        v ← μ·v − η·∇f
        θ ← θ + v
    """
    COLOR = (0.7, 0.2, 0.9)   # Purple
    LABEL = "Momentum"

    def __init__(self, *args, momentum: float = 0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.momentum = float(momentum)
        self.vx = 0.0
        self.vz = 0.0

    def _reset_state(self):
        self.vx = 0.0
        self.vz = 0.0

    def _update(self):
        gx, gz   = self._grad()
        self.vx  = self.momentum * self.vx - self.lr * gx
        self.vz  = self.momentum * self.vz - self.lr * gz
        return self.x + self.vx, self.z + self.vz


class NesterovGD(Optimizer):
    """
    Nesterov Accelerated Gradient (NAG).

    Update rule:
        θ_ahead = θ + μ·v          (look-ahead position)
        v ← μ·v − η·∇f(θ_ahead)
        θ ← θ + v
    """
    COLOR = (1.0, 0.6, 0.0)   # Orange
    LABEL = "Nesterov"

    def __init__(self, *args, momentum: float = 0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.momentum = float(momentum)
        self.vx = 0.0
        self.vz = 0.0

    def _reset_state(self):
        self.vx = 0.0
        self.vz = 0.0

    def _update(self):
        # Look ahead
        x_ahead = self.x + self.momentum * self.vx
        z_ahead = self.z + self.momentum * self.vz
        gx, gz  = self._grad(x_ahead, z_ahead)
        self.vx = self.momentum * self.vx - self.lr * gx
        self.vz = self.momentum * self.vz - self.lr * gz
        return self.x + self.vx, self.z + self.vz


class Adam(Optimizer):
    """
    Adaptive Moment Estimation (Adam).

    Update rule (bias-corrected):
        m ← β1·m + (1-β1)·g
        v ← β2·v + (1-β2)·g²
        m̂ = m / (1 - β1^t)
        v̂ = v / (1 - β2^t)
        θ ← θ − η · m̂ / (√v̂ + ε)
    """
    COLOR = (1.0, 0.9, 0.1)   # Yellow
    LABEL = "Adam"

    def __init__(self, *args,
                 beta1: float = 0.9,
                 beta2: float = 0.999,
                 epsilon: float = 1e-8,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.beta1   = float(beta1)
        self.beta2   = float(beta2)
        self.epsilon = float(epsilon)
        self.mx = 0.0;  self.mz = 0.0   # 1st moment
        self.vx = 0.0;  self.vz = 0.0   # 2nd moment
        self._t = 0                       # time step

    def _reset_state(self):
        self.mx = self.mz = 0.0
        self.vx = self.vz = 0.0
        self._t = 0

    def _update(self):
        gx, gz   = self._grad()
        self._t += 1
        t        = self._t

        self.mx  = self.beta1 * self.mx + (1.0 - self.beta1) * gx
        self.mz  = self.beta1 * self.mz + (1.0 - self.beta1) * gz
        self.vx  = self.beta2 * self.vx + (1.0 - self.beta2) * gx**2
        self.vz  = self.beta2 * self.vz + (1.0 - self.beta2) * gz**2

        m_hat_x  = self.mx / (1.0 - self.beta1**t)
        m_hat_z  = self.mz / (1.0 - self.beta1**t)
        v_hat_x  = self.vx / (1.0 - self.beta2**t)
        v_hat_z  = self.vz / (1.0 - self.beta2**t)

        new_x = self.x - self.lr * m_hat_x / (np.sqrt(v_hat_x) + self.epsilon)
        new_z = self.z - self.lr * m_hat_z / (np.sqrt(v_hat_z) + self.epsilon)
        return new_x, new_z


# ---------------------------------------------------------------------------
# Registry — ordered list used by GUI checkboxes
# ---------------------------------------------------------------------------

OPTIMIZERS = [BatchGD, SGD, MiniBatchSGD, MomentumGD, NesterovGD, Adam]
