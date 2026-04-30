"""
gui.py — Tkinter control panel for the SGD Visualiser.

No separate thread is used. The Tkinter root is created before GLFW; inside
the OpenGL render loop, the caller must invoke `panel.update()` every frame
so Tkinter processes its event queue (equivalent to `root.update()`).

Usage
-----
    panel = ControlPanel(fn_names, opt_labels)
    panel.build()          # call once before the render loop
    # inside render loop:
    panel.update()         # pump Tkinter events
    state = panel.state    # read current GUI values
"""

import tkinter as tk
from tkinter import ttk
import dataclasses
from typing import Callable, Optional


@dataclasses.dataclass
class SimState:
    """
    Shared state read by the render loop each frame.
    All fields are plain Python values — no lock needed because
    Tkinter and the render loop run on the same thread.
    """
    # ---- Function / algorithm selection ----
    function_name:   str   = "Himmelblau"
    enabled:         dict  = dataclasses.field(
        default_factory=lambda: {
            "Batch GD":        True,
            "SGD":             True,
            "Mini-Batch SGD":  True,
            "Momentum":        True,
            "Nesterov":        True,
            "Adam":            True,
        })

    # ---- Hyper-parameters ----
    learning_rate:   float = 0.05
    momentum:        float = 0.9
    beta1:           float = 0.9
    beta2:           float = 0.999
    epsilon:         float = 1e-8
    noise_scale:     float = 0.1
    batch_size:      int   = 8
    max_steps:       int   = 1000
    sim_speed:       int   = 1          # optimizer steps per frame

    # ---- Control signals ----
    start_requested: bool  = False
    stop_requested:  bool  = False
    reset_requested: bool  = False
    func_changed:    bool  = False      # True for exactly one frame when fn changes


class ControlPanel:
    """
    Tkinter control panel window.
    Call `build()` once to create all widgets,
    then `update()` every frame inside the OpenGL loop.
    """

    def __init__(self, fn_names: list[str], opt_labels: list[str]):
        self._fn_names   = fn_names
        self._opt_labels = opt_labels
        self.state       = SimState()

        # Callbacks for immediate notification (optional)
        self.on_start:  Optional[Callable] = None
        self.on_stop:   Optional[Callable] = None
        self.on_reset:  Optional[Callable] = None

        self.root: Optional[tk.Tk] = None
        self._built = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self):
        """Create the Tkinter window and all widgets."""
        self.root = tk.Tk()
        self.root.title("SGD Visualiser — Controls")
        self.root.resizable(False, False)
        self.root.configure(bg="#1e1e2e")

        self._build_ui()
        self._built = True

    def update(self):
        """Pump Tkinter events — call every frame from the OpenGL loop."""
        if self._built and self.root:
            try:
                self.root.update()
            except tk.TclError:
                pass   # window closed

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = self.root
        PAD  = dict(padx=8, pady=4)
        BG   = "#1e1e2e"
        FG   = "#cdd6f4"
        ABG  = "#313244"   # accent bg
        BTN  = "#89b4fa"   # button colour

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TLabel",       background=BG,  foreground=FG)
        style.configure("TFrame",       background=BG)
        style.configure("TLabelframe",  background=BG,  foreground=BTN)
        style.configure("TLabelframe.Label", background=BG, foreground=BTN)
        style.configure("TCheckbutton", background=BG,  foreground=FG)
        style.configure("TCombobox",    fieldbackground=ABG, foreground=FG)

        frame = ttk.Frame(root, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        # ------ Function selector ------
        ttk.Label(frame, text="Loss Function").grid(
            row=0, column=0, sticky=tk.W, **PAD)
        self._fn_var = tk.StringVar(value=self.state.function_name)
        fn_cb = ttk.Combobox(frame, textvariable=self._fn_var,
                              values=self._fn_names, state="readonly", width=15)
        fn_cb.grid(row=0, column=1, sticky=tk.EW, **PAD)
        fn_cb.bind("<<ComboboxSelected>>", self._on_fn_change)

        # ------ Algorithms checkboxes ------
        alg_frame = ttk.LabelFrame(frame, text="Algorithms", padding=5)
        alg_frame.grid(row=1, column=0, columnspan=2, sticky=tk.EW, **PAD)

        COLORS = {
            "Batch GD":       "#ff5555",   # red
            "SGD":            "#50fa7b",   # green
            "Mini-Batch SGD": "#6272a4",   # blue-ish
            "Momentum":       "#bd93f9",   # purple
            "Nesterov":       "#ffb86c",   # orange
            "Adam":           "#f1fa8c",   # yellow
        }

        self._alg_vars = {}
        for i, label in enumerate(self._opt_labels):
            var = tk.BooleanVar(value=self.state.enabled.get(label, True))
            self._alg_vars[label] = var
            cb_color = COLORS.get(label, FG)
            cb = tk.Checkbutton(
                alg_frame, text=label, variable=var,
                bg=BG, fg=cb_color, selectcolor=ABG,
                activebackground=BG, activeforeground=cb_color,
                command=self._sync_enabled)
            cb.grid(row=i // 2, column=i % 2, sticky=tk.W, padx=4, pady=2)

        # ------ Sliders ------
        sliders_frame = ttk.LabelFrame(frame, text="Hyperparameters", padding=5)
        sliders_frame.grid(row=2, column=0, columnspan=2, sticky=tk.EW, **PAD)

        self._sliders = {}
        slider_defs = [
            ("Learning Rate",   "learning_rate",  0.001, 0.02,   0.002,  "float",   3),
            ("Momentum μ",      "momentum",       0.0,   0.99,  0.9,   "float",   4),
            ("Adam β₁",         "beta1",          0.5,   0.999, 0.9,   "float",   4),
            ("Adam β₂",         "beta2",          0.9,   0.9999,0.999, "float",   4),
            ("Noise Scale",     "noise_scale",    0.0,   1.0,   0.1,   "float",   3),
            ("Batch Size",      "batch_size",     1,     64,    8,     "int",     0),
            ("Max Steps",       "max_steps",      100,   5000,  1000,  "int",     0),
            ("Anim Speed (V)",   "sim_speed",      1,     100,   20,    "int",     0),
        ]

        for row_i, (label, attr, lo, hi, default, kind, digits) in enumerate(slider_defs):
            ttk.Label(sliders_frame, text=label).grid(
                row=row_i, column=0, sticky=tk.W, padx=4, pady=2)

            val_var = tk.StringVar(value=f"{default:.{digits}f}" if kind == "float"
                                   else str(int(default)))

            scale = tk.Scale(
                sliders_frame,
                from_=lo, to=hi,
                resolution=(0.001 if kind == "float" else 1),
                orient=tk.HORIZONTAL,
                showvalue=False,
                length=160,
                bg=BG, fg=FG, troughcolor=ABG, highlightthickness=0,
                command=lambda v, a=attr, k=kind, d=digits, vv=val_var:
                    self._on_slider(v, a, k, d, vv))
            scale.set(default)
            scale.grid(row=row_i, column=1, sticky=tk.EW, padx=4, pady=2)

            ttk.Label(sliders_frame, textvariable=val_var, width=8).grid(
                row=row_i, column=2, sticky=tk.W, padx=2)
            self._sliders[attr] = scale

        # ------ Buttons ------
        btn_frame = ttk.Frame(frame, padding=5)
        btn_frame.grid(row=3, column=0, columnspan=2, **PAD)

        def _btn(text, cmd, bg_color):
            return tk.Button(btn_frame, text=text, command=cmd,
                             bg=bg_color, fg="#1e1e2e",
                             activebackground=bg_color,
                             font=("Helvetica", 10, "bold"),
                             relief=tk.FLAT, padx=12, pady=6)

        btn_start = _btn("▶  Start",   self._on_start,  "#50fa7b")
        btn_stop  = _btn("⏸  Stop",    self._on_stop,   "#ffb86c")
        btn_reset = _btn("↺  Reset",   self._on_reset,  "#ff5555")

        btn_start.pack(side=tk.LEFT, padx=6)
        btn_stop .pack(side=tk.LEFT, padx=6)
        btn_reset.pack(side=tk.LEFT, padx=6)

        # ------ Status hint ------
        self._status_var = tk.StringVar(value="Click on the viewport to set start position")
        status_lbl = tk.Label(frame, textvariable=self._status_var,
                              bg=BG, fg="#a6adc8", font=("Helvetica", 9, "italic"),
                              wraplength=280)
        status_lbl.grid(row=4, column=0, columnspan=2, pady=(6, 0))

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_fn_change(self, _event=None):
        self.state.function_name = self._fn_var.get()
        self.state.func_changed  = True

    def _on_slider(self, value, attr, kind, digits, val_var):
        v = float(value)
        if kind == "int":
            v = int(round(v))
            val_var.set(str(v))
        else:
            val_var.set(f"{v:.{digits}f}")
        setattr(self.state, attr, v)

    def _sync_enabled(self):
        for label, var in self._alg_vars.items():
            self.state.enabled[label] = var.get()

    def _on_start(self):
        self.state.start_requested = True
        self._status_var.set("Running simulation…")
        if self.on_start:
            self.on_start()

    def _on_stop(self):
        self.state.stop_requested = True
        self._status_var.set("Stopped. Press Start to continue.")
        if self.on_stop:
            self.on_stop()

    def _on_reset(self):
        self.state.reset_requested = True
        self._status_var.set("Click on the viewport to set start position")
        if self.on_reset:
            self.on_reset()

    def set_status(self, text: str):
        if self._built:
            self._status_var.set(text)

    # ------------------------------------------------------------------
    # Consume one-shot signals (call after processing them)
    # ------------------------------------------------------------------

    def clear_start(self):
        self.state.start_requested = False

    def clear_stop(self):
        self.state.stop_requested = False

    def clear_reset(self):
        self.state.reset_requested = False

    def clear_func_changed(self):
        self.state.func_changed = False
