from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np

from .materials import RenderMode
from geometry.shapes2d import shape_library as shape2d_library
from geometry.shapes3d import shape_library as shape3d_library
from .scene import DEFAULT_SURFACE_EXPRESSION


class GuiResult:
    def __init__(self, wants_capture_mouse=False, wants_capture_keyboard=False):
        self.wants_capture_mouse = wants_capture_mouse
        self.wants_capture_keyboard = wants_capture_keyboard


class GuiController:
    TRANSLATE_STEP = 0.1
    ROTATE_STEP = 5.0
    SCALE_STEP = 0.1

    _SHAPE2D_NAMES = list(shape2d_library().keys())
    _SHAPE3D_NAMES = list(shape3d_library().keys())

    def __init__(self, win, lighting, viewer_state):
        self.win = win
        self.lighting = lighting
        self.viewer_state = viewer_state
        self.available_modes = [
            ('Flat', RenderMode.FLAT),
            ('Vertex Color', RenderMode.VERTEX_COLOR),
            ('Gouraud', RenderMode.GOURAUD),
            ('Phong', RenderMode.PHONG),
            ('Texture', RenderMode.TEXTURE),
            ('Lit Texture', RenderMode.LIT_TEXTURE),
        ]
        self.root = None
        self._built = False
        self._camera_var = None
        self._mode_var = None
        self._wire_var = None
        self._depth_var = None
        self._light_vars = []
        self._status_var = None
        self._mode_to_label = {mode: label for label, mode in self.available_modes}
        self._label_to_mode = {label: mode for label, mode in self.available_modes}

        self._add_cat_var: tk.StringVar | None = None
        self._add_shape_var: tk.StringVar | None = None
        self._add_shape_combo: ttk.Combobox | None = None
        self._add_expr_var: tk.StringVar | None = None
        self._add_expr_frame: tk.Frame | None = None

        self._pending_load_paths: list[str] = []
        self._delete_requested: bool = False
        self._toggle_visible_requested: bool = False
        self._pending_transform: dict | None = None
        self._pending_add_primitive: dict | None = None
        self._pending_texture_load: bool = False

        self._scene_listbox: tk.Listbox | None = None
        self._tx_vars: list[tk.StringVar] = []
        self._rx_vars: list[tk.StringVar] = []
        self._sx_vars: list[tk.StringVar] = []
        self._ctrl_press_handler = None
        self._ctrl_release_handler = None

        self._build()

    def _build(self):
        self.root = tk.Tk()
        self.root.title('BTL P1.1 - Scene Editor')
        self.root.resizable(True, True)
        self.root.configure(bg='#1e1e2e')
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)
        self.root.bind_all('<KeyPress-Control_L>', self._handle_ctrl_press)
        self.root.bind_all('<KeyPress-Control_R>', self._handle_ctrl_press)
        self.root.bind_all('<KeyRelease-Control_L>', self._handle_ctrl_release)
        self.root.bind_all('<KeyRelease-Control_R>', self._handle_ctrl_release)

        pad = dict(padx=8, pady=4)
        bg = '#1e1e2e'
        fg = '#cdd6f4'
        abg = '#313244'
        accent = '#89b4fa'
        accent2 = '#cba6f7'
        red = '#f38ba8'
        green = '#a6e3a1'

        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TLabel', background=bg, foreground=fg)
        style.configure('TFrame', background=bg)
        style.configure('TLabelframe', background=bg, foreground=accent)
        style.configure('TLabelframe.Label', background=bg, foreground=accent)
        style.configure('TCombobox', fieldbackground=abg, foreground=fg)

        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=1)

        left = ttk.Frame(outer)
        left.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 6))

        right = ttk.Frame(outer)
        right.grid(row=0, column=1, sticky=tk.NSEW)

        self._build_left(left, pad, bg, fg, abg, accent, green)
        self._build_right(right, pad, bg, fg, abg, accent, accent2, red, green)
        self._built = True

    def _build_left(self, frame, pad, bg, fg, abg, accent, green):
        row = 0

        ttk.Label(frame, text='Viewer').grid(row=row, column=0, sticky=tk.W, **pad)
        row += 1

        self._wire_var = tk.BooleanVar(value=self.viewer_state.wireframe)
        self._depth_var = tk.BooleanVar(value=self.viewer_state.show_depth)
        tk.Checkbutton(frame, text='Wireframe', variable=self._wire_var, command=self._sync_toggles,
                       bg=bg, fg=fg, selectcolor=abg, activebackground=bg, activeforeground=fg
                       ).grid(row=row, column=0, sticky=tk.W, **pad)
        tk.Checkbutton(frame, text='Show Depth', variable=self._depth_var, command=self._sync_toggles,
                       bg=bg, fg=fg, selectcolor=abg, activebackground=bg, activeforeground=fg
                       ).grid(row=row, column=1, sticky=tk.W, **pad)
        row += 1

        ttk.Label(frame, text='Camera').grid(row=row, column=0, sticky=tk.W, **pad)
        self._camera_var = tk.StringVar(value=self.viewer_state.active_camera)
        camera_combo = ttk.Combobox(frame, textvariable=self._camera_var, values=['orbit', 'free'],
                                    state='readonly', width=14)
        camera_combo.grid(row=row, column=1, sticky=tk.EW, **pad)
        camera_combo.bind('<<ComboboxSelected>>', self._on_camera_change)
        row += 1

        ttk.Label(frame, text='Render Mode').grid(row=row, column=0, sticky=tk.W, **pad)
        self._mode_var = tk.StringVar(value=self._mode_to_label[self.viewer_state.render_mode])
        mode_combo = ttk.Combobox(frame, textvariable=self._mode_var,
                                  values=[label for label, _ in self.available_modes],
                                  state='readonly', width=18)
        mode_combo.grid(row=row, column=1, sticky=tk.EW, **pad)
        mode_combo.bind('<<ComboboxSelected>>', self._on_mode_change)
        row += 1

        prim_frame = ttk.LabelFrame(frame, text='Create Primitive', padding=6)
        prim_frame.grid(row=row, column=0, columnspan=2, sticky=tk.EW, **pad)

        ttk.Label(prim_frame, text='Category').grid(row=0, column=0, sticky=tk.W, **pad)
        self._add_cat_var = tk.StringVar(value='2D Shape')
        cat_combo = ttk.Combobox(prim_frame, textvariable=self._add_cat_var,
                                 values=['2D Shape', '3D Primitive', 'Surface'],
                                 state='readonly', width=16)
        cat_combo.grid(row=0, column=1, sticky=tk.EW, **pad)
        cat_combo.bind('<<ComboboxSelected>>', self._on_category_change)

        ttk.Label(prim_frame, text='Shape').grid(row=1, column=0, sticky=tk.W, **pad)
        self._add_shape_var = tk.StringVar(value=self._SHAPE2D_NAMES[0] if self._SHAPE2D_NAMES else '')
        self._add_shape_combo = ttk.Combobox(prim_frame, textvariable=self._add_shape_var,
                                             values=self._SHAPE2D_NAMES, state='readonly', width=20)
        self._add_shape_combo.grid(row=1, column=1, sticky=tk.EW, **pad)

        self._add_expr_frame = tk.Frame(prim_frame, bg='#1e1e2e')
        self._add_expr_frame.grid(row=2, column=0, columnspan=2, sticky=tk.EW)
        ttk.Label(self._add_expr_frame, text='z =').grid(row=0, column=0, sticky=tk.W, padx=4)
        self._add_expr_var = tk.StringVar(value=DEFAULT_SURFACE_EXPRESSION)
        expr_entry = tk.Entry(self._add_expr_frame, textvariable=self._add_expr_var, width=26,
                              bg='#313244', fg='#cdd6f4', insertbackground='#cdd6f4', relief=tk.FLAT)
        expr_entry.grid(row=0, column=1, sticky=tk.EW, padx=4, pady=2)
        expr_entry.bind('<Return>', self._request_add_primitive)
        self._add_expr_frame.grid_remove()

        tk.Button(prim_frame, text='Create', command=self._request_add_primitive,
                  bg=green, fg='#11111b', activebackground='#94e2d5',
                  relief=tk.FLAT, pady=4, font=('Segoe UI', 9, 'bold')
                  ).grid(row=3, column=0, columnspan=2, sticky=tk.EW, padx=4, pady=(4, 2))
        row += 1

        lights_frame = ttk.LabelFrame(frame, text='Lights', padding=6)
        lights_frame.grid(row=row, column=0, columnspan=2, sticky=tk.EW, **pad)
        self._light_vars = []
        for i, light in enumerate(self.lighting.lights):
            var = tk.BooleanVar(value=light.enabled)
            self._light_vars.append(var)
            tk.Checkbutton(lights_frame, text=light.name, variable=var, command=self._sync_lights,
                           bg=bg, fg=fg, selectcolor=abg, activebackground=bg, activeforeground=fg
                           ).grid(row=i, column=0, sticky=tk.W, padx=4, pady=2)
        row += 1

        self._status_var = tk.StringVar(value='Ready')
        tk.Label(frame, textvariable=self._status_var, bg=bg, fg='#a6adc8',
                 justify=tk.LEFT, wraplength=280
                 ).grid(row=row, column=0, columnspan=2, sticky=tk.W, padx=8, pady=(8, 0))

    def _build_right(self, frame, pad, bg, fg, abg, accent, accent2, red, green):
        tree_lf = ttk.LabelFrame(frame, text='Scene Objects', padding=6)
        tree_lf.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        list_frame = tk.Frame(tree_lf, bg=abg)
        list_frame.pack(fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        self._scene_listbox = tk.Listbox(
            list_frame,
            bg=abg, fg=fg,
            selectbackground='#45475a', selectforeground='#cdd6f4',
            activestyle='none',
            highlightthickness=0,
            relief=tk.FLAT,
            yscrollcommand=scrollbar.set,
            width=32, height=14,
            font=('Consolas', 9),
        )
        scrollbar.config(command=self._scene_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._scene_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._scene_listbox.bind('<<ListboxSelect>>', self._on_listbox_select)

        btn_row1 = tk.Frame(tree_lf, bg='#1e1e2e')
        btn_row1.pack(fill=tk.X, pady=(6, 2))
        tk.Button(btn_row1, text='Load File(s)', command=self._on_add_objects,
                  bg='#89dceb', fg='#11111b', activebackground='#74c7ec',
                  relief=tk.FLAT, pady=4, font=('Segoe UI', 9, 'bold')
                  ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(btn_row1, text='Delete Selected', command=self._on_delete_selected,
                  bg=red, fg='#11111b', activebackground='#eba0ac',
                  relief=tk.FLAT, pady=4, font=('Segoe UI', 9, 'bold')
                  ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        btn_row2 = tk.Frame(tree_lf, bg='#1e1e2e')
        btn_row2.pack(fill=tk.X, pady=(0, 2))
        tk.Button(btn_row2, text='Toggle Visible', command=self._on_toggle_visible,
                  bg='#fab387', fg='#11111b', activebackground='#f9e2af',
                  relief=tk.FLAT, pady=4, font=('Segoe UI', 9, 'bold')
                  ).pack(fill=tk.X, padx=0)

        btn_row3 = tk.Frame(tree_lf, bg='#1e1e2e')
        btn_row3.pack(fill=tk.X, pady=(0, 2))
        tk.Button(btn_row3, text='Load Texture', command=self._on_load_texture,
                  bg='#94e2d5', fg='#11111b', activebackground='#89dceb',
                  relief=tk.FLAT, pady=4, font=('Segoe UI', 9, 'bold')
                  ).pack(fill=tk.X, padx=0)

        xform_lf = ttk.LabelFrame(frame, text='Transform Selected Object', padding=6)
        xform_lf.pack(fill=tk.X, padx=4, pady=4)

        headers = tk.Frame(xform_lf, bg='#1e1e2e')
        headers.pack(fill=tk.X)
        for col, txt in enumerate(['', 'X', 'Y', 'Z']):
            tk.Label(headers, text=txt, bg='#1e1e2e', fg=accent, width=8,
                     font=('Segoe UI', 9, 'bold')).grid(row=0, column=col, padx=2)

        self._tx_vars = [tk.StringVar(value='0.0') for _ in range(3)]
        self._build_transform_row(xform_lf, 'Move', self._tx_vars, 'T', accent)

        self._rx_vars = [tk.StringVar(value='0.0') for _ in range(3)]
        self._build_transform_row(xform_lf, 'Rotate', self._rx_vars, 'R', accent2)

        self._sx_vars = [tk.StringVar(value='1.0') for _ in range(3)]
        self._build_transform_row(xform_lf, 'Scale', self._sx_vars, 'S', '#a6e3a1')

        tk.Label(
            xform_lf,
            text='Move/Scale in units. Rotate in degrees.\nSelect an object in Scene Objects first.',
            bg='#1e1e2e', fg='#9399b2', justify=tk.LEFT, font=('Segoe UI', 8),
        ).pack(anchor=tk.W, padx=4, pady=(4, 0))

    def _build_transform_row(self, parent, label, str_vars, kind, color):
        row_frame = tk.Frame(parent, bg='#1e1e2e')
        row_frame.pack(fill=tk.X, pady=2)
        tk.Label(row_frame, text=label, bg='#1e1e2e', fg=color,
                 width=8, anchor=tk.W, font=('Segoe UI', 9)).grid(row=0, column=0, padx=2)
        for i, var in enumerate(str_vars):
            tk.Entry(row_frame, textvariable=var, width=7, bg='#313244', fg='#cdd6f4',
                     insertbackground='#cdd6f4', relief=tk.FLAT, font=('Consolas', 9)
                     ).grid(row=0, column=1 + i, padx=2)
        tk.Button(row_frame, text='Apply',
                  command=lambda k=kind, v=str_vars: self._apply_transform(k, v),
                  bg='#585b70', fg='#cdd6f4', activebackground='#6c7086',
                  relief=tk.FLAT, font=('Segoe UI', 8), padx=4
                  ).grid(row=0, column=4, padx=(4, 2))

    def bind_ctrl_handlers(self, on_press, on_release) -> None:
        self._ctrl_press_handler = on_press
        self._ctrl_release_handler = on_release

    def refresh_scene_tree(self, names: list[str], selected_index: int | None) -> None:
        if self._scene_listbox is None:
            return
        current = list(self._scene_listbox.get(0, tk.END))
        if current != names:
            self._scene_listbox.delete(0, tk.END)
            for n in names:
                self._scene_listbox.insert(tk.END, n)
        self._scene_listbox.selection_clear(0, tk.END)
        if selected_index is not None and 0 <= selected_index < len(names):
            self._scene_listbox.selection_set(selected_index)
            self._scene_listbox.see(selected_index)

    def update_transform_display(self, position, rotation, scaling) -> None:
        for i, var in enumerate(self._tx_vars):
            var.set(f'{float(position[i]):.3f}')
        for i, var in enumerate(self._rx_vars):
            var.set(f'{float(rotation[i]):.3f}')
        for i, var in enumerate(self._sx_vars):
            var.set(f'{float(scaling[i]):.3f}')

    def clear_transform_display(self) -> None:
        self.update_transform_display(np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32))

    def _on_category_change(self, _event=None):
        cat = self._add_cat_var.get() if self._add_cat_var else ''
        if cat == '2D Shape':
            names = self._SHAPE2D_NAMES
            self._add_expr_frame.grid_remove()
            if self._add_shape_combo:
                self._add_shape_combo.configure(state='readonly')
        elif cat == '3D Primitive':
            names = self._SHAPE3D_NAMES
            self._add_expr_frame.grid_remove()
            if self._add_shape_combo:
                self._add_shape_combo.configure(state='readonly')
        else:
            names = []
            self._add_expr_frame.grid()
            if self._add_shape_combo:
                self._add_shape_combo.configure(state='disabled')
        if self._add_shape_combo:
            self._add_shape_combo['values'] = names
        if self._add_shape_var:
            self._add_shape_var.set(names[0] if names else '')

    def _request_add_primitive(self, _event=None):
        cat = self._add_cat_var.get() if self._add_cat_var else ''
        if cat == 'Surface':
            expr = self._add_expr_var.get().strip() if self._add_expr_var else DEFAULT_SURFACE_EXPRESSION
            self._pending_add_primitive = {'category': 'surface', 'name': 'surface', 'expression': expr}
        elif cat == '2D Shape':
            name = self._add_shape_var.get() if self._add_shape_var else ''
            self._pending_add_primitive = {'category': '2d', 'name': name, 'expression': ''}
        else:
            name = self._add_shape_var.get() if self._add_shape_var else ''
            self._pending_add_primitive = {'category': '3d', 'name': name, 'expression': ''}

    def _on_listbox_select(self, _event=None):
        if self._scene_listbox is None:
            return
        sel = self._scene_listbox.curselection()
        if sel:
            self._pending_transform = {'action': 'select', 'index': int(sel[0])}
        else:
            self._pending_transform = {'action': 'select', 'index': None}

    def _on_add_objects(self):
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title='Select 3D model file(s)',
            filetypes=[
                ('3D Model files', '*.obj *.ply'),
                ('OBJ files', '*.obj'),
                ('PLY files', '*.ply'),
                ('All files', '*.*'),
            ],
        )
        if paths:
            self._pending_load_paths.extend(paths)

    def _on_delete_selected(self):
        self._delete_requested = True

    def _on_toggle_visible(self):
        self._toggle_visible_requested = True

    def _on_load_texture(self):
        self._pending_texture_load = True

    def _apply_transform(self, kind: str, str_vars: list[tk.StringVar]):
        try:
            values = np.array([float(v.get()) for v in str_vars], dtype=np.float32)
        except ValueError:
            self.set_status('Error: Invalid transform value - enter numbers only')
            return
        self._pending_transform = {'action': 'set', 'kind': kind, 'values': values}

    def _handle_ctrl_press(self, _event=None):
        if callable(self._ctrl_press_handler):
            self._ctrl_press_handler()

    def _handle_ctrl_release(self, _event=None):
        if callable(self._ctrl_release_handler):
            self._ctrl_release_handler()

    def _on_close(self):
        if self.root is not None:
            self.root.withdraw()

    def consume_load_requests(self) -> list[str]:
        paths = list(self._pending_load_paths)
        self._pending_load_paths.clear()
        return paths

    def consume_delete_request(self) -> bool:
        flag = self._delete_requested
        self._delete_requested = False
        return flag

    def consume_toggle_visible_request(self) -> bool:
        flag = self._toggle_visible_requested
        self._toggle_visible_requested = False
        return flag

    def consume_transform_request(self) -> dict | None:
        req = self._pending_transform
        self._pending_transform = None
        return req

    def consume_add_primitive_request(self) -> dict | None:
        req = self._pending_add_primitive
        self._pending_add_primitive = None
        return req

    def consume_texture_load_request(self) -> bool:
        flag = self._pending_texture_load
        self._pending_texture_load = False
        return flag

    def _sync_toggles(self):
        self.viewer_state.wireframe = bool(self._wire_var.get())
        self.viewer_state.show_depth = bool(self._depth_var.get())

    def _sync_lights(self):
        for light, var in zip(self.lighting.lights, self._light_vars):
            light.enabled = bool(var.get())

    def _on_camera_change(self, _event=None):
        self.viewer_state.active_camera = self._camera_var.get()

    def _on_mode_change(self, _event=None):
        self.viewer_state.render_mode = self._label_to_mode[self._mode_var.get()]

    def update(self):
        if self.root is None:
            return GuiResult()
        try:
            self._sync_toggles()
            self._sync_lights()
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.root = None
        return GuiResult()

    def begin_frame(self):
        return self.update()

    def set_status(self, text: str):
        if self._status_var is not None:
            self._status_var.set(text)

    def shutdown(self):
        if self.root is not None:
            try:
                self.root.destroy()
            except tk.TclError:
                pass
            self.root = None
