import tkinter as tk
from tkinter import ttk
from tkinter import font as tkfont
import platform
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.lines import Line2D

# --- Configurações das Funções Objetivo ---
class ObjectiveFunction:
    def __init__(self, name, formula_str, func, grad, hess, bounds, dimension=2, plot_mode=None):
        self.name = name
        self.formula_str = formula_str
        self.func = func
        self.grad = grad
        self.hess = hess
        self.bounds = bounds
        self.dimension = dimension
        self.plot_mode = plot_mode or ("curve" if dimension == 1 else "contour")

def func_symmetric(x, y):
    return x**2 + y**2

def grad_symmetric(x, y):
    return np.array([2*x, 2*y])

def hess_symmetric(x, y):
    return np.array([[2.0, 0.0], [0.0, 2.0]])

def func_elongated(x, y):
    return 0.5 * x**2 + 10 * y**2

def grad_elongated(x, y):
    return np.array([1.0*x, 20*y])

def hess_elongated(x, y):
    return np.array([[1.0, 0.0], [0.0, 20.0]])

def func_matyas(x, y):
    # Função de Matyas: mínimo global único em (0,0), prato largo
    return 0.26 * (x**2 + y**2) - 0.48 * x * y

def grad_matyas(x, y):
    dx = 0.52 * x - 0.48 * y
    dy = 0.52 * y - 0.48 * x
    return np.array([dx, dy])

def hess_matyas(x, y):
    return np.array([[0.52, -0.48], [-0.48, 0.52]])

def func_himmelblau(x, y):
    # 4 mínimos locais
    return (x**2 + y - 11)**2 + (x + y**2 - 7)**2

def grad_himmelblau(x, y):
    dx = 2 * (x**2 + y - 11) * (2*x) + 2 * (x + y**2 - 7)
    dy = 2 * (x**2 + y - 11) + 2 * (x + y**2 - 7) * (2*y)
    return np.array([dx, dy])

def hess_himmelblau(x, y):
    dxx = 12 * x**2 + 4 * y - 42
    dxy = 4 * x + 4 * y
    dyy = 4 * x + 12 * y**2 - 26
    return np.array([[dxx, dxy], [dxy, dyy]])

def func_rosenbrock(x, y):
    return (1 - x)**2 + 100 * (y - x**2)**2

def grad_rosenbrock(x, y):
    dx = 2 * (x - 1) - 400 * x * (y - x**2)
    dy = 200 * (y - x**2)
    return np.array([dx, dy])

def hess_rosenbrock(x, y):
    dxx = 1200 * x**2 - 400 * y + 2
    dxy = -400 * x
    dyy = 200.0
    return np.array([[dxx, dxy], [dxy, dyy]])

def func_rastrigin_1d(x, _y=None):
    return 10 + x**2 - 10 * np.cos(2 * np.pi * x)

def grad_rastrigin_1d(x, _y=None):
    return np.array([2 * x + 20 * np.pi * np.sin(2 * np.pi * x)])

def hess_rastrigin_1d(x, _y=None):
    return np.array([[2 + 40 * (np.pi ** 2) * np.cos(2 * np.pi * x)]])

# Lista de funções disponíveis
FUNCTIONS = {
    "Quadrática Simétrica": ObjectiveFunction(
        "Quadrática Simétrica", 
        "f(x,y) = x² + y²", 
        func_symmetric, grad_symmetric, hess_symmetric, (-5, 5, -5, 5)
    ),
    "Quadrática Alongada (Zig-Zag)": ObjectiveFunction(
        "Quadrática Alongada", 
        "f(x,y) = 0.5x² + 10y²", 
        func_elongated, grad_elongated, hess_elongated, (-6, 6, -6, 6) # Ajustado para limites quadrados
    ),
    "Matyas (Único Mínimo)": ObjectiveFunction(
        "Matyas", 
        "f(x,y) = 0.26(x²+y²) - 0.48xy", 
        func_matyas, grad_matyas, hess_matyas, (-10, 10, -10, 10)
    ),
    "Himmelblau (4 Mínimos)": ObjectiveFunction(
        "Himmelblau", 
        "f(x,y) = (x²+y-11)² + (x+y²-7)²", 
        func_himmelblau, grad_himmelblau, hess_himmelblau, (-6, 6, -6, 6)
    ),
    "Rosenbrock (Vale Curvo)": ObjectiveFunction(
        "Rosenbrock",
        "f(x,y) = (1-x)² + 100(y-x²)²",
        func_rosenbrock, grad_rosenbrock, hess_rosenbrock, (-2, 2, -1, 3)
    ),
    "Rastrigin 1D (Multimodal)": ObjectiveFunction(
        "Rastrigin 1D",
        "f(x) = 10 + x² - 10cos(2πx)",
        func_rastrigin_1d, grad_rastrigin_1d, hess_rastrigin_1d, (-5.12, 5.12),
        dimension=1,
        plot_mode="curve"
    )
}

class GradientDescentLab:
    def __init__(self, root):
        self.root = root
        self.root.title("Laboratório Virtual: Gradiente Descendente")
        self.platform_name = platform.system()
        self.ui_font_family = "Helvetica" if self.platform_name == "Darwin" else "Arial"
        self.ui_mono_family = "Menlo" if self.platform_name == "Darwin" else "Courier New"
        self.sidebar_bg = "#f0f0f0"
        self.panel_bg = "white"
        self.base_font_size = 16 if self.platform_name == "Darwin" else 10
        self.sidebar_width = 380 if self.platform_name == "Darwin" else 330
        self.control_padx = 12
        self.control_pady = 6

        geometry = self.get_initial_geometry()
        self.root.geometry(geometry)
        self.root.minsize(1220, 780)
        self.configure_ui_fonts(self.base_font_size)

        # Estado da Simulação
        self.current_func_name = "Quadrática Simétrica"
        self.running = False
        self.paused = False
        self.path_x = []
        self.path_y = []
        self.path_z = []
        self.iter_count = 0
        self.quiver_grad = None
        self.quiver_neg_grad = None
        self.scatter_point = None
        self.line_path = None
        self.timer_id = None
        self.dragging_start_point = False
        self.start_x = None
        self.start_y = None
        self.grad_vector_scale = 1.0
        self.safety_coord_multiplier = 200.0
        self.safety_step_multiplier = 120.0
        self.safety_grad_multiplier = 2_000_000.0
        self.adam_m = np.zeros(2, dtype=float)
        self.adam_v = np.zeros(2, dtype=float)
        self.adam_t = 0
        self.momentum_velocity = np.zeros(2, dtype=float)

        self.controls_canvas = None
        self.controls_container = None
        self.controls_window_id = None
        self.header_label = None
        self.speed_section = None
        self.initializing_ui = True

        # --- Layout Principal ---
        self.right_frame = tk.Frame(self.root, bg=self.sidebar_bg, width=self.sidebar_width)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        self.right_frame.pack_propagate(False)

        self.left_frame = tk.Frame(self.root, bg=self.panel_bg)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.center_frame = tk.Frame(self.root, bg=self.panel_bg)
        self.center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # --- Configuração dos Gráficos (Matplotlib) ---
        self.fig = plt.Figure(figsize=(6, 6), dpi=100)
        self.ax_main = self.fig.add_subplot(111)
        self.ax_main.set_aspect('equal', adjustable='box')

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.left_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('button_release_event', self.on_mouse_release)

        self.fig_cost = plt.Figure(figsize=(6, 8), dpi=100)
        self.ax_cost = self.fig_cost.add_subplot(111)
        self.ax_cost.set_title("Evolução do Custo")
        self.ax_cost.set_xlabel("Iterações")
        self.ax_cost.set_ylabel("Valor f(x,y)")
        self.ax_cost.grid(True, linestyle='--', alpha=0.5)

        self.canvas_cost = FigureCanvasTkAgg(self.fig_cost, master=self.center_frame)
        self.canvas_cost.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # --- Widgets do Painel Direito ---
        self.build_controls_panel()

        tk.Label(self.controls_container, text="Função Objetivo:", bg=self.sidebar_bg).pack(
            anchor="w", padx=self.control_padx, pady=(0, 2)
        )
        self.combo_func = ttk.Combobox(self.controls_container, values=list(FUNCTIONS.keys()), state="readonly")
        self.combo_func.current(0)
        self.combo_func.pack(fill=tk.X, padx=self.control_padx, pady=(0, 8))
        self.combo_func.bind("<<ComboboxSelected>>", self.update_function_plot)

        self.lbl_formula = tk.Label(
            self.controls_container,
            text="",
            font=(self.ui_mono_family, max(self.base_font_size - 1, 10)),
            bg="#e0e0e0",
            wraplength=self.sidebar_width - 80,
            justify=tk.LEFT,
            padx=8,
            pady=6
        )
        self.lbl_formula.pack(fill=tk.X, padx=self.control_padx, pady=(0, 8))

        self.scale_alpha, self.lbl_alpha_value, _ = self.create_labeled_scale(
            self.controls_container,
            "Taxa de Aprendizagem (alpha):",
            from_=0.001,
            to=1.0,
            resolution=0.001,
            initial=0.1,
            formatter=lambda value: f"{float(value):.3f}"
        )

        self.use_newton_var = tk.BooleanVar(value=False)
        self.check_newton = tk.Checkbutton(
            self.controls_container,
            text="Correção Hessiana (Newton)",
            variable=self.use_newton_var,
            command=self.on_newton_toggle,
            bg=self.sidebar_bg,
            anchor="w",
            justify=tk.LEFT
        )
        self.check_newton.pack(fill=tk.X, padx=self.control_padx, pady=(8, 2))

        self.use_adam_var = tk.BooleanVar(value=False)
        self.check_adam = tk.Checkbutton(
            self.controls_container,
            text="Método ADAM",
            variable=self.use_adam_var,
            command=self.on_adam_toggle,
            bg=self.sidebar_bg,
            anchor="w",
            justify=tk.LEFT
        )
        self.check_adam.pack(fill=tk.X, padx=self.control_padx, pady=(0, 2))

        self.use_momentum_var = tk.BooleanVar(value=False)
        self.check_momentum = tk.Checkbutton(
            self.controls_container,
            text="Gradiente com Momentum",
            variable=self.use_momentum_var,
            command=self.on_momentum_toggle,
            bg=self.sidebar_bg,
            anchor="w",
            justify=tk.LEFT
        )
        self.check_momentum.pack(fill=tk.X, padx=self.control_padx, pady=(0, 2))

        self.frame_adam_params = tk.Frame(self.controls_container, bg=self.sidebar_bg)
        self.scale_adam_beta1, self.lbl_adam_beta1_value, _ = self.create_labeled_scale(
            self.frame_adam_params,
            "ADAM β1 (momento):",
            from_=0.50,
            to=0.99,
            resolution=0.001,
            initial=0.90,
            command=self.on_adam_params_change,
            formatter=lambda value: f"{float(value):.3f}"
        )
        self.scale_adam_beta2, self.lbl_adam_beta2_value, _ = self.create_labeled_scale(
            self.frame_adam_params,
            "ADAM β2 (variância):",
            from_=0.9000,
            to=0.9999,
            resolution=0.0001,
            initial=0.9990,
            command=self.on_adam_params_change,
            formatter=lambda value: f"{float(value):.4f}"
        )

        self.frame_momentum_params = tk.Frame(self.controls_container, bg=self.sidebar_bg)
        self.scale_momentum_beta, self.lbl_momentum_beta_value, _ = self.create_labeled_scale(
            self.frame_momentum_params,
            "Momentum β:",
            from_=0.0,
            to=0.99,
            resolution=0.01,
            initial=0.90,
            command=self.on_momentum_params_change,
            formatter=lambda value: f"{float(value):.2f}"
        )

        self.scale_speed, self.lbl_speed_value, self.speed_section = self.create_labeled_scale(
            self.controls_container,
            "Velocidade (ms):",
            from_=1,
            to=1000,
            initial=100,
            formatter=lambda value: f"{int(float(value))}"
        )

        self.scale_max_iter, self.lbl_max_iter_value, _ = self.create_labeled_scale(
            self.controls_container,
            "Máximo de Iterações:",
            from_=10,
            to=1000,
            initial=100,
            formatter=lambda value: f"{int(float(value))}"
        )

        self.scale_contours, self.lbl_contours_value, _ = self.create_labeled_scale(
            self.controls_container,
            "Nº Curvas de Nível:",
            from_=5,
            to=100,
            initial=25,
            command=lambda _value: self.update_function_plot(),
            formatter=lambda value: f"{int(float(value))}"
        )

        self.scale_fontsize, self.lbl_fontsize_value, _ = self.create_labeled_scale(
            self.controls_container,
            "Tamanho da Fonte:",
            from_=9,
            to=24,
            initial=self.base_font_size,
            command=self.update_font_size,
            formatter=lambda value: f"{int(float(value))}"
        )

        self.btn_pause = tk.Button(
            self.controls_container,
            text="Pausar Animação",
            command=self.toggle_pause,
            bg="#dddddd",
            state="disabled",
            pady=6
        )
        self.btn_pause.pack(fill=tk.X, padx=self.control_padx, pady=(14, 10))

        self.frame_stats = tk.LabelFrame(
            self.controls_container,
            text="Estado Atual",
            bg=self.sidebar_bg,
            padx=8,
            pady=8
        )
        self.frame_stats.pack(fill=tk.X, padx=self.control_padx, pady=(0, 16))

        self.lbl_pos = tk.Label(self.frame_stats, text="Posição (x, y): -", bg=self.sidebar_bg, justify=tk.LEFT)
        self.lbl_pos.pack(anchor="w", pady=(0, 4))

        self.lbl_val = tk.Label(self.frame_stats, text="Valor f(x, y): -", bg=self.sidebar_bg, justify=tk.LEFT)
        self.lbl_val.pack(anchor="w", pady=(0, 4))

        self.lbl_grad = tk.Label(self.frame_stats, text="Gradiente: -", bg=self.sidebar_bg, justify=tk.LEFT)
        self.lbl_grad.pack(anchor="w", pady=(0, 4))

        self.lbl_iter = tk.Label(self.frame_stats, text="Iteração: 0", bg=self.sidebar_bg, justify=tk.LEFT)
        self.lbl_iter.pack(anchor="w", pady=(0, 4))

        self.lbl_status = tk.Label(
            self.frame_stats,
            text="Status: Pronto para selecionar o ponto inicial",
            bg=self.sidebar_bg,
            wraplength=self.sidebar_width - 100,
            justify=tk.LEFT
        )
        self.lbl_status.pack(anchor="w", pady=(6, 0))

        self.update_font_size(self.base_font_size)
        self.initializing_ui = False
        self.update_function_plot()

    def get_initial_geometry(self):
        screen_w = max(self.root.winfo_screenwidth(), 1280)
        screen_h = max(self.root.winfo_screenheight(), 800)
        width = min(max(int(screen_w * 0.9), 1280), 1800)
        height = min(max(int(screen_h * 0.86), 820), 1200)
        return f"{width}x{height}"

    def configure_ui_fonts(self, size):
        self.base_font_size = int(size)

        for name in (
            "TkDefaultFont",
            "TkTextFont",
            "TkMenuFont",
            "TkCaptionFont",
            "TkSmallCaptionFont",
            "TkIconFont",
            "TkTooltipFont",
        ):
            try:
                tkfont.nametofont(name).configure(family=self.ui_font_family, size=self.base_font_size)
            except tk.TclError:
                pass

        try:
            tkfont.nametofont("TkHeadingFont").configure(
                family=self.ui_font_family,
                size=self.base_font_size + 5,
                weight="bold"
            )
        except tk.TclError:
            pass

        try:
            tkfont.nametofont("TkFixedFont").configure(
                family=self.ui_mono_family,
                size=max(self.base_font_size - 1, 9)
            )
        except tk.TclError:
            pass

        style = ttk.Style(self.root)
        try:
            style.theme_use(style.theme_use())
        except tk.TclError:
            pass
        style.configure("TCombobox", font=(self.ui_font_family, self.base_font_size))
        style.configure("Vertical.TScrollbar", arrowsize=max(self.base_font_size + 4, 14))

    def build_controls_panel(self):
        self.header_label = tk.Label(
            self.right_frame,
            text="Controles & Monitoramento",
            font=(self.ui_font_family, self.base_font_size + 6, "bold"),
            bg=self.sidebar_bg
        )
        self.header_label.pack(fill=tk.X, padx=self.control_padx, pady=(14, 10))

        scroll_host = tk.Frame(self.right_frame, bg=self.sidebar_bg)
        scroll_host.pack(fill=tk.BOTH, expand=True)

        self.controls_canvas = tk.Canvas(
            scroll_host,
            bg=self.sidebar_bg,
            highlightthickness=0,
            borderwidth=0
        )
        scrollbar = ttk.Scrollbar(scroll_host, orient=tk.VERTICAL, command=self.controls_canvas.yview)
        self.controls_canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.controls_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.controls_container = tk.Frame(self.controls_canvas, bg=self.sidebar_bg)
        self.controls_window_id = self.controls_canvas.create_window(
            (0, 0),
            window=self.controls_container,
            anchor="nw"
        )

        self.controls_container.bind("<Configure>", self.on_controls_container_configure)
        self.controls_canvas.bind("<Configure>", self.on_controls_canvas_configure)

        for widget in (self.controls_canvas, self.controls_container):
            widget.bind("<MouseWheel>", self.on_mousewheel)
            widget.bind("<Button-4>", self.on_mousewheel)
            widget.bind("<Button-5>", self.on_mousewheel)

    def on_controls_container_configure(self, _event=None):
        if self.controls_canvas is None:
            return
        self.controls_canvas.configure(scrollregion=self.controls_canvas.bbox("all"))

    def on_controls_canvas_configure(self, event):
        if self.controls_canvas is None or self.controls_window_id is None:
            return
        self.controls_canvas.itemconfigure(self.controls_window_id, width=event.width)

    def on_mousewheel(self, event):
        if self.controls_canvas is None:
            return

        if getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        else:
            raw_delta = getattr(event, "delta", 0)
            if raw_delta == 0:
                return
            if self.platform_name == "Darwin":
                delta = -1 if raw_delta > 0 else 1
            else:
                delta = int(-raw_delta / 120)

        self.controls_canvas.yview_scroll(delta, "units")

    def create_labeled_scale(
        self,
        parent,
        label_text,
        *,
        from_,
        to,
        initial,
        resolution=1,
        command=None,
        formatter=None
    ):
        section = tk.Frame(parent, bg=self.sidebar_bg)
        section.pack(fill=tk.X, padx=self.control_padx, pady=(self.control_pady, 0))

        header = tk.Frame(section, bg=self.sidebar_bg)
        header.pack(fill=tk.X)

        tk.Label(header, text=label_text, bg=self.sidebar_bg).pack(side=tk.LEFT, anchor="w")
        value_label = tk.Label(header, text="", bg=self.sidebar_bg)
        value_label.pack(side=tk.RIGHT, anchor="e")

        def default_formatter(value):
            numeric = float(value)
            if abs(numeric - round(numeric)) < 1e-9:
                return f"{int(round(numeric))}"
            decimals = max(0, len(str(resolution).split(".")[-1])) if "." in str(resolution) else 0
            return f"{numeric:.{min(decimals, 4)}f}"

        value_formatter = formatter or default_formatter

        def on_change(value):
            value_label.config(text=value_formatter(value))
            if command is not None and not self.initializing_ui:
                command(value)

        scale = tk.Scale(
            section,
            from_=from_,
            to=to,
            resolution=resolution,
            orient=tk.HORIZONTAL,
            bg=self.sidebar_bg,
            showvalue=False,
            highlightthickness=0,
            command=on_change
        )
        scale.pack(fill=tk.X, pady=(2, 0))
        scale.set(initial)
        on_change(scale.get())
        return scale, value_label, section

    def toggle_pause(self):
        if not self.running and not self.paused:
            return # Nada para pausar se não estiver rodando
            
        self.paused = not self.paused
        if self.paused:
            self.btn_pause.config(text="Continuar Animação", bg="#aaffaa")
            self.set_status("Simulação pausada")
        else:
            self.btn_pause.config(text="Pausar Animação", bg="#dddddd")
            self.set_status("Simulação em execução")
            self.step_gradient_descent() # Retoma o loop

    def on_newton_toggle(self):
        if self.use_newton_var.get():
            if self.use_adam_var.get():
                self.use_adam_var.set(False)
                self.on_adam_toggle()
            if self.use_momentum_var.get():
                self.use_momentum_var.set(False)
                self.on_momentum_toggle()

        self.reset_optimizer_state()
        if self.start_x is None or self.start_y is None:
            return
        if self.running:
            return
        self.update_start_point(self.start_x, self.start_y)

    def on_adam_toggle(self):
        adam_active = self.use_adam_var.get()

        if adam_active:
            self.use_newton_var.set(False)
            self.use_momentum_var.set(False)
            self.check_newton.config(state="disabled")
            self.check_momentum.config(state="disabled")
            self.frame_adam_params.pack(fill=tk.X, padx=self.control_padx, pady=(0, 4), before=self.speed_section)
            self.frame_momentum_params.pack_forget()
        else:
            self.check_newton.config(state="normal")
            self.check_momentum.config(state="normal")
            self.frame_adam_params.pack_forget()

        self.reset_optimizer_state()

        if self.start_x is None or self.start_y is None:
            return
        if self.running:
            return
        self.update_start_point(self.start_x, self.start_y)

    def on_adam_params_change(self, _=None):
        self.reset_optimizer_state()
        if self.start_x is None or self.start_y is None:
            return
        if self.running:
            return
        if not self.use_adam_var.get():
            return
        self.update_start_point(self.start_x, self.start_y)

    def on_momentum_toggle(self):
        momentum_active = self.use_momentum_var.get()

        if momentum_active:
            self.use_newton_var.set(False)
            self.use_adam_var.set(False)
            self.check_newton.config(state="disabled")
            self.check_adam.config(state="disabled")
            self.frame_adam_params.pack_forget()
            self.frame_momentum_params.pack(fill=tk.X, padx=self.control_padx, pady=(0, 4), before=self.speed_section)
        else:
            self.check_newton.config(state="normal")
            self.check_adam.config(state="normal")
            self.frame_momentum_params.pack_forget()

        self.reset_optimizer_state()

        if self.start_x is None or self.start_y is None:
            return
        if self.running:
            return
        self.update_start_point(self.start_x, self.start_y)

    def on_momentum_params_change(self, _=None):
        self.reset_optimizer_state()
        if self.start_x is None or self.start_y is None:
            return
        if self.running:
            return
        if not self.use_momentum_var.get():
            return
        self.update_start_point(self.start_x, self.start_y)

    def update_font_size(self, val):
        size = int(float(val))
        self.configure_ui_fonts(size)

        if self.header_label is not None:
            self.header_label.config(font=(self.ui_font_family, size + 6, "bold"))

        if hasattr(self, "lbl_formula"):
            self.lbl_formula.config(
                font=(self.ui_mono_family, max(size - 1, 10)),
                wraplength=self.sidebar_width - 80
            )

        if hasattr(self, "frame_stats"):
            self.frame_stats.config(font=(self.ui_font_family, size + 1, "bold"))

        if hasattr(self, "lbl_status"):
            self.lbl_status.config(wraplength=self.sidebar_width - 100)

        if self.controls_canvas is not None:
            self.on_controls_container_configure()

    def set_status(self, message):
        self.lbl_status.config(text=f"Status: {message}")

    def get_descent_legend_label(self):
        if self.use_adam_var.get():
            return "Descida ADAM"
        if self.use_momentum_var.get():
            return "Descida com Momentum"
        if self.use_newton_var.get():
            return "Descida Newton (-H⁻¹g)"
        return "Descida (-g)"

    def get_current_function(self):
        return FUNCTIONS[self.current_func_name]

    def is_one_dimensional(self, func_data):
        return func_data.dimension == 1

    def get_cost_ylabel(self, func_data):
        return "Valor f(x)" if self.is_one_dimensional(func_data) else "Valor f(x,y)"

    def reset_cost_plot(self, func_data):
        self.ax_cost.clear()
        self.ax_cost.set_title("Evolução do Custo")
        self.ax_cost.set_xlabel("Iterações")
        self.ax_cost.set_ylabel(self.get_cost_ylabel(func_data))
        self.ax_cost.grid(True, linestyle='--', alpha=0.5)

    def update_descent_legend(self):
        func_data = self.get_current_function()
        current_legend = self.ax_main.get_legend()
        if self.is_one_dimensional(func_data):
            if current_legend:
                current_legend.remove()
            return

        descent_label = self.get_descent_legend_label()
        handles = [
            Line2D([], [], marker='o', color='black', linestyle='None', markersize=6, label='Ponto'),
            Line2D([], [], color='red', linewidth=2, label='Gradiente (+)'),
            Line2D([], [], color='blue', linewidth=2, label=descent_label),
        ]
        if current_legend:
            current_legend.remove()
        self.ax_main.legend(handles=handles, loc='upper right', fontsize='small')

    def update_status_labels(self, func_data, x, y, value, grad, grad_norm, iteration_text="Iteração: 0"):
        if self.is_one_dimensional(func_data):
            self.lbl_pos.config(text=f"Posição: x = {self.format_number(x, 3)}")
            self.lbl_val.config(text=f"Valor: {self.format_number(value, 4)}")
            self.lbl_grad.config(
                text=f"Grad: {self.format_number(grad[0], 4)} | |df/dx|={self.format_number(grad_norm, 4)}"
            )
        else:
            self.lbl_pos.config(text=f"Posição: ({self.format_number(x, 2)}, {self.format_number(y, 2)})")
            self.lbl_val.config(text=f"Valor: {self.format_number(value, 4)}")
            self.lbl_grad.config(
                text=f"Grad: ({self.format_number(grad[0], 2)}, {self.format_number(grad[1], 2)}) | ||g||={self.format_number(grad_norm, 2)}"
            )
        self.lbl_iter.config(text=iteration_text)

    def format_number(self, value, precision=2):
        if value is None or not np.isfinite(value):
            return "-"
        return f"{float(value):.{precision}f}"

    def reset_optimizer_state(self):
        dimension = self.get_current_function().dimension if self.current_func_name in FUNCTIONS else 2
        self.adam_m = np.zeros(dimension, dtype=float)
        self.adam_v = np.zeros(dimension, dtype=float)
        self.adam_t = 0
        self.momentum_velocity = np.zeros(dimension, dtype=float)

    def get_numeric_limits(self, func_bounds):
        if len(func_bounds) >= 4:
            span = max(func_bounds[1] - func_bounds[0], func_bounds[3] - func_bounds[2], 1.0)
        else:
            span = max(func_bounds[1] - func_bounds[0], 1.0)
        max_abs_coord = span * self.safety_coord_multiplier
        return {
            "max_abs_coord": max_abs_coord,
            "max_step_norm": span * self.safety_step_multiplier,
            "max_grad_norm": span * self.safety_grad_multiplier,
            "max_cost_abs": (max_abs_coord ** 4) * 10.0
        }

    def validate_point(self, x, y, limits):
        if not np.isfinite(x) or not np.isfinite(y):
            return False, "coordenada não finita detectada."
        if max(abs(x), abs(y)) > limits["max_abs_coord"]:
            return False, f"ponto divergiu além do limite de segurança ({limits['max_abs_coord']:.1f})."
        return True, ""

    def validate_cost(self, value, limits):
        if value is None or not np.isfinite(value):
            return False, "valor de custo não finito detectado."
        if abs(value) > limits["max_cost_abs"]:
            return False, "valor de custo excedeu o limite de segurança."
        return True, ""

    def safe_eval_value(self, func_data, x, y):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                if self.is_one_dimensional(func_data):
                    value = func_data.func(x)
                else:
                    value = func_data.func(x, y)
            value = float(value)
        except (FloatingPointError, OverflowError, ValueError, TypeError):
            label = "f(x)" if self.is_one_dimensional(func_data) else "f(x, y)"
            return None, f"falha numérica no cálculo de {label}."

        if not np.isfinite(value):
            label = "f(x)" if self.is_one_dimensional(func_data) else "f(x, y)"
            return None, f"{label} resultou em valor não finito."
        return value, ""

    def safe_eval_grad(self, func_data, x, y):
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                if self.is_one_dimensional(func_data):
                    grad = np.asarray(func_data.grad(x), dtype=float).reshape(-1)
                else:
                    grad = np.asarray(func_data.grad(x, y), dtype=float).reshape(-1)
        except (FloatingPointError, OverflowError, ValueError, TypeError):
            return None, "falha numérica no cálculo do gradiente."

        if grad.size < func_data.dimension:
            return None, "gradiente inválido retornado pela função."

        grad = grad[:func_data.dimension]
        if not np.all(np.isfinite(grad)):
            return None, "gradiente não finito detectado."

        return grad, ""

    def safe_eval_hessian(self, func_data, x, y):
        h = self.get_hessian_step(func_data)
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                if self.is_one_dimensional(func_data):
                    fx = func_data.func(x)
                    fx_plus = func_data.func(x + h)
                    fx_minus = func_data.func(x - h)
                    second = (fx_plus - (2.0 * fx) + fx_minus) / (h ** 2)
                    hess = np.array([[second]], dtype=float)
                else:
                    f00 = func_data.func(x, y)
                    f_x_plus = func_data.func(x + h, y)
                    f_x_minus = func_data.func(x - h, y)
                    f_y_plus = func_data.func(x, y + h)
                    f_y_minus = func_data.func(x, y - h)
                    f_pp = func_data.func(x + h, y + h)
                    f_pm = func_data.func(x + h, y - h)
                    f_mp = func_data.func(x - h, y + h)
                    f_mm = func_data.func(x - h, y - h)

                    dxx = (f_x_plus - (2.0 * f00) + f_x_minus) / (h ** 2)
                    dyy = (f_y_plus - (2.0 * f00) + f_y_minus) / (h ** 2)
                    dxy = (f_pp - f_pm - f_mp + f_mm) / (4.0 * (h ** 2))
                    hess = np.array([[dxx, dxy], [dxy, dyy]], dtype=float)
        except (FloatingPointError, OverflowError, ValueError, TypeError, AttributeError):
            return None, "falha numérica no cálculo da Hessiana."

        if hess.shape != (func_data.dimension, func_data.dimension):
            return None, "Hessiana inválida retornada pela função."

        if not np.all(np.isfinite(hess)):
            return None, "Hessiana não finita detectada."

        return hess, ""

    def get_hessian_step(self, func_data):
        bounds = func_data.bounds
        if self.is_one_dimensional(func_data):
            span = max(bounds[1] - bounds[0], 1.0)
        else:
            span = max(bounds[1] - bounds[0], bounds[3] - bounds[2], 1.0)
        return max(1e-5, span * 1e-4)

    def get_adam_hyperparams(self):
        beta1 = float(self.scale_adam_beta1.get())
        beta2 = float(self.scale_adam_beta2.get())
        epsilon = 1e-8

        if not (0.0 < beta1 < 1.0):
            return None, None, None, "parâmetro β1 do ADAM fora de (0, 1)."
        if not (0.0 < beta2 < 1.0):
            return None, None, None, "parâmetro β2 do ADAM fora de (0, 1)."

        return beta1, beta2, epsilon, ""

    def get_momentum_beta(self):
        beta = float(self.scale_momentum_beta.get())
        if not (0.0 <= beta < 1.0):
            return None, "parâmetro β do Momentum fora de [0, 1)."
        return beta, ""

    def compute_adam_direction(self, grad, beta1, beta2, epsilon, m_prev, v_prev, t_prev):
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            m_new = beta1 * m_prev + (1.0 - beta1) * grad
            v_new = beta2 * v_prev + (1.0 - beta2) * (grad ** 2)

        t_new = t_prev + 1
        bias_m = 1.0 - (beta1 ** t_new)
        bias_v = 1.0 - (beta2 ** t_new)
        if bias_m <= 1e-15 or bias_v <= 1e-15:
            return None, None, None, None, "correção de viés do ADAM inválida."

        with np.errstate(over='raise', invalid='raise', divide='raise'):
            m_hat = m_new / bias_m
            v_hat = v_new / bias_v
            v_hat = np.maximum(v_hat, 0.0)
            direction = m_hat / (np.sqrt(v_hat) + epsilon)

        if not np.all(np.isfinite(direction)):
            return None, None, None, None, "direção do ADAM não finita."

        return direction, m_new, v_new, t_new, ""

    def compute_momentum_direction(self, grad, beta, velocity_prev):
        grad = np.asarray(grad, dtype=float)
        velocity_prev = np.asarray(velocity_prev, dtype=float)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            velocity_new = beta * velocity_prev + (1.0 - beta) * grad

        if not np.all(np.isfinite(velocity_new)):
            return None, None, "direção com Momentum não finita."

        return velocity_new, velocity_new, ""

    def compute_descent_direction(
        self,
        func_data,
        x,
        y,
        grad,
        update_optimizer_state=False,
        use_adam_state_for_preview=False,
        use_momentum_state_for_preview=False
    ):
        direction = np.asarray(grad, dtype=float).reshape(-1)
        if direction.size < func_data.dimension:
            return None, "direção inválida calculada a partir do gradiente."
        direction = direction[:func_data.dimension]

        if self.use_momentum_var.get():
            beta, reason = self.get_momentum_beta()
            if reason:
                return None, reason

            base_velocity = np.zeros(func_data.dimension, dtype=float)
            if update_optimizer_state or use_momentum_state_for_preview:
                base_velocity = np.array(self.momentum_velocity, dtype=float, copy=True)

            try:
                direction, velocity_new, reason = self.compute_momentum_direction(direction, beta, base_velocity)
            except (FloatingPointError, OverflowError):
                return None, "falha numérica no cálculo da direção com Momentum."

            if reason:
                return None, reason

            if update_optimizer_state:
                self.momentum_velocity = velocity_new

            return direction, ""

        if self.use_adam_var.get():
            beta1, beta2, epsilon, reason = self.get_adam_hyperparams()
            if reason:
                return None, reason

            base_m = np.zeros(func_data.dimension, dtype=float)
            base_v = np.zeros(func_data.dimension, dtype=float)
            base_t = 0
            if update_optimizer_state or use_adam_state_for_preview:
                base_m = np.array(self.adam_m, dtype=float, copy=True)
                base_v = np.array(self.adam_v, dtype=float, copy=True)
                base_t = int(self.adam_t)

            try:
                direction, m_new, v_new, t_new, reason = self.compute_adam_direction(
                    direction, beta1, beta2, epsilon, base_m, base_v, base_t
                )
            except (FloatingPointError, OverflowError):
                return None, "falha numérica no cálculo da direção ADAM."

            if reason:
                return None, reason

            if update_optimizer_state:
                self.adam_m = m_new
                self.adam_v = v_new
                self.adam_t = t_new

            return direction, ""

        if not self.use_newton_var.get():
            return direction, ""

        hess, reason = self.safe_eval_hessian(func_data, x, y)
        if reason:
            return None, reason

        try:
            direction = np.linalg.solve(hess, direction)
        except np.linalg.LinAlgError:
            try:
                direction = np.matmul(np.linalg.pinv(hess), direction)
            except np.linalg.LinAlgError:
                return None, "Hessiana singular e não invertível."

        if not np.all(np.isfinite(direction)):
            return None, "direção de Newton não finita."

        return direction, ""

    def remove_artist_safe(self, artist):
        if artist is None:
            return None
        try:
            artist.remove()
        except (ValueError, RuntimeError):
            pass
        return None

    def interrupt_simulation(self, reason):
        self.stop_animation()
        self.set_status(f"Simulação interrompida: {reason}")
        self.lbl_iter.config(text=f"Iteração: {self.iter_count} (interrompida)")

    def update_function_plot(self, event=None):
        self.stop_animation()
        self.current_func_name = self.combo_func.get()
        func_data = self.get_current_function()
        self.grad_vector_scale = self.compute_gradient_scale(func_data)
        self.reset_optimizer_state()
        self.start_x = None
        self.start_y = 0.0 if self.is_one_dimensional(func_data) else None
        self.path_x = []
        self.path_y = []
        self.path_z = []
        self.iter_count = 0
        self.quiver_grad = None
        self.quiver_neg_grad = None
        self.scatter_point = None
        self.line_path = None
        
        self.lbl_formula.config(text=func_data.formula_str)
        self.lbl_pos.config(text="Posição: x = -" if self.is_one_dimensional(func_data) else "Posição: -")
        self.lbl_val.config(text="Valor: -")
        self.lbl_grad.config(text="Grad: df/dx = -" if self.is_one_dimensional(func_data) else "Grad: -")
        self.lbl_iter.config(text="Iteração: 0")
        self.set_status("Pronto para selecionar o ponto inicial")

        self.ax_main.clear()

        if self.is_one_dimensional(func_data):
            self.plot_one_dimensional_function(func_data)
        else:
            self.plot_contour_function(func_data)

        self.canvas.draw_idle()

        self.reset_cost_plot(func_data)
        self.canvas_cost.draw_idle()

    def plot_contour_function(self, func_data):
        bounds = func_data.bounds
        x = np.linspace(bounds[0], bounds[1], 100)
        y = np.linspace(bounds[2], bounds[3], 100)
        X, Y = np.meshgrid(x, y)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            Z = np.asarray(func_data.func(X, Y), dtype=float)
        Z = np.where(np.isfinite(Z), Z, np.nan)

        n_levels = self.scale_contours.get()
        if np.all(np.isnan(Z)):
            self.ax_main.text(
                0.5, 0.5, "Falha numérica ao gerar curvas de nível.",
                ha='center', va='center', transform=self.ax_main.transAxes
            )
            self.set_status("Falha ao desenhar curvas de nível para a função selecionada")
        else:
            try:
                cp = self.ax_main.contour(X, Y, Z, levels=n_levels, cmap='cividis')
                self.ax_main.clabel(cp, inline=1, fontsize=8)
            except ValueError:
                self.ax_main.text(
                    0.5, 0.5, "Curvas de nível indisponíveis para os parâmetros atuais.",
                    ha='center', va='center', transform=self.ax_main.transAxes
                )
                self.set_status("Curvas de nível indisponíveis para a função selecionada")

        self.ax_main.set_title(f"Curvas de Nível: {func_data.name}")
        self.ax_main.set_xlabel("Eixo X")
        self.ax_main.set_ylabel("Eixo Y")
        self.ax_main.set_xlim(bounds[0], bounds[1])
        self.ax_main.set_ylim(bounds[2], bounds[3])
        self.ax_main.grid(True, linestyle=':', alpha=0.4)
        self.ax_main.set_aspect('equal', adjustable='box')

    def plot_one_dimensional_function(self, func_data):
        bounds = func_data.bounds
        x = np.linspace(bounds[0], bounds[1], 800)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            y = np.asarray(func_data.func(x), dtype=float)
        y = np.where(np.isfinite(y), y, np.nan)

        if np.all(np.isnan(y)):
            self.ax_main.text(
                0.5, 0.5, "Falha numérica ao gerar o gráfico da função.",
                ha='center', va='center', transform=self.ax_main.transAxes
            )
            self.set_status("Falha ao desenhar a função unidimensional selecionada")
            return

        finite_y = y[np.isfinite(y)]
        y_min = float(np.min(finite_y))
        y_max = float(np.max(finite_y))
        margin = 0.08 * max(y_max - y_min, 1.0)

        self.ax_main.plot(x, y, color="#263a7a", linewidth=2.2)
        self.ax_main.axhline(0.0, color="#666666", linewidth=0.8, alpha=0.5)
        self.ax_main.set_title(f"Função 1D: {func_data.name}")
        self.ax_main.set_xlabel("x")
        self.ax_main.set_ylabel("f(x)")
        self.ax_main.set_xlim(bounds[0], bounds[1])
        self.ax_main.set_ylim(y_min - margin, y_max + margin)
        self.ax_main.grid(True, linestyle=':', alpha=0.4)
        self.ax_main.set_aspect('auto')

    def compute_gradient_scale(self, func_data):
        bounds = func_data.bounds
        if self.is_one_dimensional(func_data):
            x = np.linspace(bounds[0], bounds[1], 400)
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                grad_values = np.asarray(func_data.grad(x), dtype=float)
            grad_norm = np.abs(np.asarray(grad_values, dtype=float).reshape(-1))
            plot_span = max(bounds[1] - bounds[0], 1.0)
        else:
            x = np.linspace(bounds[0], bounds[1], 40)
            y = np.linspace(bounds[2], bounds[3], 40)
            X, Y = np.meshgrid(x, y)

            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                grad_values = np.asarray(func_data.grad(X, Y), dtype=float)

            if grad_values.shape[0] < 2:
                return 1.0

            grad_norm = np.sqrt(grad_values[0]**2 + grad_values[1]**2)
            plot_span = max(bounds[1] - bounds[0], bounds[3] - bounds[2])

        grad_norm = grad_norm[np.isfinite(grad_norm)]

        if grad_norm.size == 0:
            return 1.0

        max_grad = float(np.max(grad_norm))
        if max_grad < 1e-12:
            return 1.0

        target_max_arrow = 0.2 * plot_span
        scale = target_max_arrow / max_grad
        if not np.isfinite(scale) or scale <= 0:
            return 1.0
        return float(np.clip(scale, 1e-8, 1e4))

    def draw_arrows(self, x, y, grad, descent_direction, func_data):
        self.quiver_grad = self.remove_artist_safe(self.quiver_grad)
        self.quiver_neg_grad = self.remove_artist_safe(self.quiver_neg_grad)

        if self.is_one_dimensional(func_data):
            return

        grad = np.asarray(grad, dtype=float).reshape(-1)
        if grad.size < 2:
            return
        grad = grad[:2]
        if not np.all(np.isfinite(grad)):
            return

        descent_direction = np.asarray(descent_direction, dtype=float).reshape(-1)
        if descent_direction.size < 2:
            return
        descent_direction = descent_direction[:2]
        if not np.all(np.isfinite(descent_direction)):
            return

        scaled_grad = grad * self.grad_vector_scale
        scaled_direction = descent_direction * self.grad_vector_scale
        if not np.all(np.isfinite(scaled_grad)) or not np.all(np.isfinite(scaled_direction)):
            return

        func_bounds = func_data.bounds
        plot_span = max(func_bounds[1] - func_bounds[0], func_bounds[3] - func_bounds[2])
        max_visible_arrow = 0.22 * plot_span

        grad_norm = np.linalg.norm(scaled_grad)
        if grad_norm > max_visible_arrow and grad_norm > 1e-12:
            scaled_grad = scaled_grad * (max_visible_arrow / grad_norm)
            grad_norm = max_visible_arrow

        direction_norm = np.linalg.norm(scaled_direction)
        if direction_norm > max_visible_arrow and direction_norm > 1e-12:
            scaled_direction = scaled_direction * (max_visible_arrow / direction_norm)
            direction_norm = max_visible_arrow

        ref_norm = max(grad_norm, direction_norm)
        if ref_norm < 1e-12:
            return

        head_size = np.clip(ref_norm * 0.35, 0.01 * plot_span, 0.04 * plot_span)
        if self.use_adam_var.get():
            neg_label = '-ADAM'
        elif self.use_momentum_var.get():
            neg_label = '-Momentum'
        elif self.use_newton_var.get():
            neg_label = '-H⁻¹g'
        else:
            neg_label = '-Gradiente'

        try:
            if grad_norm > 1e-12:
                self.quiver_grad = self.ax_main.arrow(
                    x, y,
                    scaled_grad[0], scaled_grad[1],
                    head_width=head_size, head_length=head_size, fc='red', ec='red', label='Gradiente'
                )

            if direction_norm > 1e-12:
                self.quiver_neg_grad = self.ax_main.arrow(
                    x, y,
                    -scaled_direction[0], -scaled_direction[1],
                    head_width=head_size, head_length=head_size, fc='blue', ec='blue', label=neg_label
                )
        except (OverflowError, ValueError):
            self.quiver_grad = None
            self.quiver_neg_grad = None

    def on_mouse_press(self, event):
        if event.button != 1 or event.inaxes != self.ax_main:
            return

        if event.xdata is None or event.ydata is None:
            return

        self.stop_animation()
        self.clean_dynamic_elements()
        self.dragging_start_point = self.update_start_point(event.xdata, event.ydata)

    def on_mouse_move(self, event):
        if not self.dragging_start_point:
            return
        if event.inaxes != self.ax_main:
            return
        if event.xdata is None or event.ydata is None:
            return

        self.update_start_point(event.xdata, event.ydata)

    def on_mouse_release(self, event):
        if event.button != 1 or not self.dragging_start_point:
            return

        self.dragging_start_point = False

        if event.inaxes == self.ax_main and event.xdata is not None and event.ydata is not None:
            self.update_start_point(event.xdata, event.ydata)

        if self.start_x is None or self.start_y is None:
            self.set_status("Selecione um ponto inicial válido")
            return

        func_data = self.get_current_function()
        limits = self.get_numeric_limits(func_data.bounds)
        is_valid_point, reason = self.validate_point(self.start_x, self.start_y, limits)
        if not is_valid_point:
            self.set_status(f"Ponto inicial inválido: {reason}")
            return

        start_z, reason = self.safe_eval_value(func_data, self.start_x, self.start_y)
        is_valid_cost, reason_cost = self.validate_cost(start_z, limits)
        if reason or not is_valid_cost:
            self.set_status(f"Ponto inicial inválido: {reason or reason_cost}")
            return

        self.reset_optimizer_state()
        self.path_x = [self.start_x]
        self.path_y = [self.start_y]
        self.path_z = [start_z]
        self.iter_count = 0
        self.running = True
        self.paused = False
        self.btn_pause.config(state="normal", text="Pausar Animação", bg="#dddddd")
        self.set_status("Simulação em execução")

        self.line_path, = self.ax_main.plot([], [], 'b.-', markersize=3, linewidth=1)
        self.step_gradient_descent()

    def update_start_point(self, x, y):
        func_data = self.get_current_function()
        limits = self.get_numeric_limits(func_data.bounds)
        internal_y = 0.0 if self.is_one_dimensional(func_data) else y

        is_valid, reason = self.validate_point(x, internal_y, limits)
        if not is_valid:
            self.set_status(f"Ponto fora dos limites de segurança: {reason}")
            return False

        grad, reason = self.safe_eval_grad(func_data, x, internal_y)
        if reason:
            self.set_status(f"Ponto inválido: {reason}")
            return False

        grad_norm = np.linalg.norm(grad)
        if grad_norm > limits["max_grad_norm"]:
            self.set_status("Ponto inválido: gradiente muito alto para simulação segura")
            return False

        direction, reason = self.compute_descent_direction(func_data, x, internal_y, grad)
        if reason:
            self.set_status(f"Ponto inválido: {reason}")
            return False

        val, reason = self.safe_eval_value(func_data, x, internal_y)
        is_valid_cost, reason_cost = self.validate_cost(val, limits)
        if reason or not is_valid_cost:
            self.set_status(f"Ponto inválido: {reason or reason_cost}")
            return False

        self.start_x = x
        self.start_y = internal_y
        display_y = val if self.is_one_dimensional(func_data) else internal_y

        if self.scatter_point is None:
            self.scatter_point, = self.ax_main.plot(x, display_y, 'ko', markersize=5)
        else:
            self.scatter_point.set_data([x], [display_y])

        self.draw_arrows(x, internal_y, grad, direction, func_data)
        self.update_descent_legend()
        self.update_status_labels(func_data, x, internal_y, val, grad, grad_norm)
        self.set_status("Ponto inicial definido. Solte o mouse para iniciar")
        self.canvas.draw_idle()
        return True

    def clean_dynamic_elements(self):
        self.quiver_grad = self.remove_artist_safe(self.quiver_grad)
        self.quiver_neg_grad = self.remove_artist_safe(self.quiver_neg_grad)
        self.scatter_point = self.remove_artist_safe(self.scatter_point)
        self.line_path = self.remove_artist_safe(self.line_path)
            
    def stop_animation(self):
        self.running = False
        self.paused = False
        self.dragging_start_point = False
        self.reset_optimizer_state()
        if hasattr(self, "btn_pause") and self.btn_pause is not None:
            self.btn_pause.config(state="disabled", text="Pausar Animação", bg="#dddddd")
        if self.timer_id:
            try:
                self.root.after_cancel(self.timer_id)
            except ValueError:
                pass
            self.timer_id = None

    def step_gradient_descent(self):
        if not self.running:
            return
            
        if self.paused:
            return

        try:
            max_iter = self.scale_max_iter.get()
            if self.iter_count >= max_iter:
                self.running = False
                self.btn_pause.config(state="disabled")
                self.set_status("Máximo de iterações atingido")
                return

            if not self.path_x:
                self.interrupt_simulation("trajetória vazia.")
                return

            alpha = float(self.scale_alpha.get())
            if not np.isfinite(alpha) or alpha <= 0:
                self.interrupt_simulation("taxa de aprendizagem inválida.")
                return

            func_data = self.get_current_function()
            limits = self.get_numeric_limits(func_data.bounds)
            
            curr_x = float(self.path_x[-1])
            curr_y = 0.0 if self.is_one_dimensional(func_data) else float(self.path_y[-1])

            is_valid_point, reason = self.validate_point(curr_x, curr_y, limits)
            if not is_valid_point:
                self.interrupt_simulation(reason)
                return
            
            grad, reason = self.safe_eval_grad(func_data, curr_x, curr_y)
            if reason:
                self.interrupt_simulation(reason)
                return

            grad_norm = np.linalg.norm(grad)
            if grad_norm > limits["max_grad_norm"]:
                self.interrupt_simulation("gradiente excedeu limite de segurança.")
                return

            direction, reason = self.compute_descent_direction(
                func_data,
                curr_x,
                curr_y,
                grad,
                update_optimizer_state=self.use_adam_var.get() or self.use_momentum_var.get()
            )
            if reason:
                self.interrupt_simulation(reason)
                return

            step = alpha * direction
            if not np.all(np.isfinite(step)):
                self.interrupt_simulation("passo de atualização não finito.")
                return

            step_norm = np.linalg.norm(step)
            if step_norm > limits["max_step_norm"]:
                self.interrupt_simulation("passo de atualização muito grande (divergência).")
                return
            
            new_x = curr_x - step[0]
            new_y = 0.0 if self.is_one_dimensional(func_data) else curr_y - step[1]

            is_valid_point, reason = self.validate_point(new_x, new_y, limits)
            if not is_valid_point:
                self.interrupt_simulation(reason)
                return

            new_z, reason = self.safe_eval_value(func_data, new_x, new_y)
            is_valid_cost, reason_cost = self.validate_cost(new_z, limits)
            if reason or not is_valid_cost:
                self.interrupt_simulation(reason or reason_cost)
                return

            new_grad, reason = self.safe_eval_grad(func_data, new_x, new_y)
            if reason:
                self.interrupt_simulation(reason)
                return

            new_direction, reason = self.compute_descent_direction(
                func_data,
                new_x,
                new_y,
                new_grad,
                use_adam_state_for_preview=self.use_adam_var.get(),
                use_momentum_state_for_preview=self.use_momentum_var.get()
            )
            if reason:
                self.interrupt_simulation(reason)
                return
            
            self.path_x.append(new_x)
            self.path_y.append(new_y)
            self.path_z.append(new_z)
            self.iter_count += 1
            
            if self.line_path:
                if self.is_one_dimensional(func_data):
                    self.line_path.set_data(self.path_x, self.path_z)
                else:
                    self.line_path.set_data(self.path_x, self.path_y)
            if self.scatter_point:
                if self.is_one_dimensional(func_data):
                    self.scatter_point.set_data([new_x], [new_z])
                else:
                    self.scatter_point.set_data([new_x], [new_y])
            
            self.draw_arrows(new_x, new_y, new_grad, new_direction, func_data)
            self.update_descent_legend()
            self.update_status_labels(
                func_data,
                new_x,
                new_y,
                new_z,
                new_grad,
                np.linalg.norm(new_grad),
                iteration_text=f"Iteração: {self.iter_count}/{max_iter}"
            )

            self.reset_cost_plot(func_data)

            cost_values = np.asarray(self.path_z, dtype=float)
            finite_mask = np.isfinite(cost_values)
            if np.any(finite_mask):
                idx = np.arange(cost_values.size)[finite_mask]
                self.ax_cost.plot(idx, cost_values[finite_mask], 'r-')

            self.canvas.draw_idle()
            self.canvas_cost.draw_idle()

            delay = int(self.scale_speed.get())
            self.timer_id = self.root.after(delay, self.step_gradient_descent)
        except Exception:
            self.interrupt_simulation("erro inesperado durante a atualização.")

if __name__ == "__main__":
    root = tk.Tk()
    try:
        root.state('zoomed') # Windows
    except:
        try:
            root.attributes('-zoomed', True) # Linux
        except:
            pass # Mac ou outros
            
    app = GradientDescentLab(root)
    root.mainloop()
