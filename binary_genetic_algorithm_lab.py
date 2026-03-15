import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ObjectiveFunction:
    def __init__(self, name, formula_str, func, bounds):
        self.name = name
        self.formula_str = formula_str
        self.func = func
        self.bounds = bounds  # (x_min, x_max, y_min, y_max)


def objective_himmelblau(x, y):
    return (x * x + y - 11.0) ** 2 + (x + y * y - 7.0) ** 2


def objective_griewank(x, y):
    return 1.0 + (x * x + y * y) / 4000.0 - np.cos(x) * np.cos(y / np.sqrt(2.0))


def objective_rosenbrock(x, y):
    return (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2


def objective_matyas(x, y):
    return 0.26 * (x * x + y * y) - 0.48 * x * y


OBJECTIVE_FUNCTIONS = {
    "Himmelblau (4 mínimos)": ObjectiveFunction(
        "Himmelblau",
        "f(x,y) = (x² + y - 11)² + (x + y² - 7)²",
        objective_himmelblau,
        (-6.0, 6.0, -6.0, 6.0),
    ),
    "Griewank (produto de cossenos)": ObjectiveFunction(
        "Griewank",
        "f(x,y) = 1 + (x²+y²)/4000 - cos(x)cos(y/√2)",
        objective_griewank,
        (-10.0, 10.0, -10.0, 10.0),
    ),
    "Rosenbrock (vale em banana)": ObjectiveFunction(
        "Rosenbrock",
        "f(x,y) = (1-x)² + 100(y-x²)²",
        objective_rosenbrock,
        (-2.0, 2.0, -1.0, 3.0),
    ),
    "Matyas (mínimo único)": ObjectiveFunction(
        "Matyas",
        "f(x,y) = 0.26(x²+y²) - 0.48xy",
        objective_matyas,
        (-10.0, 10.0, -10.0, 10.0),
    ),
}


class BinaryGeneticAlgorithmLab:
    def __init__(self, root):
        self.root = root
        self.root.title("Laboratório Virtual: Algoritmo Genético Binário")
        self.root.geometry("1400x900")

        # Configuração inicial
        self.current_func_name = "Himmelblau (4 mínimos)"
        self.current_func = OBJECTIVE_FUNCTIONS[self.current_func_name]
        self.population_size = 50
        self.max_generations = 200
        self.animation_delay_ms = 360
        self.convergence_abs_tol = 1e-4
        self.convergence_rel_tol = 1e-3

        # Estado da simulação
        self.rng = np.random.default_rng()
        self.running = False
        self.paused = False
        self.timer_id = None

        self.population = None
        self.points_xy = None
        self.obj_values = None
        self.generation = 0
        self.history_mean = []
        self.history_best = []

        self.scatter_population = None
        self.marker_best = None

        self.build_layout()
        self.setup_plots()
        self.reset_simulation_ui()

    def objective(self, x, y):
        return self.current_func.func(x, y)

    def build_layout(self):
        self.right_frame = tk.Frame(self.root, bg="#f0f0f0", width=320)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        self.right_frame.pack_propagate(False)

        self.left_frame = tk.Frame(self.root, bg="white")
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.center_frame = tk.Frame(self.root, bg="white")
        self.center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(
            self.right_frame,
            text="Parâmetros do AG",
            font=("Arial", 14, "bold"),
            bg="#f0f0f0",
        ).pack(pady=10)

        self.controls_container = tk.Frame(self.right_frame, bg="#f0f0f0")
        self.controls_container.pack(fill=tk.BOTH, expand=True, padx=10)

        tk.Label(
            self.controls_container,
            text="Função objetivo:",
            bg="#f0f0f0",
        ).pack(anchor="w")
        self.combo_function = ttk.Combobox(
            self.controls_container,
            values=list(OBJECTIVE_FUNCTIONS.keys()),
            state="readonly",
        )
        self.combo_function.set(self.current_func_name)
        self.combo_function.pack(fill=tk.X, pady=(0, 6))
        self.combo_function.bind("<<ComboboxSelected>>", self.on_function_change)

        self.lbl_formula = tk.Label(
            self.controls_container,
            text=self.current_func.formula_str,
            bg="#e0e0e0",
            wraplength=290,
            justify=tk.LEFT,
        )
        self.lbl_formula.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            self.controls_container,
            text="Tamanho da população:",
            bg="#f0f0f0",
        ).pack(anchor="w")
        self.scale_population = tk.Scale(
            self.controls_container,
            from_=10,
            to=300,
            orient=tk.HORIZONTAL,
            resolution=1,
            bg="#f0f0f0",
        )
        self.scale_population.set(self.population_size)
        self.scale_population.pack(fill=tk.X)

        tk.Label(
            self.controls_container,
            text="Máximo de gerações:",
            bg="#f0f0f0",
        ).pack(anchor="w", pady=(8, 0))
        self.scale_max_generations = tk.Scale(
            self.controls_container,
            from_=20,
            to=2000,
            orient=tk.HORIZONTAL,
            resolution=1,
            bg="#f0f0f0",
        )
        self.scale_max_generations.set(self.max_generations)
        self.scale_max_generations.pack(fill=tk.X)

        tk.Label(
            self.controls_container,
            text="Número de bits por variável:",
            bg="#f0f0f0",
        ).pack(anchor="w", pady=(8, 0))
        self.scale_bits = tk.Scale(
            self.controls_container,
            from_=4,
            to=20,
            orient=tk.HORIZONTAL,
            resolution=1,
            bg="#f0f0f0",
        )
        self.scale_bits.set(10)
        self.scale_bits.pack(fill=tk.X)

        tk.Label(
            self.controls_container,
            text="Tamanho do torneio:",
            bg="#f0f0f0",
        ).pack(anchor="w", pady=(8, 0))
        self.scale_tournament = tk.Scale(
            self.controls_container,
            from_=2,
            to=self.population_size,
            orient=tk.HORIZONTAL,
            resolution=1,
            bg="#f0f0f0",
        )
        self.scale_tournament.set(3)
        self.scale_tournament.pack(fill=tk.X)

        self.use_elitism_var = tk.BooleanVar(value=True)
        self.check_elitism = tk.Checkbutton(
            self.controls_container,
            text="Ativar elitismo",
            variable=self.use_elitism_var,
            bg="#f0f0f0",
            anchor="w",
        )
        self.check_elitism.pack(fill=tk.X, pady=(10, 2))

        self.use_mutation_var = tk.BooleanVar(value=True)
        self.check_mutation = tk.Checkbutton(
            self.controls_container,
            text="Ativar mutação",
            variable=self.use_mutation_var,
            command=self.on_mutation_toggle,
            bg="#f0f0f0",
            anchor="w",
        )
        self.check_mutation.pack(fill=tk.X)

        tk.Label(
            self.controls_container,
            text="Taxa de mutação (por bit):",
            bg="#f0f0f0",
        ).pack(anchor="w", pady=(6, 0))
        self.scale_mutation_rate = tk.Scale(
            self.controls_container,
            from_=0.0,
            to=0.20,
            orient=tk.HORIZONTAL,
            resolution=0.001,
            bg="#f0f0f0",
            command=self.on_mutation_rate_change,
        )
        self.scale_mutation_rate.set(0.05)
        self.scale_mutation_rate.pack(fill=tk.X)

        self.lbl_mutation_info = tk.Label(
            self.controls_container,
            text="",
            bg="#f0f0f0",
            justify=tk.LEFT,
            wraplength=290,
        )
        self.lbl_mutation_info.pack(fill=tk.X, pady=(2, 10))
        self.scale_population.config(command=self.on_population_change)
        self.scale_max_generations.config(command=self.on_max_generations_change)
        self.scale_bits.config(command=self.on_bits_change)

        self.btn_start = tk.Button(
            self.controls_container,
            text="Iniciar Simulação",
            command=self.start_simulation,
            bg="#cfe8ff",
        )
        self.btn_start.pack(fill=tk.X, pady=(2, 4))

        self.btn_pause = tk.Button(
            self.controls_container,
            text="Pausar",
            command=self.toggle_pause,
            state="disabled",
        )
        self.btn_pause.pack(fill=tk.X, pady=4)

        self.btn_reset = tk.Button(
            self.controls_container,
            text="Resetar",
            command=self.reset_simulation,
            bg="#eeeeee",
        )
        self.btn_reset.pack(fill=tk.X, pady=4)

        self.frame_stats = tk.LabelFrame(
            self.controls_container,
            text="Estado Atual",
            bg="#f0f0f0",
        )
        self.frame_stats.pack(fill=tk.X, pady=(12, 0))

        self.lbl_generation = tk.Label(
            self.frame_stats,
            text=f"Geração: 0/{self.max_generations}",
            bg="#f0f0f0",
        )
        self.lbl_generation.pack(anchor="w", padx=6, pady=(4, 0))

        self.lbl_best = tk.Label(self.frame_stats, text="Menor f: -", bg="#f0f0f0")
        self.lbl_best.pack(anchor="w", padx=6)

        self.lbl_mean = tk.Label(self.frame_stats, text="Média f: -", bg="#f0f0f0")
        self.lbl_mean.pack(anchor="w", padx=6)

        self.lbl_best_xy = tk.Label(self.frame_stats, text="Melhor ponto: -", bg="#f0f0f0")
        self.lbl_best_xy.pack(anchor="w", padx=6)

        self.lbl_status = tk.Label(
            self.frame_stats,
            text="Status: pronto",
            bg="#f0f0f0",
            wraplength=285,
            justify=tk.LEFT,
        )
        self.lbl_status.pack(anchor="w", padx=6, pady=(2, 6))

    def setup_plots(self):
        self.fig_main = plt.Figure(figsize=(6, 6), dpi=100)
        self.ax_main = self.fig_main.add_subplot(111)
        self.ax_main.set_aspect("equal", adjustable="box")
        self.canvas_main = FigureCanvasTkAgg(self.fig_main, master=self.left_frame)
        self.canvas_main.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.fig_history = plt.Figure(figsize=(6, 6), dpi=100)
        self.ax_history = self.fig_history.add_subplot(111)
        self.canvas_history = FigureCanvasTkAgg(self.fig_history, master=self.center_frame)
        self.canvas_history.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.draw_contours_background()
        self.reset_history_plot()

    def draw_contours_background(self):
        self.ax_main.clear()

        x_min, x_max, y_min, y_max = self.current_func.bounds
        x = np.linspace(x_min, x_max, 180)
        y = np.linspace(y_min, y_max, 180)
        xx, yy = np.meshgrid(x, y)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            zz = np.asarray(self.objective(xx, yy), dtype=float)
        zz = np.where(np.isfinite(zz), zz, np.nan)

        if np.all(np.isnan(zz)):
            self.ax_main.text(
                0.5,
                0.5,
                "Curvas de nível indisponíveis para esta função.",
                ha="center",
                va="center",
                transform=self.ax_main.transAxes,
            )
        else:
            contour = self.ax_main.contour(xx, yy, zz, levels=35, cmap="cividis")
            self.ax_main.clabel(contour, inline=1, fontsize=7)

        self.ax_main.set_title(f"Curvas de nível: {self.current_func.name}")
        self.ax_main.set_xlabel("x")
        self.ax_main.set_ylabel("y")
        self.ax_main.set_xlim(x_min, x_max)
        self.ax_main.set_ylim(y_min, y_max)
        self.ax_main.grid(True, linestyle=":", alpha=0.4)
        self.ax_main.set_aspect("equal", adjustable="box")

        self.canvas_main.draw_idle()

    def reset_history_plot(self):
        self.ax_history.clear()
        self.ax_history.set_title("Evolução da função objetivo")
        self.ax_history.set_xlabel("Geração")
        self.ax_history.set_ylabel("f(x,y)")
        self.ax_history.grid(True, linestyle="--", alpha=0.5)
        self.canvas_history.draw_idle()

    def on_bits_change(self, _=None):
        self.update_mutation_info()

    def on_function_change(self, _=None):
        self.reset_simulation()

    def on_population_change(self, _=None):
        pop_size = self.get_population_size()
        max_tournament = max(2, pop_size)
        self.scale_tournament.config(to=max_tournament)
        if self.scale_tournament.get() > max_tournament:
            self.scale_tournament.set(max_tournament)

    def on_max_generations_change(self, _=None):
        if not self.running:
            self.lbl_generation.config(text=f"Geração: 0/{self.get_max_generations()}")

    def on_mutation_toggle(self):
        self.sync_mutation_rate_state()
        self.update_mutation_info()

    def on_mutation_rate_change(self, _=None):
        self.update_mutation_info()

    def sync_mutation_rate_state(self):
        if self.running:
            self.scale_mutation_rate.config(state="disabled")
            return
        if self.use_mutation_var.get():
            self.scale_mutation_rate.config(state="normal")
        else:
            self.scale_mutation_rate.config(state="disabled")

    def update_mutation_info(self):
        bits = self.get_bits_per_variable()
        chromosome_length = 2 * bits
        base_rate = 1.0 / max(1, chromosome_length)
        selected_rate = self.get_mutation_rate()

        if self.use_mutation_var.get():
            msg = (
                f"Mutação ativa: taxa por bit = {selected_rate:.4f} "
                f"(referência 1/L = {base_rate:.4f})"
            )
        else:
            msg = (
                f"Mutação desativada (slider bloqueado). "
                f"Valor atual = {selected_rate:.4f}"
            )

        self.lbl_mutation_info.config(text=msg)

    def get_bits_per_variable(self):
        return int(self.scale_bits.get())

    def get_population_size(self):
        return int(self.scale_population.get())

    def get_max_generations(self):
        return int(self.scale_max_generations.get())

    def get_mutation_rate(self):
        return float(self.scale_mutation_rate.get())

    def get_tournament_size(self):
        k = int(self.scale_tournament.get())
        if self.population is not None:
            pop_size = int(self.population.shape[0])
        else:
            pop_size = self.get_population_size()
        return max(2, min(k, pop_size))

    def update_current_function_from_ui(self):
        selected_name = self.combo_function.get()
        if selected_name in OBJECTIVE_FUNCTIONS:
            self.current_func_name = selected_name
        self.current_func = OBJECTIVE_FUNCTIONS[self.current_func_name]

    def set_parameter_widgets_state(self, state):
        self.scale_population.config(state=state)
        self.scale_max_generations.config(state=state)
        self.scale_bits.config(state=state)
        self.scale_tournament.config(state=state)
        self.check_elitism.config(state=state)
        self.check_mutation.config(state=state)
        if state == "normal":
            self.combo_function.config(state="readonly")
        else:
            self.combo_function.config(state="disabled")
        if state == "normal":
            self.sync_mutation_rate_state()
        else:
            self.scale_mutation_rate.config(state=state)

    def set_status(self, message):
        self.lbl_status.config(text=f"Status: {message}")

    def stop_timer(self):
        if self.timer_id is not None:
            try:
                self.root.after_cancel(self.timer_id)
            except ValueError:
                pass
            self.timer_id = None

    def reset_simulation_ui(self):
        self.update_current_function_from_ui()
        self.lbl_formula.config(text=self.current_func.formula_str)
        self.on_population_change()
        self.sync_mutation_rate_state()
        self.update_mutation_info()
        self.lbl_generation.config(text=f"Geração: 0/{self.get_max_generations()}")
        self.lbl_best.config(text="Menor f: -")
        self.lbl_mean.config(text="Média f: -")
        self.lbl_best_xy.config(text="Melhor ponto: -")
        self.set_status("pronto")

    def reset_simulation(self):
        self.running = False
        self.paused = False
        self.stop_timer()
        self.update_current_function_from_ui()
        self.set_parameter_widgets_state("normal")

        self.population = None
        self.points_xy = None
        self.obj_values = None
        self.generation = 0
        self.history_mean = []
        self.history_best = []

        self.remove_dynamic_artists()
        self.draw_contours_background()
        self.reset_history_plot()

        self.btn_start.config(state="normal", text="Iniciar Simulação")
        self.btn_pause.config(state="disabled", text="Pausar")

        self.reset_simulation_ui()

    def remove_dynamic_artists(self):
        if self.scatter_population is not None:
            try:
                self.scatter_population.remove()
            except (ValueError, RuntimeError):
                pass
            self.scatter_population = None

        if self.marker_best is not None:
            try:
                self.marker_best.remove()
            except (ValueError, RuntimeError):
                pass
            self.marker_best = None

    def initialize_population(self):
        self.population_size = self.get_population_size()
        bits = self.get_bits_per_variable()
        chromosome_length = 2 * bits
        self.population = self.rng.integers(
            0,
            2,
            size=(self.population_size, chromosome_length),
            dtype=np.uint8,
        )

    def decode_population(self, population):
        bits = self.get_bits_per_variable()
        x_min, x_max, y_min, y_max = self.current_func.bounds

        left = population[:, :bits]
        right = population[:, bits:]

        weights = (2 ** np.arange(bits - 1, -1, -1, dtype=np.int64)).astype(np.int64)
        ix = left.astype(np.int64) @ weights
        iy = right.astype(np.int64) @ weights

        max_int = (2 ** bits) - 1
        if max_int <= 0:
            return np.zeros((population.shape[0], 2), dtype=float)

        x = x_min + (ix / max_int) * (x_max - x_min)
        y = y_min + (iy / max_int) * (y_max - y_min)

        return np.column_stack((x, y))

    def evaluate_population(self, population):
        points = self.decode_population(population)
        values = self.current_func.func(points[:, 0], points[:, 1])
        return points, values

    def tournament_select(self):
        k = self.get_tournament_size()
        idx = self.rng.choice(self.population_size, size=k, replace=False)
        idx_winner_local = np.argmin(self.obj_values[idx])
        idx_winner = idx[idx_winner_local]
        return self.population[idx_winner].copy()

    def one_point_crossover(self, parent_a, parent_b):
        chromosome_length = parent_a.size
        if chromosome_length < 2:
            return parent_a.copy(), parent_b.copy()

        cut = int(self.rng.integers(1, chromosome_length))
        child_a = np.concatenate((parent_a[:cut], parent_b[cut:]))
        child_b = np.concatenate((parent_b[:cut], parent_a[cut:]))
        return child_a, child_b

    def mutate_bits(self, chromosome):
        if not self.use_mutation_var.get():
            return chromosome

        mutation_rate = self.get_mutation_rate()
        mutation_mask = self.rng.random(chromosome.size) < mutation_rate
        if np.any(mutation_mask):
            chromosome = chromosome.copy()
            chromosome[mutation_mask] = 1 - chromosome[mutation_mask]
        return chromosome

    def build_next_population(self):
        use_elitism = self.use_elitism_var.get()
        next_population = []

        if use_elitism:
            elite_idx = int(np.argmin(self.obj_values))
            next_population.append(self.population[elite_idx].copy())

        while len(next_population) < self.population_size:
            parent_a = self.tournament_select()
            parent_b = self.tournament_select()

            child_a, child_b = self.one_point_crossover(parent_a, parent_b)
            child_a = self.mutate_bits(child_a)
            child_b = self.mutate_bits(child_b)

            next_population.append(child_a)
            if len(next_population) < self.population_size:
                next_population.append(child_b)

        return np.asarray(next_population, dtype=np.uint8)

    def update_stats_labels(self):
        best_idx = int(np.argmin(self.obj_values))
        best_value = float(self.obj_values[best_idx])
        mean_value = float(np.mean(self.obj_values))
        best_x, best_y = self.points_xy[best_idx]

        self.lbl_generation.config(text=f"Geração: {self.generation}/{self.max_generations}")
        self.lbl_best.config(text=f"Menor f: {best_value:.6f}")
        self.lbl_mean.config(text=f"Média f: {mean_value:.6f}")
        self.lbl_best_xy.config(text=f"Melhor ponto: ({best_x:.4f}, {best_y:.4f})")

    def update_population_plot(self):
        self.remove_dynamic_artists()

        self.scatter_population = self.ax_main.scatter(
            self.points_xy[:, 0],
            self.points_xy[:, 1],
            s=36,
            c="#1f77b4",
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
            label="População atual",
        )

        best_idx = int(np.argmin(self.obj_values))
        bx, by = self.points_xy[best_idx]
        self.marker_best = self.ax_main.plot(
            bx,
            by,
            marker="*",
            color="red",
            markersize=14,
            linestyle="None",
            label="Melhor indivíduo",
        )[0]

        self.ax_main.set_title(
            f"{self.current_func.name}: população atual (geração {self.generation})"
        )

        legend = self.ax_main.get_legend()
        if legend is not None:
            legend.remove()
        self.ax_main.legend(loc="upper right", fontsize="small")

        self.canvas_main.draw_idle()

    def update_history_plot(self):
        self.ax_history.clear()
        self.ax_history.set_title("Evolução da função objetivo")
        self.ax_history.set_xlabel("Geração")
        self.ax_history.set_ylabel("f(x,y)")
        self.ax_history.grid(True, linestyle="--", alpha=0.5)

        generations = np.arange(len(self.history_mean))
        self.ax_history.plot(generations, self.history_mean, "b-", linewidth=2, label="Média da população")
        self.ax_history.plot(generations, self.history_best, "r-", linewidth=2, label="Menor valor")
        self.ax_history.legend(loc="upper right")

        self.canvas_history.draw_idle()

    def update_visuals(self):
        self.update_stats_labels()
        self.update_population_plot()
        self.update_history_plot()

    def check_convergence(self):
        best_value = float(np.min(self.obj_values))
        mean_value = float(np.mean(self.obj_values))
        gap = max(0.0, mean_value - best_value)
        threshold = max(
            self.convergence_abs_tol,
            self.convergence_rel_tol * max(1.0, abs(best_value)),
        )
        return gap <= threshold, gap, threshold

    def initialize_run(self):
        self.max_generations = self.get_max_generations()
        self.initialize_population()
        self.points_xy, self.obj_values = self.evaluate_population(self.population)

        self.generation = 0
        self.history_mean = [float(np.mean(self.obj_values))]
        self.history_best = [float(np.min(self.obj_values))]

        self.update_visuals()

    def start_simulation(self):
        self.reset_simulation()
        self.initialize_run()

        converged, gap, threshold = self.check_convergence()
        if converged:
            self.finish_simulation(
                reason=(
                    "convergência detectada: média e menor valor muito próximos "
                    f"(Δ={gap:.6f}, limiar={threshold:.6f})"
                )
            )
            return

        self.running = True
        self.paused = False
        self.set_parameter_widgets_state("disabled")
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal", text="Pausar")
        self.set_status("simulação em execução")

        self.timer_id = self.root.after(self.animation_delay_ms, self.step_generation)

    def toggle_pause(self):
        if not self.running:
            return

        self.paused = not self.paused
        if self.paused:
            self.stop_timer()
            self.btn_pause.config(text="Continuar")
            self.set_status("simulação pausada")
        else:
            self.btn_pause.config(text="Pausar")
            self.set_status("simulação em execução")
            self.timer_id = self.root.after(self.animation_delay_ms, self.step_generation)

    def finish_simulation(self, reason="fim da simulação"):
        self.running = False
        self.paused = False
        self.stop_timer()
        self.set_parameter_widgets_state("normal")
        self.btn_start.config(state="normal")
        self.btn_pause.config(state="disabled", text="Pausar")
        self.set_status(reason)

    def step_generation(self):
        if not self.running or self.paused:
            return

        if self.generation >= self.max_generations:
            self.finish_simulation(reason="máximo de gerações atingido")
            return

        converged, gap, threshold = self.check_convergence()
        if converged:
            self.finish_simulation(
                reason=(
                    "convergência detectada: média e menor valor muito próximos "
                    f"(Δ={gap:.6f}, limiar={threshold:.6f})"
                )
            )
            return

        self.population = self.build_next_population()
        self.points_xy, self.obj_values = self.evaluate_population(self.population)

        self.generation += 1
        self.history_mean.append(float(np.mean(self.obj_values)))
        self.history_best.append(float(np.min(self.obj_values)))

        self.update_visuals()

        converged, gap, threshold = self.check_convergence()
        if converged:
            self.finish_simulation(
                reason=(
                    "convergência detectada: média e menor valor muito próximos "
                    f"(Δ={gap:.6f}, limiar={threshold:.6f})"
                )
            )
            return

        if self.generation >= self.max_generations:
            self.finish_simulation(reason="máximo de gerações atingido")
            return

        self.timer_id = self.root.after(self.animation_delay_ms, self.step_generation)


def main():
    root = tk.Tk()
    try:
        root.state("zoomed")
    except Exception:
        try:
            root.attributes("-zoomed", True)
        except Exception:
            pass

    BinaryGeneticAlgorithmLab(root)
    root.mainloop()


if __name__ == "__main__":
    main()
