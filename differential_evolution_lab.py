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
    "Himmelblau (4 minimos)": ObjectiveFunction(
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
    "Matyas (minimo unico)": ObjectiveFunction(
        "Matyas",
        "f(x,y) = 0.26(x²+y²) - 0.48xy",
        objective_matyas,
        (-10.0, 10.0, -10.0, 10.0),
    ),
}

DE_STRATEGIES = {
    "DE/rand/1/bin": "Mutacao com 3 vetores aleatorios",
    "DE/best/1/bin": "Mutacao a partir do melhor vetor",
    "DE/current-to-best/1/bin": "Mutacao combinando atual e melhor",
    "DE/rand/2/bin": "Mutacao com 5 vetores aleatorios",
}


class DifferentialEvolutionLab:
    def __init__(self, root):
        self.root = root
        self.root.title("Laboratorio Virtual: Evolucao Diferencial (DE)")
        self.root.geometry("1400x900")

        # Configuracao inicial
        self.current_func_name = "Himmelblau (4 minimos)"
        self.current_func = OBJECTIVE_FUNCTIONS[self.current_func_name]
        self.population_size = 50
        self.max_generations = 200
        self.animation_delay_ms = 360
        self.convergence_abs_tol = 1e-4
        self.convergence_rel_tol = 1e-3

        # Estado da simulacao
        self.rng = np.random.default_rng()
        self.running = False
        self.paused = False
        self.timer_id = None

        self.population = None  # array (NP, 2) de reais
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
            text="Parametros da ED",
            font=("Arial", 14, "bold"),
            bg="#f0f0f0",
        ).pack(pady=10)

        self.controls_container = tk.Frame(self.right_frame, bg="#f0f0f0")
        self.controls_container.pack(fill=tk.BOTH, expand=True, padx=10)

        # --- Funcao objetivo ---
        tk.Label(
            self.controls_container,
            text="Funcao objetivo:",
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

        # --- Estrategia DE ---
        tk.Label(
            self.controls_container,
            text="Estrategia DE:",
            bg="#f0f0f0",
        ).pack(anchor="w")
        self.combo_strategy = ttk.Combobox(
            self.controls_container,
            values=list(DE_STRATEGIES.keys()),
            state="readonly",
        )
        self.combo_strategy.set("DE/rand/1/bin")
        self.combo_strategy.pack(fill=tk.X, pady=(0, 2))

        self.lbl_strategy_info = tk.Label(
            self.controls_container,
            text=DE_STRATEGIES["DE/rand/1/bin"],
            bg="#e0e0e0",
            wraplength=290,
            justify=tk.LEFT,
        )
        self.lbl_strategy_info.pack(fill=tk.X, pady=(0, 8))
        self.combo_strategy.bind("<<ComboboxSelected>>", self.on_strategy_change)

        # --- Tamanho da populacao (NP) ---
        tk.Label(
            self.controls_container,
            text="Tamanho da populacao (NP):",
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

        # --- Maximo de geracoes ---
        tk.Label(
            self.controls_container,
            text="Maximo de geracoes:",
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

        # --- Fator de escala F ---
        tk.Label(
            self.controls_container,
            text="Fator de escala (F):",
            bg="#f0f0f0",
        ).pack(anchor="w", pady=(8, 0))
        self.scale_F = tk.Scale(
            self.controls_container,
            from_=0.0,
            to=2.0,
            orient=tk.HORIZONTAL,
            resolution=0.01,
            bg="#f0f0f0",
        )
        self.scale_F.set(0.8)
        self.scale_F.pack(fill=tk.X)

        self.lbl_F_info = tk.Label(
            self.controls_container,
            text="",
            bg="#f0f0f0",
            justify=tk.LEFT,
            wraplength=290,
        )
        self.lbl_F_info.pack(fill=tk.X, pady=(0, 2))

        # --- Taxa de cruzamento CR ---
        tk.Label(
            self.controls_container,
            text="Taxa de cruzamento (CR):",
            bg="#f0f0f0",
        ).pack(anchor="w", pady=(6, 0))
        self.scale_CR = tk.Scale(
            self.controls_container,
            from_=0.0,
            to=1.0,
            orient=tk.HORIZONTAL,
            resolution=0.01,
            bg="#f0f0f0",
        )
        self.scale_CR.set(0.9)
        self.scale_CR.pack(fill=tk.X)

        self.lbl_CR_info = tk.Label(
            self.controls_container,
            text="",
            bg="#f0f0f0",
            justify=tk.LEFT,
            wraplength=290,
        )
        self.lbl_CR_info.pack(fill=tk.X, pady=(0, 8))

        self.scale_F.config(command=self.on_F_change)
        self.scale_CR.config(command=self.on_CR_change)
        self.scale_max_generations.config(command=self.on_max_generations_change)

        # --- Botoes ---
        self.btn_start = tk.Button(
            self.controls_container,
            text="Iniciar Simulacao",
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

        # --- Estado atual ---
        self.frame_stats = tk.LabelFrame(
            self.controls_container,
            text="Estado Atual",
            bg="#f0f0f0",
        )
        self.frame_stats.pack(fill=tk.X, pady=(12, 0))

        self.lbl_generation = tk.Label(
            self.frame_stats,
            text=f"Geracao: 0/{self.max_generations}",
            bg="#f0f0f0",
        )
        self.lbl_generation.pack(anchor="w", padx=6, pady=(4, 0))

        self.lbl_best = tk.Label(self.frame_stats, text="Menor f: -", bg="#f0f0f0")
        self.lbl_best.pack(anchor="w", padx=6)

        self.lbl_mean = tk.Label(self.frame_stats, text="Media f: -", bg="#f0f0f0")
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
        gs = self.fig_history.add_gridspec(
            2, 1, height_ratios=[1, 1], hspace=0.45
        )
        self.ax_history = self.fig_history.add_subplot(gs[0])
        self.ax_polar = self.fig_history.add_subplot(gs[1], projection="polar")
        self.canvas_history = FigureCanvasTkAgg(self.fig_history, master=self.center_frame)
        self.canvas_history.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.draw_contours_background()
        self.reset_history_plot()
        self.reset_polar_plot()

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
                "Curvas de nivel indisponiveis para esta funcao.",
                ha="center",
                va="center",
                transform=self.ax_main.transAxes,
            )
        else:
            contour = self.ax_main.contour(xx, yy, zz, levels=35, cmap="cividis")
            self.ax_main.clabel(contour, inline=1, fontsize=7)

        self.ax_main.set_title(f"Curvas de nivel: {self.current_func.name}")
        self.ax_main.set_xlabel("x")
        self.ax_main.set_ylabel("y")
        self.ax_main.set_xlim(x_min, x_max)
        self.ax_main.set_ylim(y_min, y_max)
        self.ax_main.grid(True, linestyle=":", alpha=0.4)
        self.ax_main.set_aspect("equal", adjustable="box")

        self.canvas_main.draw_idle()

    def reset_history_plot(self):
        self.ax_history.clear()
        self.ax_history.set_title("Evolucao da funcao objetivo")
        self.ax_history.set_xlabel("Geracao")
        self.ax_history.set_ylabel("f(x,y)")
        self.ax_history.grid(True, linestyle="--", alpha=0.5)
        self.canvas_history.draw_idle()

    def reset_polar_plot(self):
        self.ax_polar.clear()
        self.ax_polar.set_title(
            "Vetores de diferenca da populacao", fontsize=10, pad=15
        )
        self.ax_polar.set_rticks([])
        self.canvas_history.draw_idle()

    # --- Callbacks de UI ---

    def on_function_change(self, _=None):
        self.reset_simulation()

    def on_strategy_change(self, _=None):
        strategy = self.combo_strategy.get()
        self.lbl_strategy_info.config(text=DE_STRATEGIES.get(strategy, ""))

    def on_max_generations_change(self, _=None):
        if not self.running:
            self.lbl_generation.config(text=f"Geracao: 0/{self.get_max_generations()}")

    def on_F_change(self, _=None):
        self.update_F_info()

    def on_CR_change(self, _=None):
        self.update_CR_info()

    def update_F_info(self):
        F = self.get_F()
        if F < 0.4:
            msg = f"F = {F:.2f} (baixo: pouca exploracao, convergencia rapida)"
        elif F <= 1.0:
            msg = f"F = {F:.2f} (faixa tipica: bom equilibrio)"
        else:
            msg = f"F = {F:.2f} (alto: muita exploracao, convergencia lenta)"
        self.lbl_F_info.config(text=msg)

    def update_CR_info(self):
        CR = self.get_CR()
        if CR < 0.3:
            msg = f"CR = {CR:.2f} (baixo: pouca troca de componentes)"
        elif CR <= 0.9:
            msg = f"CR = {CR:.2f} (faixa tipica)"
        else:
            msg = f"CR = {CR:.2f} (alto: vetor trial muito diferente do alvo)"
        self.lbl_CR_info.config(text=msg)

    # --- Getters ---

    def get_population_size(self):
        return int(self.scale_population.get())

    def get_max_generations(self):
        return int(self.scale_max_generations.get())

    def get_F(self):
        return float(self.scale_F.get())

    def get_CR(self):
        return float(self.scale_CR.get())

    def get_strategy(self):
        return self.combo_strategy.get()

    # --- Controle de estado ---

    def update_current_function_from_ui(self):
        selected_name = self.combo_function.get()
        if selected_name in OBJECTIVE_FUNCTIONS:
            self.current_func_name = selected_name
        self.current_func = OBJECTIVE_FUNCTIONS[self.current_func_name]

    def set_parameter_widgets_state(self, state):
        self.scale_population.config(state=state)
        self.scale_max_generations.config(state=state)
        self.scale_F.config(state=state)
        self.scale_CR.config(state=state)
        if state == "normal":
            self.combo_function.config(state="readonly")
            self.combo_strategy.config(state="readonly")
        else:
            self.combo_function.config(state="disabled")
            self.combo_strategy.config(state="disabled")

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
        self.update_F_info()
        self.update_CR_info()
        self.lbl_generation.config(text=f"Geracao: 0/{self.get_max_generations()}")
        self.lbl_best.config(text="Menor f: -")
        self.lbl_mean.config(text="Media f: -")
        self.lbl_best_xy.config(text="Melhor ponto: -")
        self.set_status("pronto")

    def reset_simulation(self):
        self.running = False
        self.paused = False
        self.stop_timer()
        self.update_current_function_from_ui()
        self.set_parameter_widgets_state("normal")

        self.population = None
        self.obj_values = None
        self.generation = 0
        self.history_mean = []
        self.history_best = []

        self.remove_dynamic_artists()
        self.draw_contours_background()
        self.reset_history_plot()
        self.reset_polar_plot()

        self.btn_start.config(state="normal", text="Iniciar Simulacao")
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

    # --- Logica do algoritmo DE ---

    def initialize_population(self):
        self.population_size = self.get_population_size()
        x_min, x_max, y_min, y_max = self.current_func.bounds
        lower = np.array([x_min, y_min])
        upper = np.array([x_max, y_max])
        self.population = self.rng.uniform(
            lower, upper, size=(self.population_size, 2)
        )

    def evaluate_population(self, population):
        values = self.current_func.func(population[:, 0], population[:, 1])
        return np.asarray(values, dtype=float)

    def clip_to_bounds(self, vector):
        x_min, x_max, y_min, y_max = self.current_func.bounds
        vector[0] = np.clip(vector[0], x_min, x_max)
        vector[1] = np.clip(vector[1], y_min, y_max)
        return vector

    def pick_distinct(self, exclude_idx, count):
        """Escolhe 'count' indices distintos, diferentes de exclude_idx."""
        candidates = np.delete(np.arange(self.population_size), exclude_idx)
        chosen = self.rng.choice(candidates, size=count, replace=False)
        return chosen

    def create_mutant(self, idx):
        """Gera vetor mutante conforme a estrategia selecionada."""
        strategy = self.get_strategy()
        F = self.get_F()

        if strategy == "DE/rand/1/bin":
            r1, r2, r3 = self.pick_distinct(idx, 3)
            mutant = self.population[r1] + F * (self.population[r2] - self.population[r3])

        elif strategy == "DE/best/1/bin":
            best_idx = int(np.argmin(self.obj_values))
            r1, r2 = self.pick_distinct(idx, 2)
            mutant = self.population[best_idx] + F * (self.population[r1] - self.population[r2])

        elif strategy == "DE/current-to-best/1/bin":
            best_idx = int(np.argmin(self.obj_values))
            r1, r2 = self.pick_distinct(idx, 2)
            mutant = (
                self.population[idx]
                + F * (self.population[best_idx] - self.population[idx])
                + F * (self.population[r1] - self.population[r2])
            )

        elif strategy == "DE/rand/2/bin":
            r1, r2, r3, r4, r5 = self.pick_distinct(idx, 5)
            mutant = (
                self.population[r1]
                + F * (self.population[r2] - self.population[r3])
                + F * (self.population[r4] - self.population[r5])
            )

        else:
            # Fallback: DE/rand/1/bin
            r1, r2, r3 = self.pick_distinct(idx, 3)
            mutant = self.population[r1] + F * (self.population[r2] - self.population[r3])

        return mutant

    def binomial_crossover(self, target, mutant):
        """Cruzamento binomial: monta vetor trial a partir de target e mutant."""
        CR = self.get_CR()
        D = target.size
        trial = target.copy()

        # Indice garantido (ao menos uma dimensao vem do mutante)
        j_rand = int(self.rng.integers(0, D))

        for j in range(D):
            if self.rng.random() < CR or j == j_rand:
                trial[j] = mutant[j]

        return trial

    def build_next_population(self):
        """Executa um passo completo de mutacao, cruzamento e selecao."""
        new_population = self.population.copy()
        new_obj_values = self.obj_values.copy()

        for i in range(self.population_size):
            # Mutacao
            mutant = self.create_mutant(i)
            mutant = self.clip_to_bounds(mutant)

            # Cruzamento binomial
            trial = self.binomial_crossover(self.population[i], mutant)
            trial = self.clip_to_bounds(trial)

            # Selecao gulosa
            trial_value = float(self.current_func.func(trial[0], trial[1]))
            if trial_value <= self.obj_values[i]:
                new_population[i] = trial
                new_obj_values[i] = trial_value

        return new_population, new_obj_values

    # --- Visualizacao ---

    def update_stats_labels(self):
        best_idx = int(np.argmin(self.obj_values))
        best_value = float(self.obj_values[best_idx])
        mean_value = float(np.mean(self.obj_values))
        best_x, best_y = self.population[best_idx]

        self.lbl_generation.config(text=f"Geracao: {self.generation}/{self.max_generations}")
        self.lbl_best.config(text=f"Menor f: {best_value:.6f}")
        self.lbl_mean.config(text=f"Media f: {mean_value:.6f}")
        self.lbl_best_xy.config(text=f"Melhor ponto: ({best_x:.4f}, {best_y:.4f})")

    def update_population_plot(self):
        self.remove_dynamic_artists()

        self.scatter_population = self.ax_main.scatter(
            self.population[:, 0],
            self.population[:, 1],
            s=36,
            c="#1f77b4",
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
            label="Populacao atual",
        )

        best_idx = int(np.argmin(self.obj_values))
        bx, by = self.population[best_idx]
        self.marker_best = self.ax_main.plot(
            bx,
            by,
            marker="*",
            color="red",
            markersize=14,
            linestyle="None",
            label="Melhor individuo",
        )[0]

        self.ax_main.set_title(
            f"{self.current_func.name}: populacao atual (geracao {self.generation})"
        )

        legend = self.ax_main.get_legend()
        if legend is not None:
            legend.remove()
        self.ax_main.legend(loc="upper right", fontsize="small")

        self.canvas_main.draw_idle()

    def update_history_plot(self):
        self.ax_history.clear()
        self.ax_history.set_title("Evolucao da funcao objetivo")
        self.ax_history.set_xlabel("Geracao")
        self.ax_history.set_ylabel("f(x,y)")
        self.ax_history.grid(True, linestyle="--", alpha=0.5)

        generations = np.arange(len(self.history_mean))
        self.ax_history.plot(generations, self.history_mean, "b-", linewidth=2, label="Media da populacao")
        self.ax_history.plot(generations, self.history_best, "r-", linewidth=2, label="Menor valor")
        self.ax_history.legend(loc="upper right")

        self.canvas_history.draw_idle()

    def update_polar_plot(self):
        self.ax_polar.clear()

        if self.population is None or len(self.population) < 4:
            self.ax_polar.set_title(
                "Vetores de diferenca da populacao", fontsize=10, pad=15
            )
            self.canvas_history.draw_idle()
            return

        pop = self.population
        NP = len(pop)

        # Vetores de diferenca entre todos os pares (ou amostra se NP grande)
        if NP <= 100:
            idx_i, idx_j = np.triu_indices(NP, k=1)
            diffs = pop[idx_i] - pop[idx_j]
            # Simetrizar: d e -d tem a mesma informacao de covariancia
            diffs = np.vstack([diffs, -diffs])
        else:
            n_sample = 4000
            idx_i = self.rng.integers(0, NP, size=n_sample)
            idx_j = self.rng.integers(0, NP - 1, size=n_sample)
            idx_j[idx_j >= idx_i] += 1
            diffs = pop[idx_i] - pop[idx_j]

        # Coordenadas polares
        angles = np.arctan2(diffs[:, 1], diffs[:, 0])
        magnitudes = np.linalg.norm(diffs, axis=1)

        # Rosa direcional ponderada pela magnitude
        n_bins = 36
        bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
        counts, _ = np.histogram(angles, bins=bin_edges, weights=magnitudes)

        max_count = counts.max()
        if max_count > 0:
            counts_norm = counts / max_count
        else:
            counts_norm = counts

        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        width = 2 * np.pi / n_bins

        self.ax_polar.bar(
            bin_centers,
            counts_norm,
            width=width * 0.9,
            color="#4a90d9",
            alpha=0.6,
            edgecolor="#2c5f8a",
            linewidth=0.5,
        )

        # Autovetores da covariancia da populacao
        cov_matrix = np.cov(pop.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Ordenar por autovalor decrescente
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

        colors_ev = ["#e74c3c", "#f39c12"]
        for k in range(2):
            ev = eigenvectors[:, k]
            angle_ev = np.arctan2(ev[1], ev[0])
            lam = max(eigenvalues[k], 0.0)
            lam_max = max(eigenvalues[0], 1e-12)
            mag = np.sqrt(lam / lam_max)

            label = f"$\\lambda_{{{k+1}}}$ = {eigenvalues[k]:.3g}"
            self.ax_polar.plot(
                [angle_ev, angle_ev],
                [0, mag],
                color=colors_ev[k],
                linewidth=2.5,
                label=label,
                solid_capstyle="round",
            )
            self.ax_polar.plot(
                [angle_ev + np.pi, angle_ev + np.pi],
                [0, mag],
                color=colors_ev[k],
                linewidth=2.5,
                solid_capstyle="round",
            )

        self.ax_polar.legend(
            loc="upper right",
            fontsize=7,
            title="Autovetores cov.",
            title_fontsize=7,
        )
        self.ax_polar.set_title(
            "Rosa direcional dos vetores de diferenca",
            fontsize=9,
            pad=15,
        )
        self.ax_polar.set_rticks([0.5, 1.0])
        self.ax_polar.set_yticklabels(["", ""], fontsize=6)
        self.ax_polar.tick_params(axis="x", labelsize=7)
        self.canvas_history.draw_idle()

    def update_visuals(self):
        self.update_stats_labels()
        self.update_population_plot()
        self.update_history_plot()
        self.update_polar_plot()

    # --- Convergencia ---

    def check_convergence(self):
        best_value = float(np.min(self.obj_values))
        mean_value = float(np.mean(self.obj_values))
        gap = max(0.0, mean_value - best_value)
        threshold = max(
            self.convergence_abs_tol,
            self.convergence_rel_tol * max(1.0, abs(best_value)),
        )
        return gap <= threshold, gap, threshold

    # --- Controle de simulacao ---

    def initialize_run(self):
        self.max_generations = self.get_max_generations()
        self.initialize_population()
        self.obj_values = self.evaluate_population(self.population)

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
                    "convergencia detectada: media e menor valor muito proximos "
                    f"(delta={gap:.6f}, limiar={threshold:.6f})"
                )
            )
            return

        self.running = True
        self.paused = False
        self.set_parameter_widgets_state("disabled")
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal", text="Pausar")
        self.set_status("simulacao em execucao")

        self.timer_id = self.root.after(self.animation_delay_ms, self.step_generation)

    def toggle_pause(self):
        if not self.running:
            return

        self.paused = not self.paused
        if self.paused:
            self.stop_timer()
            self.btn_pause.config(text="Continuar")
            self.set_status("simulacao pausada")
        else:
            self.btn_pause.config(text="Pausar")
            self.set_status("simulacao em execucao")
            self.timer_id = self.root.after(self.animation_delay_ms, self.step_generation)

    def finish_simulation(self, reason="fim da simulacao"):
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
            self.finish_simulation(reason="maximo de geracoes atingido")
            return

        converged, gap, threshold = self.check_convergence()
        if converged:
            self.finish_simulation(
                reason=(
                    "convergencia detectada: media e menor valor muito proximos "
                    f"(delta={gap:.6f}, limiar={threshold:.6f})"
                )
            )
            return

        self.population, self.obj_values = self.build_next_population()

        self.generation += 1
        self.history_mean.append(float(np.mean(self.obj_values)))
        self.history_best.append(float(np.min(self.obj_values)))

        self.update_visuals()

        converged, gap, threshold = self.check_convergence()
        if converged:
            self.finish_simulation(
                reason=(
                    "convergencia detectada: media e menor valor muito proximos "
                    f"(delta={gap:.6f}, limiar={threshold:.6f})"
                )
            )
            return

        if self.generation >= self.max_generations:
            self.finish_simulation(reason="maximo de geracoes atingido")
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

    DifferentialEvolutionLab(root)
    root.mainloop()


if __name__ == "__main__":
    main()
