import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ---------------------------------------------------------------------------
# Instâncias de cidades
# ---------------------------------------------------------------------------

class CityInstance:
    def __init__(self, name, cities):
        self.name = name
        self.cities = np.asarray(cities, dtype=float)  # (N, 2)

    @property
    def n_cities(self):
        return len(self.cities)


def _circle_cities(n, cx=50.0, cy=50.0, r=40.0):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = cx + r * np.cos(angles)
    y = cy + r * np.sin(angles)
    return np.column_stack((x, y))


def _cluster_cities(rng):
    centers = [(20, 20), (80, 20), (20, 80), (80, 80)]
    pts = []
    for cx, cy in centers:
        pts.append(rng.normal(loc=[cx, cy], scale=8.0, size=(5, 2)))
    return np.clip(np.vstack(pts), 5.0, 95.0)


def _grid_cities(rows=4, cols=4):
    xs = np.linspace(15, 85, cols)
    ys = np.linspace(15, 85, rows)
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack((xx.ravel(), yy.ravel()))


def _random_cities(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(5.0, 95.0, size=(n, 2))


_rng_cluster = np.random.default_rng(99)

CITY_INSTANCES = {
    "Circulo (12 cidades)": CityInstance("Circulo 12", _circle_cities(12)),
    "Circulo (20 cidades)": CityInstance("Circulo 20", _circle_cities(20)),
    "Clusters (20 cidades)": CityInstance("Clusters 20", _cluster_cities(_rng_cluster)),
    "Grade (16 cidades)": CityInstance("Grade 16", _grid_cities(4, 4)),
    "Aleatorio (20 cidades)": CityInstance("Aleatorio 20", _random_cities(20, seed=42)),
    "Aleatorio (40 cidades)": CityInstance("Aleatorio 40", _random_cities(40, seed=7)),
}


# ---------------------------------------------------------------------------
# Variantes do ACO
# ---------------------------------------------------------------------------

ACO_VARIANTS = {
    "AS (Sistema de Formigas)": "Todas as formigas depositam feromonio proporcional a 1/L",
    "AS Elitista": "AS + melhor solucao global deposita feromonio extra",
    "ACS (Colonia de Formigas)": (
        "Regra pseudo-aleatoria (q0), atualizacao local de feromonio "
        "e deposito global somente pela melhor solucao encontrada"
    ),
}


# ---------------------------------------------------------------------------
# Laboratório principal
# ---------------------------------------------------------------------------

class AntColonyTSPLab:
    def __init__(self, root):
        self.root = root
        self.root.title("Laboratorio Virtual: Algoritmo de Colonia de Formigas (TSP)")
        self.root.geometry("1400x900")

        # Configuracao inicial
        self.current_instance_name = "Circulo (12 cidades)"
        self.current_instance = CITY_INSTANCES[self.current_instance_name]
        self.max_iterations = 200
        self.animation_delay_ms = 360

        # Estado da simulacao
        self.rng = np.random.default_rng()
        self.running = False
        self.paused = False
        self.timer_id = None

        self.pheromone = None
        self.distance_matrix = None
        self.heuristic_matrix = None
        self.tau0 = 0.0
        self.generation = 0
        self.best_tour = None
        self.best_length = np.inf
        self.last_improvement_gen = 0
        self.history_best = []
        self.history_mean = []
        self.history_iter_best = []

        # Artistas dinamicos (painel esquerdo)
        self.tour_lines = []
        self.pheromone_lines = []
        self.city_scatter = None
        self.city_labels = []
        self.colorbar_obj = None

        self.build_layout()
        self.setup_plots()
        self.reset_simulation_ui()

    # -----------------------------------------------------------------------
    # Layout e widgets
    # -----------------------------------------------------------------------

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
            text="Parametros do ACO",
            font=("Arial", 14, "bold"),
            bg="#f0f0f0",
        ).pack(pady=10)

        # Canvas com scrollbar para o painel de controles
        self._scroll_canvas = tk.Canvas(self.right_frame, bg="#f0f0f0", highlightthickness=0)
        self._scrollbar = tk.Scrollbar(self.right_frame, orient=tk.VERTICAL, command=self._scroll_canvas.yview)
        self._scroll_canvas.configure(yscrollcommand=self._scrollbar.set)

        self._scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.controls_container = tk.Frame(self._scroll_canvas, bg="#f0f0f0", padx=10)
        self._scroll_canvas_window = self._scroll_canvas.create_window(
            (0, 0), window=self.controls_container, anchor="nw",
        )

        self.controls_container.bind("<Configure>", self._on_controls_configure)
        self._scroll_canvas.bind("<Configure>", self._on_canvas_configure)
        self._scroll_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self._scroll_canvas.bind_all("<Button-4>", self._on_mousewheel_linux)
        self._scroll_canvas.bind_all("<Button-5>", self._on_mousewheel_linux)

        # Instancia de cidades
        tk.Label(self.controls_container, text="Instancia de cidades:", bg="#f0f0f0").pack(anchor="w")
        self.combo_instance = ttk.Combobox(
            self.controls_container,
            values=list(CITY_INSTANCES.keys()),
            state="readonly",
        )
        self.combo_instance.set(self.current_instance_name)
        self.combo_instance.pack(fill=tk.X, pady=(0, 2))
        self.combo_instance.bind("<<ComboboxSelected>>", self.on_instance_change)

        self.lbl_n_cities = tk.Label(
            self.controls_container,
            text=f"Numero de cidades: {self.current_instance.n_cities}",
            bg="#e0e0e0",
        )
        self.lbl_n_cities.pack(fill=tk.X, pady=(0, 8))

        # Variante ACO
        tk.Label(self.controls_container, text="Variante ACO:", bg="#f0f0f0").pack(anchor="w")
        self.combo_variant = ttk.Combobox(
            self.controls_container,
            values=list(ACO_VARIANTS.keys()),
            state="readonly",
        )
        self.combo_variant.set("AS (Sistema de Formigas)")
        self.combo_variant.pack(fill=tk.X, pady=(0, 2))
        self.combo_variant.bind("<<ComboboxSelected>>", self.on_variant_change)

        self.lbl_variant_info = tk.Label(
            self.controls_container,
            text=ACO_VARIANTS["AS (Sistema de Formigas)"],
            bg="#e0e0e0",
            wraplength=290,
            justify=tk.LEFT,
        )
        self.lbl_variant_info.pack(fill=tk.X, pady=(0, 8))

        # Numero de formigas
        tk.Label(self.controls_container, text="Numero de formigas:", bg="#f0f0f0").pack(anchor="w")
        self.scale_ants = tk.Scale(
            self.controls_container, from_=5, to=100, orient=tk.HORIZONTAL,
            resolution=1, bg="#f0f0f0",
        )
        self.scale_ants.set(20)
        self.scale_ants.pack(fill=tk.X)

        # Maximo de iteracoes
        tk.Label(self.controls_container, text="Maximo de iteracoes:", bg="#f0f0f0").pack(anchor="w", pady=(8, 0))
        self.scale_max_iter = tk.Scale(
            self.controls_container, from_=50, to=1000, orient=tk.HORIZONTAL,
            resolution=1, bg="#f0f0f0", command=self.on_max_iter_change,
        )
        self.scale_max_iter.set(self.max_iterations)
        self.scale_max_iter.pack(fill=tk.X)

        # Alpha
        tk.Label(self.controls_container, text="Alpha α (importancia do feromonio):", bg="#f0f0f0").pack(anchor="w", pady=(8, 0))
        self.scale_alpha = tk.Scale(
            self.controls_container, from_=0.1, to=5.0, orient=tk.HORIZONTAL,
            resolution=0.1, bg="#f0f0f0",
        )
        self.scale_alpha.set(1.0)
        self.scale_alpha.pack(fill=tk.X)

        # Beta
        tk.Label(self.controls_container, text="Beta β (importancia da heuristica):", bg="#f0f0f0").pack(anchor="w", pady=(8, 0))
        self.scale_beta = tk.Scale(
            self.controls_container, from_=0.1, to=10.0, orient=tk.HORIZONTAL,
            resolution=0.1, bg="#f0f0f0",
        )
        self.scale_beta.set(2.0)
        self.scale_beta.pack(fill=tk.X)

        # Rho
        tk.Label(self.controls_container, text="Rho ρ (taxa de evaporacao):", bg="#f0f0f0").pack(anchor="w", pady=(8, 0))
        self.scale_rho = tk.Scale(
            self.controls_container, from_=0.01, to=0.99, orient=tk.HORIZONTAL,
            resolution=0.01, bg="#f0f0f0",
        )
        self.scale_rho.set(0.5)
        self.scale_rho.pack(fill=tk.X)

        # Q
        tk.Label(self.controls_container, text="Q (constante de feromonio):", bg="#f0f0f0").pack(anchor="w", pady=(8, 0))
        self.scale_Q = tk.Scale(
            self.controls_container, from_=1, to=1000, orient=tk.HORIZONTAL,
            resolution=1, bg="#f0f0f0",
        )
        self.scale_Q.set(100)
        self.scale_Q.pack(fill=tk.X)

        # q0 (parametro ACS)
        self.lbl_q0 = tk.Label(self.controls_container, text="q0 (exploracao vs. explotacao, ACS):", bg="#f0f0f0")
        self.lbl_q0.pack(anchor="w", pady=(8, 0))
        self.scale_q0 = tk.Scale(
            self.controls_container, from_=0.0, to=1.0, orient=tk.HORIZONTAL,
            resolution=0.01, bg="#f0f0f0",
        )
        self.scale_q0.set(0.9)
        self.scale_q0.pack(fill=tk.X)

        # xi (parametro de atualizacao local ACS)
        self.lbl_xi = tk.Label(self.controls_container, text="ξ (taxa de atualizacao local, ACS):", bg="#f0f0f0")
        self.lbl_xi.pack(anchor="w", pady=(8, 0))
        self.scale_xi = tk.Scale(
            self.controls_container, from_=0.01, to=0.99, orient=tk.HORIZONTAL,
            resolution=0.01, bg="#f0f0f0",
        )
        self.scale_xi.set(0.1)
        self.scale_xi.pack(fill=tk.X)

        self.update_acs_params_visibility()

        # Mostrar trilhas de feromonio
        self.show_pheromone_trails_var = tk.BooleanVar(value=True)
        self.check_pheromone_trails = tk.Checkbutton(
            self.controls_container,
            text="Mostrar trilhas de feromonio",
            variable=self.show_pheromone_trails_var,
            bg="#f0f0f0",
            anchor="w",
        )
        self.check_pheromone_trails.pack(fill=tk.X, pady=(10, 2))

        # Botoes
        self.btn_start = tk.Button(
            self.controls_container,
            text="Iniciar Simulacao",
            command=self.start_simulation,
            bg="#cfe8ff",
        )
        self.btn_start.pack(fill=tk.X, pady=(6, 4))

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

        # Estado atual
        self.frame_stats = tk.LabelFrame(
            self.controls_container, text="Estado Atual", bg="#f0f0f0",
        )
        self.frame_stats.pack(fill=tk.X, pady=(12, 0))

        self.lbl_iteration = tk.Label(
            self.frame_stats, text=f"Iteracao: 0/{self.max_iterations}", bg="#f0f0f0",
        )
        self.lbl_iteration.pack(anchor="w", padx=6, pady=(4, 0))

        self.lbl_best_length = tk.Label(self.frame_stats, text="Melhor rota: -", bg="#f0f0f0")
        self.lbl_best_length.pack(anchor="w", padx=6)

        self.lbl_mean_length = tk.Label(self.frame_stats, text="Media da colonia: -", bg="#f0f0f0")
        self.lbl_mean_length.pack(anchor="w", padx=6)

        self.lbl_stagnation = tk.Label(self.frame_stats, text="Estagnacao: -", bg="#f0f0f0")
        self.lbl_stagnation.pack(anchor="w", padx=6)

        self.lbl_status = tk.Label(
            self.frame_stats,
            text="Status: pronto",
            bg="#f0f0f0",
            wraplength=285,
            justify=tk.LEFT,
        )
        self.lbl_status.pack(anchor="w", padx=6, pady=(2, 6))

    # -----------------------------------------------------------------------
    # Scroll helpers
    # -----------------------------------------------------------------------

    def _on_controls_configure(self, _=None):
        self._scroll_canvas.configure(scrollregion=self._scroll_canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self._scroll_canvas.itemconfig(self._scroll_canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        self._scroll_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_mousewheel_linux(self, event):
        if event.num == 4:
            self._scroll_canvas.yview_scroll(-3, "units")
        elif event.num == 5:
            self._scroll_canvas.yview_scroll(3, "units")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------

    def setup_plots(self):
        # Painel esquerdo: mapa de cidades
        self.fig_main = plt.Figure(figsize=(6, 6), dpi=100)
        self.ax_main = self.fig_main.add_subplot(111)
        self.canvas_main = FigureCanvasTkAgg(self.fig_main, master=self.left_frame)
        self.canvas_main.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Painel central: historico + heatmap de feromonio
        self.fig_center = plt.Figure(figsize=(6, 6), dpi=100)
        gs = self.fig_center.add_gridspec(
            2, 2,
            height_ratios=[1, 1],
            width_ratios=[20, 1],
            hspace=0.5,
            wspace=0.25,
        )
        self.ax_history = self.fig_center.add_subplot(gs[0, :])
        self.ax_pheromone = self.fig_center.add_subplot(gs[1, 0])
        self.ax_pheromone_cbar = self.fig_center.add_subplot(gs[1, 1])
        self.canvas_center = FigureCanvasTkAgg(self.fig_center, master=self.center_frame)
        self.canvas_center.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.draw_city_map()
        self.reset_history_plot()
        self.reset_pheromone_plot()

    def draw_city_map(self):
        self.ax_main.clear()
        cities = self.current_instance.cities
        self.ax_main.scatter(
            cities[:, 0], cities[:, 1],
            s=60, c="#1f77b4", zorder=3, edgecolors="black", linewidths=0.5,
        )
        for i, (x, y) in enumerate(cities):
            self.ax_main.annotate(
                str(i), (x, y),
                textcoords="offset points", xytext=(5, 5),
                fontsize=7, color="#333333",
            )
        self.ax_main.set_title(f"Mapa de cidades: {self.current_instance.name}")
        self.ax_main.set_xlabel("x")
        self.ax_main.set_ylabel("y")
        self.ax_main.set_xlim(0, 100)
        self.ax_main.set_ylim(0, 100)
        self.ax_main.set_aspect("equal", adjustable="box")
        self.ax_main.grid(True, linestyle=":", alpha=0.4)
        self.canvas_main.draw_idle()

    def reset_history_plot(self):
        self.ax_history.clear()
        self.ax_history.set_title("Evolucao do comprimento da rota")
        self.ax_history.set_xlabel("Iteracao")
        self.ax_history.set_ylabel("Comprimento")
        self.ax_history.grid(True, linestyle="--", alpha=0.5)
        self.canvas_center.draw_idle()

    def reset_pheromone_plot(self):
        self.ax_pheromone.clear()
        self.ax_pheromone_cbar.clear()
        self.ax_pheromone_cbar.set_visible(False)
        self.ax_pheromone.set_title("Matriz de feromonio")
        self.ax_pheromone.set_xlabel("Cidade")
        self.ax_pheromone.set_ylabel("Cidade")
        self.colorbar_obj = None
        self.canvas_center.draw_idle()

    # -----------------------------------------------------------------------
    # Callbacks de UI
    # -----------------------------------------------------------------------

    def on_instance_change(self, _=None):
        self.reset_simulation()

    def on_variant_change(self, _=None):
        variant = self.combo_variant.get()
        self.lbl_variant_info.config(text=ACO_VARIANTS.get(variant, ""))
        self.update_acs_params_visibility()

    def update_acs_params_visibility(self):
        is_acs = self.combo_variant.get() == "ACS (Colonia de Formigas)"
        state = "normal" if is_acs else "disabled"
        self.scale_q0.config(state=state)
        self.scale_xi.config(state=state)

    def on_max_iter_change(self, _=None):
        if not self.running:
            self.lbl_iteration.config(text=f"Iteracao: 0/{self.get_max_iterations()}")

    # -----------------------------------------------------------------------
    # Getters
    # -----------------------------------------------------------------------

    def get_n_ants(self):
        return int(self.scale_ants.get())

    def get_max_iterations(self):
        return int(self.scale_max_iter.get())

    def get_alpha(self):
        return float(self.scale_alpha.get())

    def get_beta(self):
        return float(self.scale_beta.get())

    def get_rho(self):
        return float(self.scale_rho.get())

    def get_Q(self):
        return float(self.scale_Q.get())

    def get_variant(self):
        return self.combo_variant.get()

    def get_q0(self):
        return float(self.scale_q0.get())

    def get_xi(self):
        return float(self.scale_xi.get())

    # -----------------------------------------------------------------------
    # Controle de estado
    # -----------------------------------------------------------------------

    def update_current_instance_from_ui(self):
        name = self.combo_instance.get()
        if name in CITY_INSTANCES:
            self.current_instance_name = name
        self.current_instance = CITY_INSTANCES[self.current_instance_name]

    def set_parameter_widgets_state(self, state):
        self.scale_ants.config(state=state)
        self.scale_max_iter.config(state=state)
        self.scale_alpha.config(state=state)
        self.scale_beta.config(state=state)
        self.scale_rho.config(state=state)
        self.scale_Q.config(state=state)
        if state == "normal":
            self.combo_instance.config(state="readonly")
            self.combo_variant.config(state="readonly")
            self.update_acs_params_visibility()
        else:
            self.combo_instance.config(state="disabled")
            self.combo_variant.config(state="disabled")
            self.scale_q0.config(state=state)
            self.scale_xi.config(state=state)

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
        self.update_current_instance_from_ui()
        self.lbl_n_cities.config(text=f"Numero de cidades: {self.current_instance.n_cities}")
        self.lbl_iteration.config(text=f"Iteracao: 0/{self.get_max_iterations()}")
        self.lbl_best_length.config(text="Melhor rota: -")
        self.lbl_mean_length.config(text="Media da colonia: -")
        self.lbl_stagnation.config(text="Estagnacao: -")
        self.set_status("pronto")

    def reset_simulation(self):
        self.running = False
        self.paused = False
        self.stop_timer()
        self.update_current_instance_from_ui()
        self.set_parameter_widgets_state("normal")

        self.pheromone = None
        self.distance_matrix = None
        self.heuristic_matrix = None
        self.tau0 = 0.0
        self.generation = 0
        self.best_tour = None
        self.best_length = np.inf
        self.last_improvement_gen = 0
        self.history_best = []
        self.history_mean = []
        self.history_iter_best = []

        self.remove_dynamic_artists()
        self.draw_city_map()
        self.reset_history_plot()
        self.reset_pheromone_plot()

        self.btn_start.config(state="normal", text="Iniciar Simulacao")
        self.btn_pause.config(state="disabled", text="Pausar")

        self.reset_simulation_ui()

    def remove_dynamic_artists(self):
        for line in self.tour_lines:
            try:
                line.remove()
            except (ValueError, RuntimeError):
                pass
        self.tour_lines = []

        for line in self.pheromone_lines:
            try:
                line.remove()
            except (ValueError, RuntimeError):
                pass
        self.pheromone_lines = []

    # -----------------------------------------------------------------------
    # Núcleo do algoritmo ACO
    # -----------------------------------------------------------------------

    def compute_distance_matrix(self):
        cities = self.current_instance.cities
        n = len(cities)
        diff = cities[:, np.newaxis, :] - cities[np.newaxis, :, :]  # (n, n, 2)
        dist = np.sqrt((diff ** 2).sum(axis=2))
        return dist

    def greedy_tour_length(self):
        n = self.current_instance.n_cities
        visited = np.zeros(n, dtype=bool)
        current = 0
        visited[current] = True
        length = 0.0
        for _ in range(n - 1):
            d = self.distance_matrix[current].copy()
            d[visited] = np.inf
            next_city = int(np.argmin(d))
            length += self.distance_matrix[current, next_city]
            current = next_city
            visited[current] = True
        length += self.distance_matrix[current, 0]
        return length

    def initialize_pheromones(self):
        n = self.current_instance.n_cities
        self.distance_matrix = self.compute_distance_matrix()

        # Heurística η[i][j] = 1/d[i][j] (evita divisão por zero na diagonal)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.heuristic_matrix = np.where(
                self.distance_matrix > 0, 1.0 / self.distance_matrix, 0.0
            )

        # τ₀ = 1 / (N * L_greedy)
        L_greedy = self.greedy_tour_length()
        self.tau0 = 1.0 / max(n * L_greedy, 1e-12)

        self.pheromone = np.full((n, n), self.tau0, dtype=float)
        np.fill_diagonal(self.pheromone, 0.0)

    def compute_tour_length(self, tour):
        cities = tour
        n = len(cities)
        total = sum(
            self.distance_matrix[cities[i], cities[(i + 1) % n]]
            for i in range(n)
        )
        return total

    def construct_ant_tour(self):
        n = self.current_instance.n_cities
        alpha = self.get_alpha()
        beta = self.get_beta()
        variant = self.get_variant()
        is_acs = variant == "ACS (Colonia de Formigas)"

        if is_acs:
            q0 = self.get_q0()
            xi = self.get_xi()

        start = int(self.rng.integers(0, n))
        tour = [start]
        visited = np.zeros(n, dtype=bool)
        visited[start] = True

        for _ in range(n - 1):
            current = tour[-1]
            tau_row = self.pheromone[current]
            eta_row = self.heuristic_matrix[current]

            attractiveness = (tau_row ** alpha) * (eta_row ** beta)
            attractiveness[visited] = 0.0

            total = attractiveness.sum()
            if total <= 0.0:
                # fallback: escolhe aleatoriamente entre nao visitados
                candidates = np.where(~visited)[0]
                next_city = int(self.rng.choice(candidates))
            elif is_acs and self.rng.random() < q0:
                # ACS: regra pseudo-aleatoria — explotacao deterministica
                next_city = int(np.argmax(attractiveness))
            else:
                # Regra proporcional aleatoria padrao
                probs = attractiveness / total
                next_city = int(self.rng.choice(n, p=probs))

            tour.append(next_city)
            visited[next_city] = True

            # ACS: atualizacao local de feromonio
            if is_acs:
                self.pheromone[current][next_city] = (
                    (1.0 - xi) * self.pheromone[current][next_city] + xi * self.tau0
                )
                self.pheromone[next_city][current] = self.pheromone[current][next_city]

        return tour

    def update_pheromones(self, all_tours, all_lengths):
        rho = self.get_rho()
        Q = self.get_Q()
        variant = self.get_variant()

        # Evaporação
        self.pheromone *= (1.0 - rho)
        self.pheromone[self.pheromone < 1e-10] = 1e-10

        n = self.current_instance.n_cities

        if variant == "AS (Sistema de Formigas)":
            # Todas as formigas depositam
            for tour, length in zip(all_tours, all_lengths):
                delta = Q / length
                for k in range(n):
                    i, j = tour[k], tour[(k + 1) % n]
                    self.pheromone[i][j] += delta
                    self.pheromone[j][i] += delta

        elif variant == "AS Elitista":
            # Todas depositam (como AS)
            for tour, length in zip(all_tours, all_lengths):
                delta = Q / length
                for k in range(n):
                    i, j = tour[k], tour[(k + 1) % n]
                    self.pheromone[i][j] += delta
                    self.pheromone[j][i] += delta
            # Melhor global deposita extra com peso e = n_cities
            if self.best_tour is not None:
                e = n
                delta_elite = e * Q / self.best_length
                for k in range(n):
                    i, j = self.best_tour[k], self.best_tour[(k + 1) % n]
                    self.pheromone[i][j] += delta_elite
                    self.pheromone[j][i] += delta_elite

        elif variant == "ACS (Colonia de Formigas)":
            # ACS: somente o melhor global deposita feromonio
            # τ(i,j) ← (1-ρ)·τ(i,j) + ρ·Δτ, onde Δτ = 1/L_best
            # A evaporacao global ja foi feita acima; aqui deposita nas arestas do melhor global
            if self.best_tour is not None:
                delta = 1.0 / self.best_length
                for k in range(n):
                    i, j = self.best_tour[k], self.best_tour[(k + 1) % n]
                    self.pheromone[i][j] += rho * delta
                    self.pheromone[j][i] += rho * delta

    def build_next_generation(self):
        n_ants = self.get_n_ants()
        all_tours = []
        all_lengths = []

        for _ in range(n_ants):
            tour = self.construct_ant_tour()
            length = self.compute_tour_length(tour)
            all_tours.append(tour)
            all_lengths.append(length)

        all_lengths_arr = np.array(all_lengths)

        # Atualiza melhor global
        best_idx = int(np.argmin(all_lengths_arr))
        if all_lengths_arr[best_idx] < self.best_length:
            self.best_length = float(all_lengths_arr[best_idx])
            self.best_tour = list(all_tours[best_idx])
            self.last_improvement_gen = self.generation

        self.update_pheromones(all_tours, all_lengths_arr.tolist())

        return all_lengths_arr

    # -----------------------------------------------------------------------
    # Convergência
    # -----------------------------------------------------------------------

    def check_convergence(self):
        stagnation_limit = min(50, max(10, self.max_iterations // 5))
        stagnated_for = self.generation - self.last_improvement_gen
        return stagnated_for >= stagnation_limit, stagnated_for, stagnation_limit

    # -----------------------------------------------------------------------
    # Visualizações
    # -----------------------------------------------------------------------

    def update_stats_labels(self, mean_length):
        stagnated_for = self.generation - self.last_improvement_gen
        stagnation_limit = min(50, max(10, self.max_iterations // 5))

        self.lbl_iteration.config(text=f"Iteracao: {self.generation}/{self.max_iterations}")
        self.lbl_best_length.config(text=f"Melhor rota: {self.best_length:.2f}")
        self.lbl_mean_length.config(text=f"Media da colonia: {mean_length:.2f}")
        self.lbl_stagnation.config(text=f"Estagnacao: {stagnated_for}/{stagnation_limit} iter.")

    def update_city_plot(self):
        self.remove_dynamic_artists()

        cities = self.current_instance.cities
        n = self.current_instance.n_cities

        # Trilhas de feromônio (arestas mais feromonosas)
        if self.show_pheromone_trails_var.get() and self.pheromone is not None:
            tau = self.pheromone.copy()
            np.fill_diagonal(tau, 0.0)
            tau_max = tau.max()
            if tau_max > 0:
                tau_norm = tau / tau_max
                threshold = 0.25  # mostra somente arestas com feromônio acima de 25% do máximo
                rows, cols = np.where((tau_norm > threshold) & (np.triu(np.ones((n, n), dtype=bool), k=1)))
                for i, j in zip(rows, cols):
                    lw = 0.3 + 2.5 * tau_norm[i, j]
                    (line,) = self.ax_main.plot(
                        [cities[i, 0], cities[j, 0]],
                        [cities[i, 1], cities[j, 1]],
                        color="#aaaaaa", linewidth=lw, alpha=0.6, zorder=1,
                    )
                    self.pheromone_lines.append(line)

        # Melhor rota
        if self.best_tour is not None:
            tour = self.best_tour + [self.best_tour[0]]  # fechar ciclo
            xs = [cities[c, 0] for c in tour]
            ys = [cities[c, 1] for c in tour]
            (line,) = self.ax_main.plot(
                xs, ys, "-", color="red", linewidth=2.0, alpha=0.9, zorder=2, label="Melhor rota",
            )
            self.tour_lines.append(line)

        self.ax_main.set_title(
            f"{self.current_instance.name}: melhor rota (iter. {self.generation})"
            f"  L={self.best_length:.2f}"
        )

        legend = self.ax_main.get_legend()
        if legend is not None:
            legend.remove()
        self.ax_main.legend(loc="upper right", fontsize="small")

        self.canvas_main.draw_idle()

    def update_history_plot(self):
        self.ax_history.clear()
        self.ax_history.set_title("Evolucao do comprimento da rota")
        self.ax_history.set_xlabel("Iteracao")
        self.ax_history.set_ylabel("Comprimento")
        self.ax_history.grid(True, linestyle="--", alpha=0.5)

        iters = np.arange(len(self.history_mean))
        self.ax_history.plot(iters, self.history_mean, "b-", linewidth=1.5, label="Media colonia")
        self.ax_history.plot(iters, self.history_iter_best, "r-", linewidth=1.5, label="Melhor iteracao")
        self.ax_history.plot(iters, self.history_best, "g--", linewidth=1.5, label="Melhor global")
        self.ax_history.legend(loc="upper right", fontsize="small")

        self.canvas_center.draw_idle()

    def update_pheromone_plot(self):
        self.ax_pheromone.clear()

        if self.pheromone is None:
            self.ax_pheromone_cbar.clear()
            self.ax_pheromone_cbar.set_visible(False)
            self.colorbar_obj = None
            self.canvas_center.draw_idle()
            return

        self.ax_pheromone_cbar.clear()
        self.ax_pheromone_cbar.set_visible(True)

        im = self.ax_pheromone.imshow(self.pheromone, cmap="YlOrRd", aspect="auto")
        self.colorbar_obj = self.fig_center.colorbar(im, cax=self.ax_pheromone_cbar)
        self.ax_pheromone.set_title(f"Matriz de feromonio (iter. {self.generation})", fontsize=9)
        self.ax_pheromone.set_xlabel("Cidade", fontsize=8)
        self.ax_pheromone.set_ylabel("Cidade", fontsize=8)

        n = self.current_instance.n_cities
        if n <= 20:
            self.ax_pheromone.set_xticks(range(n))
            self.ax_pheromone.set_yticks(range(n))
            self.ax_pheromone.tick_params(axis="both", labelsize=6)
        else:
            step = max(1, n // 10)
            ticks = list(range(0, n, step))
            self.ax_pheromone.set_xticks(ticks)
            self.ax_pheromone.set_yticks(ticks)
            self.ax_pheromone.tick_params(axis="both", labelsize=6)

        self.canvas_center.draw_idle()

    def update_visuals(self, mean_length):
        self.update_stats_labels(mean_length)
        self.update_city_plot()
        self.update_history_plot()
        self.update_pheromone_plot()

    # -----------------------------------------------------------------------
    # Controle de simulação
    # -----------------------------------------------------------------------

    def initialize_run(self):
        self.max_iterations = self.get_max_iterations()
        self.initialize_pheromones()

        self.generation = 0
        self.best_tour = None
        self.best_length = np.inf
        self.last_improvement_gen = 0
        self.history_best = []
        self.history_mean = []
        self.history_iter_best = []

        # Geração 0: construir tours iniciais para popular historico
        n_ants = self.get_n_ants()
        all_tours = []
        all_lengths = []
        for _ in range(n_ants):
            tour = self.construct_ant_tour()
            length = self.compute_tour_length(tour)
            all_tours.append(tour)
            all_lengths.append(length)
        all_lengths_arr = np.array(all_lengths)

        best_idx = int(np.argmin(all_lengths_arr))
        self.best_length = float(all_lengths_arr[best_idx])
        self.best_tour = list(all_tours[best_idx])
        self.last_improvement_gen = 0

        # Atualizar feromonios ja na geracao 0
        self.update_pheromones(all_tours, all_lengths_arr.tolist())

        mean_length = float(np.mean(all_lengths_arr))
        iter_best = float(all_lengths_arr[best_idx])

        self.history_mean.append(mean_length)
        self.history_iter_best.append(iter_best)
        self.history_best.append(self.best_length)

        self.update_visuals(mean_length)

    def start_simulation(self):
        self.reset_simulation()
        self.initialize_run()

        converged, stag, lim = self.check_convergence()
        if converged:
            self.finish_simulation(reason=f"convergencia por estagnacao ({stag}/{lim} iter.)")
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

        if self.generation >= self.max_iterations:
            self.finish_simulation(reason="maximo de iteracoes atingido")
            return

        converged, stag, lim = self.check_convergence()
        if converged:
            self.finish_simulation(reason=f"convergencia por estagnacao ({stag}/{lim} iter.)")
            return

        all_lengths_arr = self.build_next_generation()
        self.generation += 1

        mean_length = float(np.mean(all_lengths_arr))
        iter_best = float(np.min(all_lengths_arr))

        self.history_mean.append(mean_length)
        self.history_iter_best.append(iter_best)
        self.history_best.append(self.best_length)

        self.update_visuals(mean_length)

        converged, stag, lim = self.check_convergence()
        if converged:
            self.finish_simulation(reason=f"convergencia por estagnacao ({stag}/{lim} iter.)")
            return

        if self.generation >= self.max_iterations:
            self.finish_simulation(reason="maximo de iteracoes atingido")
            return

        self.timer_id = self.root.after(self.animation_delay_ms, self.step_generation)


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------

def main():
    root = tk.Tk()
    try:
        root.state("zoomed")
    except Exception:
        try:
            root.attributes("-zoomed", True)
        except Exception:
            pass

    AntColonyTSPLab(root)
    root.mainloop()


if __name__ == "__main__":
    main()
