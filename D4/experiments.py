"""Эксперименты 3 и 4 на квадратичных функциях."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import diags

from optimization import gradient_descent
from oracles import QuadraticOracle
from plot_trajectory_2d import plot_levels, plot_trajectory


def trajectories():
    starts = [np.array([4., 2.]), np.array([-3., 0.])]
    colors = ["#08698f", "#c25517"]
    names = ["Постоянный шаг", "Армихо", "Вульф"]
    records = []

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))

    for row, kappa in enumerate([2, 30]):
        # Матрица диагональная, её собственные значения равны 1 и kappa
        A = np.diag([1., kappa])
        oracle = QuadraticOracle(A, np.zeros(2))

        steps = [{"method": "Constant", "c": 1 / kappa},
                 {"method": "Armijo"}, {"method": "Wolfe"}]

        for col, options in enumerate(steps):
            ax = axes[row, col]
            plt.sca(ax)
            levels = [0.5, 2, 5, 10, 15] if kappa == 2 else [1, 4, 10, 25, 50, 75]

            plot_levels(oracle.func, [-4.7, 4.7], [-2.7, 2.7], levels)

            for start, color in zip(starts, colors):
                # Разница между запусками только в начальной точке или правиле шага
                x, status, history = gradient_descent(
                    oracle, start, tolerance=1e-5,
                    line_search_options=options, trace=True
                )
                if status != "success":
                    raise RuntimeError(status)

                label = f"Старт ({start[0]:g}, {start[1]:g})"
                trajectory = history["x"]
                plot_trajectory(oracle.func, trajectory, label=label)
                ax.lines[-1].set_color(color)
                ax.scatter(*start, s=48, color=color, zorder=4)
                records.append([kappa, names[col], label, len(trajectory) - 1])

            ax.scatter(0, 0, marker="*", color="#17293a", s=115,
                       label="Минимум", zorder=5)
            ax.set_title(f"κ = {kappa}  ·  {names[col]}", fontsize=12)
            ax.set_xlabel(r"$x_1$")
            ax.set_ylabel(r"$x_2$")
            ax.set_aspect("equal", adjustable="box")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    plt.show()

    # В историю входит и стартовая точка, поэтому число шагов на единицу меньше
    table = pd.DataFrame(records, columns=["κ", "Шаг", "Старт", "Итерации"])
    return table.pivot(index=["κ", "Шаг"], columns="Старт", values="Итерации")


def conditioning(seed=42, repeats=6):
    rng = np.random.default_rng(seed)
    dimensions = [10, 100, 1000]
    kappas = np.array([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    colors = ["#0b638d", "#b7471c", "#18724f"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    medians = {}

    for n, color in zip(dimensions, colors):
        runs = []

        for repeat in range(repeats):
            counts = []

            for kappa in kappas:
                # Первое и последнее значения нужны, чтобы max(a) / min(a) = kappa
                a = rng.uniform(1, kappa, size=n)
                a[0] = 1
                a[-1] = kappa

                A = diags(a, format="dia")
                b = rng.normal(size=n)
                oracle = QuadraticOracle(A, b)

                options = {"method": "Constant", "c": 1 / kappa}
                x, status, history = gradient_descent(
                    oracle, np.zeros(n), tolerance=1e-5,
                    line_search_options=options, trace=True
                )
                if status != "success":
                    raise RuntimeError(status)

                counts.append(len(history["func"]) - 1)

            runs.append(counts)
            ax.plot(kappas, counts, color=color, linewidth=1.6, alpha=0.25)

        # Для каждого kappa нахожу медиану по шести случайным задачам
        median = np.median(runs, axis=0)
        medians[f"n = {n}"] = median
        ax.plot(kappas, median, "o-", color=color, linewidth=2.8,
                markersize=5, label=f"n = {n}")

    ax.set_xticks(kappas)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Число обусловленности κ")
    ax.set_ylabel("Число итераций до остановки")
    ax.set_title("Как обусловленность влияет на число шагов градиентного спуска")
    ax.legend(title="Медианы")
    ax.grid(alpha=0.22)
    fig.tight_layout()
    plt.show()

    table = pd.DataFrame(medians, index=kappas)
    table.index.name = "κ"
    return table
