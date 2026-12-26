"""Данные и графики для сравнения двух методов на одной и той же функции."""
from pathlib import Path
from urllib.request import urlretrieve
from hashlib import sha256

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_svmlight_file
from threadpoolctl import threadpool_limits

from oracles import LogRegL2Oracle
from optimization import gradient_descent, newton

FILES = {"w8a": "w8a", "gisette": "gisette_scale.bz2", "real-sim": "real-sim.bz2"}
BASE_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"


# Если основной сайт недоступен, беру тот же файл из папки data в репозитории курса
COURSE_URL = ("https://gitverse.ru/api/repos/imkarandashev/ML2026_autumn/"
              "raw/branch/master/hw-04-MOMO(new)/data/")
HASHES = {
    "w8a": "6a9fa8fd5f524303240a5db07d4b3d4a51e8b7b4b20a914105d8e3e8c81640f2",
    "gisette": "26d95cd35c9c51d1b25f5741dc95c0482278aab85a90f1920aa6152616b23d41",
    "real-sim": "7cd52374f55ce62e803ef33ca1c44689427c23d481eff64026f8ba9f53b8cc27",
}


def get_file(name):
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    file = folder / FILES[name]
    course_name = "w8a.txt" if name == "w8a" else file.name
    if (folder / course_name).is_file():
        return folder / course_name
    if file.is_file():
        return file

    # Переименовываем только полностью загруженный файл
    temp = folder / (file.name + ".part")
    for url in (BASE_URL + file.name, COURSE_URL + course_name):
        try:
            urlretrieve(url, str(temp))
            if sha256(temp.read_bytes()).hexdigest() != HASHES[name]:
                raise OSError("Файл загрузился не полностью")
            temp.replace(file)
            return file
        except OSError as err:
            temp.unlink(missing_ok=True)
            reason = err

    raise OSError(f"Не удалось скачать {name}. Можно положить {course_name} в data/") from reason


def load_data(name):
    """Файлы из задания подходят напрямую. Если их нет, скачиваем с LIBSVM."""
    file = get_file(name)
    A, b = load_svmlight_file(str(file))

    # У gisette почти вся матрица заполнена, выгоднее обычный массив
    if name == "gisette":
        A = A.toarray()

    return A, b


def compare_methods(name):
    A, b = load_data(name)
    m, n = A.shape
    print(f"{name}   m = {m}, n = {n}, lambda = {1/m:.6g}", flush=True)

    oracle = LogRegL2Oracle(A, b, regcoef=1 / m)
    x0 = np.zeros(n)
    histories = {}

    # Одинаковые условия для обоих методов. Загрузка данных в замер не входит
    with threadpool_limits(limits=8, user_api="blas"):
        for label, method in [("Градиентный спуск", gradient_descent),
                              ("Метод Ньютона", newton)]:
            x_star, status, history = method(oracle, x0, trace=True)
            steps = len(history["func"]) - 1
            ratio = (history["grad_norm"][-1] / history["grad_norm"][0])**2

            print(f"{label}   {status}   шагов {steps}   "
                  f"время {history['time'][-1]:.3f} с   "
                  f"f = {history['func'][-1]:.7f}   R = {ratio:.5e}", flush=True)

            histories[label] = dict(history)
            histories[label]["status"] = status

    return histories


def convergence_plot(name, histories):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), layout="constrained")
    colors = ["#12618f", "#c55524"]

    for (label, history), color in zip(histories.items(), colors):
        t = history["time"]
        norms = np.array(history["grad_norm"])
        ratio = (norms / norms[0])**2

        # В обеих частях графика у одного метода один и тот же цвет
        marker = "o" if label == "Метод Ньютона" else "s"
        for ax, values in zip(axes, [history["func"], ratio]):
            ax.plot(t, values, color=color, label=label, linewidth=2.3,
                    marker=marker, markersize=4, markevery=max(1, len(t) // 14))
            ax.scatter(t[-1], values[-1], s=40, color=color, zorder=3)

    axes[0].set_title("Значение функции")
    axes[0].set_ylabel(r"$f(x_k)$")
    axes[1].set_yscale("log")
    axes[1].set_title("Относительный квадрат нормы градиента")
    axes[1].set_ylabel(r"$\|g_k\|^2\,/\,\|g_0\|^2$")
    axes[1].axhline(1e-5, color="#555b65", ls="--", lw=1.6, label="Порог остановки")

    for ax in axes:
        ax.set_xlabel("Время работы, с")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=9)

    fig.suptitle(name, fontsize=15, fontweight="bold")
    plt.show()
