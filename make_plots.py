"""Генерация всех графиков и схем для курсовой работы (AMD RDRAND, Стрибог, Python MT19937)."""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

BASE_DIR = r"C:\Users\ikuza\Downloads\vuz-curs"
RESULTS_PATH = os.path.join(BASE_DIR, "results", "experiment_results.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
})


def make_requirements_graph() -> None:
    """Строгая академическая блок-схема требований к генераторам случайных чисел (в стиле ГОСТ)."""
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def draw_rect(cx, cy, w, h, title, body="", fill="#ffffff", lw=1.2):
        rect = patches.Rectangle(
            (cx - w / 2, cy - h / 2), w, h,
            facecolor=fill, edgecolor="#000000", linewidth=lw
        )
        ax.add_patch(rect)
        if body:
            ax.text(cx, cy + h * 0.25, title, ha="center", va="center",
                    fontsize=10, fontweight="bold", color="#000000")
            ax.plot([cx - w / 2, cx + w / 2], [cy + h * 0.06, cy + h * 0.06],
                    color="#000000", linewidth=0.7)
            ax.text(cx, cy - h * 0.20, body, ha="center", va="center",
                    fontsize=8.6, color="#111111", linespacing=1.35)
        else:
            ax.text(cx, cy, title, ha="center", va="center",
                    fontsize=10.8, fontweight="bold", color="#000000")

    def arrow_down(x, y1, y2):
        ax.annotate(
            "", xy=(x, y2), xytext=(x, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#000000", shrinkA=0, shrinkB=0)
        )

    # Уровень 0: корневой узел
    draw_rect(5.25, 4.95, 6.6, 0.72, "Требования к генератору случайных чисел", fill="#efefef", lw=1.4)

    # Ортогональная шина разветвления
    y_bus = 4.25
    ax.plot([5.25, 5.25], [4.59, y_bus], color="#000000", linewidth=1.1)
    xs = [1.75, 5.25, 8.75]
    ax.plot([xs[0], xs[-1]], [y_bus, y_bus], color="#000000", linewidth=1.1)
    for x in xs:
        arrow_down(x, y_bus, 3.85)

    # Уровень 1: три требования
    level1 = [
        (xs[0], 3.12, "1. Равномерность",
         "Равновероятность 0 и 1;\nоднородность на [0; 1);\nотсутствие корреляций"),
        (xs[1], 3.12, "2. Непредсказуемость",
         "Невозможность прогноза битов\nи восстановления состояния\nпо перехваченным выходам"),
        (xs[2], 3.12, "3. Невоспроизводимость",
         "Уникальность потока при\nкаждом запуске; опора на\nисточник энтропии"),
    ]
    for cx, cy, ttl, bdy in level1:
        draw_rect(cx, cy, 3.15, 1.46, ttl, bdy, fill="#ffffff", lw=1.1)

    # Стрелки к уровню 2
    for x in xs:
        arrow_down(x, 2.39, 1.88)

    # Уровень 2: проверка и соответствие
    level2 = [
        (xs[0], 1.12, "Проверка и выполнение",
         "Хи-квадрат, Колмогоров-Смирнов,\nпакет NIST SP 800-22.\nВыполняют: AMD, Стрибог, Python"),
        (xs[1], 1.12, "Проверка и выполнение",
         "Атаки восстановления состояния,\nобращение функции закалки.\nВыполняют: AMD, Стрибог"),
        (xs[2], 1.12, "Проверка и выполнение",
         "Сравнение повторных запусков,\nсистемный или аппаратный шум.\nВыполняют: AMD, Стрибог*"),
    ]
    for cx, cy, ttl, bdy in level2:
        draw_rect(cx, cy, 3.15, 1.50, ttl, bdy, fill="#fafafa", lw=1.0)

    ax.text(
        5.25, 0.14,
        "* Стрибог невоспроизводим при инициализации от системного источника энтропии.",
        ha="center", va="center", fontsize=8.3, style="italic", color="#333333"
    )

    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(FIG_DIR, "fig_requirements_graph.png"), dpi=300)
    plt.close(fig)


def make_autocorr_lsb_plot(data: dict) -> None:
    """Рисунок 2: модуль автокорреляции (лаг 1) и частота смены младшего значащего бита."""
    amd = data["generators"]["amd_rdrand"]["basic_stats"]
    strb = data["generators"]["streebog_drbg"]["basic_stats"]
    py = data["generators"]["python_mt19937"]["basic_stats"]

    names = ["AMD\nRDRAND", "Стрибог\n(ГОСТ)", "Python\n(MT19937)"]
    ac = [
        abs(amd["autocorr_r1"]) * 1000.0,
        abs(strb["autocorr_r1"]) * 1000.0,
        abs(py["autocorr_r1"]) * 1000.0,
    ]
    lsb = [amd["lsb_switch_pct"], strb["lsb_switch_pct"], py["lsb_switch_pct"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)

    bars1 = ax1.bar(names, ac, width=0.5, color=["#2f855a", "#2b6cb0", "#4a5568"])
    ax1.axhline(3.0, color="#c53030", linestyle="--", linewidth=1.2, label="Статистический порог (3 / √N)")
    ax1.set_title("Модуль автокорреляции (лаг 1), x10^-3", fontsize=10)
    ax1.set_ylabel("|r(1)|, x10^-3")
    ax1.set_ylim(0, 3.8)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)
    for b, v in zip(bars1, ac):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(names, lsb, width=0.5, color=["#2f855a", "#2b6cb0", "#4a5568"])
    ax2.axhline(50.0, color="#2b6cb0", linestyle="--", linewidth=1.2, label="Теоретический уровень (50 %)")
    ax2.set_title("Частота смены младшего значащего бита, %", fontsize=10)
    ax2.set_ylabel("Доля смен бита, %")
    ax2.set_ylim(0, 68)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)
    for b, v in zip(bars2, lsb):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f} %", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_autocorr_lsb.png"), dpi=300)
    plt.close(fig)


def make_nist_heatmap(data: dict) -> None:
    """Рисунок 3: Тепловая карта тестов NIST SP 800-22 (строго от красного к зелёному, без синего)."""
    amd_tests = data["generators"]["amd_rdrand"]["nist"]["tests"]
    strb_tests = data["generators"]["streebog_drbg"]["nist"]["tests"]
    py_tests = data["generators"]["python_mt19937"]["nist"]["tests"]

    keys = [
        "monobit", "block_freq", "runs", "longest_run", "matrix_rank",
        "spectral_dft", "non_overlap", "serial", "approx_entropy", "cusum_fwd"
    ]
    row_labels = [
        "Частотный побитовый",
        "Блочный частотный",
        "Тест серий",
        "Максимальная серия единиц",
        "Ранг бинарных матриц",
        "Спектральный (Фурье)",
        "Неперекрывающиеся шаблоны",
        "Последовательный тест",
        "Приближенная энтропия",
        "Кумулятивные суммы",
    ]
    col_labels = [
        "AMD RDRAND",
        "Стрибог\n(ГОСТ Р 34.11-2012)",
        "Python random\n(MT19937)",
    ]

    matrix = np.zeros((len(keys), 3), dtype=np.float64)
    for i, k in enumerate(keys):
        matrix[i, 0] = amd_tests[k]["pass_pct"]
        matrix[i, 1] = strb_tests[k]["pass_pct"]
        matrix[i, 2] = py_tests[k]["pass_pct"]

    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=300)
    cmap = plt.get_cmap("RdYlGn")
    im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(col_labels, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9.2)
    ax.set_title("Доля последовательностей, прошедших тесты NIST SP 800-22 (%)", fontsize=10.8, pad=10)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            txt_color = "#111111" if val >= 35.0 else "#ffffff"
            ax.text(j, i, f"{val:.0f} %", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Успешность, % (от красного 0 % к зеленому 100 %)", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_nist_heatmap.png"), dpi=300)
    plt.close(fig)


def make_pvalues_hist(data: dict) -> None:
    """Рисунок 4: распределение значений вероятности согласия по 10 тестам NIST для трех генераторов."""
    amd_dec = data["generators"]["amd_rdrand"]["nist"]["all_pvalues_deciles"]
    strb_dec = data["generators"]["streebog_drbg"]["nist"]["all_pvalues_deciles"]
    py_dec = data["generators"]["python_mt19937"]["nist"]["all_pvalues_deciles"]
    centers = np.linspace(0.05, 0.95, 10)

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=300, sharey=True)
    for ax, dec, title, col in [
        (axes[0], amd_dec, "AMD RDRAND", "#2f855a"),
        (axes[1], strb_dec, "Стрибог (ГОСТ)", "#2b6cb0"),
        (axes[2], py_dec, "Python MT19937", "#4a5568"),
    ]:
        ax.bar(centers, dec, width=0.088, color=col, alpha=0.88, edgecolor="#222222", linewidth=0.5)
        ax.axhline(100.0, color="#c53030", linestyle="--", linewidth=1.2, label="Уровень 100")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Интервал p-value", fontsize=9)
        ax.set_xlim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Количество попаданий")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_pvalues_hist.png"), dpi=300)
    plt.close(fig)


def make_predictability_plot(data: dict) -> None:
    """Рисунок 5: точность прогноза следующих битов при росте числа перехваченных 32-битных слов."""
    pred = data["predictability"]
    ks = [str(k) for k in pred["k_points"]]
    x = np.arange(len(ks))
    mt_acc = pred["python_mt19937"]["curve_bit_accuracy_pct"]
    amd_acc = pred["amd_rdrand"]["curve_bit_accuracy_pct"]
    strb_acc = pred["streebog_drbg"]["curve_bit_accuracy_pct"]

    fig, ax = plt.subplots(figsize=(8.8, 4.3), dpi=300)
    ax.plot(x, mt_acc, marker="s", linewidth=2.2, color="#c53030", label="Python random (MT19937: восстановление на 624 словах)")
    ax.plot(x, amd_acc, marker="o", linewidth=1.9, color="#2f855a", label="AMD RDRAND (эмпирический тест прогноза)")
    ax.plot(x, strb_acc, marker="^", linestyle="--", linewidth=1.9, color="#2b6cb0", label="Стрибог ГОСТ Р 34.11-2012 (эмпирический тест прогноза)")

    ax.set_xticks(x)
    ax.set_xticklabels(ks)
    ax.set_xlabel("Число перехваченных 32-битных слов, штук")
    ax.set_ylabel("Точность предсказания следующих битов, %")
    ax.set_title("Точность прогноза последовательности при перехвате выходов", fontsize=10.8)
    ax.set_ylim(42, 106)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", fontsize=8.6)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_predictability.png"), dpi=300)
    plt.close(fig)


def make_montecarlo_plot(data: dict) -> None:
    """Рисунок 6: сравнение средней абсолютной ошибки в задачах метода Монте-Карло."""
    amd_mc = data["generators"]["amd_rdrand"]["monte_carlo"]
    strb_mc = data["generators"]["streebog_drbg"]["monte_carlo"]
    py_mc = data["generators"]["python_mt19937"]["monte_carlo"]
    names = ["AMD\nRDRAND", "Стрибог\n(ГОСТ)", "Python\n(MT19937)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=300)

    pi_vals = [amd_mc["pi_mae"] * 1000.0, strb_mc["pi_mae"] * 1000.0, py_mc["pi_mae"] * 1000.0]
    b1 = ax1.bar(names, pi_vals, width=0.48, color=["#2f855a", "#2b6cb0", "#4a5568"])
    ax1.set_title("Средняя абсолютная ошибка числа Пи, x10^-3", fontsize=9.8)
    ax1.set_ylabel("Ошибка, x10^-3")
    ax1.set_ylim(0, max(pi_vals) * 1.28)
    ax1.grid(axis="y", alpha=0.25)
    for b, v in zip(b1, pi_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    bs_vals = [amd_mc["bs_mae"], strb_mc["bs_mae"], py_mc["bs_mae"]]
    b2 = ax2.bar(names, bs_vals, width=0.48, color=["#2f855a", "#2b6cb0", "#4a5568"])
    ax2.set_title("Средняя абсолютная ошибка опциона Блэка-Шоулза", fontsize=9.8)
    ax2.set_ylabel("Ошибка, условные единицы")
    ax2.set_ylim(0, max(bs_vals) * 1.28)
    ax2.grid(axis="y", alpha=0.25)
    for b, v in zip(b2, bs_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_montecarlo.png"), dpi=300)
    plt.close(fig)


def make_appendix_plots(data: dict) -> None:
    """Графики Приложения Б: быстродействие и частота единиц по 32 битовым позициям."""
    amd = data["generators"]["amd_rdrand"]
    strb = data["generators"]["streebog_drbg"]
    py = data["generators"]["python_mt19937"]

    fig, ax = plt.subplots(figsize=(8.8, 3.6), dpi=300)
    names = ["Стрибог (ГОСТ Р 34.11-2012)", "Python random (MT19937)", "AMD RDRAND (через DLL)"]
    speeds = [
        strb["basic_stats"]["speed_mln_per_sec"],
        py["basic_stats"]["speed_mln_per_sec"],
        amd["basic_stats"]["speed_mln_per_sec"],
    ]
    bars = ax.barh(names, speeds, height=0.48, color=["#2b6cb0", "#4a5568", "#2f855a"])
    ax.set_xlabel("Скорость генерации, млн 32-битных слов в секунду")
    ax.set_title("Производительность генерации выборки из 1 млн значений", fontsize=10.2)
    ax.set_xlim(0, max(speeds) * 1.45)
    ax.grid(axis="x", alpha=0.25)
    for b, v in zip(bars, speeds):
        ax.text(v + max(speeds) * 0.015, b.get_y() + b.get_height() / 2,
                f"{v:.2f} млн/с (NIST: 10/10)", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b1_speed.png"), dpi=300)
    plt.close(fig)

    mat = np.vstack([
        np.array(amd["basic_stats"]["bit_freq_32_pct"]),
        np.array(strb["basic_stats"]["bit_freq_32_pct"]),
        np.array(py["basic_stats"]["bit_freq_32_pct"]),
    ])
    fig, ax = plt.subplots(figsize=(9.5, 3.1), dpi=300)
    im = ax.imshow(mat, cmap="coolwarm", vmin=49.5, vmax=50.5, aspect="auto")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["AMD RDRAND", "Стрибог (ГОСТ)", "Python MT19937"], fontsize=9.2)
    ax.set_xticks(np.arange(0, 32, 2))
    ax.set_xlabel("Позиция бита (0 - старший бит, 31 - младший бит)")
    ax.set_title("Доля единиц по 32 битовым позициям на выборке 1 млн слов (%)", fontsize=10.2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Доля единиц, %")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig_b2_bit_freq.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    make_requirements_graph()
    make_autocorr_lsb_plot(data)
    make_pvalues_hist(data)
    make_nist_heatmap(data)
    make_predictability_plot(data)
    make_montecarlo_plot(data)
    make_appendix_plots(data)
    print("Все графики успешно пересозданы в", FIG_DIR)


if __name__ == "__main__":
    main()
