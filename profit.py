from pathlib import Path

import matplotlib
import numpy as np
from scipy.linalg import solve

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


def fit_polynomial(discounts, profits, degree):
    # Берём крайние точки и несколько точек через равные интервалы.
    positions = np.rint(np.linspace(0, len(discounts) - 1, degree + 1)).astype(int)
    sample_x = discounts[positions]
    sample_y = profits[positions]
    matrix = np.vander(sample_x, N=degree + 1)
    coefficients = solve(matrix, sample_y)
    predicted = np.polyval(coefficients, discounts)
    rss = np.sum((profits - predicted) ** 2)

    print(f"\nПолином степени {degree}")
    print("Выбранные точки:", list(zip(sample_x.tolist(), sample_y.tolist())))
    print("Матрица системы:")
    print(matrix)
    print("Правая часть:", sample_y)
    print("Коэффициенты от старшей степени к младшей:", coefficients)
    print("Расчётные значения:", predicted)
    print(f"RSS: {rss:.6f}")
    return predicted, coefficients, rss


def main():
    discounts, profits = np.loadtxt(
        ROOT / "data" / "data2.csv", delimiter=";", encoding="utf-8-sig", unpack=True
    )
    order = np.argsort(discounts)
    discounts, profits = discounts[order], profits[order]

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    models = []

    for degree in (2, 3):
        predicted, coefficients, rss = fit_polynomial(discounts, profits, degree)
        models.append((rss, degree, coefficients))

        figure, axis = plt.subplots(figsize=(7, 3.55), layout="constrained")
        axis.scatter(discounts, profits, s=19, label="Данные из файла", zorder=3)
        axis.plot(discounts, predicted, color="#bf4e25", label=f"Полином степени {degree}")
        axis.set(xlabel="Скидка, %", ylabel="Прибыль")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(results / f"profit_degree_{degree}.png", dpi=180)
        plt.close(figure)

    _, best_degree, best_coefficients = min(models, key=lambda model: model[0])
    print(f"\nНаименьший RSS у полинома степени {best_degree}.")
    print("Прогноз за пределами наблюдений:")
    for discount, profit in zip((6, 8), np.polyval(best_coefficients, [6, 8])):
        print(f"Скидка {discount}%: {profit:.6f}")


if __name__ == "__main__":
    main()
