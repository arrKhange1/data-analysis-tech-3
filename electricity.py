import csv
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "data"
RESULTS = Path(__file__).resolve().parent / "results"


def load_table(filename):
    path = DATA / filename
    with path.open(encoding="utf-8-sig") as file:
        years = np.array(file.readline().strip().split(",")[1:], dtype=int)

    options = dict(delimiter=",", skip_header=1, encoding="utf-8-sig")
    countries = np.genfromtxt(path, usecols=0, dtype=str, autostrip=True, **options)
    values = np.genfromtxt(
        path, usecols=range(1, len(years) + 1), dtype=float, **options
    )
    return countries, years, values


def last_five_mean(values):
    recent = values[:, -5:]
    # Если данных за все пять лет нет, среднее остаётся NaN.
    has_data = np.any(~np.isnan(recent), axis=1)
    averages = np.full(len(values), np.nan)
    averages[has_data] = np.nanmean(recent[has_data], axis=1)
    return averages


def main():
    countries, years, generation = load_table("global-electricity-generation.csv")
    other_countries, other_years, consumption = load_table(
        "global-electricity-consumption.csv"
    )
    if not (np.array_equal(countries, other_countries) and np.array_equal(years, other_years)):
        raise ValueError("Страны или годы в таблицах не совпадают.")

    mean_generation = last_five_mean(generation)
    mean_consumption = last_five_mean(consumption)

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "electricity_means.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("Страна", "Среднее производство", "Среднее потребление"))
        for country, made, used in zip(countries, mean_generation, mean_consumption):
            writer.writerow((country, f"{made:.6f}", f"{used:.6f}"))
    print(f"Загружено {len(countries)} строк, годы: {years[0]}–{years[-1]}.")
    print("Средние за 2017–2021 годы записаны в results/electricity_means.csv.")

    print("\n3.1. Потребление за каждый год, млрд кВт·ч")
    for year, total in zip(years, np.nansum(consumption, axis=0)):
        print(f"{year}: {total:.2f}")

    peak = np.nanmax(generation)
    row, col = np.unravel_index(np.nanargmax(generation), generation.shape)
    print(f"\n3.2. Максимум производства: {peak:.2f} ({countries[row]}, {years[col]})")

    print("\n3.3. Среднее производство больше 500 млрд кВт·ч")
    for country in countries[mean_generation > 500]:
        print(country)

    threshold = np.nanquantile(mean_consumption, 0.9)
    top = np.flatnonzero(mean_consumption >= threshold)
    top = top[np.argsort(-mean_consumption[top])]
    print(f"\n3.4. Страны с наибольшим потреблением. Порог: {threshold:.2f}")
    for index in top:
        print(f"{countries[index]}: {mean_consumption[index]:.2f}")

    first = generation[:, years == 1992].ravel()
    last = generation[:, years == 2021].ravel()
    # Рост в разах можно посчитать только при положительном объёме в 1992 году.
    grew = (first > 0) & (last > first * 10)
    print("\n3.5. Производство выросло больше чем в 10 раз")
    for country, factor in zip(countries[grew], last[grew] / first[grew]):
        print(f"{country}: {factor:.2f}")

    total_generation = np.nansum(generation, axis=1)
    total_consumption = np.nansum(consumption, axis=1)
    deficit = (total_consumption > 100) & (total_generation < total_consumption)
    print("\n3.6. Потребление больше 100 млрд кВт·ч и выше производства")
    for index in np.flatnonzero(deficit):
        print(
            f"{countries[index]}: {total_consumption[index]:.2f} потреблено, "
            f"{total_generation[index]:.2f} произведено"
        )

    consumption_2020 = consumption[:, years == 2020].ravel()
    leader = np.nanargmax(consumption_2020)
    print(f"\n3.7. Лидер в 2020 году: {countries[leader]}, {consumption_2020[leader]:.2f}")


if __name__ == "__main__":
    main()
