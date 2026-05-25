import csv
import math
import os
import random
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Вариант 1.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

SIMULATION_SIZE = 20000
RUNNING_MEAN_STEPS = [
    100,
    200,
    300,
    500,
    700,
    1000,
    1500,
    2000,
    3000,
    5000,
    7000,
    10000,
    12000,
    15000,
    17000,
    20000,
]


def ensure_dirs() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)


def format_num(value: float, digits: int = 6) -> str:
    if isinstance(value, int):
        return str(value)
    text = f"{value:.{digits}f}"
    text = text.rstrip("0").rstrip(".")
    return text if text else "0"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def load_distribution(path: str) -> Tuple[List[int], List[int], List[List[float]], Tuple[int, int, float]]:
    with open(path, encoding="utf-8") as file:
        rows = list(csv.reader(file))

    y_values = [int(cell) for cell in rows[0][1:]]
    x_values: List[int] = []
    matrix: List[List[float]] = []
    missing_position = (-1, -1)
    known_sum = 0.0

    for i, row in enumerate(rows[1:]):
        x_values.append(int(row[0]))
        probs: List[float] = []
        for j, cell in enumerate(row[1:]):
            if cell.strip() == "":
                probs.append(float("nan"))
                missing_position = (i, j)
            else:
                value = float(cell)
                probs.append(value)
                known_sum += value
        matrix.append(probs)

    missing_value = 1.0 - known_sum
    mi, mj = missing_position
    matrix[mi][mj] = missing_value
    return x_values, y_values, matrix, (mi, mj, missing_value)


def row_sums(matrix: Sequence[Sequence[float]]) -> List[float]:
    return [sum(row) for row in matrix]


def col_sums(matrix: Sequence[Sequence[float]]) -> List[float]:
    columns = len(matrix[0])
    return [sum(matrix[i][j] for i in range(len(matrix))) for j in range(columns)]


def joint_cdf(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    rows = len(matrix)
    cols = len(matrix[0])
    cdf = [[0.0 for _ in range(cols)] for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            total = matrix[i][j]
            if i > 0:
                total += cdf[i - 1][j]
            if j > 0:
                total += cdf[i][j - 1]
            if i > 0 and j > 0:
                total -= cdf[i - 1][j - 1]
            cdf[i][j] = total
    return cdf


def expectation(values: Sequence[int], probs: Sequence[float]) -> float:
    return sum(values[i] * probs[i] for i in range(len(values)))


def variance(values: Sequence[int], probs: Sequence[float], mean_value: float) -> float:
    return sum(((values[i] - mean_value) ** 2) * probs[i] for i in range(len(values)))


def std_dev(var_value: float) -> float:
    return math.sqrt(var_value)


def median(values: Sequence[int], probs: Sequence[float]) -> int:
    cumulative = 0.0
    for value, prob in zip(values, probs):
        cumulative += prob
        if cumulative >= 0.5:
            return value
    return values[-1]


def mode(values: Sequence[int], probs: Sequence[float]) -> List[int]:
    max_prob = max(probs)
    return [value for value, prob in zip(values, probs) if abs(prob - max_prob) < 1e-12]


def covariance(
    x_values: Sequence[int],
    y_values: Sequence[int],
    matrix: Sequence[Sequence[float]],
    ex: float,
    ey: float,
) -> float:
    exy = 0.0
    for i, x in enumerate(x_values):
        for j, y in enumerate(y_values):
            exy += x * y * matrix[i][j]
    return exy - ex * ey


def correlation(cov_xy: float, dx: float, dy: float) -> float:
    return cov_xy / math.sqrt(dx * dy)


def regression_y_on_x(
    x_values: Sequence[int],
    y_values: Sequence[int],
    matrix: Sequence[Sequence[float]],
    px: Sequence[float],
) -> List[Tuple[int, float]]:
    result = []
    for i, x in enumerate(x_values):
        conditional_mean = 0.0
        for j, y in enumerate(y_values):
            conditional_mean += y * matrix[i][j] / px[i]
        result.append((x, conditional_mean))
    return result


def build_cdf_values(values: Sequence[int], probs: Sequence[float]) -> List[float]:
    current = 0.0
    cdf = []
    for prob in probs:
        current += prob
        cdf.append(current)
    return cdf


def is_independent(
    x_values: Sequence[int],
    y_values: Sequence[int],
    matrix: Sequence[Sequence[float]],
    px: Sequence[float],
    py: Sequence[float],
) -> Tuple[bool, Tuple[int, int, float, float, float]]:
    max_diff = -1.0
    best = (0, 0, 0.0, 0.0, 0.0)
    independent = True
    for i, x in enumerate(x_values):
        for j, y in enumerate(y_values):
            product = px[i] * py[j]
            diff = matrix[i][j] - product
            if abs(diff) > 1e-12:
                independent = False
            if abs(diff) > max_diff:
                max_diff = abs(diff)
                best = (x, y, matrix[i][j], product, diff)
    return independent, best


def simulate_discrete(values: Sequence[int], probs: Sequence[float], sample_size: int) -> List[int]:
    boundaries = []
    current = 0.0
    for prob in probs:
        current += prob
        boundaries.append(current)

    sample: List[int] = []
    for _ in range(sample_size):
        u = random.random()
        for i, boundary in enumerate(boundaries):
            if u <= boundary:
                sample.append(values[i])
                break
    return sample


def relative_frequencies(values: Sequence[int], sample: Sequence[int]) -> List[float]:
    counts = {value: 0 for value in values}
    for item in sample:
        counts[item] += 1
    total = len(sample)
    return [counts[value] / total for value in values]


def running_means(sample: Sequence[int], steps: Sequence[int]) -> List[Tuple[int, float]]:
    prefix_sum = 0.0
    result = []
    step_set = set(steps)
    for i, value in enumerate(sample, start=1):
        prefix_sum += value
        if i in step_set:
            result.append((i, prefix_sum / i))
    return result


def save_histogram(values: Sequence[int], probs: Sequence[float], title: str, path: str, color: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([str(v) for v in values], probs, color=color, edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel("Значение")
    ax.set_ylabel("Вероятность / частота")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_cdf_plot(values: Sequence[int], cdf: Sequence[float], title: str, path: str, color: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.step(values, cdf, where="post", color=color, linewidth=2)
    ax.scatter(values, cdf, color=color, s=25)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.set_xlabel("Значение")
    ax.set_ylabel("F(t)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_running_mean_plot(points: Sequence[Tuple[int, float]], theoretical_mean: float, path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    ax.plot(xs, ys, marker="o", color="#8c564b", linewidth=2)
    ax.axhline(theoretical_mean, color="#d62728", linestyle="--", label="E[X]")
    ax.set_title("Зависимость выборочного среднего от объема выборки")
    ax.set_xlabel("n")
    ax.set_ylabel("Среднее")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_joint_distribution_csv(
    x_values: Sequence[int],
    y_values: Sequence[int],
    matrix: Sequence[Sequence[float]],
    path: str,
) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["X\\Y"] + list(y_values))
        for x, row in zip(x_values, matrix):
            writer.writerow([x] + [format_num(value, 4) for value in row])


def save_joint_cdf_csv(
    x_values: Sequence[int],
    y_values: Sequence[int],
    matrix: Sequence[Sequence[float]],
    path: str,
) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["F(x,y)"] + list(y_values))
        for x, row in zip(x_values, matrix):
            writer.writerow([x] + [format_num(value, 4) for value in row])


def main() -> None:
    ensure_dirs()
    random.seed(42)

    x_values, y_values, matrix, missing_info = load_distribution(CSV_PATH)
    px = row_sums(matrix)
    py = col_sums(matrix)
    cdf_xy = joint_cdf(matrix)

    fx = build_cdf_values(x_values, px)
    fy = build_cdf_values(y_values, py)

    mean_x = expectation(x_values, px)
    mean_y = expectation(y_values, py)
    var_x = variance(x_values, px, mean_x)
    var_y = variance(y_values, py, mean_y)
    std_x = std_dev(var_x)
    std_y = std_dev(var_y)

    sample_x = simulate_discrete(x_values, px, SIMULATION_SIZE)
    sim_freq_x = relative_frequencies(x_values, sample_x)
    running_mean_points = running_means(sample_x, RUNNING_MEAN_STEPS)

    save_joint_distribution_csv(
        x_values,
        y_values,
        matrix,
        os.path.join(OUTPUT_DIR, "joint_distribution_filled.csv"),
    )
    save_joint_cdf_csv(
        x_values,
        y_values,
        cdf_xy,
        os.path.join(OUTPUT_DIR, "joint_cdf.csv"),
    )

    save_histogram(
        x_values,
        px,
        "Маргинальное распределение X",
        os.path.join(FIGURES_DIR, "marginal_x_hist.png"),
        "#1f77b4",
    )
    save_histogram(
        y_values,
        py,
        "Маргинальное распределение Y",
        os.path.join(FIGURES_DIR, "marginal_y_hist.png"),
        "#ff7f0e",
    )
    save_cdf_plot(
        x_values,
        fx,
        "Функция распределения F_X(x)",
        os.path.join(FIGURES_DIR, "marginal_x_cdf.png"),
        "#1f77b4",
    )
    save_cdf_plot(
        y_values,
        fy,
        "Функция распределения F_Y(y)",
        os.path.join(FIGURES_DIR, "marginal_y_cdf.png"),
        "#ff7f0e",
    )
    save_histogram(
        x_values,
        sim_freq_x,
        "Относительные частоты смоделированной выборки X",
        os.path.join(FIGURES_DIR, "simulated_x_hist.png"),
        "#2ca02c",
    )
    save_running_mean_plot(
        running_mean_points,
        mean_x,
        os.path.join(FIGURES_DIR, "running_mean_x.png"),
    )



if __name__ == "__main__":
    main()
