from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class RegressionResult:
    model_name: str
    equation: str
    r_squared: float
    x_fit: list[float]
    y_fit: list[float]


def fit_regression(points: Iterable[tuple[float, float]], model: str, degree: int = 2) -> RegressionResult:
    x_values = [float(point[0]) for point in points]
    y_values = [float(point[1]) for point in points]

    if len(x_values) < 2:
        raise ValueError("Se necesitan al menos 2 puntos para ajustar una regresión.")

    x_norm, x_min, x_span = _normalize_values(x_values)
    y_norm, y_min, y_span = _normalize_values(y_values)

    if model == "Lineal":
        slope, intercept = _linear_fit(x_norm, y_norm)
        x_fit = _sample_range(x_values, sample_min=0.0, sample_max=8.0)
        x_fit_norm = [_normalize_value(x, x_min, x_span) for x in x_fit]
        y_fit_norm = [slope * x + intercept for x in x_fit_norm]
        y_fit = [_denormalize_value(y, y_min, y_span) for y in y_fit_norm]
        x_fit, y_fit = _extend_fit_to_grid_endpoint(x_fit, y_fit)
        y_pred_norm = [slope * x + intercept for x in x_norm]
        y_pred = [_denormalize_value(y, y_min, y_span) for y in y_pred_norm]
        return RegressionResult(
            model,
            f"y_norm = {slope:.6f} x_norm + {intercept:.6f}",
            _r_squared(y_values, y_pred),
            x_fit,
            y_fit,
        )

    if model == "Logarítmica":
        epsilon = 1e-6
        transformed_x = [math.log(max(x, epsilon)) for x in x_norm]
        slope, intercept = _linear_fit(transformed_x, y_norm)
        x_fit = _sample_range(x_values, sample_min=0.0, sample_max=8.0)
        x_fit_norm = [_normalize_value(x, x_min, x_span) for x in x_fit]
        y_fit_norm = [slope * math.log(max(x, epsilon)) + intercept for x in x_fit_norm]
        y_fit = [_denormalize_value(y, y_min, y_span) for y in y_fit_norm]
        x_fit, y_fit = _extend_fit_to_grid_endpoint(x_fit, y_fit)
        y_pred_norm = [slope * math.log(max(x, epsilon)) + intercept for x in x_norm]
        y_pred = [_denormalize_value(y, y_min, y_span) for y in y_pred_norm]
        return RegressionResult(
            model,
            f"y_norm = {intercept:.6f} + {slope:.6f} ln(x_norm + 1e-6)",
            _r_squared(y_values, y_pred),
            x_fit,
            y_fit,
        )

    if model == "ln":
        epsilon = 1e-6
        transformed_y = [math.log(max(y, epsilon)) for y in y_norm]
        slope, intercept = _linear_fit(x_norm, transformed_y)
        x_fit = _sample_range(x_values, sample_min=0.0, sample_max=8.0)
        x_fit_norm = [_normalize_value(x, x_min, x_span) for x in x_fit]
        y_fit_norm = [math.exp(intercept + slope * x) for x in x_fit_norm]
        y_fit = [_denormalize_value(y, y_min, y_span) for y in y_fit_norm]
        x_fit, y_fit = _extend_fit_to_grid_endpoint(x_fit, y_fit)
        y_pred_norm = [math.exp(intercept + slope * x) for x in x_norm]
        y_pred = [_denormalize_value(y, y_min, y_span) for y in y_pred_norm]
        return RegressionResult(
            model,
            f"y_norm = exp({intercept:.6f} + {slope:.6f} x_norm)",
            _r_squared(y_values, y_pred),
            x_fit,
            y_fit,
        )

    if model == "Polinómica":
        if degree < 1:
            raise ValueError("El grado del polinomio debe ser al menos 1.")
        if len(x_values) <= degree:
            raise ValueError("Se necesitan más puntos que el grado del polinomio.")

        coeffs = _polynomial_fit(x_norm, y_norm, degree)
        x_fit = _sample_range(x_values, sample_count=250, sample_min=0.0, sample_max=8.0)
        x_fit_norm = [_normalize_value(x, x_min, x_span) for x in x_fit]
        y_fit_norm = [_evaluate_polynomial(coeffs, x) for x in x_fit_norm]
        y_fit = [_denormalize_value(y, y_min, y_span) for y in y_fit_norm]
        x_fit, y_fit = _extend_fit_to_grid_endpoint(x_fit, y_fit)
        y_pred_norm = [_evaluate_polynomial(coeffs, x) for x in x_norm]
        y_pred = [_denormalize_value(y, y_min, y_span) for y in y_pred_norm]
        equation = _format_polynomial(coeffs)
        return RegressionResult(model, equation, _r_squared(y_values, y_pred), x_fit, y_fit)

    raise ValueError(f"Modelo no soportado: {model}")


def _linear_fit(x_values: list[float], y_values: list[float]) -> tuple[float, float]:
    count = len(x_values)
    sum_x = math.fsum(x_values)
    sum_y = math.fsum(y_values)
    sum_xx = math.fsum(value * value for value in x_values)
    sum_xy = math.fsum(x * y for x, y in zip(x_values, y_values))
    denominator = count * sum_xx - sum_x * sum_x
    if abs(denominator) < 1e-12:
        raise ValueError("No se pudo ajustar el modelo porque los valores de x no varían lo suficiente.")

    slope = (count * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / count
    return slope, intercept


def _polynomial_fit(x_values: list[float], y_values: list[float], degree: int) -> list[float]:
    size = degree + 1
    matrix = [[0.0 for _ in range(size)] for _ in range(size)]
    vector = [0.0 for _ in range(size)]

    powers = [math.fsum(x ** exponent for x in x_values) for exponent in range(2 * degree + 1)]
    for row in range(size):
        for column in range(size):
            matrix[row][column] = powers[row + column]
        vector[row] = math.fsum((x ** row) * y for x, y in zip(x_values, y_values))

    return _solve_linear_system(matrix, vector)


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [vector[index]] for index, row in enumerate(matrix)]

    for pivot_index in range(size):
        pivot_row = max(range(pivot_index, size), key=lambda row: abs(augmented[row][pivot_index]))
        if abs(augmented[pivot_row][pivot_index]) < 1e-12:
            raise ValueError("No se pudo resolver el ajuste polinómico.")

        if pivot_row != pivot_index:
            augmented[pivot_index], augmented[pivot_row] = augmented[pivot_row], augmented[pivot_index]

        pivot_value = augmented[pivot_index][pivot_index]
        for column in range(pivot_index, size + 1):
            augmented[pivot_index][column] /= pivot_value

        for row in range(size):
            if row == pivot_index:
                continue
            factor = augmented[row][pivot_index]
            if abs(factor) < 1e-12:
                continue
            for column in range(pivot_index, size + 1):
                augmented[row][column] -= factor * augmented[pivot_index][column]

    return [augmented[index][size] for index in range(size)]


def _evaluate_polynomial(coefficients: list[float], value: float) -> float:
    result = 0.0
    for coefficient in coefficients:
        result = result * value + coefficient
    return result


def _format_polynomial(coefficients: list[float]) -> str:
    degree = len(coefficients) - 1
    parts: list[str] = []

    for index, coefficient in enumerate(coefficients):
        power = degree - index
        if power == 0:
            parts.append(f"{coefficient:.6f}")
        elif power == 1:
            parts.append(f"{coefficient:.6f}x")
        else:
            parts.append(f"{coefficient:.6f}x^{power}")

    return "y_norm = " + " + ".join(parts)


def _r_squared(y_true: list[float], y_pred: list[float]) -> float:
    if len(y_true) < 2:
        return 1.0

    mean_y = math.fsum(y_true) / len(y_true)
    ss_res = math.fsum((actual - predicted) ** 2 for actual, predicted in zip(y_true, y_pred))
    ss_tot = math.fsum((actual - mean_y) ** 2 for actual in y_true)
    if abs(ss_tot) < 1e-12:
        return 1.0
    return 1.0 - (ss_res / ss_tot)


def _sample_range(
    values: list[float],
    sample_count: int = 200,
    sample_min: float | None = None,
    sample_max: float | None = None,
) -> list[float]:
    low = min(values) if sample_min is None else sample_min
    high = max(values) if sample_max is None else sample_max
    if math.isclose(low, high):
        low -= 1.0
        high += 1.0

    step = (high - low) / (sample_count - 1)
    return [low + index * step for index in range(sample_count)]


def _extend_fit_to_grid_endpoint(
    x_fit: list[float],
    y_fit: list[float],
    endpoint_x: float = 8.0,
    endpoint_y: float = 8.0,
) -> tuple[list[float], list[float]]:
    if not x_fit or not y_fit:
        return x_fit, y_fit
    if math.isclose(x_fit[-1], endpoint_x) and math.isclose(y_fit[-1], endpoint_y):
        return x_fit, y_fit

    extended_x = x_fit[:] + [endpoint_x]
    extended_y = y_fit[:] + [endpoint_y]
    return extended_x, extended_y


def _normalize_values(values: list[float]) -> tuple[list[float], float, float]:
    minimum = min(values)
    maximum = max(values)
    span = maximum - minimum
    if math.isclose(span, 0.0):
        span = 1.0
    normalized = [(value - minimum) / span for value in values]
    return normalized, minimum, span


def _normalize_value(value: float, minimum: float, span: float) -> float:
    if math.isclose(span, 0.0):
        return 0.0
    return (value - minimum) / span


def _denormalize_value(value: float, minimum: float, span: float) -> float:
    return (value * span) + minimum