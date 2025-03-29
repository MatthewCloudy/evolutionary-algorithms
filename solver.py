from typing import Sequence, Callable
import numpy as np
import math


class SolverParameters:
    def __init__(self, eps=1e-8, iter_max=100, sigma=1.0, iter_update=10):
        self.eps = eps
        self.iter_max = iter_max
        self.sigma = sigma
        self.iter_update = iter_update


class SolverResult:
    def __init__(self, point, value, iter_done):
        self.point = point
        self.value = value
        self.iter_done = iter_done


def solver(
    eval_func: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    params: SolverParameters,
) -> SolverResult:

    x_father = np.array([x0], dtype=float)
    success_count = 0
    val_father = eval_func(x_father)
    for i in range(params.iter_max):
        x_son = x_father + params.sigma * np.random.randn(len(x0))
        val_son = eval_func(x_son)
        if val_son < val_father:
            x_father = x_son
            val_father = val_son
            success_count += 1
        if i % params.iter_update == 0:
            if success_count / params.iter_update > 0.2:
                params.sigma *= 1.219512
            if success_count / params.iter_update < 0.2:
                params.sigma *= 0.82
            success_count = 0

    return SolverResult(x_father, val_father, i)


def ackley_fun(seq: Sequence[float]) -> float:
    x = np.array(seq, dtype=float)
    a = 20
    b = 0.2
    c = 2 * math.pi
    res = (
        -a * np.exp(-b * np.sqrt(np.sum(x**2) / len(x)))
        - np.exp(np.sum(np.cos(c * x)) / len(x))
        + a
        + np.exp(1)
    )
    return res


def quadratic_fun(seq: Sequence[float]) -> float:
    return np.sum(np.array(seq, dtype=float) ** 2)


def rosenbrock_fun(seq: Sequence[float]) -> float:
    x = np.array(seq, dtype=float)

    res = sum(
        100 * (x[i + 1] - x[i] ** 2) ** 2 + (x[i] - 1) ** 2 for i in range(len(x) - 1)
    )
    return res
