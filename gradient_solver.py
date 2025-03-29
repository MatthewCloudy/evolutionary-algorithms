import math
import autograd.numpy as np
from autograd import grad
from typing import Sequence, Callable
import numpy as nmp


class SolverParametersGrad:
    def __init__(self, eps=1e-8, iter_max=100, alpha=1.0, change_alpha=True):
        self.eps = eps
        self.iter_max = iter_max
        self.alpha = alpha
        self.change_alpha = change_alpha


class SolverResultGrad:
    def __init__(self, point, value, iter_done, approx_values):
        self.point = point
        self.value = value
        self.iter_done = iter_done
        self.approx_values = approx_values


def gradient(eval_func, x_k):
    h = 1e-5
    x_k = nmp.array(x_k, dtype=float)
    grad = nmp.zeros_like(x_k, dtype=float)
    for i in range(len(x_k)):
        x_plus = x_k.copy()
        x_plus[i] += h
        grad[i] = (
            eval_func(nmp.array([x_plus]))[0] - eval_func(nmp.array([x_k]))[0]
        ) / h
    return grad


def solver_grad(
    eval_func: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    params: SolverParametersGrad,
) -> SolverResultGrad:

    x_k = np.array(x0, dtype=float)
    # gradient_func = grad(eval_func)
    approx_values = [eval_func(nmp.array([x0], dtype=float))[0]]
    alfa_0 = params.alpha
    alfa = params.alpha
    k = 1.0
    iter_done = 1
    for i in range(params.iter_max):
        if nmp.linalg.norm(gradient(eval_func, x0)) < params.eps:
            break
        x_k = x_k - alfa * gradient(eval_func, x0)
        if params.change_alpha:
            alfa = alfa_0 / (1 + k * i)
        else:
            alfa = alfa_0
        # print(gradient_func(x_k))
        approx_values.append(eval_func(nmp.array([x_k.tolist()], dtype=float))[0])

    return SolverResultGrad(
        x_k, eval_func(nmp.array([x_k], dtype=float))[0], i, approx_values
    )


def quadratic_fun(seq: Sequence[float]) -> float:
    return nmp.sum(nmp.array(seq, dtype=float) ** 2)


def rosenbrock_fun(seq: Sequence[float]) -> float:
    x = np.array(seq, dtype=float)

    res = sum(
        100 * (x[i + 1] - x[i] ** 2) ** 2 + (x[i] - 1) ** 2 for i in range(len(x) - 1)
    )
    return res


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
