from solver import *
from cec2017.functions import f3, f1, f5
from cec2017.functions import f19
import numpy as np
from gradient_solver import *
from matplotlib import pyplot as plt


def test_evol_f3():

    samples = 50
    dimension = 10
    x = np.random.uniform(-100, 100, dimension)

    values = []
    points = []
    for i in range(samples):
        result = solver(
            f3, x, SolverParameters(sigma=10, iter_max=10000, iter_update=15)
        )

        values.append(result.value)
        points.append(result.point)
        print(f"f({result.point}) = {result.value}")

    print(f"Avg = {np.mean(values)}")
    print(f"Min = {min(values)}")


def test_evol_f19():

    samples = 50
    dimension = 10
    x = np.random.uniform(-100, 100, dimension)

    values = []
    points = []
    for i in range(samples):
        result = solver(
            f19, x, SolverParameters(sigma=10, iter_max=10000, iter_update=10000)
        )
        values.append(result.value)
        points.append(result.point)
        print(f"f({result.point}) = {result.value}")

    print(f"Avg = {np.mean(values)}")
    print(f"Min = {min(values)}")


def test_grad_f3():
    solver_result = solver_grad(
        f3,
        [5] * 10,
        SolverParametersGrad(1e-3, 10000, 0.001),
    )
    show_results(solver_result, 0.001)


def test_grad_f19():
    solver_result = solver_grad(
        f19,
        [5] * 10,
        SolverParametersGrad(1e-3, 10000, 0.0001),
    )
    show_results(solver_result, 0.0001)


def show_results(result, alpha):
    print(f"Wartość f. celu: {result.value}")
    print(f"Argument: {result.point}")
    print(f"Liczba iteracji: {len(result.approx_values)-1}")
    plt.plot(
        range(0, len(result.approx_values)),
        result.approx_values,
        color="#2ca02c",
        linestyle="-",
    )
    plt.grid(True)
    plt.title(rf"Wartość funkcji celu od liczby iteracji, $\alpha_0 = {alpha}$")
    plt.xlabel("Liczba iteracji")
    plt.ylabel("Wartość funkcji celu")
    plt.show()


def ddd():
    print(gradient(f3, [5] * 10))


if __name__ == "__main__":
    test_evol_f3()
    # test_evol_f19()
    # test_grad_f3()
    # test_grad_f19()
