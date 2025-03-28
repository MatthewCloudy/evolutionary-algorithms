from solver import *
from cec2017.functions import f3, f1, f5
from cec2017.functions import f19
import numpy as np
from gradient_solver import *
from matplotlib import pyplot as plt


def test1_quadratic():
    solver_result = solver_grad(
        f3,
        [10] * 10,
        SolverParametersGrad(1e-7, 1000, 1.0),
    )
    show_results(solver_result, 1.0)

def test_f3():

    samples = 1
    dimension = 10
    x = np.random.uniform(-100, 100, dimension)

    values = []
    points = []
    for i in range(50):
        result = solver(f3, x, SolverParameters(sigma=10, iter_max=10000, iter_update=15))

        values.append(result.value)
        points.append(result.point)
        print(f"f({result.point}) = {result.value}")

    print(f"Avg = {np.mean(values)}")
    print(f"Min = {min(values)}")

def test_f19():

    samples = 1
    dimension = 10
    x = np.random.uniform(-100, 100, dimension)

    values = []
    points = []
    for i in range(50):
        result = solver(f19, x, SolverParameters(sigma=10, iter_max=10000, iter_update=10000))
        values.append(result.value)
        points.append(result.point)
        print(f"f({result.point}) = {result.value}")

    print(f"Avg = {np.mean(values)}")
    print(f"Min = {min(values)}")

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

if __name__ == '__main__':
    # test_f3()
    # test_f19()
    test1_quadratic()


