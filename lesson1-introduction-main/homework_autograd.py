
import torch


def task_2_1_simple_gradients():
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(3.0, requires_grad=True)
    z = torch.tensor(4.0, requires_grad=True)

    f = x**2 + y**2 + z**2 + 2*x*y*z

    f.backward()

    print("\n2.1 — ПРОСТЫЕ ВЫЧИСЛЕНИЯ С ГРАДИЕНТАМИ")
    print("Значение функции:", f.item())
    print("Градиент по x:", x.grad.item())
    print("Градиент по y:", y.grad.item())
    print("Градиент по z:", z.grad.item())

    assert x.grad.item() == 28.0
    assert y.grad.item() == 22.0
    assert z.grad.item() == 20.0


def task_2_2_mse_gradients():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y_true = torch.tensor([3.0, 5.0, 7.0, 9.0])

    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    y_pred = w * x + b

    mse = torch.mean((y_pred - y_true) ** 2)

    mse.backward()

    print("\n2.2 — ГРАДИЕНТ ФУНКЦИИ ПОТЕРЬ")
    print("Предсказанные значения:", y_pred)
    print("Истинные значения:", y_true)
    print("MSE:", mse.item())
    print("Градиент по w:", w.grad.item())
    print("Градиент по b:", b.grad.item())


def task_2_3_chain_rule():
    x = torch.tensor(2.0, requires_grad=True)

    f = torch.sin(x**2 + 1)

    gradient = torch.autograd.grad(f, x)[0]

    print("\n2.3 — ЦЕПНОЕ ПРАВИЛО")
    print("Значение функции:", f.item())
    print("Градиент df/dx:", gradient.item())

    analytical_gradient = 2 * x * torch.cos(x**2 + 1)

    print("Аналитическая производная:", analytical_gradient.item())

    assert torch.allclose(gradient, analytical_gradient)


def main():
    print("Домашнее задание №2 — Autograd")
    print("Версия PyTorch:", torch.__version__)

    task_2_1_simple_gradients()
    task_2_2_mse_gradients()
    task_2_3_chain_rule()

    print("\nВсе задания 2.1–2.3 выполнены успешно!")


if __name__ == "__main__":
    main()
