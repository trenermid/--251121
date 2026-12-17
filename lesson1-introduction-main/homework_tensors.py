import torch


def task_1_1_create_tensors():
    random_tensor = torch.rand(3, 4)
    zeros_tensor = torch.zeros(2, 3, 4)
    ones_tensor = torch.ones(5, 5)
    range_tensor = torch.arange(16).reshape(4, 4)

    print("\n1.1 — СОЗДАНИЕ ТЕНЗОРОВ")
    print("Случайный тензор 3x4:\n", random_tensor)
    print("\nТензор нулей 2x3x4:\n", zeros_tensor)
    print("\nТензор единиц 5x5:\n", ones_tensor)
    print("\nЧисла от 0 до 15 в форме 4x4:\n", range_tensor)

    assert random_tensor.shape == (3, 4)
    assert zeros_tensor.shape == (2, 3, 4)
    assert ones_tensor.shape == (5, 5)
    assert range_tensor.shape == (4, 4)


def task_1_2_tensor_operations():
    A = torch.rand(3, 4)
    B = torch.rand(4, 3)

    A_transposed = A.T
    matrix_product = torch.matmul(A, B)
    elementwise_product = A * B.T
    total_sum = torch.sum(A)

    print("\n1.2 — ОПЕРАЦИИ С ТЕНЗОРАМИ")
    print("Тензор A:\n", A)
    print("\nТензор B:\n", B)
    print("\nТранспонированный A:\n", A_transposed)
    print("\nМатричное умножение A @ B:\n", matrix_product)
    print("\nПоэлементное умножение A * B.T:\n", elementwise_product)
    print("\nСумма элементов A:", total_sum.item())

    assert A_transposed.shape == (4, 3)
    assert matrix_product.shape == (3, 3)
    assert elementwise_product.shape == (3, 4)


def task_1_3_indexing_and_slicing():
    tensor_3d = torch.arange(125).reshape(5, 5, 5)

    first_row = tensor_3d[0, 0, :]
    last_column = tensor_3d[:, :, -1]
    center_matrix = tensor_3d[2, 1:3, 1:3]
    even_indices = tensor_3d[::2, ::2, ::2]

    print("\n1.3 — ИНДЕКСАЦИЯ И СРЕЗЫ")
    print("Исходный тензор:\n", tensor_3d)
    print("\nПервая строка первой матрицы:\n", first_row)
    print("\nПоследний столбец всех матриц:\n", last_column)
    print("\nЦентральная подматрица 2x2:\n", center_matrix)
    print("\nЭлементы с чётными индексами:\n", even_indices)

    assert first_row.shape == (5,)
    assert last_column.shape == (5, 5)
    assert center_matrix.shape == (2, 2)
    assert even_indices.shape == (3, 3, 3)


def task_1_4_reshape():
    tensor = torch.arange(24)

    tensor_2x12 = tensor.reshape(2, 12)
    tensor_3x8 = tensor.reshape(3, 8)
    tensor_4x6 = tensor.reshape(4, 6)
    tensor_2x3x4 = tensor.reshape(2, 3, 4)
    tensor_2x2x2x3 = tensor.reshape(2, 2, 2, 3)

    print("\n1.4 — ИЗМЕНЕНИЕ ФОРМЫ ТЕНЗОРА")
    print("Исходный тензор:", tensor)
    print("\nФорма 2x12:\n", tensor_2x12)
    print("\nФорма 3x8:\n", tensor_3x8)
    print("\nФорма 4x6:\n", tensor_4x6)
    print("\nФорма 2x3x4:\n", tensor_2x3x4)
    print("\nФорма 2x2x2x3:\n", tensor_2x2x2x3)

    assert tensor_2x12.numel() == 24
    assert tensor_3x8.numel() == 24
    assert tensor_4x6.numel() == 24
    assert tensor_2x3x4.numel() == 24
    assert tensor_2x2x2x3.numel() == 24


def main():
    print("Домашнее задание №1 — Основы PyTorch")
    print("Версия PyTorch:", torch.__version__)

    task_1_1_create_tensors()
    task_1_2_tensor_operations()
    task_1_3_indexing_and_slicing()
    task_1_4_reshape()

    print("\nВсе задания 1.1–1.4 выполнены успешно!")


if __name__ == "__main__":
    main()
