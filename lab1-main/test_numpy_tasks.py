import numpy as np

from grader_contracts.numpy_tasks import (
    BinarizeInput,
    ChessInput,
    EllipseInput,
    MatrixInput,
    MatrixVectorBatchInput,
    OneHotInput,
    RandomMatrixInput,
    RectangleInput,
    TimeSeriesInput,
)
from numpy_tasks import (
    analyze_time_series,
    binarize,
    chess,
    draw_ellipse,
    draw_rectangle,
    matrix_statistics,
    one_hot,
    sum_prod,
    unique_columns,
    unique_rows,
)


# Задача 1. Сумма произведений матриц на векторы
def test_sum_prod():
    matrices = np.array([
        [[1, 0], [0, 1]],
        [[2, 0], [0, 2]],
    ])
    vectors = np.array([
        [[1], [2]],
        [[3], [4]],
    ])
    result = sum_prod(MatrixVectorBatchInput(matrices, vectors))
    assert result.shape == (2, 1)
    np.testing.assert_array_equal(result, np.array([[7], [10]]))


# Задача 2. Бинаризация
def test_binarize():
    matrix = np.array([[0.1, 0.6], [0.5, 0.9]])
    result = binarize(BinarizeInput(matrix, threshold=0.5))
    np.testing.assert_array_equal(result, np.array([[0, 1], [0, 1]]))
    np.testing.assert_array_equal(matrix, np.array([[0.1, 0.6], [0.5, 0.9]]))


# Задача 3. Уникальные элементы
def test_unique_rows():
    matrix = np.array([[1, 2, 2, 3], [4, 4, 4, 4]])
    assert unique_rows(MatrixInput(matrix)) == [[1, 2, 3], [4]]


def test_unique_columns():
    matrix = np.array([[1, 2], [4, 4], [5, 6]])
    assert unique_columns(MatrixInput(matrix)) == [[1, 4, 5], [2, 4, 6]]


# Задача 4. Статистики случайной матрицы
def test_matrix_statistics():
    stats = matrix_statistics(RandomMatrixInput(rows=3, columns=4, seed=42))

    assert stats.matrix.shape == (3, 4)
    assert stats.row_means.shape == (3,)
    assert stats.column_means.shape == (4,)
    assert stats.row_variances.shape == (3,)
    assert stats.column_variances.shape == (4,)

    np.testing.assert_allclose(stats.row_means, np.mean(stats.matrix, axis=1))
    np.testing.assert_allclose(stats.column_variances, np.var(stats.matrix, axis=0))


# Задача 5. Шахматная матрица
def test_chess():
    result = chess(ChessInput(rows=3, columns=4, first=0, second=1))
    expected = np.array([
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
    ])
    np.testing.assert_array_equal(result, expected)


# Задача 6. Прямоугольник и эллипс
def test_draw_rectangle():
    img = draw_rectangle(RectangleInput(
        width=2, height=2,
        image_height=5, image_width=5,
        shape_color=(255, 0, 0),
        background_color=(0, 0, 0),
    ))
    assert img.shape == (5, 5, 3)
    assert np.all(img[1:3, 1:3] == [255, 0, 0])
    assert np.all(img[0, 0] == [0, 0, 0])


def test_draw_ellipse():
    img = draw_ellipse(EllipseInput(
        semi_axis_x=1, semi_axis_y=1,
        image_height=5, image_width=5,
        shape_color=(0, 255, 0),
        background_color=(0, 0, 0),
    ))
    assert img.shape == (5, 5, 3)
    assert np.all(img[2, 2] == [0, 255, 0])
    assert np.all(img[0, 0] == [0, 0, 0])


# Задача 7. Анализ временного ряда
def test_analyze_time_series():
    values = np.array([1, 3, 2, 5, 4, 0, 1])
    stats = analyze_time_series(TimeSeriesInput(values, window=3))

    assert stats.mean == np.mean(values)
    assert stats.variance == np.var(values)
    assert stats.std == np.std(values)

    np.testing.assert_array_equal(stats.local_maxima_indices, np.array([1, 3]))
    np.testing.assert_array_equal(stats.local_minima_indices, np.array([2, 5]))

    expected_ma = np.array([2.0, 10/3, 11/3, 3.0, 5/3])
    np.testing.assert_allclose(stats.moving_average, expected_ma)


# Задача 8. One-hot encoding
def test_one_hot():
    result = one_hot(OneHotInput(np.array([0, 2, 3, 0])))
    expected = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
    ])
    np.testing.assert_array_equal(result, expected)

    result2 = one_hot(OneHotInput(np.array([1, 0]), class_count=3))
    expected2 = np.array([
        [0, 1, 0],
        [1, 0, 0],
    ])
    np.testing.assert_array_equal(result2, expected2)