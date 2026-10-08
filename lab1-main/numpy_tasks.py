"""Реализация задач на NumPy."""

import numpy as np

from grader_contracts.numpy_tasks import (
    BinarizeInput,
    ChessInput,
    EllipseInput,
    MatrixInput,
    MatrixStatistics,
    MatrixVectorBatchInput,
    OneHotInput,
    RandomMatrixInput,
    RectangleInput,
    TimeSeriesInput,
    TimeSeriesStatistics,
)


def sum_prod(data: MatrixVectorBatchInput) -> np.ndarray:
    matrices = np.asarray(data.matrices)
    vectors = np.asarray(data.vectors)

    products = matrices @ vectors
    return np.sum(products, axis=0)


def binarize(data: BinarizeInput) -> np.ndarray:
    matrix = np.asarray(data.matrix)
    threshold = data.threshold

    return (matrix > threshold).astype(int)


def unique_rows(data: MatrixInput) -> list[list[float]]:
    matrix = np.asarray(data.matrix)
    return [np.unique(row).tolist() for row in matrix]


def unique_columns(data: MatrixInput) -> list[list[float]]:
    matrix = np.asarray(data.matrix)
    return [np.unique(column).tolist() for column in matrix.T]


def matrix_statistics(data: RandomMatrixInput) -> MatrixStatistics:
    rows = data.rows
    columns = data.columns
    mean = data.mean
    std = data.std
    seed = data.seed

    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=mean, scale=std, size=(rows, columns))

    row_means = np.mean(matrix, axis=1)
    column_means = np.mean(matrix, axis=0)
    row_variances = np.var(matrix, axis=1)
    column_variances = np.var(matrix, axis=0)

    return MatrixStatistics(
        matrix=matrix,
        row_means=row_means,
        column_means=column_means,
        row_variances=row_variances,
        column_variances=column_variances,
    )


def chess(data: ChessInput) -> np.ndarray:
    rows = data.rows
    columns = data.columns
    first = data.first
    second = data.second

    i, j = np.indices((rows, columns))
    return np.where((i + j) % 2 == 0, first, second)


def draw_rectangle(data: RectangleInput) -> np.ndarray:
    width = data.width
    height = data.height
    image_height = data.image_height
    image_width = data.image_width
    shape_color = data.shape_color
    background_color = data.background_color

    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    image[:, :] = background_color

    top = (image_height - height) // 2
    left = (image_width - width) // 2

    image[top:top + height, left:left + width] = shape_color
    return image


def draw_ellipse(data: EllipseInput) -> np.ndarray:
    semi_axis_x = data.semi_axis_x
    semi_axis_y = data.semi_axis_y
    image_height = data.image_height
    image_width = data.image_width
    shape_color = data.shape_color
    background_color = data.background_color

    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    image[:, :] = background_color

    y, x = np.ogrid[:image_height, :image_width]
    x0 = (image_width - 1) / 2
    y0 = (image_height - 1) / 2

    mask = (
        (x - x0) ** 2 / semi_axis_x ** 2
        + (y - y0) ** 2 / semi_axis_y ** 2
    ) <= 1

    image[mask] = shape_color
    return image


def analyze_time_series(data: TimeSeriesInput) -> TimeSeriesStatistics:
    values = np.asarray(data.values, dtype=float)
    window = data.window

    mean = float(np.mean(values))
    variance = float(np.var(values))
    std = float(np.std(values))

    local_maxima = np.where(
        (values[1:-1] > values[:-2]) & (values[1:-1] > values[2:])
    )[0] + 1

    local_minima = np.where(
        (values[1:-1] < values[:-2]) & (values[1:-1] < values[2:])
    )[0] + 1

    moving_average = np.convolve(
        values, np.ones(window) / window, mode="valid"
    )

    return TimeSeriesStatistics(
        mean=mean,
        variance=variance,
        std=std,
        local_maxima_indices=local_maxima,
        local_minima_indices=local_minima,
        moving_average=moving_average,
    )


def one_hot(data: OneHotInput) -> np.ndarray:
    labels = np.asarray(data.labels, dtype=int)
    class_count = data.class_count

    if labels.size == 0:
        cols = class_count if class_count is not None else 0
        return np.zeros((0, cols), dtype=int)

    if class_count is None:
        class_count = int(np.max(labels)) + 1

    result = np.zeros((len(labels), class_count), dtype=int)
    result[np.arange(len(labels)), labels] = 1

    return result