from grader_contracts.python_basics import (
    PositiveIntegerInput,
    TextInput,
    VectorPairInput,
)
from python_basics import (
    count_one_bits,
    count_vowels,
    has_unique_characters,
    is_balanced_number,
    mse,
    multiplicative_persistence,
    prime_factorization,
    pyramid,
)


# Задача 1. Подсчёт гласных
def test_count_vowels():
    assert count_vowels(TextInput("hello")) == 2
    assert count_vowels(TextInput("HELLO")) == 2
    assert count_vowels(TextInput("rhythm")) == 0
    assert count_vowels(TextInput("")) == 0


# Задача 2. Уникальные символы
def test_has_unique_characters():
    assert has_unique_characters(TextInput("abc")) is True
    assert has_unique_characters(TextInput("")) is True
    assert has_unique_characters(TextInput("abca")) is False
    assert has_unique_characters(TextInput("aa")) is False


# Задача 3. Единичные биты
def test_count_one_bits():
    assert count_one_bits(PositiveIntegerInput(1)) == 1    # 1
    assert count_one_bits(PositiveIntegerInput(5)) == 2    # 101
    assert count_one_bits(PositiveIntegerInput(255)) == 8  # 11111111


# Задача 4. Мультипликативная устойчивость
def test_multiplicative_persistence():
    assert multiplicative_persistence(PositiveIntegerInput(4)) == 0
    assert multiplicative_persistence(PositiveIntegerInput(39)) == 3
    assert multiplicative_persistence(PositiveIntegerInput(999)) == 4


# Задача 5. MSE
def test_mse():
    assert mse(VectorPairInput([1, 2, 3], [1, 2, 3])) == 0.0
    assert mse(VectorPairInput([0], [1])) == 1.0
    assert mse(VectorPairInput([1, 1], [3, 3])) == 4.0


# Задача 6. Разложение на простые множители
def test_prime_factorization():
    assert prime_factorization(PositiveIntegerInput(2)) == "(2)"
    assert prime_factorization(PositiveIntegerInput(12)) == "(2**2)(3)"
    assert prime_factorization(PositiveIntegerInput(86240)) == "(2**5)(5)(7**2)(11)"


# Задача 7. Пирамида из кубиков
def test_pyramid():
    assert pyramid(PositiveIntegerInput(1)) == 1
    assert pyramid(PositiveIntegerInput(5)) == 2
    assert pyramid(PositiveIntegerInput(14)) == 3
    assert pyramid(PositiveIntegerInput(2)) == "It is impossible"


# Задача 8. Сбалансированное число
def test_is_balanced_number():
    assert is_balanced_number(PositiveIntegerInput(1234006)) is True
    assert is_balanced_number(PositiveIntegerInput(123456)) is False
    assert is_balanced_number(PositiveIntegerInput(121)) is True
    assert is_balanced_number(PositiveIntegerInput(12345)) is False