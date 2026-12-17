"""Эксперимент с ансамблем или полносвязной нейронной сетью."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
)

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучаем Random Forest и возвращаем метрики на тесте."""

    # 1. Подготовка данных
    scaler = StandardScaler()
    X_train = scaler.fit_transform(data.train_features)
    X_test = scaler.transform(data.test_features)

    y_train = np.asarray(data.train_target).ravel()
    y_test = np.asarray(data.test_target).ravel()

    # 2. Инициализация модели
    model = RandomForestClassifier(
        n_estimators=300,  # 300 деревьев (хороший баланс)
        max_depth=8,  # Ограничиваем глубину (чтобы не переобучиться)
        min_samples_split=5,
        class_weight='balanced',  # Помогает при дисбалансе классов
        random_state=data.random_seed,
        n_jobs=-1  # Использовать все ядра процессора
    )

    # 3. Обучение (только на train)
    model.fit(X_train, y_train)

    # 4. Предсказание
    probabilities = model.predict_proba(X_test)[:, 1]  # Вероятности класса 1
    predictions = model.predict(X_test)  # Бинарные метки (0 или 1)

    # 5. Формируем ответ
    return EnsembleResult(
        model_name="RandomForest (n=300, depth=8)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0))
    )