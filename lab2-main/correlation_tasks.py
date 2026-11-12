"""Задачи второй части лабораторной: корреляционный анализ."""
from __future__ import annotations

import math
import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput


FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]


def _mri_correlations(group: pd.DataFrame) -> dict[str, float]:
    """Считает корреляции Пирсона признаков с MRI_Count внутри группы."""
    return {
        feature: float(group[feature].corr(group["MRI_Count"]))
        for feature in FEATURES
    }


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Проанализируйте brainsize.txt."""
    df = pd.read_csv(data.csv_path, sep="\t", na_values=["NA"])

    women = df[df["Gender"] == "Female"]
    men = df[df["Gender"] == "Male"]

    women_corr = _mri_correlations(women)
    men_corr = _mri_correlations(men)

    candidates = list(women_corr.items()) + list(men_corr.items())
    candidates = [
        (feature, corr)
        for feature, corr in candidates
        if corr is not None and not math.isnan(corr)
    ]

    strongest_mri_feature = (
        max(candidates, key=lambda item: abs(item[1]))[0]
        if candidates
        else ""
    )

    return BrainCorrelationSummary(
        men_count=int(len(men)),
        women_count=int(len(women)),
        women_mri_correlation=women_corr,
        men_mri_correlation=men_corr,
        strongest_mri_feature=strongest_mri_feature,
    )