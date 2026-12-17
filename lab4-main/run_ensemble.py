import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

# Модели для сравнения
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier

from grader_contracts.ensembles import EnsembleInput
from ensemble_models import run_ensemble_experiment

print("Загрузка данных german.csv...")
df = pd.read_csv("german.csv", sep=";")
X = df.drop(columns=["Creditability"]).to_numpy(dtype=float)
y = df["Creditability"].to_numpy(dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Стандартизация (KNN и LogisticRegression очень чувствительны к масштабу!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

all_results = {}


def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    probs = model.predict_proba(X_te)[:, 1]

    metrics = {
        "roc_auc": round(roc_auc_score(y_te, probs), 4),
        "accuracy": round(accuracy_score(y_te, preds), 4),
        "precision": round(precision_score(y_te, preds, zero_division=0), 4),
        "recall": round(recall_score(y_te, preds, zero_division=0), 4),
        "f1": round(f1_score(y_te, preds, zero_division=0), 4)
    }
    all_results[name] = metrics
    print(f"{name:22} | ROC-AUC: {metrics['roc_auc']:.4f} | Accuracy: {metrics['accuracy']:.4f}")


print("\n--- СРАВНЕНИЕ МОДЕЛЕЙ ---")

# 1. Логистическая регрессия
evaluate_model("Logistic Regression", LogisticRegression(max_iter=2000),
               X_train_scaled, X_test_scaled, y_train, y_test)

# 2. KNN (K-соседей)
evaluate_model("KNN (k=5)", KNeighborsClassifier(n_neighbors=5),
               X_train_scaled, X_test_scaled, y_train, y_test)

# 3. Extra Trees
evaluate_model("Extra Trees", ExtraTreesClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
               X_train_scaled, X_test_scaled, y_train, y_test)

# 4. Gradient Boosting
evaluate_model("Gradient Boosting", GradientBoostingClassifier(n_estimators=150, max_depth=4, random_state=42),
               X_train_scaled, X_test_scaled, y_train, y_test)

# 5. Random Forest (ФИНАЛЬНАЯ МОДЕЛЬ)
evaluate_model("Random Forest (Final)",
               RandomForestClassifier(n_estimators=300, max_depth=8, class_weight='balanced', random_state=42,
                                      n_jobs=-1),
               X_train_scaled, X_test_scaled, y_train, y_test)

print("\n--- ПРОВЕРКА КОНТРАКТНОЙ ФУНКЦИИ ---")
# Проверяем, что функция возвращает именно Random Forest с нужными метриками
contract_result = run_ensemble_experiment(EnsembleInput(
    train_features=X_train, train_target=y_train,
    test_features=X_test, test_target=y_test,
    random_seed=42
))
print(f"Модель: {contract_result.model_name}")
print(f"ROC-AUC: {contract_result.roc_auc:.4f}")

# Сохраняем ВСЕ модели в JSON для отчета
with open("experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, ensure_ascii=False, indent=4)

print("\nУспех! Все результаты сохранены в experiment_results.json")