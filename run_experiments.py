import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import compare_classical_models, train_linear_regression, train_logistic_classifier


def main():
    root = Path(__file__).resolve().parent
    sp = pd.read_csv(root / 'Student_Performance.csv')
    sp['Extracurricular Activities'] = sp['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
    X = sp.drop(columns=['Performance Index']).to_numpy(dtype=float)
    y = sp['Performance Index'].to_numpy(dtype=float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)
    reg = train_linear_regression(RegressionInput(Xtr_s, ytr, Xte_s, yte, 0.05, 800))
    test_mse = float(mean_squared_error(yte, reg.predictions))

    german = pd.read_csv(root / 'german.csv')
    if german.shape[1] == 1:
        german = pd.read_csv(root / 'german.csv', sep=';')
    yg = german.iloc[:, 0].to_numpy(dtype=int)
    if set(np.unique(yg)) == {1, 2}:
        yg = (yg == 1).astype(int)
    Xg = german.iloc[:, 1:].to_numpy(dtype=float)
    Xtr, Xte, ytr, yte = train_test_split(Xg, yg, test_size=0.2, random_state=42, stratify=yg)
    scaler = StandardScaler()
    Xtr_s, Xte_s = scaler.fit_transform(Xtr), scaler.transform(Xte)
    inp = ClassificationInput(Xtr_s, ytr, Xte_s, yte, 0.1, 1000)
    own = train_logistic_classifier(inp)
    own_metrics = {
        'roc_auc': roc_auc_score(yte, own.probabilities),
        'accuracy': accuracy_score(yte, own.predictions),
        'precision': precision_score(yte, own.predictions, zero_division=0),
        'recall': recall_score(yte, own.predictions, zero_division=0),
        'f1': f1_score(yte, own.predictions, zero_division=0),
    }
    comp = compare_classical_models(inp)
    results = {
        'linear_regression': {'test_mse': round(test_mse, 6)},
        'classification': {'own_logistic': {k: round(float(v), 6) for k, v in own_metrics.items()},
            'logistic_regression': {k: round(v, 6) for k, v in asdict(comp.logistic_regression).items()},
            'decision_tree': {k: round(v, 6) for k, v in asdict(comp.decision_tree).items()},
            'knn': {k: round(v, 6) for k, v in asdict(comp.knn).items()}},
    }
    (root / 'experiment_results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
