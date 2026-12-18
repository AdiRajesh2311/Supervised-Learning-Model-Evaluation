from pathlib import Path
import csv
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.dummy import DummyRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_absolute_error

ROOT = Path(__file__).resolve().parent

def run():
    tests = []
    def check(case, inputs, expected, actual, passed):
        tests.append([case, inputs, expected, str(actual), 'PASS' if passed else 'FAIL'])
    wine = load_wine()
    data = np.loadtxt(ROOT / 'data/delivery_times.csv', delimiter=',', skiprows=1)
    for task, X, y, models, scoring, cv in [
        ('Classification', wine.data, wine.target, {
            'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            'KNN k=7': make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
            'SVM': make_pipeline(StandardScaler(), SVC())},
            'accuracy', StratifiedKFold(4, shuffle=True, random_state=73)),
        ('Regression', data[:, :1], data[:, 1], {
            'Dummy': DummyRegressor(), 'Linear': LinearRegression(),
            'Polynomial degree=2': make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())},
            'neg_mean_absolute_error', KFold(4, shuffle=True, random_state=73))]:
        classification = task == 'Classification'
        dev, hold = train_test_split(np.arange(len(y)), test_size=0.30, random_state=73, stratify=y if classification else None)
        folds = list(cv.split(X[dev], y[dev]))
        print(f'\n{task}: development={len(dev)}, held-out={len(hold)}')
        print('Held-out row indices:', hold.tolist())
        scores = {}
        for name, model in models.items():
            scores[name] = cross_val_score(model, X[dev], y[dev], cv=folds, scoring=scoring).mean()
            print(f'{name}: validation {"accuracy" if classification else "MAE"} = {scores[name] if classification else -scores[name]:.4f}')
        selected = max(scores, key=scores.get)
        print('Development-only baseline; held-out rows reserved for final run.')
        continue

if __name__ == '__main__':
    run()
