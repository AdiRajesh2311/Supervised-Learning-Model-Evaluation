# Supervised Prediction Comparison — Week 03

## Purpose and limitations
Compare simple supervised predictors using reproducible teaching data. Wine classification predicts a category (cultivar 0, 1 or 2), whereas regression predicts a numeric delivery time in minutes. Wine is not a delivery-lateness dataset. The fictional delivery data are deliberately nonlinear, contain only 18 rows and cannot establish real-world delivery performance. The small held-out sets and one fixed split limit generalization.

## Data provenance and features
- Wine: built-in `sklearn.datasets.load_wine`, 178 rows, 13 chemical measurements (alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols, proanthocyanins, color intensity, hue, OD280/OD315 and proline). Target: cultivar class.
- Delivery: self-created 18-row CSV in `data/`, distance 2–19 km; target minutes generated as 9 + 2.4 × distance + 0.09 × distance² plus fixed noise between -3 and 3 minutes.

## Setup and execution
Use Python 3.11 or newer (with compatible wheels for the pinned dependencies). From this folder:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python walkthrough/sample_walkthrough.py > outputs/walkthrough_output.txt
python baseline.py > outputs/baseline_output.txt
python supervised_prediction.py > outputs/actual_output.txt
```
The final script also writes `outputs/test_report.csv`. Run baseline before final; the baseline records development scores only. Successful execution prints metrics and predictions and reports 14 passing checks.

## Methods
Fixed seed 73, approximately 70% development and 30% held-out. Four shared development folds per task; stratification for classification. Scaling is fitted inside each classification pipeline to prevent leakage. Compare logistic regression, KNN and SVM using accuracy. Compare dummy mean, linear and polynomial regression using mean absolute error (MAE). Select by development scores only, then fit on all development rows and evaluate the selected model on held-out rows. The baseline uses development folds only; held-out scores are produced only by the final script. Classification split: 124/54; regression split: 12/6.

## Actual results
| Classifier | Validation accuracy |
|---|---:|
| Logistic regression | 0.9758 |
| KNN k=7 | 0.9435 |
| SVM | 0.9597 |
| KNN k=4 | 0.9274 |

Logistic regression was selected using development accuracy. All 54 held-out examples were classified correctly. Reducing k from 7 to 4 reduced validation accuracy by about 1.61 percentage points. Perfect accuracy on this small split does not establish universal performance.

| Regressor | Validation MAE (minutes) |
|---|---:|
| Dummy | 17.1346 |
| Linear | 2.5765 |
| Polynomial degree 2 | 1.9459 |
| Polynomial degree 4 | 2.2284 |

Degree 2 was selected; held-out MAE was 1.1808 minutes. Degree 4 increased validation error, suggesting extra complexity was not helpful. The largest held-out error was at zero-based row 9: actual 43.29 minutes, predicted 46.5672 minutes.

## Testing and evidence
14/14 checks passed in the final run. Empty inputs correctly raise ValueError; a single row produces one prediction. Repeating normal predictions after the boundary case gives identical results. All candidates use the same development folds. See outputs for full results and CSV test report. The test report records observed rather than assumed results.

## Walkthrough status
Sheet 3 was not supplied. The walkthrough folder contains an independently created illustrative example, not an exact reproduction. Replace it with the supplied Sheet 3 code and inputs and regenerate its output before submission if exact reproduction is required.

## References
- https://scikit-learn.org/stable/supervised_learning.html
- https://scikit-learn.org/stable/auto_examples/index.html
- https://github.com/scikit-learn/scikit-learn
- https://docs.python.org/3/tutorial/
