"""Illustrative walkthrough; exact Sheet 3 inputs were not supplied."""
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X = np.array([[2], [4], [6], [8], [10], [12]])
y = np.array([15, 20, 25, 30, 35, 40])
model = LinearRegression().fit(X, y)
print('Regression prediction for distance 14:', model.predict([[14]]).tolist())
classifier = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, [0,0,0,1,1,1])
print('Classification predictions:', classifier.predict([[4],[10]]).tolist())
