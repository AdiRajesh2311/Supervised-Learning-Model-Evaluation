# Experiment plan
Input: 178 wine observations and 18 fictional delivery records.
Output: cultivar labels and delivery minutes, validation scores, final predictions and test evidence.
Sequence: run illustrative walkthrough, save development-only baseline, compare k=7 and k=4 and degrees 2 and 4 on shared folds, select by validation, evaluate held-out rows, test boundary inputs and repeat predictions.
Dependencies: NumPy and scikit-learn. Seed 73; 30% held out.
