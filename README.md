# Machine Learning from Scratch

A collection of three classical supervised machine learning algorithms implemented in Python with NumPy. Each project is based on a university laboratory exercise and includes a synthetic dataset, a preprocessing pipeline, a reproducible experiment, and a separate explanation of the algorithm.

The models do not call scikit-learn or other machine learning libraries. Pandas is used for data preparation and Matplotlib for visualization.

## Projects

| Algorithm | Application | Evaluation | Result |
| --- | --- | --- | --- |
| [Decision Tree](./decision-tree/) | Watermelon ripeness classification | Leave-one-out, 17 labeled examples | Accuracy 82.35% |
| [Linear Regression](./linear-regression/) | Monthly cloud bill prediction | Grouped leave-one-out, 26 labeled examples | MAE $36.98; R² 0.473 |
| [Logistic Regression](./logistic-regression/) | Passenger-flow overload prediction | Stratified holdout, 16 test examples | Accuracy 100%; ROC AUC 1.000 |

These are results on small, synthetic educational datasets and different tasks. They are not directly comparable benchmarks or evidence of real-world predictive accuracy. Details, baselines and limitations are in each project's README.

### Decision tree

Gini impurity, recursive binary splits and majority-class leaves.

![Decision tree fitted on the eligible watermelon records](./decision-tree/results/tree.png)

### Linear regression

Multiple linear regression using NumPy least squares, with a grouped evaluation that keeps repeated input profiles in the same fold.

![Out-of-fold actual versus predicted cloud bills and residuals](./linear-regression/results/prediction_diagnostics.png)

### Logistic regression

Binary classification with a stable sigmoid, cross-entropy loss, L2 regularization and gradient descent.

![Training objective and held-out confusion matrix](./logistic-regression/results/evaluation.png)

## Getting started

Python 3.12 was used to develop and test the projects.

Create a virtual environment from the repository root:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the examples independently:

```bash
python decision-tree/main.py
python linear-regression/main.py
python logistic-regression/main.py
```

Each script reads its own dataset and regenerates tables and plots in its `results/` directory. Paths are relative to each script, so it can also be run from its own project folder.

Run all tests:

```bash
python -m unittest discover -s tests -v
```

The suite contains 26 tests for model mathematics, edge cases, preprocessing, splits and reference results. The GitHub Actions workflow regenerates the experiments and runs the suite.

## Repository structure

```text
machine-learning-from-scratch/
├── decision-tree/
│   ├── data/
│   ├── results/
│   ├── tree.py
│   ├── watermelon_data.py
│   ├── main.py
│   └── README.md
├── linear-regression/
│   ├── data/
│   ├── results/
│   ├── linear_model.py
│   ├── cloud_data.py
│   ├── main.py
│   └── README.md
├── logistic-regression/
│   ├── data/
│   ├── results/
│   ├── logistic_model.py
│   ├── passenger_data.py
│   ├── main.py
│   └── README.md
├── tests/test_models.py
├── .github/workflows/tests.yml
├── .gitignore
├── requirements.txt
└── README.md
```

## About the data and evaluation

The examples retain the records and problem statements from the original university labs. The watermelon CSV is preserved byte-for-byte; the cloud and passenger-flow records are exported from the original Python lists to CSV. The cloud columns have descriptive names.

The refactored experiments separate deterministic validation from training-fitted preprocessing. They do not estimate imputation or scaling statistics from held-out rows. The decision tree retains conflicting binary patterns rather than deleting difficult examples after encoding. Linear regression evaluates on original valid labels, not capped test targets. Logistic regression uses a fixed decision threshold rather than choosing it from test performance.

All included datasets are educational examples. Larger, independently collected data and an appropriate evaluation design would be required for deployment.
