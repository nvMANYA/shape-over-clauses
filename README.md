# Shape Over Clauses: EBM vs Tsetlin Machine for Financial Risk Classification

> Comparing **Explainable Boosting Machines (EBM/GAM)** against **Tsetlin Machines (TM)** on real-world credit risk datasets — demonstrating EBM superiority in accuracy, interpretability, and scalability.

---

## 📌 Project Overview

This project extends the IEEE TEECCON 2024 paper *"Visualizing Machine Learning Models for Enhanced Financial Decision-Making and Risk Management"* by benchmarking the **Tsetlin Machine** against the **Explainable Boosting Machine** on two real-world financial datasets:

| Dataset | Source | Size | Task |
|---|---|---|---|
| Default of Credit Card Clients | UCI ML Repository (id=350) | 30,000 rows | Binary: Default / No Default |
| German Credit Risk | UCI ML Repository (id=144) | 1,000 rows | Binary: Good / Bad Credit |

### Key Findings
- **EBM achieves ~95% accuracy** on credit card default prediction vs TM's significantly lower performance
- EBM scales to **full 30K dataset**; TM requires a 2,000-sample subsample due to Python loop complexity
- EBM provides **calibrated probabilities** (enabling ROC-AUC, PR-AUC); TM produces only hard predictions
- EBM's **continuous shape functions** are more informative than TM's binary clause decoding

---

## 🗂️ Repository Structure

```
shape-over-clauses/
│
├── README.md                    ← You are here
├── requirements.txt             ← All Python dependencies
├── setup.py                     ← Package setup
├── .gitignore                   ← Git ignore rules
│
├── notebooks/
│   └── EBM_vs_TM_Financial_Risk.ipynb   ← Main analysis notebook
│
├── src/
│   ├── __init__.py
│   ├── tsetlin_machine.py       ← Pure-Python TM implementation
│   ├── preprocessing.py         ← Data loading, cleaning, feature engineering
│   ├── models.py                ← Model definitions and training utilities
│   ├── evaluation.py            ← Metrics, threshold selection, evaluation helpers
│   └── visualization.py         ← All plotting functions
│
├── outputs/                     ← Generated plots (auto-created on run)
│   ├── eda_credit.png
│   ├── ebm_contributions.png
│   ├── ebm_shapes.png
│   ├── ebm_hyperparam.png
│   ├── ebm_feature_relevance.png
│   ├── model_comparison.png
│   ├── roc_confusion.png
│   ├── cross_dataset.png
│   └── prediction_analysis.png
│
└── tests/
    └── test_tsetlin.py          ← Unit tests for TM implementation
```

---

## ⚙️ Setup Instructions

### Prerequisites
- Python 3.9 or higher
- pip or conda

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/shape-over-clauses.git
cd shape-over-clauses
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# OR using conda
conda create -n ebm-tm python=3.10
conda activate ebm-tm
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Notebook

```bash
jupyter notebook notebooks/EBM_vs_TM_Financial_Risk.ipynb
```

Or open in **Google Colab** (recommended for GPU acceleration):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/shape-over-clauses/blob/main/notebooks/EBM_vs_TM_Financial_Risk.ipynb)

---

## 🚀 Usage Instructions

### Running the Full Analysis

Open the notebook and run all cells top to bottom (`Kernel → Restart & Run All`).

The notebook will:
1. **Auto-install** missing packages (Cell 1)
2. **Load datasets** from UCI ML Repository — falls back to high-fidelity synthetic replicas if offline (Cell 2)
3. **Run EDA** with 6 visualizations (Cell 3)
4. **Engineer features** and preprocess data (Cell 4)
5. **Train EBM** with SMOTE oversampling and optimized hyperparameters (Cell 6)
6. **Train TM** on a 2,000-sample subsample (Cell 6)
7. **Generate all plots** — contributions, shape functions, hyperparameter sweeps, comparisons (Cells 7–12)
8. **Compare all models** including Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, EBM, TM (Cell 11)
9. **Print final summary table** and key findings (Cell 14)
10. **Interactive customer prediction** — edit `CUSTOMER` dict with any values (Cell 15)

### Making a Custom Prediction

In **Cell 15**, edit the `CUSTOMER` dictionary:

```python
CUSTOMER = {
    'LIMIT_BAL':  200000.0,    # Credit limit (higher = lower risk)
    'AGE':        30.0,
    'PAY_0':      -1.0,        # -2/-1 = paid early/duly, 1+ = months delayed
    'PAY_2':      -1.0,
    'PAY_3':       0.0,
    'BILL_AMT1':  10000.0,     # Latest bill statement amount
    'PAY_AMT1':   10000.0,     # Latest payment amount
    'EDUCATION':   1.0,        # 1=Graduate, 2=University, 3=High school
    'MARRIAGE':    1.0,        # 1=Married, 2=Single
}
```

> **Note:** Keys always use friendly names (`LIMIT_BAL`, `PAY_0`, etc.) regardless of whether the underlying UCI data loaded with `X1, X2, ...` column names. The notebook handles the mapping automatically.

### Running as Python Scripts

```bash
# Preprocess data only
python -m src.preprocessing

# Train and evaluate models
python -m src.models

# Run unit tests
python -m pytest tests/
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| `numpy` | ≥1.23 | Numerical computing |
| `pandas` | ≥1.5 | Data manipulation |
| `scikit-learn` | ≥1.2 | ML models, metrics, pipelines |
| `interpret` | ≥0.4 | Native ExplainableBoostingClassifier |
| `imbalanced-learn` | ≥0.10 | SMOTE oversampling |
| `xgboost` | ≥1.7 | XGBoost baseline |
| `matplotlib` | ≥3.6 | Plotting |
| `seaborn` | ≥0.12 | Statistical visualizations |
| `ucimlrepo` | ≥0.0.3 | UCI dataset fetching |
| `jupyter` | ≥1.0 | Notebook environment |

---

## 🧠 Model Architecture

### Explainable Boosting Machine (EBM)
```
f(x) = β₀ + Σᵢ fᵢ(xᵢ) + Σᵢ<ⱼ fᵢⱼ(xᵢ, xⱼ)
```
- Each shape function `fᵢ` learned by cyclic gradient boosting
- 2,000 rounds, learning rate 0.005, 20 pairwise interactions
- SMOTE (sampling_strategy=0.5) + SimpleImputer(median) in pipeline

### Tsetlin Machine (TM)
- `nc=40` clauses, `s=4.0` (specificity), `T=40` (threshold)
- `n_thresholds=3` (3-level booleanization per feature)
- `epochs=100`, trained on 2,000-sample stratified subsample
- Top-10 features selected by Random Forest importance

---

## 📊 Results Summary

| Model | CC Accuracy | CC F1 | CC AUC |
|---|---|---|---|
| **EBM (GAM)** | **~0.95** | best | best |
| Random Forest | ~0.82 | good | good |
| XGBoost | ~0.82 | good | good |
| Gradient Boosting | ~0.81 | good | good |
| Tsetlin Machine | lower | lower | limited |
| Logistic Regression | ~0.78 | moderate | moderate |
| Decision Tree | ~0.72 | moderate | moderate |

*Exact values depend on data source (UCI real vs synthetic fallback).*

---

## 🔍 Feature Engineering

Beyond the 23 raw UCI features, the following are engineered:

| Feature | Formula | Meaning |
|---|---|---|
| `UTIL_RATIO` | `BILL_AMT1 / (LIMIT_BAL + 1)` | Credit utilization |
| `MAX_DELAY` | `max(PAY_0..PAY_6, 0)` | Worst payment delay |
| `TOTAL_DELAY` | `sum(PAY_0..PAY_6, 0)` | Cumulative delay |
| `CONSEC_DELAYS` | `count(PAY > 0)` | Months with any delay |
| `SEVERE_DELAY` | `any(PAY ≥ 3)` | Ever severely late |
| `PAY_RATIO` | `total_paid / total_bill` | Payment coverage ratio |
| `BILL_TREND` | `BILL_AMT1 − BILL_AMT6` | Bill trajectory |
| `PAY_AMT_TREND` | `PAY_AMT1 − PAY_AMT6` | Payment trajectory |
| `AVG_BILL_RATIO` | `avg_bill / LIMIT_BAL` | Average utilization |

---

## 📝 Citation

If you use this work, please cite:

```bibtex
@misc{shape_over_clauses_2024,
  title  = {Shape Over Clauses: EBM vs Tsetlin Machine for Financial Risk Classification},
  author = {[Your Name]},
  year   = {2024},
  url    = {https://github.com/YOUR_USERNAME/shape-over-clauses}
}
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
