# Week 4: Improve and Present

Tuning our best Week 3 Titanic classifier (**Logistic Regression**) through domain feature engineering and `GridSearchCV`, interpreting standardized feature coefficients, and presenting a non-technical executive summary.

## Links
* **Google Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1SNIctKCJKVDXoONLPr8V314q8P09J9m-?usp=sharing)

## Before vs. After Results (80/20 Split: 712 Train / 179 Test)

| Stage | 5-Fold CV | Test Acc | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0. Baseline LR (Week 3) | 0.7963 | 0.8045 | 0.7931 | 0.6667 | 0.7244 | 0.8437 |
| 1. + Feature Engineering | 0.8005 | 0.8045 | 0.7833 | 0.6812 | 0.7287 | 0.8535 |
| 2. + `GridSearchCV` (`C=0.05`) | **0.8132** | **0.8268** | **0.8519** | 0.6667 | **0.7480** | **0.8538** |

## Repository Contents
* `Week4_Improve_and_Present_Colab.ipynb` — Google Colab notebook with domain feature engineering, `GridSearchCV`, before/after chart, coefficient chart, and executive summary.
* `Week4_Improve_and_Present_Report.docx` / `Week4_Improve_and_Present_Report.pdf` — 4-page report with before/after metrics, feature importance chart, final pipeline code, standalone one-page manager summary, and Colab link.
* `screenshots/` — Before/after progression chart, feature coefficient chart, and Colab output snapshot.
* `generate_deliverables.py` — Script to reproduce model tuning, visuals, DOCX, and PDF locally.
* `requirements.txt` — Python dependencies.

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python generate_deliverables.py
```
