# Credit Risk Scoring: Logistic Regression vs. a Neural Network

Final project for CISB-60, Mt. San Antonio College.

The task was to take a classification problem, build a traditional machine learning model and a deep learning model, tune both, and compare how they perform. I used the German Credit dataset (1,000 loan applicants, 20 features) to predict whether an applicant is a good or bad credit risk.

## What's in here

- `CISB60_Final_Project_Credit_Risk.ipynb` - the main notebook with all the code, charts and write-up
- `CISB60_Final_Project_Credit_Risk.html` - static HTML export of the notebook
- `data/german_credit.csv` - the dataset
- `figures/` - the plots the notebook generates

## How to run it

```
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
jupyter notebook CISB60_Final_Project_Credit_Risk.ipynb
```

The data is also loaded straight from scikit-learn (`fetch_openml("credit-g")`), so the csv is just there for reference.

## Results

![Credit amount by risk class](figures/01_eda_overview.png)

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.78 | 0.804 |
| Logistic Regression (tuned, C=0.1) | 0.79 | 0.810 |
| Neural Network | 0.77 | 0.788 |

Logistic regression came out slightly stronger and is easier to explain, which matters for lending decisions. The neural network caught a few more of the bad-risk applicants, which is often the error you care about most in credit scoring.

![Logistic regression confusion matrix](figures/03_lr_confusion.png)

## Data source

German Credit Data (credit-g) from the UCI Machine Learning Repository, accessed through scikit-learn's `fetch_openml`.
