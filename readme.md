# Customer Churn AI

An end-to-end machine learning project that predicts which telecom customers are likely to churn, with an interactive Streamlit app that scores a customer and explains the result.

**Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 7,043 customers and 21 columns. After cleaning, 7,032 customers remain and 26.6% of them churned.

## Results

| Metric (held-out test set, 1,407 customers) | Value |
|---|---|
| Churn recall | 0.80 |
| Churn precision | 0.49 |
| Churn F1 | 0.61 |
| ROC-AUC | 0.83 |

- **Final model:** Logistic Regression with balanced class weights, chosen over Random Forest and Gradient Boosting using 5-fold cross-validation. Tuned Gradient Boosting (0.850 ROC-AUC) was not meaningfully better than Logistic Regression (0.846), so the simpler, explainable model was kept.
- **Decision threshold:** 0.50, chosen from out-of-fold predictions on the training data.
- **Key findings:** month-to-month customers churn at 42.7% (two-year: 2.8%), customers in their first six months churn at 53.3%, and fiber optic and electronic check customers churn at about twice the rate of the alternatives.
- **Scores are for ranking:** balanced class weights make raw scores higher than real churn rates, so the app shows a *risk score*, not a literal probability. See the report for details.

The full write-up with charts and recommendations is in `reports/Customer_Churn_Report.docx`.

## Project structure

```
Customer-Churn-AI/
├── data/
│   ├── Telco-Customer-Churn.csv   # raw Kaggle file
│   └── churn_clean.csv            # cleaned data (built by 01_eda.ipynb or src/data.py)
├── notebooks/
│   ├── 01_eda.ipynb               # cleaning and exploratory analysis
│   └── 02_modeling.ipynb          # model comparison, cross-validation, tuning, threshold
├── src/
│   ├── data.py                    # loading, cleaning, train/test split
│   └── train.py                   # pipeline, evaluation, saves the model
├── models/
│   └── churn_model.joblib         # saved final pipeline
├── app/
│   └── app.py                     # Streamlit app
├── reports/
│   └── Customer_Churn_Report.docx
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
# Windows:  venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
```

Place `Telco-Customer-Churn.csv` in `data/` (download it from Kaggle).

## Usage

Run everything from the project root.

**Retrain and save the model**

```bash
python -m src.train
```

This builds `data/churn_clean.csv` if it is missing, prints the test-set report and threshold table, and saves `models/churn_model.joblib`.

**Launch the app**

```bash
streamlit run app/app.py
```

Enter a customer's details and click **Predict churn risk** to see the risk score, a risk level and a chart of the factors that push the score up or down.

**Explore the analysis**

Open `notebooks/01_eda.ipynb` and then `notebooks/02_modeling.ipynb` in VS Code or Jupyter and run the cells in order.

## Method summary

1. **Cleaning:** convert `TotalCharges` to numeric, drop the 11 rows with a blank value (all new customers with tenure 0), and drop `customerID`.
2. **Split:** stratified 80/20 train/test split with a fixed random seed.
3. **Preprocessing:** standard scaling for `tenure`, `MonthlyCharges` and `TotalCharges`, one-hot encoding for the other columns.
4. **Model selection:** four models compared with 5-fold stratified cross-validation, scored on ROC-AUC, recall, precision and F1.
5. **Tuning and threshold:** grid and randomized search on the training data, then a threshold chosen from out-of-fold predictions. The test set was used once, for the final check.

## Limitations

- One dataset from a single telecom, with no time dimension, so results may not transfer elsewhere.
- Findings are correlations, and business impact has not been measured.
- Scores are not calibrated probabilities. Recalibration (for example, isotonic regression) is a possible next step.
