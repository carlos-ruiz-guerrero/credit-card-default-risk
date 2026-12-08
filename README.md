# 💳 Credit Card Default Risk

Predicting credit card customer defaults: data cleaning and auditing, exploratory analysis, machine learning models, selection of the decision threshold based on cost, fairness audit, and an interactive app in Streamlit.

**🔗 Deployed app:** https://credit-card-default-risk-faathmnelyoxkmebzrgzgf.streamlit.app/

![Simulador de cliente](reports/figures/simulador.png)

## Main results 

| Model               | ROC-AUC (test) | ROC-AUC (cross validation) | PR-AUC |
|---------------------|----------------|----------------------------|---|
| Logistic regression | 0,760          | 0,771                      | 0,527 |
| Gradient Boosting   | **0,781**      | **0,786**                  | **0,558** |

The default rate in the dataset is 22.1%. With the default threshold (0.50), the model detects only 37% of defaults, so the threshold was chosen to minimize the cost. On the test set (6,000 customers, 1,327 defaults):

| Scenario                     | Non-detected default | Good clients flagged | Total cost | Recall | Precision |
|------------------------------|----------------------|----------------------|------------|---|-----------|
| Approve for all              | 1.327                | 0                    | 6.635      | 0 % | –         |
| Threshold 0,50               | 840                  | 247                  | 4.447      | 36,7 % | 66,4 %    |
| **Optimal threshold (0,16)** | **314**              | 1.736                | **3.306**  | **76,3 %** | 36,9 %    |

The optimal threshold reduces costs by 50% compared to passing everyone and by 26% compared to a threshold of 0.50.

> **Key assumption:** An undetected default costs five times more than incorrectly flagging a good customer (a 5-to-1 ratio). This is a hypothesis, not a fact. Given that ratio, the theoretical threshold is 1/(1+5) ≈ 0.17, and the empirical value (0.16) matches it, indicating a reasonably well-calibrated model. The app allows you to change the ratio and the threshold.


## Dataset and cleaning

Dataset: Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H (30.000 Taiwanese clients, 2005, 23 variables).

Data cleaning decisions (registered in `reports/findings/data_audit.csv`):

- `PAY_0` is renamed to `PAY_1` and target variable to `default`.
- `EDUCATION` with non-documented values (0, 5, 6): 345 rows grouped in "others".
- `MARRIAGE` with non-documented value (0): 54 rows grouped in "others".
- `PAY_*` with -2 and 0 (non-documented, more than half of the rows): preserved without modifying and treated as categories.
- 35 duplicate rows (without taking into account `id`): preserved.

## Modeling

- Training/test split (80/20, stratified) **before** adjusting any models or thresholds.
- Derived variables: utilization rate, payment ratio, months in arrears, maximum arrears, and debt trend.
- **The `sex` variable is not used in the model**, so that gender treatment can be audited later.
- The threshold is chosen based on cross-validation predictions on the training set; the test set is used only for the final report.
- Variable importance by permutation: `pay_1` and `months_late` top the list, practically tied because they contain very similar information.

## Equity

| Group  | Real default | Flagged | Recall | False positive |
|--------|--------------|---------|---|----------------|
| Male   | 23,4 %       | 47,9 %  | 78,3 % | 38,6 %         |
| Female | 21,3 %       | 44,4 %  | 74,9 % | 36,2 %         |

- **Gender:** Without including this variable, the differences are small and proportional to the actual default rate.
- **Age:** The false positive rate rises from 33.6% (ages 30–39) to 43.7% (age 50+). Age is indeed a variable in the model. This is a point to watch; this analysis does not include confidence intervals.
- Excluding a sensitive variable does not guarantee the absence of bias, because other variables may act as substitutes.


## Limitations

- Data from Taiwan for 2005: does not reflect current credit conditions in other markets.
- A single test partition; confidence intervals have not been calculated.
- The 5-to-1 cost ratio is an assumption, and the cost of a false positive is simplified.
- Highly correlated variables share significance, and significance does not imply causality.
- Educational project: should not be used for actual credit decisions.


## Project structure

```
app/                 Streamlitt App (cover + 3 pages)
src/credit_default/  Pipeline: data cleaning, EDA, variables, training, threshold, equity, explicability
data/processed/      Clean dataset used by the app
models/              Trained model and threshold
reports/findings/    Output table that the App reads
reports/figures/     Charts
```

## How to replicate it

1. Clone the repository and create and enviornment with Python 3.12:
   ```bash
   pip install -r requirements-dev.txt
   ```
2. Download the dataset from https://doi.org/10.24432/C55S3H, extract the `.zip` and save the file as `data/raw/default_of_credit_card_clients.xls`.
3. Run the pipeline from the root (`PYTHONPATH=src` in Linux/Mac, `$env:PYTHONPATH = "src"` in PowerShell):
   ```bash
   python -m credit_default.data_preparation
   python -m credit_default.eda
   python -m credit_default.train
   python -m credit_default.threshold
   python -m credit_default.fairness
   python -m credit_default.explain
   ```
4. Deploy the App:
   ```bash
   streamlit run app/streamlit_app.py
   ```

Model saved depends on Streamlit version (1.9.1), set in `requirements.txt`. 

Next steps suggested: 

1. GitHub Action that runs `pytest` on every `push` (with the "passing" tag).
2. Have Streamlit use the API instead of loading the model directly, the usual production architecture. 
3. Add Docker containers to pack the API 

## API

In addition to the dashboard, the model is served as a REST API using FastAPI (`src/credit_default/api/`).

### Run locally

```bash
pip install -r requirements-api.txt
# Linux/Mac: PYTHONPATH=src  ·  PowerShell: $env:PYTHONPATH = "src"
uvicorn credit_default.api.main:app --reload
```

Interactive document (Swagger) is found http://127.0.0.1:8000/docs, where it can be tested `POST /predict` with an already filled-in example.

### 🐳 Docker 

The FastAPI prediction service can be packaged and executed in a Docker container.

```bash
docker build -t credit-default-api .
docker run --rm -p 8000:8000 credit-default-api
```

### API Documentation

Once the container is running (http://localhost:8000/docs), interactive Swagger documentation will be available for testing the prediction endpoints.

### Endpoints

| Method | Path             | Description                                                  |
|--------|------------------|--------------------------------------------------------------|
| GET    | `/health`        | Status check                                                 |
| GET    | `/model-info`    | Model, threshold, costs, variables and scikit-learn versions |
| POST   | `/predict`       | Credit default probability and decision                      |
| POST   | `/predict/batch` | The same up to 1,000 clientes                                |

Example of `/predict` response:

```json
{ "probability": 0.0686, "threshold": 0.16, "flagged": false }
```

### Design details

- **Strict input validation** (Pydantic): age between 18 and 100, `education` between 1 and 4, `pay_*` between -2 and 8, non-negative amounts. Invalid data return error 422.
- **Field `sex` is rejected on purpose**: model does not use it and the API does not accept it, so that decision is reflected in contract.
- **Baseline threshold** taken from `models/threshold.json` (0,16, chosen depending on every error cost). Can be overwritten with `?threshold=0.3`.
- Model is loaded only once on start, and the API displays a log if the scikit-learn version does not match the training one (`1.9.1`).
- Educational project: it might not be used to real credit decisions.