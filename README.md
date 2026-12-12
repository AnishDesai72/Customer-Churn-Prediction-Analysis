# Customer Churn Prediction & Analysis

An end-to-end Data Science, Machine Learning, MySQL, and Streamlit Business Intelligence project built to analyze telecom customer churn, predict churn probability, segment customers by risk, and recommend targeted retention strategies.

---

## Project Structure

```text
├── app/
│   └── streamlit_app.py             # Interactive Streamlit analytics & prediction dashboard
├── data/
│   ├── raw/                         # Raw IBM Telco Customer Churn dataset
│   └── processed/                   # Cleaned & feature-engineered CSVs
├── models/
│   ├── best_churn_model.joblib      # Saved best ML pipeline (preprocessor + classifier)
│   └── model_metadata.json          # Active model metadata & evaluation metrics
├── notebooks/
│   └── 01_eda_telco_churn.ipynb     # Executed Exploratory Data Analysis notebook
├── reports/
│   ├── figures/                     # Saved EDA, ROC, Confusion Matrix & Feature Importance plots
│   ├── model_comparison.csv         # Quantitative model evaluation table
│   └── model_comparison.md          # Detailed model comparison report
├── sql/
│   ├── schema.sql                   # MySQL DDL for customers & churn_predictions tables
│   └── analysis_queries.sql         # Business intelligence SQL queries
├── src/
│   ├── config.py                    # Central paths, thresholds & MySQL config
│   ├── data_loader.py               # Dataset download & loading utilities
│   ├── preprocessing.py             # Cleaning, feature engineering & sklearn ColumnTransformer
│   ├── train_models.py              # Model training, 5-fold CV, evaluation & artifact export
│   ├── predict.py                   # Single & batch churn prediction + retention recommendations
│   ├── database.py                  # MySQL connector, upsert & analytical query runner
│   └── sync_db.py                   # CLI script to populate MySQL with scored customers
├── tests/
│   └── test_pipeline.py             # Automated pytest suite
├── .env.example                     # Sample MySQL environment variables
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## Key Features & Methodology

1. **Data Cleaning & Feature Engineering (`src/preprocessing.py`)**:
   - Handles missing `TotalCharges` for zero-tenure customers, deduplicates records, and standardizes categorical values.
   - Engineers domain features: `tenure_group`, `avg_monthly_spend`, `charge_ratio`, `num_addon_services`, `has_auto_payment`, `is_month_to_month`, and `has_family_ties`.
   - Uses a scikit-learn `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) fitted strictly on training folds to prevent data leakage.

2. **Exploratory Data Analysis (`notebooks/01_eda_telco_churn.ipynb`)**:
   - Analyzes overall churn rate (`26.54%` across `7,043` customers), contract type, tenure, monthly/total charges, payment methods, internet/add-on services, and demographics using Matplotlib & Seaborn.

3. **Machine Learning & Evaluation (`src/train_models.py`)**:
   - Evaluates **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** using 80/20 stratified train-test split and 5-fold Stratified Cross-Validation.
   - Uses balanced class weights (`class_weight='balanced'` / `scale_pos_weight`) to prioritize **Recall** and **ROC-AUC** for churn identification.

   | Model | CV ROC-AUC | CV Recall | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | **Random Forest** | 0.8462 | 0.7358 | 0.7686 | 0.5469 | 0.7487 | 0.6321 | **0.8428** |
   | **Logistic Regression** | 0.8452 | 0.7967 | 0.7331 | 0.4983 | 0.7861 | 0.6100 | 0.8419 |
   | **XGBoost** | 0.8451 | 0.7686 | 0.7516 | 0.5217 | 0.7701 | 0.6220 | 0.8404 |
   | **Decision Tree** | 0.8225 | 0.7893 | 0.7275 | 0.4917 | 0.7914 | 0.6066 | 0.8269 |

4. **Churn Risk Segmentation & Recommendations (`src/predict.py`)**:
   - Segments customers into **Low** (`< 35%`), **Medium** (`35%–65%`), and **High** (`>= 65%`) churn risk with tailored retention actions.

5. **MySQL Integration (`sql/schema.sql`, `sql/analysis_queries.sql`, `src/database.py`)**:
   - Persists customer profiles and prediction results in MySQL and provides analytical queries for segmentation, contract-wise churn, high-risk customer lists, and monthly revenue at risk.

6. **Interactive Streamlit Dashboard (`app/streamlit_app.py`)**:
   - **Overview**: KPIs, risk segmentation donut chart, and model comparison table.
   - **Customer Analytics**: Churn by contract, tenure, payment method, and expected revenue at risk.
   - **Churn Predictor**: Interactive form with probability gauge and personalized retention recommendations.
   - **MySQL Analytics**: Live database sync and SQL query views.

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Data Preprocessing & Model Training
```bash
python -m src.train_models
```

### 3. (Optional) Configure & Sync MySQL
Copy `.env.example` to `.env` and set your MySQL credentials, then run:
```bash
python -m src.sync_db
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

### 5. Run Automated Tests
```bash
pytest -v
```
