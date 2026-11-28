# Customer Churn Prediction Using Machine Learning

## 1. Project Overview
This project demonstrates a machine-learning workflow for predicting customer churn. It covers dataset profiling, data cleaning, exploratory data analysis, statistical analysis, feature engineering, preprocessing, model training, evaluation, hyperparameter tuning, and feature-importance analysis.

## 2. Business Problem
Customer churn can lead to revenue loss and increased customer-acquisition costs. A churn prediction model can help an organization identify customers who may leave and plan appropriate retention activities.

## 3. Objectives
- Understand and profile customer data.
- Clean and validate the dataset.
- Perform exploratory and statistical analysis.
- Create useful features and preprocess model inputs.
- Train and compare Logistic Regression, Decision Tree, and Random Forest models.
- Evaluate the selected model using classification metrics.

## 4. Dataset and Privacy
The original project dataset contained 8,000 records, with the target variable `Churn` (6,560 `No` and 1,440 `Yes`). **The source dataset and customer-level derived files are intentionally not included in this public repository.** This avoids publishing potentially private or confidential customer information.

To run the notebooks, obtain a public, synthetic, or otherwise authorized dataset with the expected schema and save it locally as:

`data/raw/Customer_Churn_Prediction_8000_Records.csv`

See [`data/README.md`](data/README.md). Do not commit private customer data, credentials, or confidential company information.

## 5. Tools and Technologies
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, Joblib
- Jupyter Notebook

## 6. Repository Structure
```text
Customer_Churn_Prediction/
├── data/
│   ├── raw/                 # Local authorized source data; not committed
│   ├── processed/           # Generated local datasets; not committed
│   └── README.md
├── models/
│   ├── final_logistic_model.joblib
│   └── random_forest_model.joblib
├── notebooks/               # Run notebooks in numeric order (01–13)
├── reports/                 # Aggregate metrics and documentation only
├── src/
│   ├── clean_data.py
│   ├── feature_engineering.py
│   └── preprocessing.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 7. Data Cleaning
The project cleaning workflow handles selected missing values, checks duplicate rows, and performs selected business-rule validations. The cleaning log is generated locally under `reports/`. The exact cleaning outcome depends on the authorized dataset supplied by the user.

## 8. Exploratory Data Analysis
The EDA notebooks examine churn distribution, numerical and categorical variables, customer patterns, correlations, and visual summaries.

## 9. Feature Engineering
The feature-engineering workflow creates tenure, spending, usage, and service-interaction groups, plus scaled usage/call scores and an engagement score.

## 10. Machine Learning Workflow
1. Profile the dataset.
2. Clean and validate the data.
3. Perform EDA and statistical analysis.
4. Engineer features.
5. Preprocess numerical and categorical variables.
6. Split data into training and testing sets.
7. Train Logistic Regression, Decision Tree, and Random Forest models.
8. Compare validation metrics and tune model parameters.
9. Evaluate the selected model and inspect feature importance.

## 11. Model Comparison
The project report records the following validation comparison from the original project run:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7469 | 0.3941 | 0.7609 | 0.5193 | 0.8433 |
| Decision Tree | 0.7734 | 0.3750 | 0.3913 | 0.3830 | 0.6242 |
| Random Forest | 0.8250 | 0.5143 | 0.4696 | 0.4909 | 0.8156 |

The original project selected Logistic Regression based on its validation recall, F1 score, and ROC-AUC.

## 12. Evaluation Metrics
Accuracy, precision, recall, F1 score, and ROC-AUC are used to assess model performance. Recall is particularly relevant when identifying as many actual churn cases as possible.

## 13. Saved Models and Results
The repository includes the saved Logistic Regression and Random Forest model artifacts from the project. The original report recorded final Logistic Regression test results of 77.69% accuracy, 43.25% precision, 76.74% recall, 55.32% F1 score, and 85.64% ROC-AUC. These are historical results from the supplied project files and are not a guarantee of performance on a different dataset.

## 14. How to Set Up and Run
Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Place your authorized dataset at `data/raw/Customer_Churn_Prediction_8000_Records.csv`. Then run the preparation scripts from the repository root:

```bash
python src/clean_data.py
python src/feature_engineering.py
python src/preprocessing.py
```

To run the notebooks in execution order, launch Jupyter from the `notebooks` directory so the relative paths in the notebooks resolve consistently:

```bash
cd notebooks
jupyter notebook
```

Run `01_Dataset_Profiling.ipynb` through `13_Feature_Importance.ipynb` in numeric order. Some later notebooks depend on outputs generated by earlier notebooks.

## 15. Load the Saved Logistic Regression Model
```python
import joblib
model = joblib.load("models/final_logistic_model.joblib")
```

The input data must have the same feature schema and preprocessing expectations used when the model was trained.

## 16. Limitations
- Performance depends on the quality and representativeness of the supplied dataset.
- Precision in the original run was lower than recall, so some predicted churn cases may be false positives.
- Predictions are estimates, not guaranteed outcomes.
- The included model artifacts are historical outputs and should be validated before business use.

## 17. Future Scope
- Validate on additional authorized datasets.
- Explore further model tuning and calibration.
- Develop an interactive dashboard or application.
- Connect predictions to practical retention strategies.

## 18. Conclusion
This project demonstrates an end-to-end customer churn prediction workflow using Python and machine learning. Logistic Regression was selected in the original project based on validation results and recorded a test recall of 76.74% and ROC-AUC of 85.64%.

---
**Project:** Customer Churn Prediction Using Machine Learning  
**Selected model:** Logistic Regression  
**Language:** Python
