from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "feature_engineered_data.csv"
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Feature-engineered dataset not found: {INPUT_FILE}. Run src/feature_engineering.py first.")
df = pd.read_csv(INPUT_FILE)
X = df.drop(columns=["Churn", "CustomerID"], errors="ignore")
y = df["Churn"].map({"No": 0, "Yes": 1})
if y.isna().any():
    raise ValueError("Target column Churn contains values other than 'No' and 'Yes'.")
numeric_features = X.select_dtypes(include=["number"]).columns
categorical_features = X.select_dtypes(exclude=["number"]).columns
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer([("num", numeric_transformer, numeric_features), ("cat", categorical_transformer, categorical_features)])
pipeline = Pipeline([("preprocessor", preprocessor)])
X_train_processed = pipeline.fit_transform(X_train)
X_test_processed = pipeline.transform(X_test)
print("Original dataset:", df.shape)
print("Training data:", X_train_processed.shape)
print("Testing data:", X_test_processed.shape)
print("Preprocessing completed successfully!")
