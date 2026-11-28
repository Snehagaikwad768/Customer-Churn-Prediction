from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "Customer_Churn_Prediction_8000_Records.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = PROCESSED_DIR / "cleaned_customer_churn.csv"
OUTPUT_EXCEL = REPORTS_DIR / "Data_Cleaning_Log.xlsx"

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}. See data/README.md for setup instructions."
    )

df = pd.read_csv(INPUT_FILE)
original_rows = len(df)
missing_values_identified = int(df.isnull().sum().sum())
duplicates_identified = int(df.duplicated().sum())
print("Original Shape:", df.shape)
print("Missing Values:", missing_values_identified)
print("Duplicate Rows:", duplicates_identified)

if "OnlineBackup" in df.columns:
    df["OnlineBackup"] = df["OnlineBackup"].fillna("Unknown")
numerical_fill_columns = [c for c in ["AvgMonthlyDataUsageGB", "SatisfactionScore", "DaysSinceLastContact"] if c in df.columns]
for col in numerical_fill_columns:
    df[col] = df[col].fillna(df[col].median())

invalid_checks = {}
checks = {
    "TenureMonths outside 0-72": lambda x: (x["TenureMonths"] < 0) | (x["TenureMonths"] > 72),
    "MonthlyCharges <= 0": lambda x: x["MonthlyCharges"] <= 0,
    "TotalCharges < 0": lambda x: x["TotalCharges"] < 0,
    "Negative data usage": lambda x: x["AvgMonthlyDataUsageGB"] < 0,
    "Negative monthly calls": lambda x: x["AvgMonthlyCalls"] < 0,
    "Satisfaction outside 1-5": lambda x: (x["SatisfactionScore"] < 1) | (x["SatisfactionScore"] > 5),
    "Negative days since contact": lambda x: x["DaysSinceLastContact"] < 0,
}
for label, check in checks.items():
    if set(["TenureMonths", "MonthlyCharges", "TotalCharges", "AvgMonthlyDataUsageGB", "AvgMonthlyCalls", "SatisfactionScore", "DaysSinceLastContact"]).issubset(df.columns):
        invalid_checks[label] = int(check(df).sum())

df.to_csv(OUTPUT_CSV, index=False)
log_df = pd.DataFrame([
    ["Original row count", original_rows],
    ["Missing values identified", missing_values_identified],
    ["Duplicates identified", duplicates_identified],
    ["Invalid values found in selected checks", sum(invalid_checks.values())],
    ["Actions performed", "Filled selected missing values using Unknown and median; ran selected business-rule checks."],
    ["Final row count", len(df)],
], columns=["Item", "Details"])
checks_df = pd.DataFrame(list(invalid_checks.items()), columns=["Business Rule", "Invalid Count"])
with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
    log_df.to_excel(writer, sheet_name="Cleaning Log", index=False)
    checks_df.to_excel(writer, sheet_name="Validation Checks", index=False)
print("\nCleaning completed successfully!")
print("Final Shape:", df.shape)
print("Remaining Missing Values:", int(df.isnull().sum().sum()))
print("Cleaned CSV:", OUTPUT_CSV)
print("Cleaning Log Excel:", OUTPUT_EXCEL)
