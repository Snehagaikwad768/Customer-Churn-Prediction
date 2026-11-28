from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "cleaned_customer_churn.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "feature_engineered_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Cleaned dataset not found: {INPUT_FILE}. Run src/clean_data.py first.")
df = pd.read_csv(INPUT_FILE)

df["Tenure_Group"] = pd.cut(df["TenureMonths"], bins=[-1, 12, 36, float("inf")], labels=["New", "Medium", "Long-term"])
df["Spending_Category"] = pd.cut(df["MonthlyCharges"], bins=[-float("inf"), 50, 90, float("inf")], labels=["Low Spending", "Medium Spending", "High Spending"])
df["Usage_Category"] = pd.cut(df["AvgMonthlyDataUsageGB"], bins=[-1, 20, 50, float("inf")], labels=["Low Usage", "Medium Usage", "High Usage"])
df["Service_Interaction"] = pd.cut(df["SupportCallsLast90Days"], bins=[-1, 0, 2, float("inf")], labels=["No Interaction", "Low Interaction", "High Interaction"])
for source, target in [("AvgMonthlyDataUsageGB", "DataUsage_Score"), ("AvgMonthlyCalls", "CallsUsage_Score")]:
    minimum, maximum = df[source].min(), df[source].max()
    df[target] = 0.0 if maximum == minimum else ((df[source] - minimum) / (maximum - minimum)) * 100
df["Engagement_Score"] = 0.5 * df["DataUsage_Score"] + 0.5 * df["CallsUsage_Score"]
df.to_csv(OUTPUT_FILE, index=False)

dictionary_df = pd.DataFrame({
    "Feature Name": ["Tenure_Group", "Spending_Category", "Usage_Category", "Service_Interaction", "DataUsage_Score", "CallsUsage_Score", "Engagement_Score"],
    "Definition": ["Customer tenure grouped into New, Medium, and Long-term", "Monthly charges grouped into Low, Medium, and High Spending", "Data usage grouped into Low, Medium, and High Usage", "Support calls grouped into No, Low, and High Interaction", "Scaled data usage score", "Scaled monthly calls score", "Combined score based on data usage and monthly calls"],
    "Purpose": ["Analyze churn across tenure groups", "Analyze customer spending patterns", "Understand customer usage behavior", "Analyze support interactions", "Represent relative data usage", "Represent relative calling activity", "Summarize customer engagement"]
})
dictionary_df.to_excel(REPORTS_DIR / "Feature_Dictionary.xlsx", index=False)
print("Feature engineering completed successfully!")
print("Dataset shape:", df.shape)
print("Saved:", OUTPUT_FILE)
