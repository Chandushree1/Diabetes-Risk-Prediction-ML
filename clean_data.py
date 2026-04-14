import pandas as pd

# Load dataset
df = pd.read_csv("diabetes.csv")

# Replace 0 with NaN in important columns
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols] = df[cols].replace(0, pd.NA)

# Fill missing values with mean
df.fillna(df.mean(), inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Save cleaned data
df.to_csv("clean_diabetes.csv", index=False)

print("Data cleaned successfully ✅")