import pandas as pd

# Load dataset
data = pd.read_csv("dataset.csv")

print("DATASET LOADED SUCCESSFULLY\n")

print(data)

# Test input
test_text = "patient has fever and cough"

# Simple prediction logic
if "fever" in test_text or "cough" in test_text:

    prediction = "Viral"

elif "pressure" in test_text or "diabetes" in test_text:

    prediction = "Chronic"

else:

    prediction = "Acute"

print("\nTEST INPUT:")
print(test_text)

print("\nPREDICTION:")
print(prediction)