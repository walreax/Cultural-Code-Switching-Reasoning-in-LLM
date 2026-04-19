import pandas as pd
import re

# ==============================
# STEP 1: Define regions
# ==============================

regions = [
    "Andaman and Nicobar", "Andhra Pradesh", "Arunachal Pradesh", "Assam",
    "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana", "Himachal Pradesh",
    "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra",
    "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Delhi", "Jammu and Kashmir", "Ladakh"
]

# ==============================
# STEP 2: Extract region from question text
# ==============================

def extract_region(question):
    q = str(question).lower()
    
    for region in regions:
        if re.search(region.lower(), q):
            return region
    
    return "Unknown"

# ==============================
# STEP 3: Load dataset
# ==============================

df = pd.read_csv("sanskriti_L3_20k.csv")

if "question" not in df.columns:
    raise ValueError("CSV must contain a 'question' column")

# ==============================
# STEP 4: Add new column
# ==============================

df["question_region"] = df["question"].apply(extract_region)

# ==============================
# STEP 5: Sort by detected region
# ==============================

df_sorted = df.sort_values(by="question_region")

# ==============================
# STEP 6: Save updated file
# ==============================

df_sorted.to_csv("sorted_by_question_region.csv", index=False)

print("✅ Saved: sorted_by_question_region.csv")