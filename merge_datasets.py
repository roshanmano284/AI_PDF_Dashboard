import pandas as pd
import zipfile

dfs = []

# ==========================================================
# Finance Dataset
# ==========================================================
print("Loading Finance Dataset...")

finance_rows = []

with zipfile.ZipFile("datasets/archive (9).zip") as z:

    finance_folders = [
        "Balance Sheets",
        "Cash Flows",
        "Income Statements",
        "Notes",
        "Others"
    ]

    for file in z.namelist():

        if file.endswith(".html"):

            for folder in finance_folders:

                if f"/{folder}/" in file:

                    html = z.read(file).decode("utf-8", errors="ignore")

                    finance_rows.append({
                        "Text": html,
                        "Category": "Finance"
                    })

                    break

finance = pd.DataFrame(finance_rows)

dfs.append(finance)

# ==========================================================
# Medical Dataset
# ==========================================================
print("Loading Medical Dataset...")

with zipfile.ZipFile("datasets/mtsamples.csv (1).zip") as z:
    medical = pd.read_csv(z.open("mtsamples.csv"))

medical["Text"] = medical["transcription"].fillna("").astype(str)

medical["Category"] = "Medical"

medical = medical[["Text", "Category"]]

dfs.append(medical)

# ==========================================================
# Business Dataset
# ==========================================================
print("Loading Business Dataset...")

business_rows = []

with zipfile.ZipFile("datasets/archive (8).zip") as z:
    for file in z.namelist():
        if file.startswith("business/") and file.endswith(".txt"):
            text = z.read(file).decode("utf-8", errors="ignore")

            business_rows.append({
                "Text": text,
                "Category": "Business"
            })

business = pd.DataFrame(business_rows)

dfs.append(business)



# ==========================================================
# Resume Dataset
# ==========================================================
print("Loading Resume Dataset...")

resume = pd.read_csv("datasets/resume_data.csv")

resume["Text"] = (
    resume["career_objective"].fillna("").astype(str) + " " +
    resume["skills"].fillna("").astype(str) + " " +
    resume["degree_names"].fillna("").astype(str) + " " +
    resume["responsibilities"].fillna("").astype(str)
)

resume["Category"] = "Resume"

resume = resume[["Text", "Category"]]

dfs.append(resume)

education_rows = []

with zipfile.ZipFile("datasets/archive (8).zip") as z:
    for file in z.namelist():
        if file.startswith("education/") and file.endswith(".txt"):
            text = z.read(file).decode("utf-8", errors="ignore")
            education_rows.append({
                "Text": text,
                "Category": "Education"
            })

education = pd.DataFrame(education_rows)
dfs.append(education)


# ==========================================================
# Research Dataset
# ==========================================================
print("Loading Research Dataset...")

with zipfile.ZipFile("datasets/data_set.csv.zip") as z:
    research = pd.read_csv(z.open("data_set.csv"))

research["Text"] = (
    research["title"].fillna("").astype(str) + " " +
    research["abstract"].fillna("").astype(str)
)

research["Category"] = "Research"

research = research[["Text", "Category"]]

dfs.append(research)



# ==========================================================
# Existing Mixed Dataset
# ==========================================================
print("Loading Existing Mixed Dataset...")

mixed = pd.read_csv("datasets/pdf_dataset_fixed.csv")

mixed = mixed[["Text", "Category"]]

dfs.append(mixed)

# ==========================================================
# Merge All Datasets
# ==========================================================
print("\nMerging datasets...")

combined = pd.concat(dfs, ignore_index=True)

combined.dropna(subset=["Text"], inplace=True)

combined["Text"] = combined["Text"].astype(str)

combined = combined[combined["Text"].str.strip() != ""]

combined.drop_duplicates(subset=["Text"], inplace=True)

combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

combined.to_csv("datasets/combined_dataset.csv", index=False)

print("\nCombined Dataset Saved!")

print("\nCategory Counts:")
print(combined["Category"].value_counts())

# ==========================================================
# Create Balanced Dataset
# ==========================================================
print("\nCreating Balanced Dataset...")

counts = combined["Category"].value_counts()

# Ignore categories with very few samples
valid_categories = counts[counts >= 100].index

minimum = counts[valid_categories].min()

print(f"\nUsing {minimum} samples from each category.\n")

balanced = []

for category in valid_categories:
    temp = combined[combined["Category"] == category]
    temp = temp.sample(n=minimum, random_state=42)
    balanced.append(temp)

balanced = pd.concat(balanced)

balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

balanced.to_csv("datasets/balanced_dataset.csv", index=False)

print("Balanced Dataset Saved!")

print("\nBalanced Category Counts:")
print(balanced["Category"].value_counts())

print("\nTotal Samples:", len(balanced))