import pandas as pd
import random

categories = {
    "Finance": [
        "Balance sheet for the financial year",
        "Bank account statement",
        "Income tax return document",
        "GST invoice",
        "Profit and loss statement"
    ],

    "Medical": [
        "Patient medical report",
        "Doctor prescription",
        "Blood test report",
        "X-ray scan report",
        "Hospital discharge summary"
    ],

    "Education": [
        "Student marksheet",
        "University degree certificate",
        "School transfer certificate",
        "Semester examination result",
        "Course completion certificate"
    ],

    "Business": [
        "Business proposal document",
        "Company annual report",
        "Sales report",
        "Purchase invoice",
        "Employee payroll report"
    ],

    "Research": [
        "Artificial Intelligence research paper",
        "Machine Learning journal",
        "Data Science project report",
        "Research methodology document",
        "Conference paper"
    ]
}

data = []

for category, texts in categories.items():
    for _ in range(250):      # 250 samples × 5 categories = 1250 rows
        sentence = random.choice(texts)
        data.append([sentence, category])

df = pd.DataFrame(data, columns=["Text", "Category"])

df = df.sample(frac=1).reset_index(drop=True)

df.to_csv("datasets/pdf_dataset.csv", index=False)

print("Dataset Created Successfully!")
print("Total Rows:", len(df))