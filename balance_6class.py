import pandas as pd

df = pd.read_csv("datasets/combined_dataset.csv")

categories = [
    "Resume",
    "Finance",
    "Medical",
    "Research",
    "Business",
    "Education"
]

balanced = []

for cat in categories:
    temp = df[df["Category"] == cat]

    if len(temp) < 249:
        print(f"{cat} has only {len(temp)} samples")
    else:
        balanced.append(temp.sample(n=249, random_state=42))

balanced = pd.concat(balanced)

balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)

balanced.to_csv("datasets/balanced_6class.csv", index=False)

print(balanced["Category"].value_counts())