import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------
# Load dataset
# ----------------------------

df = pd.read_csv("datasets/balanced_6class.csv")

df = df[["Text", "Category"]]

df["Text"] = df["Text"].fillna("").astype(str)
df["Category"] = df["Category"].fillna("").astype(str)

df = df[
    (df["Text"].str.strip() != "") &
    (df["Category"].str.strip() != "")
]

print("\nCategory Counts\n")
print(df["Category"].value_counts())

# ----------------------------
# Encode labels
# ----------------------------

encoder = LabelEncoder()

y = encoder.fit_transform(df["Category"])

X = df["Text"]

# ----------------------------
# Train Test Split
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# ----------------------------
# Model
# ----------------------------

model = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            max_features=20000,
            min_df=2,
            sublinear_tf=True
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            C=2.0,
            random_state=42
        )
    )

])

print("\nTraining Model...\n")

model.fit(X_train, y_train)

# ----------------------------
# Evaluation
# ----------------------------

pred = model.predict(X_test)

print("\nAccuracy :", accuracy_score(y_test, pred))

print("\nClassification Report\n")
print(classification_report(
    y_test,
    pred,
    target_names=encoder.classes_
))



# ----------------------------
# Save
# ----------------------------

joblib.dump(model, "model/pdf_classifier.pkl")

joblib.dump(encoder, "model/label_encoder.pkl")

print("\nModel Saved Successfully!")