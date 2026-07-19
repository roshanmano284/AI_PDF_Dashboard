import joblib
import os

# ============================
# Load Saved Model
# ============================

MODEL_PATH = "model/pdf_classifier.pkl"
LABEL_PATH = "model/label_encoder.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("pdf_classifier.pkl not found!")

if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError("label_encoder.pkl not found!")

model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(LABEL_PATH)


# ============================
# Predict Function
# ============================

def predict_category(text):

    prediction = model.predict([text])[0]

    category = label_encoder.inverse_transform([prediction])[0]

    probability = model.predict_proba([text]).max()

    return category, probability




if __name__ == "__main__":

    samples = [

        "Patient blood test report and doctor prescription.",

        "University semester examination marksheet and degree certificate.",

        "Purchase invoice for office furniture.",

        "Bank account statement for the month of June.",

        "Artificial Intelligence research paper on deep learning.",

        "Employee salary payslip for July.",

        "Software Engineer resume with Python and Machine Learning skills.",

        "Legal agreement between two companies.",

        "Insurance policy document for health insurance.",

        "Electricity bill for the month of August."

    ]

    for sample in samples:

        category, confidence = predict_category(sample)

        print("-" * 60)
        print("Text :", sample)
        print("Predicted Category :", category)
        print("Confidence :", f"{confidence*100:.2f}%")


        