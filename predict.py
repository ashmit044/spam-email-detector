"""CLI prediction script for Spam Email Detector."""

from pathlib import Path

import joblib


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


class ModelArtifactsError(RuntimeError):
    """Model artifacts are missing, corrupt, or incompatible with this runtime."""


def load_artifacts(model_path=MODEL_PATH, vectorizer_path=VECTORIZER_PATH):
    """Load model artifacts or raise an actionable error for the caller to show."""
    missing = [
        str(path)
        for path in (model_path, vectorizer_path)
        if not Path(path).is_file()
    ]
    if missing:
        raise ModelArtifactsError(
            "Model files not found: " + ", ".join(missing) + ". Run 'python train_model.py' first."
        )
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return model, vectorizer
    except Exception as error:
        raise ModelArtifactsError(
            "Could not load the trained model files. They may be corrupt or "
            "incompatible; run 'python train_model.py' to recreate them."
        ) from error

def classify_message(text: str, model, vectorizer):
    """Classify input text message as Spam or Ham."""
    features = vectorizer.transform([text])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    label = "Spam" if prediction == 1 else "Ham (Legitimate)"
    confidence = probabilities[prediction] * 100
    return label, confidence


def explain_message(text: str, model, vectorizer, top_n: int = 5):
    """Return strongest token-level Naive Bayes signals for spam and ham."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Message text must not be empty.")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    class_labels = list(model.classes_)
    if 0 not in class_labels or 1 not in class_labels:
        raise ValueError("The trained model must include ham (0) and spam (1) classes.")
    spam_index = class_labels.index(1)
    ham_index = class_labels.index(0)
    features = vectorizer.transform([text]).tocsr()
    weights = model.feature_log_prob_[spam_index] - model.feature_log_prob_[ham_index]
    contributions = features.multiply(weights).toarray()[0]
    terms = vectorizer.get_feature_names_out()

    spam_indices = sorted(
        (index for index, score in enumerate(contributions) if score > 0),
        key=lambda index: contributions[index],
        reverse=True,
    )[:top_n]
    ham_indices = sorted(
        (index for index, score in enumerate(contributions) if score < 0),
        key=lambda index: contributions[index],
    )[:top_n]
    return {
        "spam_signals": [(str(terms[index]), float(contributions[index])) for index in spam_indices],
        "ham_signals": [(str(terms[index]), float(contributions[index])) for index in ham_indices],
    }

def main():
    print("--- 📧 Spam Email & SMS Classifier CLI ---")
    try:
        model, vectorizer = load_artifacts()
    except ModelArtifactsError as error:
        print(f"Error: {error}")
        return 1
    print("Model loaded successfully. Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("Enter email/message text: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if not user_input:
            continue

        label, confidence = classify_message(user_input, model, vectorizer)
        print(f"Result: [{label}] (Confidence: {confidence:.1f}%)\n")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
