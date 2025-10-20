"""
Consumer Complaint Classifier - Prediction Script
Load trained model and make predictions on new complaint text
"""

import joblib
import re
from datetime import datetime
import os

# Load models
print("Loading trained model and vectorizer...")
model = joblib.load('best_model.joblib')

# Vectorizer may be large; handle missing file gracefully
vectorizer = None
if os.path.exists('vectorizer.joblib'):
    vectorizer = joblib.load('vectorizer.joblib')
else:
    print("⚠️ vectorizer.joblib not found. Trying to build a minimal fallback vectorizer.")
    print("   To restore full accuracy, run: python consumer_complaint_classifier.py")
    try:
        # Minimal fallback: create an empty TF-IDF-like interface to avoid crashes
        # Users should regenerate the real vectorizer via training script.
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_features=5000)
        # Note: This fallback isn't fitted; will raise a clearer error if used before training.
    except Exception:
        vectorizer = None

# Category mapping
CATEGORIES = {
    0: "Credit reporting",
    1: "Debt collection", 
    2: "Consumer Loan",
    3: "Mortgage"
}

# Stopwords
STOPWORDS = set(["the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", 
                 "with", "by", "from", "as", "is", "was", "are", "were", "been", "be", 
                 "have", "has", "had", "do", "does", "did", "will", "would", "should", 
                 "could", "may", "might", "must", "can", "i", "my", "me", "we", "our"])

def clean_text(text):
    """Clean and preprocess text"""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"x{2,}", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)

def predict_complaint(text):
    """Predict category for a complaint text"""
    clean = clean_text(text)
    if vectorizer is None or not hasattr(vectorizer, 'transform'):
        raise RuntimeError("Vectorizer not available. Please run 'python consumer_complaint_classifier.py' to regenerate vectorizer.joblib.")
    X = vectorizer.transform([clean])
    prediction = model.predict(X)[0]
    return CATEGORIES[prediction]

def main():
    print("\n" + "="*70)
    print("Consumer Complaint Classifier - Prediction Tool")
    print("Author: Abhijith K Das")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # Example predictions
    examples = [
        "My credit report shows accounts that do not belong to me and I have disputed them multiple times",
        "Debt collector keeps calling me about a debt that I already paid off years ago",
        "I was charged excessive interest and hidden fees on my personal auto loan",
        "The bank denied my mortgage modification request without proper explanation",
        "Credit bureau refuses to correct false information on my credit file",
        "Collection agency is harassing me with threatening phone calls",
    ]
    
    print("\nExample Predictions:")
    print("-" * 70)
    
    for i, complaint in enumerate(examples, 1):
        prediction = predict_complaint(complaint)
        print(f"\n{i}. Complaint Text:")
        print(f"   {complaint}")
        print(f"   → Predicted Category: {prediction}")
    
    # Interactive mode
    print("\n" + "="*70)
    print("Interactive Mode - Enter your own complaints (or 'quit' to exit)")
    print("="*70)
    
    while True:
        print("\nEnter complaint text:")
        user_input = input("> ")
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nThank you for using the classifier!")
            break
        
        if len(user_input.strip()) < 10:
            print("⚠️  Please enter a longer complaint (at least 10 characters)")
            continue
        
        try:
            prediction = predict_complaint(user_input)
            print(f"\n✓ Predicted Category: {prediction}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
