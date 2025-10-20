import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import VotingClassifier
import re
import joblib
import warnings
warnings.filterwarnings("ignore")

sns.set_style("whitegrid")

TARGET_PRODUCTS = {"Credit reporting": 0, "Debt collection": 1, "Consumer Loan": 2, "Mortgage": 3}
LABEL_NAMES = {v: k for k, v in TARGET_PRODUCTS.items()}

# Common stopwords (faster than NLTK)
STOPWORDS = set(["the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", 
                 "with", "by", "from", "as", "is", "was", "are", "were", "been", "be", 
                 "have", "has", "had", "do", "does", "did", "will", "would", "should", 
                 "could", "may", "might", "must", "can", "i", "my", "me", "we", "our"])

def load_data(csv_path):
    print("Loading data...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"Total records: {len(df)}")
    df = df[df["Product"].isin(TARGET_PRODUCTS.keys())].copy()
    print(f"Filtered records: {len(df)}")
    df["label"] = df["Product"].map(TARGET_PRODUCTS)
    df["text"] = df["Consumer complaint narrative"].fillna("")
    df = df[df["text"].str.strip() != ""].copy()
    print(f"Records with narratives: {len(df)}")
    return df[["Product", "text", "label"]]

def clean_text_improved(text):
    text = str(text).lower()
    # Remove URLs and emails
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    # Remove xxxx patterns (redacted info)
    text = re.sub(r"x{2,}", " ", text)
    # Keep letters and important punctuation
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Remove stopwords
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)

def main():
    print("\n" + "="*70)
    print("FAST IMPROVED CLASSIFIER")
    print("="*70)
    
    df = load_data(r"C:\Users\ABHIJITH K DAS\Downloads\consumer complaint\Consumer_Complaints.csv")
    
    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index().rename(index=LABEL_NAMES))
    
    print("\nCleaning text (removing stopwords, short words)...")
    df["text_clean"] = df["text"].apply(clean_text_improved)
    df = df[df["text_clean"].str.split().str.len() >= 5].copy()
    print(f"Records after filtering: {len(df)}")
    
    print("\n" + "="*70)
    print("IMPROVED FEATURE EXTRACTION")
    print("="*70)
    
    # Better TF-IDF parameters
    vectorizer = TfidfVectorizer(
        max_features=10000,  # More features
        ngram_range=(1, 3),  # Include trigrams
        min_df=3,
        max_df=0.85,
        sublinear_tf=True,
        use_idf=True,
        smooth_idf=True
    )
    
    X = vectorizer.fit_transform(df["text_clean"])
    y = df["label"].values
    
    print(f"Feature matrix: {X.shape}")
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)
    
    models = {}
    results = {}
    
    # 1. Logistic Regression with tuned parameters
    print("\n1. Logistic Regression (tuned)")
    lr = LogisticRegression(
        max_iter=1000, 
        random_state=42, 
        C=2.0,  # Slightly less regularization
        solver="saga",
        class_weight="balanced",
        n_jobs=-1
    )
    lr.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, lr.predict(X_train))
    val_acc = accuracy_score(y_val, lr.predict(X_val))
    test_acc = accuracy_score(y_test, lr.predict(X_test))
    print(f"   Train: {train_acc:.4f} | Val: {val_acc:.4f} | Test: {test_acc:.4f}")
    models["LR"] = lr
    results["LR"] = {"train": train_acc, "val": val_acc, "test": test_acc, "pred": lr.predict(X_test)}
    
    # 2. Linear SVM (very fast and often more accurate)
    print("\n2. Linear SVM")
    svm = LinearSVC(
        max_iter=2000,
        random_state=42,
        C=0.5,
        class_weight="balanced"
    )
    svm.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, svm.predict(X_train))
    val_acc = accuracy_score(y_val, svm.predict(X_val))
    test_acc = accuracy_score(y_test, svm.predict(X_test))
    print(f"   Train: {train_acc:.4f} | Val: {val_acc:.4f} | Test: {test_acc:.4f}")
    models["SVM"] = svm
    results["SVM"] = {"train": train_acc, "val": val_acc, "test": test_acc, "pred": svm.predict(X_test)}
    
    # 3. Naive Bayes
    print("\n3. Multinomial Naive Bayes")
    nb = MultinomialNB(alpha=0.05)
    nb.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, nb.predict(X_train))
    val_acc = accuracy_score(y_val, nb.predict(X_val))
    test_acc = accuracy_score(y_test, nb.predict(X_test))
    print(f"   Train: {train_acc:.4f} | Val: {val_acc:.4f} | Test: {test_acc:.4f}")
    models["NB"] = nb
    results["NB"] = {"train": train_acc, "val": val_acc, "test": test_acc, "pred": nb.predict(X_test)}
    
    # 4. Ensemble - Voting Classifier (combines predictions)
    print("\n4. Ensemble (LR + SVM + NB)")
    print("   Creating voting ensemble...")
    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("svm", svm), ("nb", nb)],
        voting="hard"
    )
    ensemble.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, ensemble.predict(X_train))
    val_acc = accuracy_score(y_val, ensemble.predict(X_val))
    test_acc = accuracy_score(y_test, ensemble.predict(X_test))
    print(f"   Train: {train_acc:.4f} | Val: {val_acc:.4f} | Test: {test_acc:.4f}")
    models["Ensemble"] = ensemble
    results["Ensemble"] = {"train": train_acc, "val": val_acc, "test": test_acc, "pred": ensemble.predict(X_test)}
    
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    print(f"\n{'Model':<15} {'Train':<10} {'Val':<10} {'Test':<10} {'Overfit':<10}")
    print("-"*70)
    for name, res in results.items():
        gap = (res["train"] - res["test"]) * 100
        print(f"{name:<15} {res['train']:<10.4f} {res['val']:<10.4f} {res['test']:<10.4f} {gap:<10.2f}%")
    
    # Find best model
    best_name = max(results, key=lambda k: results[k]["test"])
    best_model = models[best_name]
    best_result = results[best_name]
    
    print("\n" + "="*70)
    print(f"BEST MODEL: {best_name}")
    print("="*70)
    print(f"Test Accuracy: {best_result['test']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, best_result["pred"], 
                                target_names=[LABEL_NAMES[i] for i in range(4)], digits=4))
    
    # Confusion matrix
    fig, axes = plt.subplots(1, len(results), figsize=(5*len(results), 4))
    if len(results) == 1:
        axes = [axes]
    
    for idx, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res["pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                   xticklabels=[LABEL_NAMES[i][:10] for i in range(4)],
                   yticklabels=[LABEL_NAMES[i][:10] for i in range(4)])
        axes[idx].set_title(f"{name}\nTest: {res['test']:.4f}")
        axes[idx].set_ylabel("True")
        axes[idx].set_xlabel("Predicted")
    
    plt.tight_layout()
    plt.savefig("fast_improved_results.png", dpi=150, bbox_inches="tight")
    print("\n Saved: fast_improved_results.png")
    plt.close()
    
    # Save best model
    joblib.dump(best_model, "best_model_improved.joblib")
    joblib.dump(vectorizer, "vectorizer_improved.joblib")
    print("\n Saved: best_model_improved.joblib")
    print(" Saved: vectorizer_improved.joblib")
    
    # Example predictions
    print("\n" + "="*70)
    print("EXAMPLE PREDICTIONS")
    print("="*70)
    
    examples = [
        "My credit report shows accounts that do not belong to me",
        "Debt collector keeps calling about debt I already paid",
        "My auto loan has excessive interest charges and hidden fees",
        "Bank refused to process my mortgage modification request"
    ]
    
    for text in examples:
        clean = clean_text_improved(text)
        X_new = vectorizer.transform([clean])
        pred = best_model.predict(X_new)[0]
        print(f"\n{text}")
        print(f"   {LABEL_NAMES[pred]}")
    
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)

if __name__ == "__main__":
    main()
