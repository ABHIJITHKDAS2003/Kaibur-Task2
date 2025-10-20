# Consumer Complaint Classifier

A machine learning system that automatically categorizes consumer financial complaints into 4 product types using text classification.

## What's Inside

This project trains a classifier on consumer complaint narratives from the CFPB database. It uses TF-IDF features and a Linear SVM to achieve **90.92% accuracy** on unseen data.

## Features

- Classifies complaints into 4 categories (Credit reporting, Debt collection, Consumer Loan, Mortgage)
- Fast training (< 5 minutes on 110K samples)
- Interactive prediction tool
- Saved model for reuse
- Comprehensive evaluation metrics
- Screenshot proof of execution

## Tech Stack

| Layer | Tools Used |
|-------|-----------|
| Language | Python 3.11 |
| ML Library | scikit-learn |
| Data Processing | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model Storage | joblib |

## Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 90.92% |
| Algorithm | Linear SVM |
| Dataset Size | 110,089 complaints |
| Training Time | ~5 minutes |
| Overfitting Gap | 4.24% |

### Per-Category Results

| Category | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| Credit reporting | 91.32% | 89.22% | 90.26% |
| Debt collection | 90.71% | 90.72% | 90.72% |
| Consumer Loan | 75.69% | 78.08% | 76.86% |
| Mortgage | 95.17% | 96.36% | 95.76% |

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Predictions (using pre-trained model)
```bash
python predict.py
```

### 3. Retrain Model (optional)
Update the CSV path in `consumer_complaint_classifier.py` (line 52), then:
```bash
python consumer_complaint_classifier.py
```

### 4. Test Everything
```bash
python test_setup.py
```

## 📸 Screenshots (Proof of Execution)

All screenshots are in `./screenshots/` with timestamp + username visible.

### Training Output
![Training](screenshots/1_training_output.png)

### Model Results
![Results](screenshots/2_confusion_matrices.png)

### Prediction Demo
![Predictions](screenshots/3_prediction_demo.png)

### File Structure
![Files](screenshots/4_file_structure.png)

### Test Suite
![Tests](screenshots/5_test_passing.png)

## How It Works

1. **Data Loading**: Filters CFPB complaint database for 4 target products
2. **Text Preprocessing**: Cleans text (lowercase, remove stopwords, URLs, special chars)
3. **Feature Extraction**: TF-IDF vectorization with 10K features, trigrams
4. **Model Training**: Trains Linear SVM with balanced class weights
5. **Evaluation**: Tests on held-out 20% of data

## Notes

- Uses only complaint narratives (no product/issue fields to avoid data leakage)
- Handles class imbalance (4.29:1 ratio) with balanced weights
- Train/validation/test split: 60/20/20
- Vectorizer regenerates automatically if missing

## Project Structure

```
kaibur-5/
├── screenshots/                          # Execution proof with timestamps
├── consumer_complaint_classifier.py      # Main training script
├── predict.py                            # Interactive prediction tool
├── test_setup.py                         # Automated test suite
├── best_model.joblib                     # Trained SVM model (313 KB)
├── model_results.png                     # Confusion matrices
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

## Author

Abhijith K Das  
October 20, 2025
