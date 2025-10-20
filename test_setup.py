"""
Test Script - Verify that everything is working correctly
Author: Abhijith K Das
Date: October 20, 2025
"""

import os
import sys
from datetime import datetime

def check_file_exists(filepath):
    """Check if a file exists"""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        print(f"  ✓ {filepath} ({size:,} bytes)")
        return True
    else:
        print(f"  ✗ {filepath} - MISSING!")
        return False

def test_model_loading():
    """Test if models can be loaded"""
    try:
        import joblib
        model = joblib.load('best_model.joblib')
        vectorizer = joblib.load('vectorizer.joblib')
        print("  ✓ Models loaded successfully")
        return True
    except Exception as e:
        print(f"  ✗ Error loading models: {e}")
        return False

def test_prediction():
    """Test if prediction works"""
    try:
        import joblib
        import re
        
        model = joblib.load('best_model.joblib')
        vectorizer = joblib.load('vectorizer.joblib')
        
        # Simple cleaning
        text = "my credit report has errors"
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        
        X = vectorizer.transform([text])
        prediction = model.predict(X)[0]
        
        categories = {0: "Credit reporting", 1: "Debt collection", 
                     2: "Consumer Loan", 3: "Mortgage"}
        
        print(f"  ✓ Prediction works: '{text}' → {categories[prediction]}")
        return True
    except Exception as e:
        print(f"  ✗ Prediction error: {e}")
        return False

def test_dependencies():
    """Test if all required packages are installed"""
    packages = ['pandas', 'numpy', 'sklearn', 'matplotlib', 'seaborn', 'joblib']
    all_ok = True
    
    for package in packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - NOT INSTALLED!")
            all_ok = False
    
    return all_ok

def main():
    print("\n" + "="*70)
    print("CONSUMER COMPLAINT CLASSIFIER - TEST SUITE")
    print(f"Author: Abhijith K Das")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    tests_passed = 0
    tests_total = 0
    
    # Test 1: Check required files
    print("\n1. Checking Required Files:")
    tests_total += 1
    required_files = [
        'consumer_complaint_classifier.py',
        'predict.py',
        'best_model.joblib',
        'vectorizer.joblib',
        'model_results.png',
        'requirements.txt',
        'README.md'
    ]
    
    all_files_ok = all(check_file_exists(f) for f in required_files)
    if all_files_ok:
        tests_passed += 1
        print("  → All required files present ✓")
    else:
        print("  → Some files are missing ✗")
    
    # Test 2: Check dependencies
    print("\n2. Checking Dependencies:")
    tests_total += 1
    if test_dependencies():
        tests_passed += 1
        print("  → All dependencies installed ✓")
    else:
        print("  → Some dependencies missing ✗")
    
    # Test 3: Load models
    print("\n3. Testing Model Loading:")
    tests_total += 1
    if test_model_loading():
        tests_passed += 1
    
    # Test 4: Test prediction
    print("\n4. Testing Prediction:")
    tests_total += 1
    if test_prediction():
        tests_passed += 1
    
    # Test 5: Check documentation
    print("\n5. Checking Documentation:")
    tests_total += 1
    doc_files = ['README.md', 'QUICKSTART.md', 'SUBMISSION_CHECKLIST.md']
    all_docs_ok = all(check_file_exists(f) for f in doc_files)
    if all_docs_ok:
        tests_passed += 1
        print("  → All documentation present ✓")
    
    # Summary
    print("\n" + "="*70)
    print(f"TEST RESULTS: {tests_passed}/{tests_total} tests passed")
    print("="*70)
    
    if tests_passed == tests_total:
        print("\n✓ ALL TESTS PASSED! Project is ready for submission.")
        print("\nNext steps:")
        print("1. Take screenshots (with timestamp + username)")
        print("2. Add screenshots to screenshots/ folder")
        print("3. Push to GitHub")
        print("4. Verify README displays correctly on GitHub")
        return 0
    else:
        print("\n✗ Some tests failed. Please fix the issues above.")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
