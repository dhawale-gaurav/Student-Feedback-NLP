# Student Feedback Analysis — NLP Embedding & Classifier Benchmark

An end-to-end NLP sentiment classification pipeline comparing four text representation methods across three classifier families on a balanced student feedback dataset.

## Dataset
- **Size:** 600 synthetic feedback samples across 20 students
- **Classes:** Balanced (10 Positive, 10 Negative, 10 Neutral per student)
- **Split:** 80% Train / 20% Test

## Pipeline Overview
1. **Preprocessing:** Text normalization, frequent word removal, and tokenization
2. **Feature / Embedding Methods:**
   - One-Hot Encoding
   - Term Frequency (TF)
   - TF-IDF
   - Word2Vec
3. **Classifiers:**
   - Logistic Regression
   - Support Vector Machine (SVM)
   - RNN
4. **Evaluation:** Accuracy, Macro-F1, and 3×4 confusion matrices across all 12 `(embedding × model)` combinations.

## Results

### Confusion Matrices (3×4 Grid)
![Confusion Matrices](assets/confusion_matrices.png)

### Accuracy & Macro-F1 Comparison
![Metrics Comparison](assets/metrics_comparison.png)

## How to Run
```bash
git clone [https://github.com/dhawale-gaurav/student-feedback-nlp.git](https://github.com/dhawale-gaurav/student-feedback-nlp.git)
cd student-feedback-nlp
pip install -r requirements.txt
python src/pipeline.py
