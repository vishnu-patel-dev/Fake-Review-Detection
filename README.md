# Fake Review Detection (Text-Only)

A beginner-friendly NLP project that classifies review text as **fake** or **genuine**.
It uses TF-IDF and Logistic Regression as a baseline. No reviewer metadata is used.

## Features
- Text cleaning and TF-IDF vectorization
- Logistic Regression classifier
- Train/test split and Accuracy, Precision, Recall, F1
- Confusion matrix
- Small illustrative dataset included so the demo runs immediately

## Run
```bash
pip install -r requirements.txt
python app.py
```

## Important
The included examples are illustrative, not a research-grade dataset. For your research,
replace `sample_reviews.csv` with your properly labeled combined Yelp + Amazon dataset.
Do not report demo metrics as final research results.

## Research extensions
- Add BERT semantic embeddings/classification
- Add linguistic and sentiment features
- Evaluate Yelp-to-Amazon and Amazon-to-Yelp generalization
- Add SHAP/LIME explanations
