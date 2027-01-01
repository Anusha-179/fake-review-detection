# Fake Review Detection

A web app that checks whether an Amazon product review looks real or fake.

## What it does
- Takes a review, its star rating and whether it was a verified purchase
- Predicts **Real Review** or **Fake Review**, with the model's confidence
- Has user sign-up, login and an admin page

## Method
- Data: 21,000 labelled Amazon reviews (10,500 per class), split 80/20
- Text features: TF-IDF (5,000 words)
- Other features: verified purchase, rating, review length
- Models compared: Random Forest, Linear SVM, Logistic Regression, Gradient Boosting, Naive Bayes, DistilBERT
- A SMOTE step is included, although the data is already balanced

## Result
Random Forest performed best, with **81.6% accuracy** on 4,200 test reviews.

The best model was chosen using the same test reviews, so accuracy on new data may be lower.

## Tools
Python, Flask, scikit-learn, Transformers (DistilBERT), pandas

## How to run
1. `pip install -r requirements.txt`
2. Put the dataset in this folder as `amazon_reviews.txt` (tab-separated). It is not included here.
   Needed columns: `LABEL`, `RATING`, `VERIFIED_PURCHASE`, `REVIEW_TEXT`
3. `python train.py` (DistilBERT training is slow without a GPU)
4. `python app.py`, then open http://127.0.0.1:5000

This is a learning project. The app creates a default `admin` account with a demo password in `app.py`, so change it before using the app anywhere public.
