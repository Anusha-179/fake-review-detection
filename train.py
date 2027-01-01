import pandas as pd
import numpy as np
import os
import joblib
import json
import torch
import warnings
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback
from torch.utils.data import Dataset

# --- NEW IMPORTS FOR SMOTE ---
try:
    from imblearn.over_sampling import SMOTE, RandomOverSampler
except ImportError:
    print("❌ Error: 'imbalanced-learn' is not installed.")
    print("   Please run: pip install imbalanced-learn")
    exit()

warnings.filterwarnings("ignore")

# --- SETUP ---
if not os.path.exists('saved_models'):
    os.makedirs('saved_models')

def load_data():
    """Loads and prepares features without discarding data."""
    print("🔄 Loading Dataset...")
    try:
        df = pd.read_csv('amazon_reviews.txt', sep='\t')
    except:
        print("❌ Error: 'amazon_reviews.txt' not found.")
        return None

    # Map labels: Fake=0, Real=1
    df['target'] = df['LABEL'].map({'__label1__': 0, '__label2__': 1})
    
    # Feature Engineering
    df['is_verified'] = df['VERIFIED_PURCHASE'].map({'Y': 1, 'N': 0, 'y': 1, 'n': 0}).fillna(0)
    df['review_len'] = df['REVIEW_TEXT'].astype(str).apply(lambda x: len(x.split()))
    df['rating'] = pd.to_numeric(df['RATING'], errors='coerce').fillna(3)

    # NO UNDERSAMPLING here. We want the full dataset for SMOTE.
    print(f"✅ Full Dataset Loaded: {len(df)} rows")
    return df

# --- SKLEARN MODELS (SMOTE Enabled) ---
def train_sklearn_models(X_train_df, X_test_df, y_train, y_test):
    print("\n🚀 Training Traditional Models (with SMOTE + Metadata)...")
    
    # 1. Vectorize Text
    print("   > Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train_df['REVIEW_TEXT'].astype(str))
    X_test_tfidf = vectorizer.transform(X_test_df['REVIEW_TEXT'].astype(str))
    
    # 2. Combine Metadata
    meta_cols = ['is_verified', 'rating', 'review_len']
    X_train_meta = X_train_df[meta_cols].values
    X_test_meta = X_test_df[meta_cols].values
    
    X_train_combined = hstack([X_train_tfidf, X_train_meta])
    X_test_combined = hstack([X_test_tfidf, X_test_meta])
    
    # 3. Apply SMOTE
    # This generates synthetic samples for the minority class in the feature space
    print(f"   > Applying SMOTE balancing... (Original: {X_train_combined.shape[0]})")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_combined, y_train)
    print(f"     -> Resampled Size: {X_train_res.shape[0]}")
    
    results = {}
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        'Linear SVM': LinearSVC(dual=False, max_iter=3000),
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Naive Bayes': MultinomialNB()
    }
    
    for name, model in models.items():
        print(f"   > Training {name}...")
        model.fit(X_train_res, y_train_res)
        acc = accuracy_score(y_test, model.predict(X_test_combined))
        results[name] = {'model': model, 'accuracy': acc, 'vectorizer': vectorizer, 'type': 'sklearn'}
        print(f"     Accuracy: {acc*100:.2f}%")
    
    return results

# --- BERT MODEL (Random Oversampling) ---
class AmazonReviewDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

def train_bert_model(X_train_text, X_test_text, y_train, y_test):
    print("\n🚀 Training DistilBERT (Deep Learning with Balancing)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   > Using Device: {device}")
    
    # Handle Imbalance for BERT (SMOTE doesn't work on raw text, so we Random Oversample)
    print("   > Balancing textual data via RandomOverSampler...")
    ros = RandomOverSampler(random_state=42)
    # Reshape for sampling
    X_train_np = np.array(X_train_text).reshape(-1, 1)
    X_train_res, y_train_res = ros.fit_resample(X_train_np, y_train)
    # Flatten back to list
    X_train_res = X_train_res.flatten().tolist()
    
    print(f"     -> Training Samples after balancing: {len(X_train_res)}")

    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    train_enc = tokenizer(X_train_res, truncation=True, padding=True, max_length=128)
    test_enc = tokenizer(X_test_text, truncation=True, padding=True, max_length=128)
    
    train_dataset = AmazonReviewDataset(train_enc, y_train_res)
    test_dataset = AmazonReviewDataset(test_enc, y_test)
    
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2).to(device)
    
    args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        fp16=(device == "cuda"),
        logging_steps=50,
        report_to="none"
    )
    
    def compute_metrics(p):
        preds = np.argmax(p.predictions, axis=1)
        return {"accuracy": accuracy_score(p.label_ids, preds)}
    
    trainer = Trainer(
        model=model, args=args, 
        train_dataset=train_dataset, 
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)]
    )
    
    trainer.train()
    
    metrics = trainer.evaluate()
    acc = metrics['eval_accuracy']
    print(f"     Accuracy: {acc*100:.2f}%")
    
    return {
        'BERT': {
            'model': model, 
            'tokenizer': tokenizer, 
            'accuracy': acc, 
            'type': 'bert'
        }
    }

# --- MAIN DRIVER ---
if __name__ == "__main__":
    # 1. Load Data (Full, no dropping)
    df = load_data()
    
    if df is not None:
        y = df['target'].tolist()
        # Stratified split ensures distribution is kept, then SMOTE fixes the training set
        X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=42, stratify=y)
        
        # 2. Train Traditional Models (SMOTE Applied internally)
        sklearn_results = train_sklearn_models(X_train, X_test, y_train, y_test)
        
        # 3. Train BERT (Random Oversampling Applied internally)
        try:
            bert_results = train_bert_model(
                X_train['REVIEW_TEXT'].astype(str).tolist(), 
                X_test['REVIEW_TEXT'].astype(str).tolist(), 
                y_train, y_test
            )
        except Exception as e:
            print(f"⚠️ BERT Training skipped due to error: {e}")
            bert_results = {}

        # 4. Find the Champion
        all_models = {**sklearn_results, **bert_results}
        best_name = max(all_models, key=lambda k: all_models[k]['accuracy'])
        champion = all_models[best_name]
        
        print(f"\n🏆 AND THE WINNER IS: {best_name} ({champion['accuracy']*100:.2f}%)")
        print("   (This model will be used by the website)")
        
        # 5. Save Champion & Config
        config = {'model_type': champion['type'], 'accuracy': champion['accuracy'], 'name': best_name}
        
        if champion['type'] == 'sklearn':
            joblib.dump(champion['model'], 'saved_models/champion_model.pkl')
            joblib.dump(champion['vectorizer'], 'saved_models/champion_vectorizer.pkl')
        else:
            champion['model'].save_pretrained('saved_models/champion_bert')
            champion['tokenizer'].save_pretrained('saved_models/champion_bert')
            
        with open('saved_models/model_config.json', 'w') as f:
            json.dump(config, f)
            
        print("💾 Best model saved to 'saved_models/'. Run 'python app.py' to start the app.")