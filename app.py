from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt
import os
import json
import joblib
import numpy as np
import scipy.sparse
import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# --- CONFIGURATION ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# --- DATABASE MODEL ---
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(20), unique=True, nullable=False)
    password = db.Column(db.String(60), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- CHAMPION PREDICTOR ---
class ChampionPredictor:
    def __init__(self):
        self.model_type = None
        self.model = None
        self.tokenizer = None 
        self.vectorizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.load_champion()

    def load_champion(self):
        config_path = 'saved_models/model_config.json'
        
        if not os.path.exists(config_path):
            print(" No trained model found. Please run 'train.py'.")
            return

        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
                self.model_type = config['model_type']
                print(f" Loading Champion Model")

            if self.model_type == 'bert':
                self.tokenizer = DistilBertTokenizer.from_pretrained('saved_models/champion_bert')
                self.model = DistilBertForSequenceClassification.from_pretrained('saved_models/champion_bert').to(self.device)
                self.model.eval()
                
            elif self.model_type == 'sklearn':
                self.model = joblib.load('saved_models/champion_model.pkl')
                self.vectorizer = joblib.load('saved_models/champion_vectorizer.pkl')
        except Exception as e:
            print(f" Error loading model: {e}")

    def predict(self, text, rating=3, is_verified=0):
        if not self.model:
            return "Error: Model not loaded", 0

        try:
            # --- BERT PREDICTION (Text Only) ---
            if self.model_type == 'bert':
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(self.device)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probs = F.softmax(outputs.logits, dim=1)
                    confidence, predicted_class = torch.max(probs, dim=1)
                
                label = "Real Review" if predicted_class.item() == 1 else "Fake Review"
                score = round(confidence.item() * 100, 2)
                return label, score

            # --- SKLEARN PREDICTION (Text + Metadata) ---
            elif self.model_type == 'sklearn':
                # 1. Text Features
                tfidf_features = self.vectorizer.transform([text])
                
                # 2. Metadata Features (Must match order in train.py: is_verified, rating, review_len)
                review_len = len(text.split())
                meta_features = np.array([[int(is_verified), int(rating), review_len]])
                
                # 3. Combine
                final_features = scipy.sparse.hstack([tfidf_features, meta_features])
                
                # 4. Predict
                prediction = self.model.predict(final_features)[0]
                label = "Real Review" if prediction == 1 else "Fake Review"
                score = None
                if hasattr(self.model, "predict_proba"):
                    score = round(float(self.model.predict_proba(final_features).max()) * 100, 2)
                return label, score

        except Exception as e:
            print(f"Prediction Error: {e}")
            return "Error", 0

# Initialize
predictor = ChampionPredictor()

# --- ROUTES ---
@app.route('/')
def home(): return render_template('index.html')

@app.route('/base_paper')
def base_paper(): return render_template('base_paper.html')

@app.route('/info')
def info(): return render_template('info.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated: return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        hashed_pw = bcrypt.generate_password_hash(password).decode('utf-8')
        
        if User.query.filter_by(username=username).first():
            flash('Username exists.', 'danger')
        else:
            user = User(username=username, password=hashed_pw, is_admin=False)
            db.session.add(user)
            db.session.commit()
            flash('Account created!', 'success')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated: return redirect(url_for('home'))
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form.get('username')).first()
        if user and bcrypt.check_password_hash(user.password, request.form.get('password')):
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Login failed.', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/admin')
@login_required
def admin_dashboard():
    if not current_user.is_admin: return redirect(url_for('home'))
    return render_template('admin.html', users=User.query.all())

@app.route('/admin/delete/<int:user_id>')
@login_required
def delete_user(user_id):
    if not current_user.is_admin: return redirect(url_for('home'))
    user = User.query.get(user_id)
    if user and user.id != current_user.id:
        db.session.delete(user)
        db.session.commit()
        flash('User deleted.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    label, score, text = None, 0, ""
    rating = 3
    is_verified = False
    
    if request.method == 'POST':
        text = request.form.get('review_text')
        rating = request.form.get('rating')
        is_verified = 'is_verified' in request.form
        
        label, score = predictor.predict(text, rating, is_verified)
        
    return render_template('predict.html', prediction=label, confidence=score, review_text=text)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', password=bcrypt.generate_password_hash('admin123').decode('utf-8'), is_admin=True)
            db.session.add(admin)
            db.session.commit()
    app.run(debug=True)