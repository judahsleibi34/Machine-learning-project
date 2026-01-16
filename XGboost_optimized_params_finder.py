import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import resample
from scipy.sparse import hstack
import xgboost as xgb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import time
import warnings
import optuna

warnings.filterwarnings('ignore')

os.makedirs('fine_tunned_plots', exist_ok=True)
os.makedirs('fine_tunned_models', exist_ok=True)
print("Created 'plots' and 'models' directories")

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*60)
print("OPTIMIZED WORD-LEVEL LANGUAGE CLASSIFIER")
print("="*60)

start_time_total = time.time()

def tokenize_text(text):
    tokens = re.findall(r'[\w\u0600-\u06FF]+', str(text))
    return [t for t in tokens if len(t) >= 2]

def preprocess_arabic_text(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[أإآ]', 'ا', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'[\u064B-\u0652\u0670\u0640]', '', text)
    return text.strip()

def extract_advanced_features(text):
    features = {}
    features['word_count'] = len(text.split())
    features['char_count'] = len(text)
    features['avg_word_length'] = np.mean([len(w) for w in text.split()]) if text.split() else 0
    arabic_chars = re.findall(r'[\u0600-\u06FF]', text)
    features['arabic_char_ratio'] = len(arabic_chars) / len(text) if text else 0
    punctuations = re.findall(r'[^\w\s\u0600-\u06FF]', text)
    features['punctuation_count'] = len(punctuations)
    digits = re.findall(r'\d', text)
    features['digit_count'] = len(digits)
    return features

print("\nLoading dataset...")
start_time_load = time.time()
dataframe = pd.read_csv('combined_dataset.csv')
load_time = time.time() - start_time_load
print(f"Original dataset: {len(dataframe):,} sentences")
print(f"⏱️  Loading time: {load_time:.2f} seconds")

dataframe['processed_text'] = dataframe['text'].apply(preprocess_arabic_text)

advanced_features = []
for text in dataframe['processed_text']:
    features = extract_advanced_features(text)
    advanced_features.append(features)

features_df = pd.DataFrame(advanced_features)

print("\nExtracting words from sentences...")
start_time_extract = time.time()
word_data = []

for idx, row in dataframe.iterrows():
    text = row['processed_text']
    label = [row['is_arabic'], row['is_english'], row['is_arabizi']].index(1)
    
    words = tokenize_text(text)
    for word in words:
        word_data.append({
            'word': word,
            'label': label,
            'original_sentence_id': idx
        })
    
    if (idx + 1) % 50000 == 0:
        print(f"  Processed {idx + 1:,} sentences...")

word_df = pd.DataFrame(word_data)
extract_time = time.time() - start_time_extract
print(f"\n✓ Extracted {len(word_df):,} words")
print(f"⏱️  Extraction time: {extract_time:.2f} seconds")

y_temp = word_df['label'].values
print("\nOriginal word distribution:")
print(f"Arabic (0):  {(y_temp == 0).sum():,}")
print(f"English (1): {(y_temp == 1).sum():,}")
print(f"Arabizi (2): {(y_temp == 2).sum():,}")

arabic_words = word_df[word_df['label'] == 0]
english_words = word_df[word_df['label'] == 1]
arabizi_words = word_df[word_df['label'] == 2]

target_size = min(len(arabic_words), len(english_words), len(arabizi_words))
print(f"\nBalancing to smallest class: {target_size:,} words")

start_time_balance = time.time()
arabic_balanced = arabic_words if len(arabic_words) == target_size else resample(arabic_words, n_samples=target_size, replace=False, random_state=42)
english_balanced = english_words if len(english_words) == target_size else resample(english_words, n_samples=target_size, replace=False, random_state=42)
arabizi_balanced = arabizi_words if len(arabizi_words) == target_size else resample(arabizi_words, n_samples=target_size, replace=False, random_state=42)

word_df = pd.concat([arabic_balanced, english_balanced, arabizi_balanced])
word_df = word_df.sample(frac=1, random_state=42).reset_index(drop=True)
balance_time = time.time() - start_time_balance

print("\nBalanced word distribution:")
print(f"Arabic (0):  {(word_df['label'] == 0).sum():,}")
print(f"English (1): {(word_df['label'] == 1).sum():,}")
print(f"Arabizi (2): {(word_df['label'] == 2).sum():,}")
print(f"Total: {len(word_df):,}")
print(f"⏱️  Balancing time: {balance_time:.2f} seconds")
print("=="*60)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

original_counts = pd.Series({
    'Arabic': (y_temp == 0).sum(),
    'English': (y_temp == 1).sum(),
    'Arabizi': (y_temp == 2).sum()
})
axes[0,0].bar(original_counts.index, original_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
axes[0,0].set_title('Original Word Distribution', fontsize=14, fontweight='bold')
axes[0,0].set_ylabel('Count', fontsize=12)
axes[0,0].ticklabel_format(style='plain', axis='y')
for i, v in enumerate(original_counts.values):
    axes[0,0].text(i, v + 10000, f'{v:,}', ha='center', fontsize=10)

balanced_counts = pd.Series({
    'Arabic': (word_df['label'] == 0).sum(),
    'English': (word_df['label'] == 1).sum(),
    'Arabizi': (word_df['label'] == 2).sum()
})
axes[0,1].bar(balanced_counts.index, balanced_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
axes[0,1].set_title('Balanced Word Distribution', fontsize=14, fontweight='bold')
axes[0,1].set_ylabel('Count', fontsize=12)
axes[0,1].ticklabel_format(style='plain', axis='y')
for i, v in enumerate(balanced_counts.values):
    axes[0,1].text(i, v + 10000, f'{v:,}', ha='center', fontsize=10)

word_lengths = word_df['word'].apply(len)
sns.histplot(data=word_df, x=word_lengths, hue='label', multiple='stack', 
             palette=['#FF6B6B', '#4ECDC4', '#45B7D1'], ax=axes[1,0])
axes[1,0].set_title('Word Length Distribution by Language', fontsize=14, fontweight='bold')
axes[1,0].set_xlabel('Word Length', fontsize=12)
axes[1,0].set_ylabel('Frequency', fontsize=12)

top_words = word_df.groupby(['label', 'word']).size().reset_index(name='count')
top_words = top_words.sort_values(['label', 'count'], ascending=[True, False])
top_words['language'] = top_words['label'].map({0: 'Arabic', 1: 'English', 2: 'Arabizi'})
top_20_arabic = top_words[top_words['label'] == 0].head(20)
top_20_english = top_words[top_words['label'] == 1].head(20)
top_20_arabizi = top_words[top_words['label'] == 2].head(20)

top_combined = pd.concat([top_20_arabic, top_20_english, top_20_arabizi])
top_combined['language'] = top_combined['label'].map({0: 'Arabic', 1: 'English', 2: 'Arabizi'})

sns.barplot(data=top_combined, x='count', y='word', hue='language', 
            palette=['#FF6B6B', '#4ECDC4', '#45B7D1'], ax=axes[1,1])
axes[1,1].set_title('Top 20 Words by Language', fontsize=14, fontweight='bold')
axes[1,1].set_xlabel('Frequency', fontsize=12)
axes[1,1].set_ylabel('Words', fontsize=12)

plt.tight_layout()
plt.savefig('fine_tunned_plots/enhanced_word_distributions.png', dpi=300, bbox_inches='tight')
print("Saved: fine_tunned_plots/enhanced_word_distributions.png")
plt.close()

print("\n" + "="*60)
print("FEATURE EXTRACTION")
print("="*60)

X = word_df['word']
y = word_df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Creating optimized vectorizers...")
print("=="*60)

start_time_vectorize = time.time()

word_vectorizer = TfidfVectorizer(
    max_features=12000,
    ngram_range=(1, 2),
    analyzer='word',
    min_df=1,
    max_df=0.98,
    sublinear_tf=True,
    lowercase=False,
    stop_words=None,
    strip_accents='unicode'
)

char_vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(2, 5),
    analyzer='char',
    min_df=1,
    max_df=0.98,
    sublinear_tf=True,
    lowercase=False,
    strip_accents='unicode'
)

X_train_word = word_vectorizer.fit_transform(X_train)
X_train_char = char_vectorizer.fit_transform(X_train)
X_test_word = word_vectorizer.transform(X_test)
X_test_char = char_vectorizer.transform(X_test)

X_train_combined = hstack([X_train_word, X_train_char])
X_test_combined = hstack([X_test_word, X_test_char])

vectorize_time = time.time() - start_time_vectorize

print(f"\nCombined feature shape: {X_train_combined.shape}")
print(f"  • Word features: {X_train_word.shape[1]:,}")
print(f"  • Character features: {X_train_char.shape[1]:,}")
print(f"  • Total features: {X_train_combined.shape[1]:,}")
print(f"⏱️  Vectorization time: {vectorize_time:.2f} seconds")
print("=="*60)

dtrain = xgb.DMatrix(X_train_combined, label=y_train)
dtest = xgb.DMatrix(X_test_combined, label=y_test)

def objective(trial):
    params = {
        'objective': 'multi:softmax',
        'num_class': 3,
        'tree_method': 'hist',
        'device': 'cuda',
        'max_depth': trial.suggest_int('max_depth', 6, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'eval_metric': 'mlogloss',
        'random_state': 42,
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 0.0, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 2.0)
    }
    
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        evals=[(dtest, 'test')],
        early_stopping_rounds=10,
        verbose_eval=False
    )

    y_pred = model.predict(dtest)
    
    if y_pred.ndim == 1:
        y_pred_classes = y_pred
    else:
        y_pred_classes = np.argmax(y_pred, axis=1)
    
    accuracy = accuracy_score(y_test, y_pred_classes)
    return accuracy

print("\nStarting hyperparameter optimization with Optuna...")
start_time_optuna = time.time()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30)

optuna_time = time.time() - start_time_optuna

print(f"Optimization completed in {optuna_time:.2f} seconds")
print("Best parameters:", study.best_params)
print("Best accuracy:", study.best_value)

best_params = study.best_params
best_params.update({
    'objective': 'multi:softprob',
    'num_class': 3,
    'tree_method': 'hist',
    'device': 'cpu',
    'random_state': 42
})

print("\nTraining optimized model with best parameters...")
start_time_training = time.time()

evals_result = {}
model = xgb.train(
    best_params,
    dtrain,
    num_boost_round=400,
    evals=[(dtrain, 'train'), (dtest, 'test')],
    early_stopping_rounds=25,
    verbose_eval=20,
    evals_result=evals_result
)

training_time = time.time() - start_time_training
print(f"Training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")

fig, ax = plt.subplots(figsize=(12, 6))
epochs = range(len(evals_result['train']['mlogloss']))
ax.plot(epochs, evals_result['train']['mlogloss'], label='Train Loss', linewidth=2, color='#FF6B6B', marker='o', markersize=4)
ax.plot(epochs, evals_result['test']['mlogloss'], label='Test Loss', linewidth=2, color='#4ECDC4', marker='s', markersize=4)
ax.set_xlabel('Boosting Round', fontsize=12)
ax.set_ylabel('Multi-class Log Loss', fontsize=12)
ax.set_title('Training vs Test Loss', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.axvline(x=model.best_iteration, color='gray', linestyle='--', alpha=0.7, label=f'Best Iteration: {model.best_iteration}')
ax.legend()

plt.tight_layout()
plt.savefig('fine_tunned_plots/enhanced_training_loss.png', dpi=300, bbox_inches='tight')
print("Saved: fine_tunned_plots/enhanced_training_loss.png")
plt.close()

print("\nMaking predictions...")
print("=="*60)

y_pred = model.predict(dtest)

if y_pred.ndim == 1:
    y_pred_classes = y_pred
else:
    y_pred_classes = np.argmax(y_pred, axis=1)

print("\n" + "="*60)
print("MODEL PERFORMANCE (WORD-LEVEL)")
print("="*60)
print(f"Accuracy: {accuracy_score(y_test, y_pred_classes):.4f}")

print("\nClassification Report:")
class_report = classification_report(y_test, y_pred_classes, target_names=['Arabic', 'English', 'Arabizi'], output_dict=True)
print(classification_report(y_test, y_pred_classes, target_names=['Arabic', 'English', 'Arabizi']))

cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Arabic', 'English', 'Arabizi'],
            yticklabels=['Arabic', 'English', 'Arabizi'],
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix (Word-Level)', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

for i in range(3):
    for j in range(3):
        percentage = cm[i, j] / cm[i].sum() * 100
        plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)',
                ha='center', va='center', fontsize=10, color='gray')

plt.tight_layout()
plt.savefig('fine_tunned_plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: fine_tunned_plots/confusion_matrix.png")
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Arabic', 'English', 'Arabizi'],
            yticklabels=['Arabic', 'English', 'Arabizi'],
            ax=axes[0,0])
axes[0,0].set_title('Confusion Matrix')
axes[0,0].set_ylabel('True Label')
axes[0,0].set_xlabel('Predicted Label')

metrics_df = pd.DataFrame(class_report).T
metrics_df = metrics_df.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
metrics_df = metrics_df[['precision', 'recall', 'f1-score']]
sns.heatmap(metrics_df.T, annot=True, cmap='viridis', ax=axes[0,1], fmt='.3f')
axes[0,1].set_title('Classification Metrics by Class')

per_class_acc = [cm[i, i] / cm[i].sum() for i in range(3)]
langs = ['Arabic', 'English', 'Arabizi']
sns.barplot(x=langs, y=per_class_acc, palette=['#FF6B6B', '#4ECDC4', '#45B7D1'], ax=axes[1,0])
axes[1,0].set_title('Per-Class Accuracy')
axes[1,0].set_ylabel('Accuracy')
for i, v in enumerate(per_class_acc):
    axes[1,0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)

confidence_scores = np.max(y_pred, axis=1)
sns.histplot(confidence_scores, bins=50, ax=axes[1,1], color='purple', alpha=0.7)
axes[1,1].set_title('Prediction Confidence Distribution')
axes[1,1].set_xlabel('Confidence Score')
axes[1,1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('fine_tunned_plots/enhanced_performance_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: fine_tunned_plots/enhanced_performance_analysis.png")
plt.close()

print("\nPer-class Accuracy:")
for i, lang in enumerate(['Arabic', 'English', 'Arabizi']):
    class_acc = cm[i, i] / cm[i].sum()
    print(f"{lang}: {class_acc:.4f} ({cm[i, i]}/{cm[i].sum()})")

model_file = 'fine_tunned_models/optimized_language_classifier.json'
word_vec_file = 'fine_tunned_models/optimized_word_vectorizer.pkl'
char_vec_file = 'fine_tunned_models/optimized_char_vectorizer.pkl'

model.save_model(model_file)
print(f"\n✓ Model saved as '{model_file}'")

with open(word_vec_file, 'wb') as f:
    pickle.dump(word_vectorizer, f)
print(f"✓ Word vectorizer saved as '{word_vec_file}'")

with open(char_vec_file, 'wb') as f:
    pickle.dump(char_vectorizer, f)
print(f"✓ Char vectorizer saved as '{char_vec_file}'")

print("\n" + "="*60)
print("TESTING OPTIMIZED MODEL")
print("="*60)

def predict_word_optimized(word, model, word_vec, char_vec):
    word_features = word_vec.transform([word])
    char_features = char_vec.transform([word])
    combined = hstack([word_features, char_features])
    dmat = xgb.DMatrix(combined)
    prediction = model.predict(dmat)
    
    if prediction.ndim == 1:
        pred_class = int(prediction[0])
        confidence = 1.0
    else:
        pred_class = int(np.argmax(prediction[0]))
        confidence = np.max(prediction[0])
    
    return pred_class, confidence

loaded_model = xgb.Booster()
loaded_model.load_model(model_file)

with open(word_vec_file, 'rb') as f:
    loaded_word_vec = pickle.load(f)

with open(char_vec_file, 'rb') as f:
    loaded_char_vec = pickle.load(f)

test_sentences = [
    "Hello how are you today",
    "مرحبا كيف حالك اليوم",
    "ya3ni ana mesh fahm 7aga",
    "hii dady kefo how are you",
    "أهلا وسهلا في منزلكم",
    "good morning everyone",
    "ana ba2es mesh fahem",
    "test word english",
    "another common word"
]

language_map = {0: 'Arabic', 1: 'English', 2: 'Arabizi'}

print("\nTesting optimized model:")
print("-" * 80)

for sentence in test_sentences:
    print(f"\n📝 Sentence: '{sentence}'")
    words = tokenize_text(sentence)
    
    print("🔎 Word-by-word analysis:")
    for idx, word in enumerate(words):
        pred_class, confidence = predict_word_optimized(
            word, loaded_model, loaded_word_vec, loaded_char_vec
        )
        print(f"{idx:>2} | {word:<15} → {language_map[pred_class]:<8} (Conf: {confidence:.3f})")

print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

importance = model.get_score(importance_type='weight')
importance_df = pd.DataFrame(list(importance.items()), columns=['feature', 'importance'])
importance_df = importance_df.sort_values(by='importance', ascending=False)

top_features = importance_df.head(20)
plt.figure(figsize=(12, 8))
sns.barplot(data=top_features, y='feature', x='importance', palette='viridis')
plt.title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
plt.xlabel('Feature Importance', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.tight_layout()
plt.savefig('fine_tunned_plots/feature_importance.png', dpi=300, bbox_inches='tight')
print("Saved: fine_tunned_plots/feature_importance.png")
plt.close()

print(f"\nTop 10 Most Important Features:")
for i, row in top_features.head(10).iterrows():
    print(f"  {row['feature']}: {row['importance']}")

study_df = pd.DataFrame(study.trials_dataframe())
study_df = study_df.sort_values('value', ascending=False)

plt.figure(figsize=(12, 8))
plt.plot(study_df.index, study_df['value'], marker='o', color='#FF6B6B', linewidth=2)
plt.title('Optuna Optimization History', fontsize=14, fontweight='bold')
plt.xlabel('Trial Number', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fine_tunned_plots/optimization_history.png', dpi=300, bbox_inches='tight')
print("Saved: fine_tunned_plots/optimization_history.png")
plt.close()

print("\n" + "="*60)
print("OPTIMIZED TRAINING COMPLETE!")
print("="*60)

total_time = time.time() - start_time_total

print("\n⏱️  TIMING SUMMARY:")
print("-" * 60)
print(f"Data Loading:        {load_time:>8.2f} seconds")
print(f"Word Extraction:     {extract_time:>8.2f} seconds")
print(f"Data Balancing:      {balance_time:>8.2f} seconds")
print(f"Vectorization:       {vectorize_time:>8.2f} seconds")
print(f"Optuna Time:         {optuna_time:>8.2f} seconds")
print(f"Model Training:      {training_time:>8.2f} seconds ({training_time/60:.2f} min)")
print("-" * 60)
print(f"TOTAL TIME:          {total_time:>8.2f} seconds ({total_time/60:.2f} min)")
print("=" * 60)

print("\n🎯 OPTIMIZED WORD-LEVEL APPROACH:")
print("   • Corrected hyperparameters to fix misclassification")
print("   • Enhanced preprocessing for Arabic text")
print("   • Optimized feature extraction")
print("   • Improved model architecture")
print("\n📊 Generated Visualizations in 'plots/' folder:")
print("   1. enhanced_word_distributions.png")
print("   2. enhanced_training_loss.png")
print("   3. confusion_matrix.png")
print("   4. enhanced_performance_analysis.png")
print("   5. feature_importance.png")
print("   6. optimization_history.png")
print("\n🤖 Model Files:")
print("   • optimized_language_classifier.json")
print("   • optimized_word_vectorizer.pkl")
print("   • optimized_char_vectorizer.pkl")
print("="*60)
