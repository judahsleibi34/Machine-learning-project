import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import resample
from sklearn.manifold import TSNE
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import hstack
import xgboost as xgb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import time
import warnings

from config import XGboost_params, XGboost_params_fine_tunned

warnings.filterwarnings('ignore')

os.makedirs('fine_tunned_XGboost_plots', exist_ok=True)
os.makedirs('fine_tunned_XGboost_models', exist_ok=True)
os.makedirs('temp_chunks', exist_ok=True)

sns.set_style("whitegrid")

start_time_total = time.time()

FREQ_THRESHOLD = 1000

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

def predict_word_optimized(word, model, word_vec, char_vec):
    word_features = word_vec.transform([word])
    char_features = char_vec.transform([word])
    combined      = hstack([word_features, char_features])
    dmat          = xgb.DMatrix(combined)
    prediction    = model.predict(dmat)
    pred_class    = int(np.argmax(prediction[0]))
    confidence    = np.max(prediction[0])
    return pred_class, confidence

print("="*60)
print("OPTIMIZED WORD-LEVEL LANGUAGE CLASSIFIER")
print(f"Frequency Threshold: {FREQ_THRESHOLD}")
print("="*60)

if not os.path.exists('combined_dataset_shuffled.csv'):
    print("\nShuffling dataset (one-time operation)...")
    dataframe = pd.read_csv('combined_dataset.csv')
    dataframe = dataframe.sample(frac=1, random_state=42).reset_index(drop=True)
    dataframe.to_csv('combined_dataset_shuffled.csv', index=False)
    del dataframe
    print("Saved to combined_dataset_shuffled.csv")
else:
    print("\nShuffled dataset already exists, skipping...")

CHUNK_SIZE   = 100_000
chunk_files  = []
skipped_rows = 0

start_time_load = time.time()
print("\nLoading and processing dataset in chunks...")

for i, chunk in enumerate(pd.read_csv('combined_dataset_shuffled.csv', chunksize=CHUNK_SIZE)):
    chunk['processed_text'] = chunk['text'].apply(preprocess_arabic_text)

    word_data = []
    for text, a, e, z in zip(chunk['processed_text'], chunk['is_arabic'], chunk['is_english'], chunk['is_arabizi']):
        flags = [a, e, z]
        if sum(flags) != 1:
            skipped_rows += 1
            continue
        label = int(np.argmax(flags))
        words = tokenize_text(text)
        for word in words:
            word_data.append((word, label))

    chunk_df   = pd.DataFrame(word_data, columns=['word', 'label'])
    chunk_file = f'temp_chunks/chunk_{i}.parquet'
    chunk_df.to_parquet(chunk_file, index=False)
    chunk_files.append(chunk_file)

    print(f"  Chunk {i+1} done — {len(chunk_df):,} words")
    del chunk_df, word_data, chunk

load_time = time.time() - start_time_load
print(f"Loading time: {load_time:.2f} seconds")
print(f"Skipped rows (bad labels): {skipped_rows:,}")

print("\nCombining chunks...")
start_time_extract = time.time()
word_df      = pd.concat([pd.read_parquet(f) for f in chunk_files])
word_df      = word_df.reset_index(drop=True)
extract_time = time.time() - start_time_extract

for f in chunk_files:
    os.remove(f)
os.rmdir('temp_chunks')

print(f"Extracted {len(word_df):,} total word tokens")
print(f"Extraction time: {extract_time:.2f} seconds")

print("\nFrequency distribution before capping:")
freq_dist = word_df.groupby(['word', 'label']).size()
print(freq_dist.describe().to_string())
print(f"\nWords with frequency > {FREQ_THRESHOLD}: {(freq_dist > FREQ_THRESHOLD).sum():,}")
print(f"Words with frequency <= {FREQ_THRESHOLD}: {(freq_dist <= FREQ_THRESHOLD).sum():,}")

print(f"\nApplying frequency threshold (max {FREQ_THRESHOLD} per word-label pair)...")
start_time_thresh = time.time()

word_df = (
    word_df
    .groupby(['word', 'label'], sort=False)
    .head(FREQ_THRESHOLD)
    .reset_index(drop=True)
)

thresh_time = time.time() - start_time_thresh
print(f"After frequency capping: {len(word_df):,} word tokens")
print(f"Threshold time: {thresh_time:.2f} seconds")

y_temp = word_df['label'].values
print("\nWord distribution after frequency capping:")
print(f"Arabic (0):  {(y_temp == 0).sum():,}")
print(f"English (1): {(y_temp == 1).sum():,}")
print(f"Arabizi (2): {(y_temp == 2).sum():,}")

arabic_words  = word_df[word_df['label'] == 0]
english_words = word_df[word_df['label'] == 1]
arabizi_words = word_df[word_df['label'] == 2]

target_size = len(arabizi_words)
print(f"\nBalancing — target size per class: {target_size:,}")

start_time_balance = time.time()
arabic_balanced  = resample(arabic_words,  n_samples=target_size, replace=True,  random_state=42)
english_balanced = resample(english_words, n_samples=target_size, replace=False, random_state=42)
arabizi_balanced = arabizi_words

word_df      = pd.concat([arabic_balanced, english_balanced, arabizi_balanced])
word_df      = word_df.sample(frac=1, random_state=42).reset_index(drop=True)
balance_time = time.time() - start_time_balance

print("\nBalanced word distribution:")
print(f"Arabic (0):  {(word_df['label'] == 0).sum():,}")
print(f"English (1): {(word_df['label'] == 1).sum():,}")
print(f"Arabizi (2): {(word_df['label'] == 2).sum():,}")
print(f"Total: {len(word_df):,}")
print(f"Balancing time: {balance_time:.2f} seconds")

X = word_df['word']
y = word_df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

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
X_test_word  = word_vectorizer.transform(X_test)
X_test_char  = char_vectorizer.transform(X_test)

X_train_combined = hstack([X_train_word, X_train_char])
X_test_combined  = hstack([X_test_word,  X_test_char])

vectorize_time = time.time() - start_time_vectorize
print(f"\nCombined feature shape: {X_train_combined.shape}")
print(f"Word features: {X_train_word.shape[1]:,}")
print(f"Character features: {X_train_char.shape[1]:,}")
print(f"Total features: {X_train_combined.shape[1]:,}")
print(f"Vectorization time: {vectorize_time:.2f} seconds")

class_counts   = np.bincount(y_train)
total_samples  = len(y_train)
class_weights  = total_samples / (len(class_counts) * class_counts)
sample_weights = np.array([class_weights[label] for label in y_train])

print("\nClass weights:")
for i, (count, weight) in enumerate(zip(class_counts, class_weights)):
    print(f"  Class {i}: {count:,} samples — weight {weight:.4f}")

dtrain = xgb.DMatrix(X_train_combined, label=y_train, weight=sample_weights)
dtest  = xgb.DMatrix(X_test_combined,  label=y_test)

print("\nTraining model...")
start_time_training = time.time()

params       = XGboost_params_fine_tunned
evals_result = {}

model = xgb.train(
    params,
    dtrain,
    num_boost_round=600,
    evals=[(dtrain, 'train'), (dtest, 'test')],
    early_stopping_rounds=25,
    verbose_eval=20,
    evals_result=evals_result
)

training_time = time.time() - start_time_training
print(f"Training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")

y_pred         = model.predict(dtest)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\n" + "="*60)
print("MODEL PERFORMANCE")
print("="*60)
print(f"Accuracy: {accuracy_score(y_test, y_pred_classes):.4f}")
print("\nClassification Report:")
class_report = classification_report(
    y_test, y_pred_classes,
    target_names=['Arabic', 'English', 'Arabizi'],
    output_dict=True
)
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
        plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', ha='center', va='center', fontsize=10, color='gray')
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(12, 6))
epochs = range(len(evals_result['train']['mlogloss']))
plt.plot(epochs, evals_result['train']['mlogloss'], label='Train Loss', linewidth=2, color='#FF6B6B', marker='o', markersize=4)
plt.plot(epochs, evals_result['test']['mlogloss'],  label='Test Loss',  linewidth=2, color='#4ECDC4', marker='s', markersize=4)
plt.axvline(x=model.best_iteration, color='gray', linestyle='--', alpha=0.7, label=f'Best Iteration: {model.best_iteration}')
plt.xlabel('Boosting Round', fontsize=12)
plt.ylabel('Multi-class Log Loss', fontsize=12)
plt.title('Training vs Test Loss', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/training_loss.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
metrics_df = pd.DataFrame(class_report).T
metrics_df = metrics_df.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
metrics_df = metrics_df[['precision', 'recall', 'f1-score']]
sns.heatmap(metrics_df.T, annot=True, cmap='viridis', fmt='.3f')
plt.title('Classification Metrics by Class', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/classification_metrics.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
per_class_acc = [cm[i, i] / cm[i].sum() for i in range(3)]
langs = ['Arabic', 'English', 'Arabizi']
sns.barplot(x=langs, y=per_class_acc, palette=['#FF6B6B', '#4ECDC4', '#45B7D1'])
plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12)
for i, v in enumerate(per_class_acc):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/per_class_accuracy.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
confidence_scores = np.max(y_pred, axis=1)
sns.histplot(confidence_scores, bins=50, color='purple', alpha=0.7)
plt.title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Confidence Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/confidence_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

correct_mask   = y_pred_classes == y_test
test_words     = X_test.values
word_lengths   = np.array([len(w) for w in test_words])
length_buckets = np.clip(word_lengths, 1, 15)
bucket_acc     = {}
for length in sorted(set(length_buckets)):
    mask = length_buckets == length
    if mask.sum() > 0:
        bucket_acc[length] = correct_mask[mask].mean()

plt.figure(figsize=(10, 6))
plt.bar(bucket_acc.keys(), bucket_acc.values(), color='#45B7D1')
plt.title('Accuracy by Word Length', fontsize=14, fontweight='bold')
plt.xlabel('Word Length (capped at 15)', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/accuracy_by_word_length.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
plt.hist(confidence_scores[correct_mask],  bins=50, alpha=0.6, color='#4ECDC4', label='Correct')
plt.hist(confidence_scores[~correct_mask], bins=50, alpha=0.6, color='#FF6B6B', label='Incorrect')
plt.title('Confidence: Correct vs Incorrect Predictions', fontsize=14, fontweight='bold')
plt.xlabel('Confidence Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/confidence_correct_vs_incorrect.png', dpi=300, bbox_inches='tight')
plt.close()

arabic_mask  = y_test == 0
arabizi_mask = y_test == 2

arabic_pred_as_arabizi = test_words[arabic_mask  & (y_pred_classes == 2)]
arabizi_pred_as_arabic = test_words[arabizi_mask & (y_pred_classes == 0)]

arabic_confused  = pd.Series(arabic_pred_as_arabizi).value_counts().head(20)
arabizi_confused = pd.Series(arabizi_pred_as_arabic).value_counts().head(20)

plt.figure(figsize=(10, 7))
sns.barplot(x=arabic_confused.values, y=arabic_confused.index, palette='Reds_r')
plt.title('Top 20 Arabic Words Misclassified as Arabizi', fontsize=14, fontweight='bold')
plt.xlabel('Frequency', fontsize=12)
plt.ylabel('Word', fontsize=12)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/arabic_confused_as_arabizi.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 7))
sns.barplot(x=arabizi_confused.values, y=arabizi_confused.index, palette='Blues_r')
plt.title('Top 20 Arabizi Words Misclassified as Arabic', fontsize=14, fontweight='bold')
plt.xlabel('Frequency', fontsize=12)
plt.ylabel('Word', fontsize=12)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/arabizi_confused_as_arabic.png', dpi=300, bbox_inches='tight')
plt.close()

arabizi_numerals = re.compile(r'[237-9]')
has_numeral      = pd.Series(test_words).apply(lambda w: bool(arabizi_numerals.search(w))).values
numeral_mask     = has_numeral & arabizi_mask

numeral_correct   = correct_mask[numeral_mask].mean()
nonumeral_correct = correct_mask[arabizi_mask & ~has_numeral].mean()

plt.figure(figsize=(8, 6))
sns.barplot(x=['With Arabic Numerals\n(e.g. 7, 3, 2)', 'Without Arabic Numerals'],
            y=[numeral_correct, nonumeral_correct],
            palette=['#FF6B6B', '#4ECDC4'])
plt.title('Arabizi Classification Accuracy\nWith vs Without Numeral Substitution', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12)
plt.ylim(0, 1.2)
for i, v in enumerate([numeral_correct, nonumeral_correct]):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=11)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/arabizi_numeral_substitution.png', dpi=300, bbox_inches='tight')
plt.close()

print("Running TruncatedSVD + t-SNE...")
tsne_sample = min(5000, len(X_test))
tsne_idx    = np.random.choice(len(X_test), tsne_sample, replace=False)

X_test_sparse = X_test_combined[tsne_idx]
tsne_labels   = y_test[tsne_idx]

svd        = TruncatedSVD(n_components=50, random_state=42)
X_test_svd = svd.fit_transform(X_test_sparse)

tsne        = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
tsne_result = tsne.fit_transform(X_test_svd)

tsne_df = pd.DataFrame({
    'x':        tsne_result[:, 0],
    'y':        tsne_result[:, 1],
    'language': pd.Series(tsne_labels).map({0: 'Arabic', 1: 'English', 2: 'Arabizi'})
})

plt.figure(figsize=(12, 9))
for lang, color in zip(['Arabic', 'English', 'Arabizi'], ['#FF6B6B', '#4ECDC4', '#45B7D1']):
    mask = tsne_df['language'] == lang
    plt.scatter(tsne_df.loc[mask, 'x'], tsne_df.loc[mask, 'y'],
                c=color, label=lang, alpha=0.5, s=10)
plt.title('t-SNE Visualization of TF-IDF Features (SVD-reduced)', fontsize=14, fontweight='bold')
plt.xlabel('t-SNE Dimension 1', fontsize=12)
plt.ylabel('t-SNE Dimension 2', fontsize=12)
plt.legend(fontsize=11, markerscale=3)
plt.tight_layout()
plt.savefig('fine_tunned_XGboost_plots/tsne_features.png', dpi=300, bbox_inches='tight')
plt.close()

model_file    = 'fine_tunned_XGboost_models/optimized_language_classifier.json'
word_vec_file = 'fine_tunned_XGboost_models/optimized_word_vectorizer.pkl'
char_vec_file = 'fine_tunned_XGboost_models/optimized_char_vectorizer.pkl'

model.save_model(model_file)

with open(word_vec_file, 'wb') as f:
    pickle.dump(word_vectorizer, f)

with open(char_vec_file, 'wb') as f:
    pickle.dump(char_vectorizer, f)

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

print("\nTesting model:")
print("-" * 80)

for sentence in test_sentences:
    print(f"\nSentence: '{sentence}'")
    words = tokenize_text(sentence)
    for idx, word in enumerate(words):
        pred_class, confidence = predict_word_optimized(word, loaded_model, loaded_word_vec, loaded_char_vec)
        print(f"{idx:>2} | {word:<15} → {language_map[pred_class]:<8} (Conf: {confidence:.3f})")

total_time = time.time() - start_time_total

print("\n" + "="*60)
print("TIMING SUMMARY")
print("="*60)
print(f"Data Loading:        {load_time:>8.2f} seconds")
print(f"Word Extraction:     {extract_time:>8.2f} seconds")
print(f"Freq Thresholding:   {thresh_time:>8.2f} seconds")
print(f"Data Balancing:      {balance_time:>8.2f} seconds")
print(f"Vectorization:       {vectorize_time:>8.2f} seconds")
print(f"Model Training:      {training_time:>8.2f} seconds ({training_time/60:.2f} min)")
print("-" * 60)
print(f"TOTAL TIME:          {total_time:>8.2f} seconds ({total_time/60:.2f} min)")
print("="*60)