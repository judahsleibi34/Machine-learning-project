import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import label_binarize
from sklearn.utils import resample
from scipy.sparse import hstack
import xgboost as xgb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import cycle
import os
import time
import psutil
import GPUtil

os.makedirs('plots', exist_ok=True)
os.makedirs('models', exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*60)
print("+ DATASET LOADING")
print("="*60)

dataframe = pd.read_csv('combined_dataset.csv')
print(dataframe.head(5))
print("Dataset loaded")
print("=="*60)

y_temp = dataframe[['is_arabic', 'is_english', 'is_arabizi']].values.argmax(axis=1)
print("\nOriginal class distribution:")
print(f"Arabic (0):  {(y_temp == 0).sum():,}")
print(f"English (1): {(y_temp == 1).sum():,}")
print(f"Arabizi (2): {(y_temp == 2).sum():,}")

arabic_df = dataframe[dataframe['is_arabic'] == 1]
english_df = dataframe[dataframe['is_english'] == 1]
arabizi_df = dataframe[dataframe['is_arabizi'] == 1]

target_size = min(len(arabic_df), len(english_df), len(arabizi_df))
print(f"\nRandom downsampling to smallest class: {target_size:,} samples")
print(f"  • Arabic: {len(arabic_df):,} → {'no change' if len(arabic_df) == target_size else f'downsampling to {target_size:,}'}")
print(f"  • English: {len(english_df):,} → {'no change' if len(english_df) == target_size else f'downsampling to {target_size:,}'}")
print(f"  • Arabizi: {len(arabizi_df):,} → {'no change' if len(arabizi_df) == target_size else f'downsampling to {target_size:,}'}")

arabic_balanced = arabic_df  
english_balanced = resample(english_df, n_samples=target_size, replace=False, random_state=42)
arabizi_balanced = resample(arabizi_df, n_samples=target_size, replace=False, random_state=42)

dataframe = pd.concat([arabic_balanced, english_balanced, arabizi_balanced])
dataframe = dataframe.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nBalanced class distribution:")
print(f"Arabic (0):  {dataframe['is_arabic'].sum():,}")
print(f"English (1): {dataframe['is_english'].sum():,}")
print(f"Arabizi (2): {dataframe['is_arabizi'].sum():,}")
print(f"Total: {len(dataframe):,}")
print("=="*60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

original_counts = pd.Series({
    'Arabic': (y_temp == 0).sum(),
    'English': (y_temp == 1).sum(),
    'Arabizi': (y_temp == 2).sum()
})
axes[0].bar(original_counts.index, original_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
axes[0].set_title('Original Class Distribution', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Count', fontsize=12)
axes[0].ticklabel_format(style='plain', axis='y')
for i, v in enumerate(original_counts.values):
    axes[0].text(i, v + 1000, f'{v:,}', ha='center', fontsize=10)

balanced_counts = pd.Series({
    'Arabic': dataframe['is_arabic'].sum(),
    'English': dataframe['is_english'].sum(),
    'Arabizi': dataframe['is_arabizi'].sum()
})
axes[1].bar(balanced_counts.index, balanced_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
axes[1].set_title('Balanced Class Distribution', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=12)
axes[1].ticklabel_format(style='plain', axis='y')
for i, v in enumerate(balanced_counts.values):
    axes[1].text(i, v + 1000, f'{v:,}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('plots/class_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/class_distribution.png")
plt.close()

print("\n" + "="*60)
print("FEATURE EXTRACTION - PURE ML (NO RULES)")
print("="*60)

X = dataframe['text']
y = dataframe[['is_arabic', 'is_english', 'is_arabizi']].values.argmax(axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Vectorizing text data...")
print("  • Using word-level TF-IDF (1-3 grams)")
print("  • Using character-level TF-IDF (2-5 grams)")
print("  • Model will learn patterns automatically")
print("=="*60)

word_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 3), 
    analyzer='word',
    min_df=2,
    max_df=0.95
)

char_vectorizer = TfidfVectorizer(
    max_features=3000,
    ngram_range=(2, 5), 
    analyzer='char',
    min_df=2,
    max_df=0.95
)

X_train_word = word_vectorizer.fit_transform(X_train)
X_train_char = char_vectorizer.fit_transform(X_train)
X_test_word = word_vectorizer.transform(X_test)
X_test_char = char_vectorizer.transform(X_test)

X_train_combined = hstack([X_train_word, X_train_char])
X_test_combined = hstack([X_test_word, X_test_char])

print(f"\nCombined feature shape: {X_train_combined.shape}")
print(f"  • Word features: {X_train_word.shape[1]:,}")
print(f"  • Character features: {X_train_char.shape[1]:,}")
print(f"  • Total features: {X_train_combined.shape[1]:,}")
print("=="*60)

dtrain = xgb.DMatrix(X_train_combined, label=y_train)
dtest = xgb.DMatrix(X_test_combined, label=y_test)

params = {
    'objective': 'multi:softmax',
    'num_class': 3,
    'tree_method': 'hist',
    'device': 'cuda',
    'max_depth': 10,          
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'eval_metric': 'mlogloss',
    'random_state': 42,
    'min_child_weight': 1,      
    'gamma': 0.0,               
    'reg_alpha': 0.1,           
    'reg_lambda': 1.0           
}

print("\nTraining XGBoost model on GPU...")
print("  • Pure learning-based approach")
print("  • No hand-crafted features")
print("  • Model learns script patterns automatically")
print("=="*60)

start_time = time.time()
evals_result = {}

model = xgb.train(
    params,
    dtrain,
    num_boost_round=300,
    evals=[(dtrain, 'train'), (dtest, 'test')],
    early_stopping_rounds=20,
    verbose_eval=10,
    evals_result=evals_result
)

training_time = time.time() - start_time

fig, ax = plt.subplots(figsize=(12, 6))
epochs = range(len(evals_result['train']['mlogloss']))

ax.plot(epochs, evals_result['train']['mlogloss'], label='Train Loss', linewidth=2, color='#FF6B6B')
ax.plot(epochs, evals_result['test']['mlogloss'], label='Test Loss', linewidth=2, color='#4ECDC4')
ax.set_xlabel('Boosting Round', fontsize=12)
ax.set_ylabel('Multi-class Log Loss', fontsize=12)
ax.set_title('Training vs Test Loss (Learning Curve)', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/training_loss.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/training_loss.png")
plt.close()

print("\nMaking predictions...")
print("=="*60)

y_pred = model.predict(dtest)

params_prob = params.copy()
params_prob['objective'] = 'multi:softprob'
model_prob = xgb.train(
    params_prob,
    dtrain,
    num_boost_round=model.best_iteration + 1,
    verbose_eval=False
)
y_prob = model_prob.predict(dtest)

print("\n" + "="*60)
print("MODEL PERFORMANCE")
print("="*60)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

print("\nClassification Report:")
class_report = classification_report(y_test, y_pred, target_names=['Arabic', 'English', 'Arabizi'], output_dict=True)
print(classification_report(y_test, y_pred, target_names=['Arabic', 'English', 'Arabizi']))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Arabic', 'English', 'Arabizi'],
            yticklabels=['Arabic', 'English', 'Arabizi'],
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

for i in range(3):
    for j in range(3):
        percentage = cm[i, j] / cm[i].sum() * 100
        plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                ha='center', va='center', fontsize=10, color='gray')

plt.tight_layout()
plt.savefig('plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/confusion_matrix.png")
plt.close()

metrics_df = pd.DataFrame({
    'Class': ['Arabic', 'English', 'Arabizi'],
    'Precision': [class_report['Arabic']['precision'], 
                  class_report['English']['precision'], 
                  class_report['Arabizi']['precision']],
    'Recall': [class_report['Arabic']['recall'], 
               class_report['English']['recall'], 
               class_report['Arabizi']['recall']],
    'F1-Score': [class_report['Arabic']['f1-score'], 
                 class_report['English']['f1-score'], 
                 class_report['Arabizi']['f1-score']]
})

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(metrics_df))
width = 0.25

bars1 = ax.bar(x - width, metrics_df['Precision'], width, label='Precision', color='#FF6B6B')
bars2 = ax.bar(x, metrics_df['Recall'], width, label='Recall', color='#4ECDC4')
bars3 = ax.bar(x + width, metrics_df['F1-Score'], width, label='F1-Score', color='#45B7D1')

ax.set_xlabel('Class', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_df['Class'])
ax.legend(fontsize=11)
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3, axis='y')

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('plots/per_class_metrics.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/per_class_metrics.png")
plt.close()

y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
n_classes = 3

fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

plt.figure(figsize=(10, 8))
colors = cycle(['#FF6B6B', '#4ECDC4', '#45B7D1'])
class_names = ['Arabic', 'English', 'Arabizi']

for i, color, name in zip(range(n_classes), colors, class_names):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'{name} (AUC = {roc_auc[i]:.3f})')

plt.plot(fpr["micro"], tpr["micro"], color='navy', lw=2, linestyle='--',
         label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/roc_curves.png")
plt.close()

precision = dict()
recall = dict()
for i in range(n_classes):
    precision[i], recall[i], _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])

plt.figure(figsize=(10, 8))
for i, color, name in zip(range(n_classes), colors, class_names):
    plt.plot(recall[i], precision[i], color=color, lw=2,
             label=f'{name} (AP = {auc(recall[i], precision[i]):.3f})')

plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
plt.legend(loc="lower left", fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/precision_recall_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/precision_recall_curves.png")
plt.close()

feature_importance = model.get_score(importance_type='weight')
importance_df = pd.DataFrame({
    'feature': list(feature_importance.keys()),
    'importance': list(feature_importance.values())
}).sort_values('importance', ascending=False).head(20)

plt.figure(figsize=(12, 8))
sns.barplot(data=importance_df, y='feature', x='importance', palette='viridis')
plt.title('Top 20 Most Important Features (Learned by Model)', fontsize=14, fontweight='bold')
plt.xlabel('Importance (Weight)', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/feature_importance.png")
plt.close()

print("\nPer-class Accuracy:")
for i, lang in enumerate(['Arabic', 'English', 'Arabizi']):
    class_acc = cm[i, i] / cm[i].sum()
    print(f"{lang}: {class_acc:.4f} ({cm[i, i]}/{cm[i].sum()})")

model_file = 'models/xgboost_pure_ml_classifier.json'
word_vec_file = 'models/word_vectorizer.pkl'
char_vec_file = 'models/char_vectorizer.pkl'

model.save_model(model_file)
print(f"\n✓ Model saved as '{model_file}'")

with open(word_vec_file, 'wb') as f:
    pickle.dump(word_vectorizer, f)
print(f"✓ Word vectorizer saved as '{word_vec_file}'")

with open(char_vec_file, 'wb') as f:
    pickle.dump(char_vectorizer, f)
print(f"✓ Char vectorizer saved as '{char_vec_file}'")

print("\n" + "="*60)
print("TESTING WITH NEW EXAMPLES")
print("="*60)

def predict_language(text, model, word_vec, char_vec):
    """Pure ML prediction - no rules, just learned patterns"""
    text_word = word_vec.transform([text])
    text_char = char_vec.transform([text])
    
    text_combined = hstack([text_word, text_char])
    
    dtext = xgb.DMatrix(text_combined)
    prediction = int(model.predict(dtext)[0])
    
    return prediction

loaded_model = xgb.Booster()
loaded_model.load_model(model_file)

with open(word_vec_file, 'rb') as f:
    loaded_word_vec = pickle.load(f)

with open(char_vec_file, 'rb') as f:
    loaded_char_vec = pickle.load(f)

test_texts = [
    "Hello, how are you today?",
    "مرحبا كيف حالك",
    "ya3ni mesh fahm 7aga",
    "انا بحبك كتير يا حبيبي",
    "I love machine learning and AI",
    "w3a enta mesh 3aref eh elly b7sal",
    "الله يحفظك ويحميك",
    "This is a simple English sentence",
    "3amel eh ya basha",
    "كل عام وانت بخير"
]

language_map = {0: 'Arabic', 1: 'English', 2: 'Arabizi'}

print("\nTesting with examples (Pure ML predictions):")
print("-" * 60)
for text in test_texts:
    prediction = predict_language(text, loaded_model, loaded_word_vec, loaded_char_vec)
    
    print(f"\nText: '{text}'")
    print(f"Predicted: {language_map[prediction]}")

print(f"\nTraining Time: {training_time:.2f} seconds")

memory_usage = psutil.Process().memory_info().rss / 1024 / 1024

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.bar(['Training Time'], [training_time], color='#FF6B6B', width=0.5)
plt.ylabel('Time (seconds)')
plt.title('Training Duration')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.bar(['Memory Usage'], [memory_usage], color='#4ECDC4', width=0.5)
plt.ylabel('Memory (MB)')
plt.title('Memory Usage During Training')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/time_memory_usage.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/time_memory_usage.png")
plt.close()

try:
    gpus = GPUtil.getGPUs()
    if gpus:
        gpu = gpus[0]
        gpu_memory = gpu.memoryUtil * 100
        gpu_load = gpu.load * 100
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.bar(['GPU Load'], [gpu_load], color='#45B7D1', width=0.5)
        plt.ylabel('Load (%)')
        plt.title('GPU Load During Training')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.bar(['GPU Memory'], [gpu_memory], color='#FF6B6B', width=0.5)
        plt.ylabel('Memory Utilization (%)')
        plt.title('GPU Memory Usage During Training')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/gpu_usage.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: plots/gpu_usage.png")
        plt.close()
except:
    print("GPU monitoring not available")

plt.figure(figsize=(12, 6))
epochs = range(len(evals_result['train']['mlogloss']))

plt.subplot(1, 2, 1)
plt.plot(epochs, evals_result['train']['mlogloss'], label='Train Loss', linewidth=2, color='#FF6B6B')
plt.plot(epochs, evals_result['test']['mlogloss'], label='Test Loss', linewidth=2, color='#4ECDC4')
plt.xlabel('Boosting Round', fontsize=12)
plt.ylabel('Multi-class Log Loss', fontsize=12)
plt.title('Training vs Test Loss', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs, evals_result['train']['mlogloss'], label='Train Accuracy', linewidth=2, color='#FF6B6B')
plt.plot(epochs, evals_result['test']['mlogloss'], label='Test Accuracy', linewidth=2, color='#4ECDC4')
plt.xlabel('Boosting Round', fontsize=12)
plt.ylabel('Multi-class Log Loss', fontsize=12)
plt.title('Loss Over Time', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/loss_accuracy_over_time.png', dpi=300, bbox_inches='tight')
print("✓ Saved: plots/loss_accuracy_over_time.png")
plt.close()

print("\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)
print("\n🎯 PURE MACHINE LEARNING APPROACH:")
print("   • No hand-crafted rules")
print("   • No script detection code")
print("   • Model learns patterns automatically from data")
print("   • TF-IDF captures word and character patterns")
print("   • XGBoost learns discriminative features")
print(f"\n⏰ Training Time: {training_time:.2f} seconds")
print(f"💾 Memory Usage: {memory_usage:.2f} MB")
print("\n📊 Generated Visualizations in 'plots/' folder:")
print("   1. class_distribution.png - Original vs Balanced class distribution")
print("   2. training_loss.png - Training vs Test loss curves")
print("   3. confusion_matrix.png - Confusion matrix with percentages")
print("   4. per_class_metrics.png - Precision, Recall, F1-Score per class")
print("   5. roc_curves.png - ROC curves with AUC scores")
print("   6. precision_recall_curves.png - Precision-Recall curves")
print("   7. feature_importance.png - Top 20 features learned by model")
print("   8. time_memory_usage.png - Training time and memory usage")
print("   9. loss_accuracy_over_time.png - Loss over training epochs")
print("\n🤖 Saved Model Files in 'models/' folder:")
print("   1. xgboost_pure_ml_classifier.json - XGBoost model")
print("   2. word_vectorizer.pkl - Word-level TF-IDF vectorizer")
print("   3. char_vectorizer.pkl - Character-level TF-IDF vectorizer")
print("="*60)
