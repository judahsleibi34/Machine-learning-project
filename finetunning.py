import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, 
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve, ConfusionMatrixDisplay
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
from torch.utils.data import Dataset, WeightedRandomSampler
from collections import Counter

# Set style for professional plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ----------------------------- Logging ---------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("improved_finetune")

# ----------------------------- Dataset ---------------------------------
class TextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int):
        self.texts = df["input_text"].tolist()
        self.labels = df["Label_id"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
        )
        item = {k: v for k, v in enc.items()}
        item["labels"] = self.labels[idx]
        return item

# ----------------------------- Data Cleaning ---------------------------
def detect_outliers(df, text_col='text', label_col='Label'):
    """Detect potential mislabeled examples based on keywords"""
    
    HATE_KEYWORDS = [
        'خنزير', 'خنازير', 'كلب', 'كلاب', 'حمار', 'بقر', 'قرد',
        'ديوث', 'عاهر', 'حقير', 'نجس', 'ارهابي', 'خائن', 'مجرم',
        'وسخ', 'قذر', 'حثالة', 'بلطجي'
    ]
    
    suspicious_indices = []
    
    for idx, row in df.iterrows():
        if row[label_col] == 0:
            text = str(row[text_col]).lower()
            hate_count = sum(1 for word in HATE_KEYWORDS if word in text)
            
            if hate_count >= 2:
                suspicious_indices.append(idx)
    
    return suspicious_indices

# ----------------------------- Custom Trainer --------------------------
class ImbalancedTrainer(Trainer):
    """Enhanced trainer for heavily imbalanced datasets"""
    
    def __init__(self, class_weights=None, sampler_weights=None, 
                 focal_loss=False, focal_gamma=2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.class_weights = None
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        
        self.sampler_weights = sampler_weights
        self.focal_loss = focal_loss
        self.focal_gamma = focal_gamma
        
        if focal_loss:
            logger.info(f"Using Focal Loss with gamma={focal_gamma}")

    def get_train_dataloader(self):
        """Use weighted sampler to oversample minority class"""
        if self.train_dataset is None or self.sampler_weights is None:
            return super().get_train_dataloader()
        
        from torch.utils.data import DataLoader
        sampler = WeightedRandomSampler(
            weights=self.sampler_weights,
            num_samples=len(self.sampler_weights),
            replacement=True
        )
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.focal_loss:
            ce_loss = torch.nn.functional.cross_entropy(
                logits, labels, reduction='none',
                weight=self.class_weights.to(logits.device) if self.class_weights is not None else None
            )
            pt = torch.exp(-ce_loss)
            focal_loss = ((1 - pt) ** self.focal_gamma * ce_loss).mean()
            return (focal_loss, outputs) if return_outputs else focal_loss
        else:
            loss_fn = torch.nn.CrossEntropyLoss(
                weight=self.class_weights.to(logits.device) if self.class_weights is not None else None,
                label_smoothing=self.args.label_smoothing_factor
            )
            loss = loss_fn(logits, labels)
            return (loss, outputs) if return_outputs else loss

# ----------------------------- Metrics ---------------------------------
def compute_metrics_fn():
    def _fn(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=1)
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
        
        try:
            auc = roc_auc_score(labels, probs[:, 1])
        except:
            auc = 0.0
        
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
            "f1_class1": f1_score(labels, preds, labels=[1], average="binary", zero_division=0),
            "recall_class1": recall_score(labels, preds, labels=[1], average="binary", zero_division=0),
            "precision_class1": precision_score(labels, preds, labels=[1], average="binary", zero_division=0),
            "auc": auc,
        }
    return _fn

# ----------------------- Multi-Threshold Evaluation --------------------
def evaluate_multiple_thresholds(y_true, probs_pos):
    """Find best thresholds for different metrics"""
    
    thresholds = np.linspace(0.05, 0.95, 37)
    results = []
    
    for t in thresholds:
        y_pred = (probs_pos >= t).astype(int)
        
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
        recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
        precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
        
        results.append({
            'threshold': t,
            'accuracy': acc,
            'f1': f1,
            'recall': recall,
            'precision': precision,
            'f1_x_recall': f1 * recall,
        })
    
    df = pd.DataFrame(results)
    
    best_f1_idx = df['f1'].idxmax()
    best_recall_idx = df['recall'].idxmax()
    best_balanced_idx = df['f1_x_recall'].idxmax()
    
    return {
        'best_f1': {
            'threshold': df.loc[best_f1_idx, 'threshold'],
            'f1': df.loc[best_f1_idx, 'f1'],
            'recall': df.loc[best_f1_idx, 'recall'],
            'precision': df.loc[best_f1_idx, 'precision'],
        },
        'best_recall': {
            'threshold': df.loc[best_recall_idx, 'threshold'],
            'f1': df.loc[best_recall_idx, 'f1'],
            'recall': df.loc[best_recall_idx, 'recall'],
            'precision': df.loc[best_recall_idx, 'precision'],
        },
        'best_balanced': {
            'threshold': df.loc[best_balanced_idx, 'threshold'],
            'f1': df.loc[best_balanced_idx, 'f1'],
            'recall': df.loc[best_balanced_idx, 'recall'],
            'precision': df.loc[best_balanced_idx, 'precision'],
        },
        'all_results': df
    }


# def create_publication_visualization_report(output_dir, train_df, val_df, test_df, 
#                                            val_labels, val_probs, test_labels, test_probs,
#                                            test_pred_ids, threshold_results, best_threshold,
#                                            id2label, trainer=None, test_ds=None):
#     """Create comprehensive visualization report for academic paper publication"""
    
#     viz_dir = os.path.join(output_dir, "visualizations")
#     os.makedirs(viz_dir, exist_ok=True)
    
#     # Set publication-quality style
#     plt.rcParams['font.size'] = 11
#     plt.rcParams['axes.labelsize'] = 12
#     plt.rcParams['axes.titlesize'] = 13
#     plt.rcParams['xtick.labelsize'] = 10
#     plt.rcParams['ytick.labelsize'] = 10
#     plt.rcParams['legend.fontsize'] = 10
#     plt.rcParams['figure.titlesize'] = 14
    
#     # 1. CLASS DISTRIBUTION (Enhanced with imbalance ratio)
#     fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
#     for idx, (df, title) in enumerate([
#         (train_df, 'Training Set'),
#         (val_df, 'Validation Set'),
#         (test_df, 'Test Set')
#     ]):
#         counts = df['Label_id'].value_counts().sort_index()
#         bars = axes[idx].bar([id2label[i] for i in counts.index], counts.values, 
#                             color=['#3498db', '#e74c3c'], edgecolor='black', linewidth=1.2)
#         axes[idx].set_title(f'{title}\n(n={len(df)})', fontsize=12, fontweight='bold')
#         axes[idx].set_ylabel('Count', fontsize=11)
#         axes[idx].set_xlabel('Class', fontsize=11)
        
#         # Add percentage labels above bars
#         for i, v in enumerate(counts.values):
#             axes[idx].text(i, v + len(df)*0.02, f'{v}\n({v/len(df)*100:.1f}%)', 
#                           ha='center', va='bottom', fontsize=9, fontweight='bold')
        
#         # Add imbalance ratio
#         if len(counts) == 2:
#             ratio = counts.values[0] / counts.values[1]
#             axes[idx].text(0.5, 0.98, f'Imbalance Ratio: {ratio:.2f}:1', 
#                           transform=axes[idx].transAxes, ha='center', va='top',
#                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
#                           fontsize=9)
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '1_class_distribution.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '1_class_distribution.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 2. CONFUSION MATRIX (Enhanced with normalized version)
#     fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
#     cm = confusion_matrix(test_labels, test_pred_ids)
#     cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
#     # Absolute counts
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
#                 xticklabels=[id2label[0], id2label[1]],
#                 yticklabels=[id2label[0], id2label[1]],
#                 ax=axes[0], cbar_kws={'label': 'Count'}, linewidths=2, linecolor='black')
#     axes[0].set_title(f'Confusion Matrix (Counts)\nThreshold={best_threshold:.3f}', 
#                      fontsize=12, fontweight='bold', pad=15)
#     axes[0].set_ylabel('True Label', fontsize=11)
#     axes[0].set_xlabel('Predicted Label', fontsize=11)
    
#     # Normalized
#     sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Oranges', 
#                 xticklabels=[id2label[0], id2label[1]],
#                 yticklabels=[id2label[0], id2label[1]],
#                 ax=axes[1], cbar_kws={'label': 'Proportion'}, linewidths=2, linecolor='black')
#     axes[1].set_title('Confusion Matrix (Normalized)\nRow-wise Percentages', 
#                      fontsize=12, fontweight='bold', pad=15)
#     axes[1].set_ylabel('True Label', fontsize=11)
#     axes[1].set_xlabel('Predicted Label', fontsize=11)
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '2_confusion_matrix_enhanced.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '2_confusion_matrix_enhanced.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 3. ROC CURVE (Enhanced with confidence interval if possible)
#     fig, ax = plt.subplots(figsize=(8, 7))
    
#     fpr, tpr, thresholds_roc = roc_curve(test_labels, test_probs)
#     auc_score = roc_auc_score(test_labels, test_probs)
    
#     ax.plot(fpr, tpr, linewidth=2.5, label=f'ROC Curve (AUC = {auc_score:.4f})', color='#2c3e50')
#     ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier (AUC = 0.5000)')
    
#     # Mark the operating point
#     current_pred = (test_probs >= best_threshold).astype(int)
#     current_fpr = np.sum((current_pred == 1) & (test_labels == 0)) / np.sum(test_labels == 0)
#     current_tpr = np.sum((current_pred == 1) & (test_labels == 1)) / np.sum(test_labels == 1)
#     ax.plot(current_fpr, current_tpr, 'ro', markersize=10, 
#             label=f'Operating Point (FPR={current_fpr:.3f}, TPR={current_tpr:.3f})', 
#             markeredgecolor='black', markeredgewidth=1.5)
    
#     ax.set_xlim([0.0, 1.0])
#     ax.set_ylim([0.0, 1.05])
#     ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
#     ax.set_ylabel('True Positive Rate (Recall)', fontsize=12, fontweight='bold')
#     ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='lower right', fontsize=10, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '3_roc_curve_enhanced.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '3_roc_curve_enhanced.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 4. PRECISION-RECALL CURVE (Enhanced)
#     fig, ax = plt.subplots(figsize=(8, 7))
    
#     precision, recall, thresholds_pr = precision_recall_curve(test_labels, test_probs)
#     baseline = test_labels.sum() / len(test_labels)
    
#     # Calculate Average Precision
#     from sklearn.metrics import average_precision_score
#     ap_score = average_precision_score(test_labels, test_probs)
    
#     ax.plot(recall, precision, linewidth=2.5, label=f'PR Curve (AP = {ap_score:.4f})', color='#16a085')
#     ax.axhline(y=baseline, color='r', linestyle='--', linewidth=1.5, 
#               label=f'Baseline (Random) = {baseline:.4f}')
    
#     # Mark operating point
#     current_precision = precision_score(test_labels, current_pred, zero_division=0)
#     current_recall = recall_score(test_labels, current_pred, zero_division=0)
#     ax.plot(current_recall, current_precision, 'ro', markersize=10,
#             label=f'Operating Point (P={current_precision:.3f}, R={current_recall:.3f})',
#             markeredgecolor='black', markeredgewidth=1.5)
    
#     ax.set_xlim([0.0, 1.0])
#     ax.set_ylim([0.0, 1.05])
#     ax.set_xlabel('Recall', fontsize=12, fontweight='bold')
#     ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
#     ax.set_title('Precision-Recall Curve', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='best', fontsize=10, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '4_precision_recall_enhanced.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '4_precision_recall_enhanced.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 5. THRESHOLD ANALYSIS (Improved layout)
#     fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
#     df_thresh = threshold_results['all_results']
    
#     # F1 Score
#     axes[0, 0].plot(df_thresh['threshold'], df_thresh['f1'], linewidth=2.5, color='#2ecc71', marker='o', markersize=3)
#     best_f1_t = threshold_results['best_f1']['threshold']
#     axes[0, 0].axvline(x=best_f1_t, color='r', linestyle='--', alpha=0.7, linewidth=2)
#     axes[0, 0].set_title('F1 Score vs Threshold', fontsize=12, fontweight='bold')
#     axes[0, 0].set_xlabel('Threshold', fontsize=11)
#     axes[0, 0].set_ylabel('F1 Score', fontsize=11)
#     axes[0, 0].grid(True, alpha=0.3)
#     axes[0, 0].text(best_f1_t + 0.05, df_thresh['f1'].max()*0.9, 
#                    f'Max F1\n@{best_f1_t:.3f}', fontsize=9, 
#                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
#     # Recall
#     axes[0, 1].plot(df_thresh['threshold'], df_thresh['recall'], linewidth=2.5, color='#e74c3c', marker='o', markersize=3)
#     axes[0, 1].axvline(x=best_threshold, color='r', linestyle='--', alpha=0.7, linewidth=2)
#     axes[0, 1].set_title('Recall vs Threshold', fontsize=12, fontweight='bold')
#     axes[0, 1].set_xlabel('Threshold', fontsize=11)
#     axes[0, 1].set_ylabel('Recall', fontsize=11)
#     axes[0, 1].grid(True, alpha=0.3)
#     axes[0, 1].text(best_threshold + 0.05, df_thresh['recall'].max()*0.9, 
#                    f'Selected\n@{best_threshold:.3f}', fontsize=9,
#                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
#     # Precision
#     axes[1, 0].plot(df_thresh['threshold'], df_thresh['precision'], linewidth=2.5, color='#3498db', marker='o', markersize=3)
#     axes[1, 0].axvline(x=best_threshold, color='r', linestyle='--', alpha=0.7, linewidth=2)
#     axes[1, 0].set_title('Precision vs Threshold', fontsize=12, fontweight='bold')
#     axes[1, 0].set_xlabel('Threshold', fontsize=11)
#     axes[1, 0].set_ylabel('Precision', fontsize=11)
#     axes[1, 0].grid(True, alpha=0.3)
    
#     # Combined metrics
#     axes[1, 1].plot(df_thresh['threshold'], df_thresh['f1'], linewidth=2.5, 
#                    label='F1 Score', color='#2ecc71', marker='o', markersize=3)
#     axes[1, 1].plot(df_thresh['threshold'], df_thresh['recall'], linewidth=2.5, 
#                    label='Recall', color='#e74c3c', marker='s', markersize=3)
#     axes[1, 1].plot(df_thresh['threshold'], df_thresh['precision'], linewidth=2.5, 
#                    label='Precision', color='#3498db', marker='^', markersize=3)
#     axes[1, 1].axvline(x=best_threshold, color='k', linestyle='--', alpha=0.5, linewidth=2,
#                       label=f'Selected ({best_threshold:.3f})')
#     axes[1, 1].set_title('All Metrics vs Threshold', fontsize=12, fontweight='bold')
#     axes[1, 1].set_xlabel('Threshold', fontsize=11)
#     axes[1, 1].set_ylabel('Score', fontsize=11)
#     # Fix legend overlap
#     axes[1, 1].legend(loc='upper left', bbox_to_anchor=(0.02, 0.98), fontsize=9, 
#                      framealpha=0.95, edgecolor='black')
#     axes[1, 1].grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '5_threshold_analysis.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '5_threshold_analysis.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 6. PERFORMANCE METRICS COMPARISON
#     fig, ax = plt.subplots(figsize=(12, 6))
    
#     cm = confusion_matrix(test_labels, test_pred_ids)
    
#     metrics = {
#         'Accuracy': accuracy_score(test_labels, test_pred_ids),
#         'Precision\n(Class 1)': precision_score(test_labels, test_pred_ids, pos_label=1, zero_division=0),
#         'Recall\n(Class 1)': recall_score(test_labels, test_pred_ids, pos_label=1, zero_division=0),
#         'F1 Score\n(Class 1)': f1_score(test_labels, test_pred_ids, pos_label=1, zero_division=0),
#         'F1 Macro': f1_score(test_labels, test_pred_ids, average='macro', zero_division=0),
#         'AUC-ROC': auc_score,
#         'AP': ap_score
#     }
    
#     bars = ax.bar(range(len(metrics)), list(metrics.values()), 
#                   color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22'],
#                   edgecolor='black', linewidth=1.5)
#     ax.set_xticks(range(len(metrics)))
#     ax.set_xticklabels(list(metrics.keys()), rotation=0, ha='center', fontsize=10)
#     ax.set_ylabel('Score', fontsize=12, fontweight='bold')
#     ax.set_title('Model Performance Metrics on Test Set', fontsize=13, fontweight='bold', pad=15)
#     ax.set_ylim([0, 1.15])
#     ax.grid(True, alpha=0.3, axis='y', linestyle='--')
#     ax.axhline(y=1.0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    
#     # Add value labels on bars
#     for bar, (name, value) in zip(bars, metrics.items()):
#         height = bar.get_height()
#         ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
#                 f'{value:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '6_performance_metrics.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '6_performance_metrics.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 7. PREDICTION CONFIDENCE DISTRIBUTION
#     fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
#     # For correctly vs incorrectly classified
#     correct_mask = (test_pred_ids == test_labels)
#     correct_probs = test_probs[correct_mask]
#     incorrect_probs = test_probs[~correct_mask]
    
#     axes[0].hist(correct_probs, bins=30, alpha=0.7, color='#2ecc71', 
#                 label=f'Correct (n={len(correct_probs)})', edgecolor='black', linewidth=1)
#     axes[0].hist(incorrect_probs, bins=30, alpha=0.7, color='#e74c3c', 
#                 label=f'Incorrect (n={len(incorrect_probs)})', edgecolor='black', linewidth=1)
#     axes[0].axvline(x=best_threshold, color='k', linestyle='--', linewidth=2.5, 
#                    label=f'Threshold ({best_threshold:.3f})')
#     axes[0].set_xlabel('Prediction Confidence (Probability for Class 1)', fontsize=11, fontweight='bold')
#     axes[0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
#     axes[0].set_title('Confidence Distribution by Correctness', fontsize=12, fontweight='bold')
#     # Fix legend overlap
#     axes[0].legend(loc='upper right', fontsize=10, framealpha=0.95, edgecolor='black')
#     axes[0].grid(True, alpha=0.3, axis='y', linestyle='--')
    
#     # By true class
#     class_0_probs = test_probs[test_labels == 0]
#     class_1_probs = test_probs[test_labels == 1]
    
#     axes[1].hist(class_0_probs, bins=30, alpha=0.7, color='#3498db', 
#                 label=f'True {id2label[0]} (n={len(class_0_probs)})', edgecolor='black', linewidth=1)
#     axes[1].hist(class_1_probs, bins=30, alpha=0.7, color='#e74c3c', 
#                 label=f'True {id2label[1]} (n={len(class_1_probs)})', edgecolor='black', linewidth=1)
#     axes[1].axvline(x=best_threshold, color='k', linestyle='--', linewidth=2.5, 
#                    label=f'Threshold ({best_threshold:.3f})')
#     axes[1].set_xlabel('Prediction Confidence (Probability for Class 1)', fontsize=11, fontweight='bold')
#     axes[1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
#     axes[1].set_title('Confidence Distribution by True Class', fontsize=12, fontweight='bold')
#     # Fix legend overlap
#     axes[1].legend(loc='upper center', fontsize=10, framealpha=0.95, edgecolor='black')
#     axes[1].grid(True, alpha=0.3, axis='y', linestyle='--')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '7_confidence_distribution.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '7_confidence_distribution.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # ==== NEW PLOTS FOR PUBLICATION ====
    
#     # 8. F1-RECALL TRADE-OFF CURVE
#     fig, ax = plt.subplots(figsize=(8, 7))
    
#     scatter = ax.scatter(df_thresh['recall'], df_thresh['f1'], 
#                         c=df_thresh['threshold'], cmap='viridis', 
#                         s=80, alpha=0.7, edgecolors='black', linewidth=1)
    
#     # Mark special points
#     best_f1_point = threshold_results['best_f1']
#     best_recall_point = threshold_results['best_recall']
#     best_balanced_point = threshold_results['best_balanced']
    
#     ax.plot(best_f1_point['recall'], best_f1_point['f1'], 'r*', markersize=20,
#             label='Best F1', markeredgecolor='black', markeredgewidth=1.5)
#     ax.plot(best_recall_point['recall'], best_recall_point['f1'], 'g*', markersize=20,
#             label='Best Recall', markeredgecolor='black', markeredgewidth=1.5)
#     ax.plot(best_balanced_point['recall'], best_balanced_point['f1'], 'b*', markersize=20,
#             label='Balanced (Selected)', markeredgecolor='black', markeredgewidth=1.5)
    
#     cbar = plt.colorbar(scatter, ax=ax)
#     cbar.set_label('Threshold', fontsize=11, fontweight='bold')
    
#     ax.set_xlabel('Recall (Class 1)', fontsize=12, fontweight='bold')
#     ax.set_ylabel('F1 Score (Class 1)', fontsize=12, fontweight='bold')
#     ax.set_title('F1-Recall Trade-off Curve', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='lower left', fontsize=10, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '8_f1_recall_tradeoff.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '8_f1_recall_tradeoff.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 9. PRECISION-RECALL TRADE-OFF
#     fig, ax = plt.subplots(figsize=(8, 7))
    
#     scatter = ax.scatter(df_thresh['recall'], df_thresh['precision'], 
#                         c=df_thresh['threshold'], cmap='plasma', 
#                         s=80, alpha=0.7, edgecolors='black', linewidth=1)
    
#     ax.plot(best_balanced_point['recall'], best_balanced_point['precision'], 'w*', 
#             markersize=20, label='Selected Operating Point',
#             markeredgecolor='black', markeredgewidth=2)
    
#     cbar = plt.colorbar(scatter, ax=ax)
#     cbar.set_label('Threshold', fontsize=11, fontweight='bold')
    
#     ax.set_xlabel('Recall (Class 1)', fontsize=12, fontweight='bold')
#     ax.set_ylabel('Precision (Class 1)', fontsize=12, fontweight='bold')
#     ax.set_title('Precision-Recall Trade-off', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='lower left', fontsize=10, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '9_precision_recall_tradeoff.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '9_precision_recall_tradeoff.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 10. ERROR ANALYSIS - Misclassified Examples Distribution
#     fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
#     # False Positives
#     fp_mask = (test_pred_ids == 1) & (test_labels == 0)
#     fp_probs = test_probs[fp_mask]
    
#     axes[0].hist(fp_probs, bins=20, alpha=0.7, color='#e74c3c', edgecolor='black', linewidth=1)
#     axes[0].axvline(x=best_threshold, color='k', linestyle='--', linewidth=2.5,
#                    label=f'Threshold ({best_threshold:.3f})')
#     axes[0].set_xlabel('Predicted Probability (Class 1)', fontsize=11, fontweight='bold')
#     axes[0].set_ylabel('Count', fontsize=11, fontweight='bold')
#     axes[0].set_title(f'False Positives Distribution (n={len(fp_probs)})', 
#                      fontsize=12, fontweight='bold')
#     axes[0].legend(loc='upper right', fontsize=10, framealpha=0.95, edgecolor='black')
#     axes[0].grid(True, alpha=0.3, axis='y', linestyle='--')
    
#     # False Negatives
#     fn_mask = (test_pred_ids == 0) & (test_labels == 1)
#     fn_probs = test_probs[fn_mask]
    
#     axes[1].hist(fn_probs, bins=20, alpha=0.7, color='#f39c12', edgecolor='black', linewidth=1)
#     axes[1].axvline(x=best_threshold, color='k', linestyle='--', linewidth=2.5,
#                    label=f'Threshold ({best_threshold:.3f})')
#     axes[1].set_xlabel('Predicted Probability (Class 1)', fontsize=11, fontweight='bold')
#     axes[1].set_ylabel('Count', fontsize=11, fontweight='bold')
#     axes[1].set_title(f'False Negatives Distribution (n={len(fn_probs)})', 
#                      fontsize=12, fontweight='bold')
#     axes[1].legend(loc='upper left', fontsize=10, framealpha=0.95, edgecolor='black')
#     axes[1].grid(True, alpha=0.3, axis='y', linestyle='--')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '10_error_analysis.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '10_error_analysis.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 11. CALIBRATION CURVE (Reliability Diagram)
#     from sklearn.calibration import calibration_curve
    
#     fig, ax = plt.subplots(figsize=(8, 7))
    
#     prob_true, prob_pred = calibration_curve(test_labels, test_probs, n_bins=10, strategy='uniform')
    
#     ax.plot(prob_pred, prob_true, marker='o', linewidth=2.5, markersize=8, 
#             label='Model Calibration', color='#2c3e50')
#     ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect Calibration')
    
#     ax.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
#     ax.set_ylabel('Fraction of Positives', fontsize=12, fontweight='bold')
#     ax.set_title('Calibration Curve (Reliability Diagram)', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='upper left', fontsize=11, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
#     ax.set_xlim([0, 1])
#     ax.set_ylim([0, 1])
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '11_calibration_curve.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '11_calibration_curve.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 12. LEARNING CURVES (if trainer history is available)
#     if trainer is not None and hasattr(trainer.state, 'log_history'):
#         fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
#         log_history = trainer.state.log_history
        
#         # Extract metrics
#         train_loss = [x['loss'] for x in log_history if 'loss' in x]
#         eval_loss = [x['eval_loss'] for x in log_history if 'eval_loss' in x]
#         eval_f1 = [x.get('eval_f1_class1', 0) for x in log_history if 'eval_f1_class1' in x]
#         eval_recall = [x.get('eval_recall_class1', 0) for x in log_history if 'eval_recall_class1' in x]
        
#         epochs_train = range(1, len(train_loss) + 1)
#         epochs_eval = range(1, len(eval_loss) + 1)
        
#         # Loss curve
#         axes[0, 0].plot(epochs_train, train_loss, 'o-', linewidth=2, markersize=4, 
#                        label='Training Loss', color='#3498db')
#         if len(eval_loss) > 0:
#             axes[0, 0].plot(epochs_eval, eval_loss, 's-', linewidth=2, markersize=4, 
#                            label='Validation Loss', color='#e74c3c')
#         axes[0, 0].set_xlabel('Epoch', fontsize=11, fontweight='bold')
#         axes[0, 0].set_ylabel('Loss', fontsize=11, fontweight='bold')
#         axes[0, 0].set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
#         axes[0, 0].legend(loc='best', fontsize=10, framealpha=0.95, edgecolor='black')
#         axes[0, 0].grid(True, alpha=0.3, linestyle='--')
        
#         # F1 Score evolution
#         if len(eval_f1) > 0:
#             axes[0, 1].plot(epochs_eval, eval_f1, 'o-', linewidth=2, markersize=6, 
#                            label='F1 Score (Class 1)', color='#2ecc71')
#             axes[0, 1].set_xlabel('Epoch', fontsize=11, fontweight='bold')
#             axes[0, 1].set_ylabel('F1 Score', fontsize=11, fontweight='bold')
#             axes[0, 1].set_title('F1 Score Evolution', fontsize=12, fontweight='bold')
#             axes[0, 1].legend(loc='best', fontsize=10, framealpha=0.95, edgecolor='black')
#             axes[0, 1].grid(True, alpha=0.3, linestyle='--')
        
#         # Recall evolution
#         if len(eval_recall) > 0:
#             axes[1, 0].plot(epochs_eval, eval_recall, 'o-', linewidth=2, markersize=6, 
#                            label='Recall (Class 1)', color='#e74c3c')
#             axes[1, 0].set_xlabel('Epoch', fontsize=11, fontweight='bold')
#             axes[1, 0].set_ylabel('Recall', fontsize=11, fontweight='bold')
#             axes[1, 0].set_title('Recall Evolution', fontsize=12, fontweight='bold')
#             axes[1, 0].legend(loc='best', fontsize=10, framealpha=0.95, edgecolor='black')
#             axes[1, 0].grid(True, alpha=0.3, linestyle='--')
        
#         # Combined metrics
#         if len(eval_f1) > 0 and len(eval_recall) > 0:
#             axes[1, 1].plot(epochs_eval, eval_f1, 'o-', linewidth=2, markersize=5, 
#                            label='F1 Score', color='#2ecc71')
#             axes[1, 1].plot(epochs_eval, eval_recall, 's-', linewidth=2, markersize=5, 
#                            label='Recall', color='#e74c3c')
#             axes[1, 1].set_xlabel('Epoch', fontsize=11, fontweight='bold')
#             axes[1, 1].set_ylabel('Score', fontsize=11, fontweight='bold')
#             axes[1, 1].set_title('F1 and Recall Over Training', fontsize=12, fontweight='bold')
#             axes[1, 1].legend(loc='lower right', fontsize=10, framealpha=0.95, edgecolor='black')
#             axes[1, 1].grid(True, alpha=0.3, linestyle='--')
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(viz_dir, '12_learning_curves.png'), dpi=300, bbox_inches='tight')
#         plt.savefig(os.path.join(viz_dir, '12_learning_curves.pdf'), bbox_inches='tight')
#         plt.close()
    
#     # 13. CLASS-WISE PERFORMANCE COMPARISON
#     fig, ax = plt.subplots(figsize=(10, 6))
    
#     class_0_precision = precision_score(test_labels, test_pred_ids, pos_label=0, zero_division=0)
#     class_0_recall = recall_score(test_labels, test_pred_ids, pos_label=0, zero_division=0)
#     class_0_f1 = f1_score(test_labels, test_pred_ids, pos_label=0, zero_division=0)
    
#     class_1_precision = precision_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)
#     class_1_recall = recall_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)
#     class_1_f1 = f1_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)
    
#     x = np.arange(3)
#     width = 0.35
    
#     class_0_scores = [class_0_precision, class_0_recall, class_0_f1]
#     class_1_scores = [class_1_precision, class_1_recall, class_1_f1]
    
#     bars1 = ax.bar(x - width/2, class_0_scores, width, label=f'Class {id2label[0]}', 
#                    color='#3498db', edgecolor='black', linewidth=1.2)
#     bars2 = ax.bar(x + width/2, class_1_scores, width, label=f'Class {id2label[1]}', 
#                    color='#e74c3c', edgecolor='black', linewidth=1.2)
    
#     ax.set_ylabel('Score', fontsize=12, fontweight='bold')
#     ax.set_title('Class-wise Performance Comparison', fontsize=13, fontweight='bold', pad=15)
#     ax.set_xticks(x)
#     ax.set_xticklabels(['Precision', 'Recall', 'F1 Score'], fontsize=11)
#     ax.legend(loc='upper right', fontsize=11, framealpha=0.95, edgecolor='black')
#     ax.set_ylim([0, 1.1])
#     ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
#     # Add value labels
#     for bars in [bars1, bars2]:
#         for bar in bars:
#             height = bar.get_height()
#             ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
#                     f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '13_classwise_performance.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '13_classwise_performance.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 14. CUMULATIVE GAIN CHART
#     fig, ax = plt.subplots(figsize=(8, 7))
    
#     # Sort by predicted probability
#     sorted_indices = np.argsort(test_probs)[::-1]
#     sorted_labels = test_labels[sorted_indices]
    
#     # Calculate cumulative gains
#     total_positives = sorted_labels.sum()
#     cumulative_positives = np.cumsum(sorted_labels)
#     cumulative_percentage = np.arange(1, len(sorted_labels) + 1) / len(sorted_labels) * 100
#     gain = cumulative_positives / total_positives * 100
    
#     # Perfect model
#     perfect_gain = np.minimum(cumulative_percentage / (total_positives / len(sorted_labels) * 100) * 100, 100)
    
#     # Random model
#     random_gain = cumulative_percentage
    
#     ax.plot(cumulative_percentage, gain, linewidth=2.5, label='Model', color='#2c3e50')
#     ax.plot(cumulative_percentage, perfect_gain, '--', linewidth=2, label='Perfect Model', color='#2ecc71')
#     ax.plot(cumulative_percentage, random_gain, '--', linewidth=2, label='Random Model', color='#e74c3c')
    
#     ax.set_xlabel('Percentage of Dataset', fontsize=12, fontweight='bold')
#     ax.set_ylabel('Percentage of Positive Class Captured', fontsize=12, fontweight='bold')
#     ax.set_title('Cumulative Gain Chart', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='lower right', fontsize=11, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
#     ax.set_xlim([0, 100])
#     ax.set_ylim([0, 100])
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '14_cumulative_gain.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '14_cumulative_gain.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 15. LIFT CHART
#     fig, ax = plt.subplots(figsize=(8, 7))
    
#     # Calculate lift
#     baseline_rate = total_positives / len(sorted_labels)
#     lift = gain / random_gain
#     lift[0] = lift[1]  # Fix division by zero at start
    
#     ax.plot(cumulative_percentage, lift, linewidth=2.5, label='Model Lift', color='#8e44ad')
#     ax.axhline(y=1, color='k', linestyle='--', linewidth=1.5, label='Baseline (Random)')
    
#     ax.set_xlabel('Percentage of Dataset', fontsize=12, fontweight='bold')
#     ax.set_ylabel('Lift', fontsize=12, fontweight='bold')
#     ax.set_title('Lift Chart', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='upper right', fontsize=11, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
#     ax.set_xlim([0, 100])
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '15_lift_chart.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '15_lift_chart.pdf'), bbox_inches='tight')
#     plt.close()
    
#     # 16. SCORE DISTRIBUTION BY CLASS (KDE Plot)
#     fig, ax = plt.subplots(figsize=(10, 6))
    
#     from scipy.stats import gaussian_kde
    
#     # Create KDE for each class
#     if len(class_0_probs) > 1:
#         kde_0 = gaussian_kde(class_0_probs)
#         x_range = np.linspace(0, 1, 200)
#         ax.plot(x_range, kde_0(x_range), linewidth=2.5, 
#                label=f'Class {id2label[0]} (n={len(class_0_probs)})', color='#3498db')
#         ax.fill_between(x_range, kde_0(x_range), alpha=0.3, color='#3498db')
    
#     if len(class_1_probs) > 1:
#         kde_1 = gaussian_kde(class_1_probs)
#         x_range = np.linspace(0, 1, 200)
#         ax.plot(x_range, kde_1(x_range), linewidth=2.5, 
#                label=f'Class {id2label[1]} (n={len(class_1_probs)})', color='#e74c3c')
#         ax.fill_between(x_range, kde_1(x_range), alpha=0.3, color='#e74c3c')
    
#     ax.axvline(x=best_threshold, color='k', linestyle='--', linewidth=2.5, 
#               label=f'Decision Threshold ({best_threshold:.3f})')
    
#     ax.set_xlabel('Predicted Probability (Class 1)', fontsize=12, fontweight='bold')
#     ax.set_ylabel('Density', fontsize=12, fontweight='bold')
#     ax.set_title('Probability Distribution by True Class (KDE)', fontsize=13, fontweight='bold', pad=15)
#     ax.legend(loc='upper center', fontsize=10, framealpha=0.95, edgecolor='black')
#     ax.grid(True, alpha=0.3, linestyle='--')
#     ax.set_xlim([0, 1])
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(viz_dir, '16_score_distribution_kde.png'), dpi=300, bbox_inches='tight')
#     plt.savefig(os.path.join(viz_dir, '16_score_distribution_kde.pdf'), bbox_inches='tight')
#     plt.close()
    
#     logger.info(f"\n✓ All 16 publication-quality visualizations saved to: {viz_dir}")
#     logger.info(f"  - Saved as both PNG (300 DPI) and PDF formats")
#     logger.info(f"  - All legends positioned to avoid overlapping")
#     logger.info(f"  - Ready for academic paper submission")
    
#     # Create summary document
#     summary_text = f"""
# VISUALIZATION SUMMARY FOR PUBLICATION
# =====================================

# Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
# Model: {id2label}
# Selected Threshold: {best_threshold:.4f}

# AVAILABLE PLOTS:
# ---------------
# 1.  Class Distribution (1_class_distribution.png/pdf)
#     - Shows train/val/test split with imbalance ratios
    
# 2.  Confusion Matrix Enhanced (2_confusion_matrix_enhanced.png/pdf)
#     - Both absolute counts and normalized percentages
    
# 3.  ROC Curve Enhanced (3_roc_curve_enhanced.png/pdf)
#     - With AUC score and operating point marked
    
# 4.  Precision-Recall Enhanced (4_precision_recall_enhanced.png/pdf)
#     - With Average Precision and operating point
    
# 5.  Threshold Analysis (5_threshold_analysis.png/pdf)
#     - F1, Recall, Precision vs threshold with optimal points
    
# 6.  Performance Metrics (6_performance_metrics.png/pdf)
#     - Bar chart of all key metrics
    
# 7.  Confidence Distribution (7_confidence_distribution.png/pdf)
#     - By correctness and by true class
    
# 8.  F1-Recall Trade-off (8_f1_recall_tradeoff.png/pdf)
#     - Scatter plot colored by threshold
    
# 9.  Precision-Recall Trade-off (9_precision_recall_tradeoff.png/pdf)
#     - Decision boundary visualization
    
# 10. Error Analysis (10_error_analysis.png/pdf)
#     - False positive and false negative distributions
    
# 11. Calibration Curve (11_calibration_curve.png/pdf)
#     - Model reliability diagram
    
# 12. Learning Curves (12_learning_curves.png/pdf)
#     - Training dynamics over epochs (if available)
    
# 13. Class-wise Performance (13_classwise_performance.png/pdf)
#     - Side-by-side comparison of both classes
    
# 14. Cumulative Gain Chart (14_cumulative_gain.png/pdf)
#     - Model vs perfect vs random classifier
    
# 15. Lift Chart (15_lift_chart.png/pdf)
#     - Performance improvement over baseline
    
# 16. Score Distribution KDE (16_score_distribution_kde.png/pdf)
#     - Kernel density estimation by true class

# RECOMMENDED FIGURES FOR PAPER:
# ------------------------------
# - Main Results: Figures 2, 3, 4, 6
# - Threshold Selection: Figures 5, 8, 9
# - Model Behavior: Figures 7, 10, 16
# - Business Value: Figures 14, 15
# - Supplementary: Figures 1, 11, 12, 13

# All plots are publication-ready at 300 DPI and available in both PNG and PDF formats.
# """
    
#     with open(os.path.join(viz_dir, 'VISUALIZATION_GUIDE.txt'), 'w', encoding='utf-8') as f:
#         f.write(summary_text)
    
#     logger.info(f"\n✓ Visualization guide saved: {viz_dir}/VISUALIZATION_GUIDE.txt")

def create_publication_visualization_report(output_dir, train_df, val_df, test_df, 
                                           val_labels, val_probs, test_labels, test_probs,
                                           test_pred_ids, threshold_results, best_threshold,
                                           id2label, trainer=None, test_ds=None):
    """Create comprehensive visualization report for academic paper publication"""
    
    viz_dir = os.path.join(output_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    
    # Set publication-quality style
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 13
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.titlesize'] = 14

    legend_style = dict(framealpha=0.95, edgecolor="black")

    # 1. CLASS DISTRIBUTION (Enhanced with imbalance ratio)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, (df, title) in enumerate([
        (train_df, 'Training Set'),
        (val_df, 'Validation Set'),
        (test_df, 'Test Set')
    ]):
        counts = df['Label_id'].value_counts().sort_index()
        bars = axes[idx].bar(
            [id2label[i] for i in counts.index],
            counts.values,
            color=['#3498db', '#e74c3c'],
            edgecolor='black',
            linewidth=1.2
        )
        axes[idx].set_title(f'{title}\n(n={len(df)})', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Count', fontsize=11)
        axes[idx].set_xlabel('Class', fontsize=11)
        
        # Add percentage labels above bars
        for i, v in enumerate(counts.values):
            axes[idx].text(
                i, v + len(df)*0.02,
                f'{v}\n({v/len(df)*100:.1f}%)', 
                ha='center', va='bottom',
                fontsize=9, fontweight='bold'
            )
        
        # Add imbalance ratio (slightly lower so it does not clash with bar labels)
        if len(counts) == 2:
            ratio = counts.values[0] / counts.values[1]
            axes[idx].text(
                0.5, 0.90,
                f'Imbalance Ratio: {ratio:.2f}:1', 
                transform=axes[idx].transAxes,
                ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
                fontsize=9
            )
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '1_class_distribution.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '1_class_distribution.pdf'), bbox_inches='tight')
    plt.close()
    
    # 2. CONFUSION MATRIX (Enhanced with normalized version)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    cm = confusion_matrix(test_labels, test_pred_ids)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', 
        xticklabels=[id2label[0], id2label[1]],
        yticklabels=[id2label[0], id2label[1]],
        ax=axes[0], cbar_kws={'label': 'Count'},
        linewidths=2, linecolor='black'
    )
    axes[0].set_title(
        f'Confusion Matrix (Counts)\nThreshold={best_threshold:.3f}', 
        fontsize=12, fontweight='bold', pad=15
    )
    axes[0].set_ylabel('True Label', fontsize=11)
    axes[0].set_xlabel('Predicted Label', fontsize=11)
    
    sns.heatmap(
        cm_normalized, annot=True, fmt='.2%', cmap='Oranges', 
        xticklabels=[id2label[0], id2label[1]],
        yticklabels=[id2label[0], id2label[1]],
        ax=axes[1], cbar_kws={'label': 'Proportion'},
        linewidths=2, linecolor='black'
    )
    axes[1].set_title(
        'Confusion Matrix (Normalized)\nRow-wise Percentages', 
        fontsize=12, fontweight='bold', pad=15
    )
    axes[1].set_ylabel('True Label', fontsize=11)
    axes[1].set_xlabel('Predicted Label', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '2_confusion_matrix_enhanced.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '2_confusion_matrix_enhanced.pdf'), bbox_inches='tight')
    plt.close()
    
    # 3. ROC CURVE
    fig, ax = plt.subplots(figsize=(8, 7))
    
    fpr, tpr, thresholds_roc = roc_curve(test_labels, test_probs)
    auc_score = roc_auc_score(test_labels, test_probs)
    
    ax.plot(fpr, tpr, linewidth=2.5, label=f'ROC Curve (AUC = {auc_score:.4f})', color='#2c3e50')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier (AUC = 0.5000)')
    
    current_pred = (test_probs >= best_threshold).astype(int)
    current_fpr = np.sum((current_pred == 1) & (test_labels == 0)) / np.sum(test_labels == 0)
    current_tpr = np.sum((current_pred == 1) & (test_labels == 1)) / np.sum(test_labels == 1)
    ax.plot(
        current_fpr, current_tpr, 'ro', markersize=10, 
        label=f'Operating Point (FPR={current_fpr:.3f}, TPR={current_tpr:.3f})', 
        markeredgecolor='black', markeredgewidth=1.5
    )
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=12, fontweight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=13, fontweight='bold', pad=15)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=1, **legend_style)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '3_roc_curve_enhanced.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '3_roc_curve_enhanced.pdf'), bbox_inches='tight')
    plt.close()
    
    # 4. PRECISION-RECALL CURVE
    fig, ax = plt.subplots(figsize=(8, 7))
    
    precision, recall, thresholds_pr = precision_recall_curve(test_labels, test_probs)
    baseline = test_labels.sum() / len(test_labels)
    from sklearn.metrics import average_precision_score
    ap_score = average_precision_score(test_labels, test_probs)
    
    ax.plot(recall, precision, linewidth=2.5, label=f'PR Curve (AP = {ap_score:.4f})', color='#16a085')
    ax.axhline(
        y=baseline, color='r', linestyle='--', linewidth=1.5, 
        label=f'Baseline (Random) = {baseline:.4f}'
    )
    
    current_precision = precision_score(test_labels, current_pred, zero_division=0)
    current_recall = recall_score(test_labels, current_pred, zero_division=0)
    ax.plot(
        current_recall, current_precision, 'ro', markersize=10,
        label=f'Operating Point (P={current_precision:.3f}, R={current_recall:.3f})',
        markeredgecolor='black', markeredgewidth=1.5
    )
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
    ax.set_title('Precision-Recall Curve', fontsize=13, fontweight='bold', pad=15)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=1, **legend_style)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '4_precision_recall_enhanced.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '4_precision_recall_enhanced.pdf'), bbox_inches='tight')
    plt.close()
    
    # 5. THRESHOLD ANALYSIS
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    df_thresh = threshold_results['all_results']
    
    axes[0, 0].plot(df_thresh['threshold'], df_thresh['f1'], linewidth=2.5, color='#2ecc71', marker='o', markersize=3)
    best_f1_t = threshold_results['best_f1']['threshold']
    axes[0, 0].axvline(x=best_f1_t, color='r', linestyle='--', alpha=0.7, linewidth=2)
    axes[0, 0].set_title('F1 Score vs Threshold', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Threshold', fontsize=11)
    axes[0, 0].set_ylabel('F1 Score', fontsize=11)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].text(
        best_f1_t + 0.02, df_thresh['f1'].max()*0.9, 
        f'Max F1\n@{best_f1_t:.3f}', fontsize=9, 
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )
    
    axes[0, 1].plot(df_thresh['threshold'], df_thresh['recall'], linewidth=2.5, color='#e74c3c', marker='o', markersize=3)
    axes[0, 1].axvline(x=best_threshold, color='r', linestyle='--', alpha=0.7, linewidth=2)
    axes[0, 1].set_title('Recall vs Threshold', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Threshold', fontsize=11)
    axes[0, 1].set_ylabel('Recall', fontsize=11)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].text(
        best_threshold + 0.02, df_thresh['recall'].max()*0.9, 
        f'Selected\n@{best_threshold:.3f}', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )
    
    axes[1, 0].plot(df_thresh['threshold'], df_thresh['precision'], linewidth=2.5, color='#3498db', marker='o', markersize=3)
    axes[1, 0].axvline(x=best_threshold, color='r', linestyle='--', alpha=0.7, linewidth=2)
    axes[1, 0].set_title('Precision vs Threshold', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Threshold', fontsize=11)
    axes[1, 0].set_ylabel('Precision', fontsize=11)
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(df_thresh['threshold'], df_thresh['f1'], linewidth=2.5, 
                   label='F1 Score', color='#2ecc71', marker='o', markersize=3)
    axes[1, 1].plot(df_thresh['threshold'], df_thresh['recall'], linewidth=2.5, 
                   label='Recall', color='#e74c3c', marker='s', markersize=3)
    axes[1, 1].plot(df_thresh['threshold'], df_thresh['precision'], linewidth=2.5, 
                   label='Precision', color='#3498db', marker='^', markersize=3)
    axes[1, 1].axvline(
        x=best_threshold, color='k', linestyle='--', alpha=0.5, linewidth=2,
        label=f'Selected ({best_threshold:.3f})'
    )
    axes[1, 1].set_title('All Metrics vs Threshold', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Threshold', fontsize=11)
    axes[1, 1].set_ylabel('Score', fontsize=11)
    axes[1, 1].legend(
        loc='upper left', bbox_to_anchor=(1.02, 1.0), ncol=1, **legend_style
    )
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '5_threshold_analysis.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '5_threshold_analysis.pdf'), bbox_inches='tight')
    plt.close()
    
    # 6. PERFORMANCE METRICS COMPARISON (no legend needed – bar labels instead)
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = {
        'Accuracy': accuracy_score(test_labels, test_pred_ids),
        'Precision\n(Class 1)': precision_score(test_labels, test_pred_ids, pos_label=1, zero_division=0),
        'Recall\n(Class 1)': recall_score(test_labels, test_pred_ids, pos_label=1, zero_division=0),
        'F1 Score\n(Class 1)': f1_score(test_labels, test_pred_ids, pos_label=1, zero_division=0),
        'F1 Macro': f1_score(test_labels, test_pred_ids, average='macro', zero_division=0),
        'AUC-ROC': auc_score,
        'AP': ap_score
    }
    
    bars = ax.bar(
        range(len(metrics)), list(metrics.values()), 
        color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22'],
        edgecolor='black', linewidth=1.5
    )
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(list(metrics.keys()), rotation=0, ha='center', fontsize=10)
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Metrics on Test Set', fontsize=13, fontweight='bold', pad=15)
    ax.set_ylim([0, 1.15])
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.axhline(y=1.0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    
    for bar, (name, value) in zip(bars, metrics.items()):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{value:.3f}', ha='center', va='bottom',
            fontsize=10, fontweight='bold'
        )
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '6_performance_metrics.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '6_performance_metrics.pdf'), bbox_inches='tight')
    plt.close()
    
    # 7. PREDICTION CONFIDENCE DISTRIBUTION
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    correct_mask = (test_pred_ids == test_labels)
    correct_probs = test_probs[correct_mask]
    incorrect_probs = test_probs[~correct_mask]
    
    axes[0].hist(
        correct_probs, bins=30, alpha=0.7, color='#2ecc71', 
        label=f'Correct (n={len(correct_probs)})', edgecolor='black', linewidth=1
    )
    axes[0].hist(
        incorrect_probs, bins=30, alpha=0.7, color='#e74c3c', 
        label=f'Incorrect (n={len(incorrect_probs)})', edgecolor='black', linewidth=1
    )
    axes[0].axvline(
        x=best_threshold, color='k', linestyle='--', linewidth=2.5, 
        label=f'Threshold ({best_threshold:.3f})'
    )
    axes[0].set_xlabel('Prediction Confidence (Probability for Class 1)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[0].set_title('Confidence Distribution by Correctness', fontsize=12, fontweight='bold')
    axes[0].legend(
        loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=3, **legend_style
    )
    axes[0].grid(True, alpha=0.3, axis='y', linestyle='--')
    
    class_0_probs = test_probs[test_labels == 0]
    class_1_probs = test_probs[test_labels == 1]
    
    axes[1].hist(
        class_0_probs, bins=30, alpha=0.7, color='#3498db', 
        label=f'True {id2label[0]} (n={len(class_0_probs)})', edgecolor='black', linewidth=1
    )
    axes[1].hist(
        class_1_probs, bins=30, alpha=0.7, color='#e74c3c', 
        label=f'True {id2label[1]} (n={len(class_1_probs)})', edgecolor='black', linewidth=1
    )
    axes[1].axvline(
        x=best_threshold, color='k', linestyle='--', linewidth=2.5, 
        label=f'Threshold ({best_threshold:.3f})'
    )
    axes[1].set_xlabel('Prediction Confidence (Probability for Class 1)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
    axes[1].set_title('Confidence Distribution by True Class', fontsize=12, fontweight='bold')
    axes[1].legend(
        loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=3, **legend_style
    )
    axes[1].grid(True, alpha=0.3, axis='y', linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '7_confidence_distribution.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '7_confidence_distribution.pdf'), bbox_inches='tight')
    plt.close()
    
    # 8. F1-RECALL TRADE-OFF CURVE
    fig, ax = plt.subplots(figsize=(8, 7))
    
    scatter = ax.scatter(
        df_thresh['recall'], df_thresh['f1'], 
        c=df_thresh['threshold'], cmap='viridis', 
        s=80, alpha=0.7, edgecolors='black', linewidth=1
    )
    
    best_f1_point = threshold_results['best_f1']
    best_recall_point = threshold_results['best_recall']
    best_balanced_point = threshold_results['best_balanced']
    
    ax.plot(
        best_f1_point['recall'], best_f1_point['f1'], 'r*', markersize=20,
        label='Best F1', markeredgecolor='black', markeredgewidth=1.5
    )
    ax.plot(
        best_recall_point['recall'], best_recall_point['f1'], 'g*', markersize=20,
        label='Best Recall', markeredgecolor='black', markeredgewidth=1.5
    )
    ax.plot(
        best_balanced_point['recall'], best_balanced_point['f1'], 'b*', markersize=20,
        label='Balanced (Selected)', markeredgecolor='black', markeredgewidth=1.5
    )
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Threshold', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Recall (Class 1)', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1 Score (Class 1)', fontsize=12, fontweight='bold')
    ax.set_title('F1-Recall Trade-off Curve', fontsize=13, fontweight='bold', pad=15)
    ax.legend(
        loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=3, **legend_style
    )
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '8_f1_recall_tradeoff.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '8_f1_recall_tradeoff.pdf'), bbox_inches='tight')
    plt.close()
    
    # 9. PRECISION-RECALL TRADE-OFF
    fig, ax = plt.subplots(figsize=(8, 7))
    
    scatter = ax.scatter(
        df_thresh['recall'], df_thresh['precision'], 
        c=df_thresh['threshold'], cmap='plasma', 
        s=80, alpha=0.7, edgecolors='black', linewidth=1
    )
    
    ax.plot(
        best_balanced_point['recall'], best_balanced_point['precision'], 'w*', 
        markersize=20, label='Selected Operating Point',
        markeredgecolor='black', markeredgewidth=2
    )
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Threshold', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Recall (Class 1)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Precision (Class 1)', fontsize=12, fontweight='bold')
    ax.set_title('Precision-Recall Trade-off', fontsize=13, fontweight='bold', pad=15)
    ax.legend(
        loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2, **legend_style
    )
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '9_precision_recall_tradeoff.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '9_precision_recall_tradeoff.pdf'), bbox_inches='tight')
    plt.close()
    
    # 10. ERROR ANALYSIS
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    fp_mask = (test_pred_ids == 1) & (test_labels == 0)
    fp_probs = test_probs[fp_mask]
    
    axes[0].hist(fp_probs, bins=20, alpha=0.7, color='#e74c3c', edgecolor='black', linewidth=1)
    axes[0].axvline(
        x=best_threshold, color='k', linestyle='--', linewidth=2.5,
        label=f'Threshold ({best_threshold:.3f})'
    )
    axes[0].set_xlabel('Predicted Probability (Class 1)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=11, fontweight='bold')
    axes[0].set_title(f'False Positives Distribution (n={len(fp_probs)})', fontsize=12, fontweight='bold')
    axes[0].legend(
        loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=1, **legend_style
    )
    axes[0].grid(True, alpha=0.3, axis='y', linestyle='--')
    
    fn_mask = (test_pred_ids == 0) & (test_labels == 1)
    fn_probs = test_probs[fn_mask]
    
    axes[1].hist(fn_probs, bins=20, alpha=0.7, color='#f39c12', edgecolor='black', linewidth=1)
    axes[1].axvline(
        x=best_threshold, color='k', linestyle='--', linewidth=2.5,
        label=f'Threshold ({best_threshold:.3f})'
    )
    axes[1].set_xlabel('Predicted Probability (Class 1)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Count', fontsize=11, fontweight='bold')
    axes[1].set_title(f'False Negatives Distribution (n={len(fn_probs)})', fontsize=12, fontweight='bold')
    axes[1].legend(
        loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=1, **legend_style
    )
    axes[1].grid(True, alpha=0.3, axis='y', linestyle='--')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '10_error_analysis.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '10_error_analysis.pdf'), bbox_inches='tight')
    plt.close()
    
    # 11. CALIBRATION CURVE
    from sklearn.calibration import calibration_curve
    
    fig, ax = plt.subplots(figsize=(8, 7))
    
    prob_true, prob_pred = calibration_curve(test_labels, test_probs, n_bins=10, strategy='uniform')
    
    ax.plot(prob_pred, prob_true, marker='o', linewidth=2.5, markersize=8, 
            label='Model Calibration', color='#2c3e50')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect Calibration')
    
    ax.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
    ax.set_ylabel('Fraction of Positives', fontsize=12, fontweight='bold')
    ax.set_title('Calibration Curve (Reliability Diagram)', fontsize=13, fontweight='bold', pad=15)
    ax.legend(
        loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=1, **legend_style
    )
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '11_calibration_curve.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '11_calibration_curve.pdf'), bbox_inches='tight')
    plt.close()
    
    # 12. LEARNING CURVES
    if trainer is not None and hasattr(trainer.state, 'log_history'):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        log_history = trainer.state.log_history
        
        train_loss = [x['loss'] for x in log_history if 'loss' in x]
        eval_loss = [x['eval_loss'] for x in log_history if 'eval_loss' in x]
        eval_f1 = [x.get('eval_f1_class1', 0) for x in log_history if 'eval_f1_class1' in x]
        eval_recall = [x.get('eval_recall_class1', 0) for x in log_history if 'eval_recall_class1' in x]
        
        epochs_train = range(1, len(train_loss) + 1)
        epochs_eval = range(1, len(eval_loss) + 1)
        
        axes[0, 0].plot(epochs_train, train_loss, 'o-', linewidth=2, markersize=4, 
                       label='Training Loss', color='#3498db')
        if len(eval_loss) > 0:
            axes[0, 0].plot(epochs_eval, eval_loss, 's-', linewidth=2, markersize=4, 
                           label='Validation Loss', color='#e74c3c')
        axes[0, 0].set_xlabel('Epoch', fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Loss', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
        axes[0, 0].legend(
            loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=2, **legend_style
        )
        axes[0, 0].grid(True, alpha=0.3, linestyle='--')
        
        if len(eval_f1) > 0:
            axes[0, 1].plot(epochs_eval, eval_f1, 'o-', linewidth=2, markersize=6, 
                           label='F1 Score (Class 1)', color='#2ecc71')
            axes[0, 1].set_xlabel('Epoch', fontsize=11, fontweight='bold')
            axes[0, 1].set_ylabel('F1 Score', fontsize=11, fontweight='bold')
            axes[0, 1].set_title('F1 Score Evolution', fontsize=12, fontweight='bold')
            axes[0, 1].legend(
                loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=1, **legend_style
            )
            axes[0, 1].grid(True, alpha=0.3, linestyle='--')
        
        if len(eval_recall) > 0:
            axes[1, 0].plot(epochs_eval, eval_recall, 'o-', linewidth=2, markersize=6, 
                           label='Recall (Class 1)', color='#e74c3c')
            axes[1, 0].set_xlabel('Epoch', fontsize=11, fontweight='bold')
            axes[1, 0].set_ylabel('Recall', fontsize=11, fontweight='bold')
            axes[1, 0].set_title('Recall Evolution', fontsize=12, fontweight='bold')
            axes[1, 0].legend(
                loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=1, **legend_style
            )
            axes[1, 0].grid(True, alpha=0.3, linestyle='--')
        
        if len(eval_f1) > 0 and len(eval_recall) > 0:
            axes[1, 1].plot(epochs_eval, eval_f1, 'o-', linewidth=2, markersize=5, 
                           label='F1 Score', color='#2ecc71')
            axes[1, 1].plot(epochs_eval, eval_recall, 's-', linewidth=2, markersize=5, 
                           label='Recall', color='#e74c3c')
            axes[1, 1].set_xlabel('Epoch', fontsize=11, fontweight='bold')
            axes[1, 1].set_ylabel('Score', fontsize=11, fontweight='bold')
            axes[1, 1].set_title('F1 and Recall Over Training', fontsize=12, fontweight='bold')
            axes[1, 1].legend(
                loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=2, **legend_style
            )
            axes[1, 1].grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(os.path.join(viz_dir, '12_learning_curves.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(viz_dir, '12_learning_curves.pdf'), bbox_inches='tight')
        plt.close()
    
    # 13. CLASS-WISE PERFORMANCE COMPARISON
    fig, ax = plt.subplots(figsize=(10, 6))
    
    class_0_precision = precision_score(test_labels, test_pred_ids, pos_label=0, zero_division=0)
    class_0_recall = recall_score(test_labels, test_pred_ids, pos_label=0, zero_division=0)
    class_0_f1 = f1_score(test_labels, test_pred_ids, pos_label=0, zero_division=0)
    
    class_1_precision = precision_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)
    class_1_recall = recall_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)
    class_1_f1 = f1_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)
    
    x = np.arange(3)
    width = 0.35
    
    class_0_scores = [class_0_precision, class_0_recall, class_0_f1]
    class_1_scores = [class_1_precision, class_1_recall, class_1_f1]
    
    bars1 = ax.bar(
        x - width/2, class_0_scores, width, label=f'Class {id2label[0]}', 
        color='#3498db', edgecolor='black', linewidth=1.2
    )
    bars2 = ax.bar(
        x + width/2, class_1_scores, width, label=f'Class {id2label[1]}', 
        color='#e74c3c', edgecolor='black', linewidth=1.2
    )
    
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Class-wise Performance Comparison', fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(['Precision', 'Recall', 'F1 Score'], fontsize=11)
    ax.legend(
        loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=2, **legend_style
    )
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.3f}', ha='center', va='bottom',
                fontsize=9, fontweight='bold'
            )
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '13_classwise_performance.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '13_classwise_performance.pdf'), bbox_inches='tight')
    plt.close()
    
    # 14. CUMULATIVE GAIN CHART
    fig, ax = plt.subplots(figsize=(8, 7))
    
    sorted_indices = np.argsort(test_probs)[::-1]
    sorted_labels = test_labels[sorted_indices]
    
    total_positives = sorted_labels.sum()
    cumulative_positives = np.cumsum(sorted_labels)
    cumulative_percentage = np.arange(1, len(sorted_labels) + 1) / len(sorted_labels) * 100
    gain = cumulative_positives / total_positives * 100
    
    perfect_gain = np.minimum(
        cumulative_percentage / (total_positives / len(sorted_labels) * 100) * 100, 100
    )
    
    random_gain = cumulative_percentage
    
    ax.plot(cumulative_percentage, gain, linewidth=2.5, label='Model', color='#2c3e50')
    ax.plot(cumulative_percentage, perfect_gain, '--', linewidth=2, label='Perfect Model', color='#2ecc71')
    ax.plot(cumulative_percentage, random_gain, '--', linewidth=2, label='Random Model', color='#e74c3c')
    
    ax.set_xlabel('Percentage of Dataset', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Positive Class Captured', fontsize=12, fontweight='bold')
    ax.set_title('Cumulative Gain Chart', fontsize=13, fontweight='bold', pad=15)
    ax.legend(
        loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=3, **legend_style
    )
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([0, 100])
    ax.set_ylim([0, 100])
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '14_cumulative_gain.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '14_cumulative_gain.pdf'), bbox_inches='tight')
    plt.close()
    
    # 15. LIFT CHART
    fig, ax = plt.subplots(figsize=(8, 7))
    
    baseline_rate = total_positives / len(sorted_labels)
    lift = gain / random_gain
    lift[0] = lift[1]
    
    ax.plot(cumulative_percentage, lift, linewidth=2.5, label='Model Lift', color='#8e44ad')
    ax.axhline(y=1, color='k', linestyle='--', linewidth=1.5, label='Baseline (Random)')
    
    ax.set_xlabel('Percentage of Dataset', fontsize=12, fontweight='bold')
    ax.set_ylabel('Lift', fontsize=12, fontweight='bold')
    ax.set_title('Lift Chart', fontsize=13, fontweight='bold', pad=15)
    ax.legend(
        loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2, **legend_style
    )
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([0, 100])
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '15_lift_chart.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '15_lift_chart.pdf'), bbox_inches='tight')
    plt.close()
    
    # 16. SCORE DISTRIBUTION BY CLASS (KDE Plot)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    from scipy.stats import gaussian_kde
    
    if len(class_0_probs) > 1:
        kde_0 = gaussian_kde(class_0_probs)
        x_range = np.linspace(0, 1, 200)
        ax.plot(
            x_range, kde_0(x_range), linewidth=2.5, 
            label=f'Class {id2label[0]} (n={len(class_0_probs)})', color='#3498db'
        )
        ax.fill_between(x_range, kde_0(x_range), alpha=0.3, color='#3498db')
    
    if len(class_1_probs) > 1:
        kde_1 = gaussian_kde(class_1_probs)
        x_range = np.linspace(0, 1, 200)
        ax.plot(
            x_range, kde_1(x_range), linewidth=2.5, 
            label=f'Class {id2label[1]} (n={len(class_1_probs)})', color='#e74c3c'
        )
        ax.fill_between(x_range, kde_1(x_range), alpha=0.3, color='#e74c3c')
    
    ax.axvline(
        x=best_threshold, color='k', linestyle='--', linewidth=2.5, 
        label=f'Decision Threshold ({best_threshold:.3f})'
    )
    
    ax.set_xlabel('Predicted Probability (Class 1)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title('Probability Distribution by True Class (KDE)', fontsize=13, fontweight='bold', pad=15)
    ax.legend(
        loc='upper center', bbox_to_anchor=(0.5, 1.16), ncol=3, **legend_style
    )
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([0, 1])
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, '16_score_distribution_kde.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(viz_dir, '16_score_distribution_kde.pdf'), bbox_inches='tight')
    plt.close()
    
    logger.info(f"\n✓ All 16 publication-quality visualizations saved to: {viz_dir}")
    logger.info("  - Saved as both PNG (300 DPI) and PDF formats")
    logger.info("  - Legends moved outside or above plots to avoid overlap")
    
    # (summary file creation part can stay exactly as you had it below this)


def main():
    # ============ IMPROVED CONFIGURATION ============
    # MODEL_CHECKPOINT = "out_marbv2"
    MODEL_CHECKPOINT = "aubmindlab/bert-base-arabertv2"
    CSV_FILE = "Dataset_clean.csv"
    TEXT_COLUMN = "text"
    LABEL_COLUMN = "label"
    OUTPUT_DIR = "out_marbv2_improved"
    
    MAX_LENGTH = 256
    BATCH_SIZE = 8
    EVAL_BATCH_SIZE = 32
    GRAD_ACCUM = 4
    LEARNING_RATE = 3e-6
    NUM_EPOCHS = 8
    WEIGHT_DECAY = 0.01
    LABEL_SMOOTHING = 0.0
    WARMUP_RATIO = 0.15
    
    MINORITY_WEIGHT = 5.0
    USE_FOCAL_LOSS = True
    FOCAL_GAMMA = 2.0
    REMOVE_OUTLIERS = True
    
    SEED = 42
    # ================================================
    
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    logger.info("="*80)
    logger.info("IMPROVED FINE-TUNING FOR IMBALANCED DATA")
    logger.info("="*80)
    logger.info(f"Model: {MODEL_CHECKPOINT}")
    logger.info(f"Minority weight: {MINORITY_WEIGHT}x")
    logger.info(f"Focal loss: {USE_FOCAL_LOSS}")
    logger.info(f"Remove outliers: {REMOVE_OUTLIERS}")
    
    # Load data
    logger.info(f"\nLoading: {CSV_FILE}")
    df = pd.read_csv(CSV_FILE)
    logger.info(f"Initial samples: {len(df)}")
    
    # Clean data
    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN])
    df = df.drop_duplicates(subset=[TEXT_COLUMN])
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).str.strip()
    df = df[df[TEXT_COLUMN].str.len() >= 3]
    
    # Detect and remove outliers
    if REMOVE_OUTLIERS:
        logger.info("\nDetecting potential mislabeled examples...")
        outlier_indices = detect_outliers(df, TEXT_COLUMN, LABEL_COLUMN)
        
        if len(outlier_indices) > 0:
            logger.info(f"Found {len(outlier_indices)} suspicious Class 0 examples")
            logger.info(f"Removing {min(len(outlier_indices), 500)} most suspicious...")
            
            df = df.drop(outlier_indices[:500])
            logger.info(f"Samples after cleaning: {len(df)}")
    
    # Check class distribution
    class_dist = df[LABEL_COLUMN].value_counts()
    logger.info(f"\nClass distribution:")
    for label, count in class_dist.items():
        logger.info(f"  Class {label}: {count} ({count/len(df)*100:.1f}%)")
    
    # Map labels
    unique_labels = sorted(df[LABEL_COLUMN].unique())
    if len(unique_labels) != 2:
        raise ValueError(f"Expected 2 classes, got {len(unique_labels)}")
    
    label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
    id2label = {i: str(lbl) for lbl, i in label2id.items()}
    df["Label_id"] = df[LABEL_COLUMN].map(label2id)
    df["input_text"] = df[TEXT_COLUMN]
    
    # Split data
    from sklearn.model_selection import train_test_split
    
    train_df, temp_df = train_test_split(
        df[["input_text", "Label_id"]], 
        test_size=0.3,
        random_state=SEED,
        stratify=df["Label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=SEED,
        stratify=temp_df["Label_id"]
    )
    
    logger.info(f"\nData split:")
    logger.info(f"  Train: {len(train_df)}")
    logger.info(f"  Val:   {len(val_df)}")
    logger.info(f"  Test:  {len(test_df)}")
    
    # Calculate class weights
    train_labels = train_df["Label_id"].values
    class_weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=train_labels)
    
    logger.info(f"\nClass weights (from train):")
    logger.info(f"  Class 0: {class_weights[0]:.4f}")
    logger.info(f"  Class 1: {class_weights[1]:.4f}")
    logger.info(f"  Ratio: {class_weights[1]/class_weights[0]:.2f}x")
    
    # Create sampler weights
    sampler_weights = np.where(train_labels == 1, MINORITY_WEIGHT, 1.0).astype(np.float32)
    logger.info(f"Sampler: Class 1 will be sampled {MINORITY_WEIGHT}x more")
    
    # Load model and tokenizer
    logger.info(f"\nLoading model from {MODEL_CHECKPOINT}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=2,
        id2label=id2label,
        label2id={v: k for k, v in id2label.items()},
    )
    
    # Create datasets
    train_ds = TextDataset(train_df, tokenizer, MAX_LENGTH)
    val_ds = TextDataset(val_df, tokenizer, MAX_LENGTH)
    test_ds = TextDataset(test_df, tokenizer, MAX_LENGTH)
    
    data_collator = DataCollatorWithPadding(tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="recall_class1",
        greater_is_better=True,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        label_smoothing_factor=LABEL_SMOOTHING,
        save_total_limit=3,
        report_to="none",
        seed=SEED,
    )
    
    # Create trainer
    trainer = ImbalancedTrainer(
        class_weights=class_weights,
        sampler_weights=sampler_weights,
        focal_loss=USE_FOCAL_LOSS,
        focal_gamma=FOCAL_GAMMA,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    
    logger.info("\n" + "="*80)
    logger.info("STARTING TRAINING...")
    logger.info("="*80 + "\n")
    
    # Train
    trainer.train()
    
    # Multi-threshold evaluation on validation set
    logger.info("\n" + "="*80)
    logger.info("FINDING OPTIMAL THRESHOLDS")
    logger.info("="*80)
    
    val_preds = trainer.predict(val_ds)
    val_logits = val_preds.predictions
    val_labels = val_preds.label_ids
    val_probs_pos = torch.softmax(torch.tensor(val_logits), dim=1).numpy()[:, 1]
    
    threshold_results = evaluate_multiple_thresholds(val_labels, val_probs_pos)
    
    logger.info("\nBest thresholds for different objectives:")
    logger.info(f"\n1. BEST F1:")
    logger.info(f"   Threshold: {threshold_results['best_f1']['threshold']:.4f}")
    logger.info(f"   F1: {threshold_results['best_f1']['f1']:.4f}")
    logger.info(f"   Recall: {threshold_results['best_f1']['recall']:.4f}")
    logger.info(f"   Precision: {threshold_results['best_f1']['precision']:.4f}")
    
    logger.info(f"\n2. BEST RECALL (catches more Class 1):")
    logger.info(f"   Threshold: {threshold_results['best_recall']['threshold']:.4f}")
    logger.info(f"   F1: {threshold_results['best_recall']['f1']:.4f}")
    logger.info(f"   Recall: {threshold_results['best_recall']['recall']:.4f}")
    logger.info(f"   Precision: {threshold_results['best_recall']['precision']:.4f}")
    
    logger.info(f"\n3. BALANCED (F1 × Recall):")
    logger.info(f"   Threshold: {threshold_results['best_balanced']['threshold']:.4f}")
    logger.info(f"   F1: {threshold_results['best_balanced']['f1']:.4f}")
    logger.info(f"   Recall: {threshold_results['best_balanced']['recall']:.4f}")
    logger.info(f"   Precision: {threshold_results['best_balanced']['precision']:.4f}")
    
    # Use balanced threshold
    best_threshold = threshold_results['best_balanced']['threshold']
    
    # Test set evaluation
    logger.info("\n" + "="*80)
    logger.info(f"TEST SET EVALUATION (threshold={best_threshold:.4f})")
    logger.info("="*80)
    
    test_preds = trainer.predict(test_ds)
    test_logits = test_preds.predictions
    test_labels = test_preds.label_ids
    test_probs_pos = torch.softmax(torch.tensor(test_logits), dim=1).numpy()[:, 1]
    test_pred_ids = (test_probs_pos >= best_threshold).astype(int)
    
    # Classification report
    report = classification_report(
        test_labels, test_pred_ids,
        target_names=[id2label[0], id2label[1]],
        digits=4
    )
    logger.info(f"\n{report}")
    
    # Confusion matrix
    cm = confusion_matrix(test_labels, test_pred_ids)
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"        pred_0  pred_1")
    logger.info(f"true_0  {cm[0][0]:6d}  {cm[0][1]:6d}")
    logger.info(f"true_1  {cm[1][0]:6d}  {cm[1][1]:6d}")
    
    class_1_recall = cm[1][1] / cm[1].sum() if cm[1].sum() > 0 else 0
    class_1_precision = cm[1][1] / (cm[0][1] + cm[1][1]) if (cm[0][1] + cm[1][1]) > 0 else 0
    
    logger.info(f"\nClass 1 Performance:")
    logger.info(f"  Recall: {class_1_recall:.4f}")
    logger.info(f"  Precision: {class_1_precision:.4f}")
    
    # CREATE ALL VISUALIZATIONS
    logger.info("\n" + "="*80)
    logger.info("GENERATING VISUALIZATIONS FOR STAKEHOLDERS")
    logger.info("="*80)
    
    create_publication_visualization_report(
    output_dir=OUTPUT_DIR,
    train_df=train_df,
    val_df=val_df,
    test_df=test_df,
    val_labels=val_labels,
    val_probs=val_probs_pos,
    test_labels=test_labels,
    test_probs=test_probs_pos,
    test_pred_ids=test_pred_ids,
    threshold_results=threshold_results,
    best_threshold=best_threshold,
    id2label=id2label,
    trainer=trainer,  # NEW: Pass trainer for learning curves
    test_ds=test_ds    # NEW: Pass test dataset
)
    # Save model and results
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    with open(os.path.join(OUTPUT_DIR, "thresholds.json"), "w") as f:
        json.dump({
            'best_f1_threshold': float(threshold_results['best_f1']['threshold']),
            'best_recall_threshold': float(threshold_results['best_recall']['threshold']),
            'recommended_threshold': float(best_threshold),
        }, f, indent=2)
    
    threshold_results['all_results'].to_csv(
        os.path.join(OUTPUT_DIR, "threshold_analysis.csv"),
        index=False
    )
    
    # Save summary report
    summary_report = {
        'model': MODEL_CHECKPOINT,
        'training_config': {
            'epochs': NUM_EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'minority_weight': MINORITY_WEIGHT,
            'focal_loss': USE_FOCAL_LOSS,
        },
        'data_stats': {
            'total_samples': len(df),
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'test_samples': len(test_df),
            'class_0_count': int(class_dist[unique_labels[0]]),
            'class_1_count': int(class_dist[unique_labels[1]]),
        },
        'test_results': {
            'threshold': float(best_threshold),
            'accuracy': float(accuracy_score(test_labels, test_pred_ids)),
            'precision_class1': float(precision_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)),
            'recall_class1': float(recall_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)),
            'f1_class1': float(f1_score(test_labels, test_pred_ids, pos_label=1, zero_division=0)),
            'f1_macro': float(f1_score(test_labels, test_pred_ids, average='macro', zero_division=0)),
            'auc_roc': float(roc_auc_score(test_labels, test_probs_pos)),
        },
        'confusion_matrix': {
            'true_negative': int(cm[0][0]),
            'false_positive': int(cm[0][1]),
            'false_negative': int(cm[1][0]),
            'true_positive': int(cm[1][1]),
        }
    }
    
    with open(os.path.join(OUTPUT_DIR, "summary_report.json"), "w") as f:
        json.dump(summary_report, f, indent=2)
    
    logger.info("\n" + "="*80)
    logger.info("✓ TRAINING COMPLETE")
    logger.info(f"Model saved to: {OUTPUT_DIR}")
    logger.info(f"Recommended threshold: {best_threshold:.4f}")
    logger.info(f"Summary report: {OUTPUT_DIR}/summary_report.json")
    logger.info(f"Visualizations: {OUTPUT_DIR}/visualizations/")
    logger.info("="*80 + "\n")
    
    logger.info("\n📊 STAKEHOLDER PRESENTATION PACKAGE READY:")
    logger.info("   1. Class Distribution Charts")
    logger.info("   2. Confusion Matrix")
    logger.info("   3. ROC Curve")
    logger.info("   4. Precision-Recall Curve")
    logger.info("   5. Threshold Analysis")
    logger.info("   6. Performance Metrics Summary")
    logger.info("   7. Confidence Distribution")


if __name__ == "__main__":
    main()
