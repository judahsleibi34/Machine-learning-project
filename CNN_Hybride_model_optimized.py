import pandas as pd
import numpy as np
import re
import os
import gc
import time
import pickle
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import OneCycleLR

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import resample

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

warnings.filterwarnings('ignore')

os.makedirs('cnn_plots_optimized_optimized',  exist_ok=True)
os.makedirs('cnn_models_optimized_optimized', exist_ok=True)

sns.set_style("whitegrid")

# ─── Fixed hyperparameters ────────────────────────────────────────────────────
FREQ_THRESHOLD = 1000
RANDOM_STATE   = 42
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_WORD_LEN   = 20
MAX_VOCAB_WORD = 50000

# Optuna settings
N_TRIALS       = 30          # number of Optuna trials
TUNE_EPOCHS    = 10          # epochs per trial (keep small for speed)
FINAL_EPOCHS   = 30          # epochs for final training with best params
PATIENCE       = 5


# ─── Text utilities ───────────────────────────────────────────────────────────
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


# ─── Data loading ─────────────────────────────────────────────────────────────
def load_data():
    CHUNK_SIZE   = 100_000
    chunk_files  = []
    skipped_rows = 0
    temp_dir     = 'temp_cnn_chunks'
    os.makedirs(temp_dir, exist_ok=True)

    print("\nLoading dataset in chunks...")
    t0 = time.time()

    for i, chunk in enumerate(pd.read_csv('combined_dataset_shuffled.csv', chunksize=CHUNK_SIZE)):
        chunk['processed_text'] = chunk['text'].apply(preprocess_arabic_text)
        word_data = []
        for text, a, e, z in zip(chunk['processed_text'],
                                  chunk['is_arabic'], chunk['is_english'], chunk['is_arabizi']):
            flags = [a, e, z]
            if sum(flags) != 1:
                skipped_rows += 1
                continue
            label = int(np.argmax(flags))
            for word in tokenize_text(text):
                word_data.append((word, label))

        chunk_df   = pd.DataFrame(word_data, columns=['word', 'label'])
        chunk_file = f'{temp_dir}/chunk_{i}.parquet'
        chunk_df.to_parquet(chunk_file, index=False)
        chunk_files.append(chunk_file)
        del chunk_df, word_data, chunk

    print(f"  Chunks: {len(chunk_files)}  |  Skipped: {skipped_rows:,}")

    word_df = pd.concat([pd.read_parquet(f) for f in chunk_files]).reset_index(drop=True)
    for f in chunk_files:
        os.remove(f)
    os.rmdir(temp_dir)

    print(f"  Tokens before capping: {len(word_df):,}")
    word_df = (
        word_df
        .groupby(['word', 'label'], sort=False)
        .head(FREQ_THRESHOLD)
        .reset_index(drop=True)
    )
    print(f"  After freq capping:    {len(word_df):,}")

    arabic_words  = word_df[word_df['label'] == 0]
    english_words = word_df[word_df['label'] == 1]
    arabizi_words = word_df[word_df['label'] == 2]
    target_size   = len(arabizi_words)

    arabic_bal  = resample(arabic_words,  n_samples=target_size, replace=True,  random_state=RANDOM_STATE)
    english_bal = resample(english_words, n_samples=target_size, replace=False, random_state=RANDOM_STATE)
    word_df = pd.concat([arabic_bal, english_bal, arabizi_words])
    word_df = word_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"  After balancing:       {len(word_df):,}  ({target_size:,}/class)")
    print(f"  Load time: {time.time()-t0:.1f}s")
    gc.collect()
    return word_df


# ─── Vocabulary ───────────────────────────────────────────────────────────────
class Vocab:
    PAD = 0
    UNK = 1

    def __init__(self):
        self.char2idx = {'<PAD>': 0, '<UNK>': 1}
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}

    def build(self, words, max_vocab_word=MAX_VOCAB_WORD):
        from collections import Counter
        char_counts = Counter(ch for w in words for ch in w)
        for ch in sorted(char_counts, key=char_counts.get, reverse=True):
            if ch not in self.char2idx:
                self.char2idx[ch] = len(self.char2idx)
        word_counts = Counter(words)
        for w, _ in word_counts.most_common(max_vocab_word):
            if w not in self.word2idx:
                self.word2idx[w] = len(self.word2idx)
        print(f"  Char vocab: {len(self.char2idx):,}  |  Word vocab: {len(self.word2idx):,}")

    def encode_char(self, word, max_len=MAX_WORD_LEN):
        ids = [self.char2idx.get(ch, self.UNK) for ch in word[:max_len]]
        ids += [self.PAD] * (max_len - len(ids))
        return ids

    def encode_word(self, word):
        return self.word2idx.get(word, self.UNK)


# ─── Dataset ──────────────────────────────────────────────────────────────────
class WordDataset(Dataset):
    def __init__(self, words, labels, vocab):
        self.char_ids = torch.tensor([vocab.encode_char(w) for w in words], dtype=torch.long)
        self.word_ids = torch.tensor([vocab.encode_word(w) for w in words], dtype=torch.long)
        self.labels   = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.char_ids[idx], self.word_ids[idx], self.labels[idx]


# ─── Model ────────────────────────────────────────────────────────────────────
class HybridCNN(nn.Module):
    """
    Hyperparameters now passed at construction so Optuna can vary them.
    """
    # def __init__(self,
    #              char_vocab_size,
    #              word_vocab_size,
    #              embed_dim_char=32,
    #              embed_dim_word=64,
    #              num_filters=256,
    #              char_kernels=(2, 3, 4, 5),
    #              word_kernels=(1, 2, 3),
    #              dropout=0.4,
    #              fc_hidden=512,
    #              num_classes=3):
    #     super().__init__()
    
    
    def __init__(self,
             char_vocab_size,
             word_vocab_size,
             embed_dim_char=64,       # was 32  ✓
             embed_dim_word=32,       # was 64  ✓
             num_filters=512,         # was 256 ✓
             char_kernels=(2,3,4,5),  # medium  ✓ (unchanged)
             word_kernels=(1,2,3),    # medium  ✓ (unchanged)
             dropout=0.2,             # was 0.4 ✓
             fc_hidden=512,           # unchanged ✓
             num_classes=3):
        super().__init__()

        self.char_embed = nn.Embedding(char_vocab_size, embed_dim_char, padding_idx=0)
        self.word_embed = nn.Embedding(word_vocab_size, embed_dim_word, padding_idx=0)

        self.char_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embed_dim_char, num_filters, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(num_filters),
                nn.GELU(),
            )
            for k in char_kernels
        ])

        self.word_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embed_dim_word, num_filters, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(num_filters),
                nn.GELU(),
            )
            for k in word_kernels
        ])

        total_filters = num_filters * (len(char_kernels) + len(word_kernels))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_filters, fc_hidden),
            nn.BatchNorm1d(fc_hidden),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(fc_hidden, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.zeros_(m.weight[0])

    def forward(self, char_ids, word_ids):
        char_emb = self.char_embed(char_ids).permute(0, 2, 1)
        char_out = [F.adaptive_max_pool1d(conv(char_emb), 1).squeeze(-1) for conv in self.char_convs]

        word_emb = self.word_embed(word_ids.unsqueeze(-1)).permute(0, 2, 1)
        word_out = [F.adaptive_max_pool1d(conv(word_emb), 1).squeeze(-1) for conv in self.word_convs]

        combined = torch.cat(char_out + word_out, dim=1)
        return self.classifier(combined)


# ─── Training helpers ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for char_ids, word_ids, labels in loader:
        char_ids = char_ids.to(DEVICE)
        word_ids = word_ids.to(DEVICE)
        labels   = labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(char_ids, word_ids)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * labels.size(0)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    for char_ids, word_ids, labels in loader:
        char_ids = char_ids.to(DEVICE)
        word_ids = word_ids.to(DEVICE)
        labels   = labels.to(DEVICE)
        logits   = model(char_ids, word_ids)
        loss     = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        preds       = logits.argmax(1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


# ─── Optuna objective ─────────────────────────────────────────────────────────
def build_objective(train_loader, val_loader, vocab):
    """
    Returns an objective function closed over the data loaders and vocab.
    Optuna will call objective(trial) N_TRIALS times.
    """
    def objective(trial):
        # ── Suggest hyperparameters ──────────────────────────────────────────
        embed_dim_char = trial.suggest_categorical('embed_dim_char', [16, 32, 64])
        embed_dim_word = trial.suggest_categorical('embed_dim_word', [32, 64, 128])
        num_filters    = trial.suggest_categorical('num_filters',    [128, 256, 512])
        fc_hidden      = trial.suggest_categorical('fc_hidden',      [256, 512, 1024])
        dropout        = trial.suggest_float('dropout',  0.2, 0.6, step=0.1)
        lr             = trial.suggest_float('lr',       1e-4, 1e-2, log=True)
        weight_decay   = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
        batch_size     = trial.suggest_categorical('batch_size', [1024, 2048, 4096])
        label_smooth   = trial.suggest_float('label_smoothing', 0.0, 0.2, step=0.05)

        # Kernel sets encoded as choice index
        char_kernel_options = {
            'small':  [2, 3, 4],
            'medium': [2, 3, 4, 5],
            'large':  [3, 4, 5, 6],
        }
        word_kernel_options = {
            'small':  [1, 2],
            'medium': [1, 2, 3],
            'large':  [2, 3, 4],
        }
        char_kernels = char_kernel_options[trial.suggest_categorical('char_kernels', list(char_kernel_options))]
        word_kernels = word_kernel_options[trial.suggest_categorical('word_kernels', list(word_kernel_options))]

        # ── Build model ──────────────────────────────────────────────────────
        model = HybridCNN(
            char_vocab_size=len(vocab.char2idx),
            word_vocab_size=len(vocab.word2idx),
            embed_dim_char=embed_dim_char,
            embed_dim_word=embed_dim_word,
            num_filters=num_filters,
            char_kernels=char_kernels,
            word_kernels=word_kernels,
            dropout=dropout,
            fc_hidden=fc_hidden,
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss(label_smoothing=label_smooth)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        # Re-create loaders with trial batch size
        train_ds = train_loader.dataset
        val_ds   = val_loader.dataset
        t_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
        v_loader = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        scheduler = OneCycleLR(
            optimizer,
            max_lr=lr,
            steps_per_epoch=len(t_loader),
            epochs=TUNE_EPOCHS,
            pct_start=0.1,
            anneal_strategy='cos',
        )

        best_val_acc = 0.0
        for epoch in range(1, TUNE_EPOCHS + 1):
            train_epoch(model, t_loader, optimizer, scheduler, criterion)
            _, val_acc, _, _ = eval_epoch(model, v_loader, criterion)
            best_val_acc = max(best_val_acc, val_acc)

            # Optuna pruning: report intermediate value and maybe prune
            trial.report(val_acc, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        del model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        return best_val_acc

    return objective


# ─── Plotting helpers ─────────────────────────────────────────────────────────
def plot_training(history):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history['train_loss'], color='#FF6B6B', linewidth=2, label='Train')
    axes[0].plot(epochs, history['val_loss'],   color='#4ECDC4', linewidth=2, label='Val')
    axes[0].axvline(x=history['best_epoch'], color='gray', linestyle='--', alpha=0.7,
                    label=f"Best: {history['best_epoch']}")
    axes[0].set_title('Loss', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Cross-Entropy Loss')
    axes[0].legend()

    axes[1].plot(epochs, history['train_acc'], color='#FF6B6B', linewidth=2, label='Train')
    axes[1].plot(epochs, history['val_acc'],   color='#4ECDC4', linewidth=2, label='Val')
    axes[1].axvline(x=history['best_epoch'], color='gray', linestyle='--', alpha=0.7,
                    label=f"Best: {history['best_epoch']}")
    axes[1].set_title('Accuracy', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('cnn_plots_optimized/training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion(cm):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Arabic', 'English', 'Arabizi'],
                yticklabels=['Arabic', 'English', 'Arabizi'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix (CNN)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    for i in range(3):
        for j in range(3):
            pct = cm[i, j] / cm[i].sum() * 100
            plt.text(j + 0.5, i + 0.7, f'({pct:.1f}%)',
                     ha='center', va='center', fontsize=10, color='gray')
    plt.tight_layout()
    plt.savefig('cnn_plots_optimized/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_optuna_results(study):
    """Save Optuna visualizations."""
    try:
        import optuna.visualization.matplotlib as optvis

        fig = optvis.plot_optimization_history(study)
        fig.figure.savefig('cnn_plots_optimized/optuna_history.png', dpi=150, bbox_inches='tight')
        plt.close()

        fig = optvis.plot_param_importances(study)
        fig.figure.savefig('cnn_plots_optimized/optuna_importances.png', dpi=150, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"  (Optuna plots skipped: {e})")


# ─── Inference helper ─────────────────────────────────────────────────────────
def predict_word(word, model, vocab):
    model.eval()
    char_ids = torch.tensor([vocab.encode_char(word)], dtype=torch.long).to(DEVICE)
    word_ids = torch.tensor([vocab.encode_word(word)], dtype=torch.long).to(DEVICE)
    with torch.no_grad():
        logits = model(char_ids, word_ids)
        probs  = F.softmax(logits, dim=1)[0]
    return int(probs.argmax()), float(probs.max())


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    print("=" * 60)
    print("HYBRID CNN + OPTUNA TUNING  (PyTorch)")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # 1. Load & split data
    word_df = load_data()

    print("\nBuilding vocabulary...")
    vocab = Vocab()
    vocab.build(word_df['word'].tolist())

    X = word_df['word'].values
    y = word_df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=RANDOM_STATE, stratify=y_train
    )
    print(f"Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")

    print("\nBuilding datasets...")
    t0 = time.time()
    train_ds = WordDataset(X_train, y_train, vocab)
    val_ds   = WordDataset(X_val,   y_val,   vocab)
    test_ds  = WordDataset(X_test,  y_test,  vocab)
    print(f"  Dataset build time: {time.time()-t0:.1f}s")

    # Default loaders (batch size may be overridden per trial inside objective)
    train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=2048, shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=2048, shuffle=False, num_workers=0, pin_memory=True)

    # ── 2. Optuna search ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"OPTUNA HYPERPARAMETER SEARCH  ({N_TRIALS} trials × {TUNE_EPOCHS} epochs)")
    print(f"{'='*60}")

    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=RANDOM_STATE),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3),
        study_name='hybrid_cnn_tuning',
    )

    objective = build_objective(train_loader, val_loader, vocab)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    print(f"\nBest trial:  #{study.best_trial.number}")
    print(f"Best val acc: {study.best_value:.4f}")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    # Save Optuna plots
    plot_optuna_results(study)

    # ── 3. Final training with best params ────────────────────────────────────
    bp = study.best_params

    char_kernel_options = {
        'small':  [2, 3, 4],
        'medium': [2, 3, 4, 5],
        'large':  [3, 4, 5, 6],
    }
    word_kernel_options = {
        'small':  [1, 2],
        'medium': [1, 2, 3],
        'large':  [2, 3, 4],
    }

    best_char_kernels = char_kernel_options[bp['char_kernels']]
    best_word_kernels = word_kernel_options[bp['word_kernels']]
    best_batch_size   = bp['batch_size']

    print(f"\n{'='*60}")
    print(f"FINAL TRAINING  ({FINAL_EPOCHS} epochs, best params)")
    print(f"{'='*60}")

    model = HybridCNN(
        char_vocab_size=len(vocab.char2idx),
        word_vocab_size=len(vocab.word2idx),
        embed_dim_char=bp['embed_dim_char'],
        embed_dim_word=bp['embed_dim_word'],
        num_filters=bp['num_filters'],
        char_kernels=best_char_kernels,
        word_kernels=best_word_kernels,
        dropout=bp['dropout'],
        fc_hidden=bp['fc_hidden'],
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    final_train_loader = DataLoader(train_ds, batch_size=best_batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    final_val_loader   = DataLoader(val_ds,   batch_size=best_batch_size, shuffle=False, num_workers=0, pin_memory=True)
    final_test_loader  = DataLoader(test_ds,  batch_size=best_batch_size, shuffle=False, num_workers=0, pin_memory=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=bp['label_smoothing'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=bp['lr'], weight_decay=bp['weight_decay'])
    scheduler = OneCycleLR(
        optimizer,
        max_lr=bp['lr'],
        steps_per_epoch=len(final_train_loader),
        epochs=FINAL_EPOCHS,
        pct_start=0.1,
        anneal_strategy='cos',
    )

    history = {
        'train_loss': [], 'val_loss':  [],
        'train_acc':  [], 'val_acc':   [],
        'best_epoch': 1,
    }

    best_val_acc = 0.0
    no_improve   = 0
    start_train  = time.time()

    print("-" * 60)
    for epoch in range(1, FINAL_EPOCHS + 1):
        t_ep = time.time()
        train_loss, train_acc   = train_epoch(model, final_train_loader, optimizer, scheduler, criterion)
        val_loss, val_acc, _, _ = eval_epoch(model, final_val_loader, criterion)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc          = val_acc
            history['best_epoch'] = epoch
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'best_params':      bp,
                'val_acc':          val_acc,
                'val_loss':         val_loss,
            }, 'cnn_models_optimized_optimized/best_model.pt')
            no_improve = 0
        else:
            no_improve += 1

        marker = " ✓" if improved else ""
        print(f"Epoch {epoch:>2}/{FINAL_EPOCHS} | "
              f"Train loss: {train_loss:.4f} acc: {train_acc:.4f} | "
              f"Val loss: {val_loss:.4f} acc: {val_acc:.4f} | "
              f"{time.time()-t_ep:.1f}s{marker}")

        if no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    training_time = time.time() - start_train
    print(f"\nTraining time: {training_time:.1f}s ({training_time/60:.2f} min)")
    print(f"Best val accuracy: {best_val_acc:.4f} at epoch {history['best_epoch']}")

    # ── 4. Evaluate on test set ───────────────────────────────────────────────
    print("\nLoading best model for evaluation...")
    checkpoint = torch.load('cnn_models_optimized/best_model.pt', map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])

    _, test_acc, y_pred, y_true = eval_epoch(model, final_test_loader, criterion)

    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE")
    print("=" * 60)
    print(f"Test Accuracy: {test_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Arabic', 'English', 'Arabizi']))

    cm = confusion_matrix(y_true, y_pred)
    plot_training(history)
    plot_confusion(cm)

    per_class_acc = [cm[i, i] / cm[i].sum() for i in range(3)]
    plt.figure(figsize=(8, 5))
    sns.barplot(x=['Arabic', 'English', 'Arabizi'], y=per_class_acc,
                palette=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    plt.title('Per-Class Accuracy', fontweight='bold')
    plt.ylabel('Accuracy')
    for i, v in enumerate(per_class_acc):
        plt.text(i, v + 0.005, f'{v:.3f}', ha='center')
    plt.tight_layout()
    plt.savefig('cnn_plots_optimized/per_class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.close()

    with open('cnn_models_optimized/vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f)

    # Save best hyperparameters for reference
    with open('cnn_models_optimized/best_params.pkl', 'wb') as f:
        pickle.dump(bp, f)

    print("\nModel, vocab, and best params saved to cnn_models_optimized/")

    # ── 5. Quick inference demo ───────────────────────────────────────────────
    test_sentences = [
        "Hello how are you today",
        "مرحبا كيف حالك اليوم",
        "ya3ni ana mesh fahm 7aga",
        "hii dady kefo how are you",
        "أهلا وسهلا في منزلكم",
        "good morning everyone",
        "ana ba2es mesh fahem",
    ]

    language_map = {0: 'Arabic', 1: 'English', 2: 'Arabizi'}

    print("\nTesting model:")
    print("-" * 80)
    for sentence in test_sentences:
        print(f"\nSentence: '{sentence}'")
        words = tokenize_text(preprocess_arabic_text(sentence))
        for idx, word in enumerate(words):
            pred_class, confidence = predict_word(word, model, vocab)
            print(f"{idx:>2} | {word:<15} → {language_map[pred_class]:<8} (Conf: {confidence:.3f})")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)