"""
INCREMENTAL TRANSFORMER TRAINER - OPTION A (FIXED VAL + STREAMING TRAIN)
========================================================================
Changes from previous version:
1. One-time preprocessing: saves val.csv (200K) and train.csv (rest)
2. Fixed validation set across ALL batches → metrics are now comparable
3. Train data streamed in 500K chunks from disk → low RAM
4. LR bug fixed: batch_step resets per batch, global_step for logging only
5. Vocab built with set.update() loop → no massive RAM string join
6. Eval uses autocast for speed and consistency
7. Only clip_grad_norm_ (removed duplicate clip_grad_value_)
8. EVAL_SAMPLE_SIZE=500 for stable metrics
9. Accurate LR logging (returned from train_epoch)
10. progress clamped to [0.0, 1.0] in get_lr
"""

import math
import random
from pathlib import Path
from typing import Dict
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

set_seed(42)

# ============================================================================
# TEXT NORMALIZATION
# ============================================================================
def normalize_arabic(text: str) -> str:
    if not text or pd.isna(text):
        return ""
    text = str(text)
    text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
    text = text.replace('ى', 'ي')
    text = text.replace('ـ', '')
    text = ' '.join(text.split())
    return text.strip()

def normalize_arabizi(text: str) -> str:
    if not text or pd.isna(text):
        return ""
    text = str(text).lower().strip()
    result = []
    for i, ch in enumerate(text):
        if i < 2 or ch != text[i-1] or ch != text[i-2]:
            result.append(ch)
    text = ' '.join(''.join(result).split())
    return text

# ============================================================================
# ERROR METRICS
# ============================================================================
def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def compute_cer(pred: str, target: str) -> float:
    if len(target) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return levenshtein_distance(pred, target) / len(target)

def compute_wer(pred: str, target: str) -> float:
    pred_words = pred.split()
    target_words = target.split()
    if len(target_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    return levenshtein_distance(pred_words, target_words) / len(target_words)

def compute_bleu_score(pred: str, target: str, n_gram: int = 4) -> float:
    pred_words = pred.split()
    target_words = target.split()
    if len(pred_words) == 0 or len(target_words) == 0:
        return 0.0
    bp = 1.0 if len(pred_words) >= len(target_words) else math.exp(1 - len(target_words) / len(pred_words))
    precisions = []
    for n in range(1, min(n_gram + 1, len(pred_words) + 1)):
        pred_ngrams = [tuple(pred_words[i:i+n]) for i in range(len(pred_words) - n + 1)]
        target_ngrams = [tuple(target_words[i:i+n]) for i in range(len(target_words) - n + 1)]
        if len(pred_ngrams) == 0:
            precisions.append(0)
            continue
        matches = sum(1 for ng in pred_ngrams if ng in target_ngrams)
        precisions.append(matches / len(pred_ngrams))
    if all(p == 0 for p in precisions):
        return 0.0
    geo_mean = math.exp(sum(math.log(p + 1e-10) for p in precisions) / len(precisions))
    return bp * geo_mean

def compute_length_accuracy(pred: str, target: str, tolerance: float = 0.2) -> bool:
    if len(target) == 0:
        return len(pred) == 0
    ratio = len(pred) / len(target)
    return (1 - tolerance) <= ratio <= (1 + tolerance)

# ============================================================================
# ENCODING & DECODING
# ============================================================================
def encode_text(text: str, stoi: Dict[str, int], max_len: int):
    ids = [stoi.get(ch, UNK_IDX) for ch in str(text)]
    ids = ids[:max_len - 1] + [EOS_IDX]
    return ids

def ids_to_text(ids, itos):
    out = []
    for x in ids:
        x = int(x)
        if x == EOS_IDX:
            break
        if x >= 4:
            out.append(itos.get(x, ""))
    return "".join(out)

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class EnhancedTransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model, n_heads, num_encoder_layers,
                 num_decoder_layers, ff_dim, dropout):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD_IDX)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_decoder_layers)

        self.out_proj = nn.Linear(d_model, tgt_vocab)
        self.out_proj.weight = self.tgt_embed.weight

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device):
        return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, src, tgt, src_key_padding_mask=None, tgt_key_padding_mask=None):
        src_emb = self.pos_enc(self.src_embed(src) * math.sqrt(self.d_model))
        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        tgt_emb = self.pos_enc(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        tgt_mask = self._generate_square_subsequent_mask(tgt.size(1), tgt.device)
        out = self.decoder(
            tgt_emb, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.out_proj(out)

# ============================================================================
# DECODING
# ============================================================================
@torch.no_grad()
def greedy_decode(model, src_text, src_stoi, tgt_itos, device, max_len: int):
    model.eval()
    src_ids = encode_text(src_text, src_stoi, max_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_key_padding_mask = src.eq(PAD_IDX)
    src_emb = model.pos_enc(model.src_embed(src) * math.sqrt(model.d_model))
    memory = model.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
    ys = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)
    for _ in range(max_len):
        tgt_emb = model.pos_enc(model.tgt_embed(ys) * math.sqrt(model.d_model))
        tgt_mask = model._generate_square_subsequent_mask(ys.size(1), device)
        out = model.decoder(
            tgt_emb, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=ys.eq(PAD_IDX),
            memory_key_padding_mask=src_key_padding_mask,
        )
        next_token = model.out_proj(out[:, -1]).argmax(dim=-1).item()
        if next_token == EOS_IDX:
            break
        ys = torch.cat([ys, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1)
    out_tokens = [tgt_itos.get(i, "") for i in ys[0].tolist()[1:] if i >= 4]
    return "".join(out_tokens)

# ============================================================================
# DATASET
# ============================================================================
class ArabiziDataset(Dataset):
    def __init__(self, df, src_stoi, tgt_stoi, max_src_len, max_tgt_len):
        self.df = df.reset_index(drop=True)
        self.src_stoi = src_stoi
        self.tgt_stoi = tgt_stoi
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        src = normalize_arabizi(row["arabizi_new"])
        tgt = normalize_arabic(row["arabic_new"])
        src_ids = encode_text(src, self.src_stoi, self.max_src_len)
        tgt_ids = encode_text(tgt, self.tgt_stoi, self.max_tgt_len)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)

def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)
    src_lens = [len(s) for s in src_batch]
    tgt_lens = [len(t) for t in tgt_batch]
    src_padded = torch.full((len(batch), max(src_lens)), PAD_IDX, dtype=torch.long)
    tgt_padded = torch.full((len(batch), max(tgt_lens)), PAD_IDX, dtype=torch.long)
    for i, (s, t) in enumerate(zip(src_batch, tgt_batch)):
        src_padded[i, :len(s)] = s
        tgt_padded[i, :len(t)] = t
    return src_padded, tgt_padded

# ============================================================================
# LR SCHEDULER
# ============================================================================
def get_lr(step, total_steps, warmup_steps, base_lr):
    if step < warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = max(0.0, min(progress, 1.0))  # clamp both directions
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))

# ============================================================================
# TRAINING
# ============================================================================
def train_epoch(model, loader, optimizer, criterion, device, scaler, epoch,
                grad_accum_steps=1, batch_step=0, global_step=0,
                total_steps=0, warmup_steps=0, base_lr=1e-4):
    model.train()
    total_loss = 0
    optimizer.zero_grad(set_to_none=True)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    lr = get_lr(batch_step, total_steps, warmup_steps, base_lr)

    for batch_idx, (src, tgt) in enumerate(pbar):
        src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)

        B = tgt.size(0)
        tgt_in = torch.cat(
            [torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt[:, :-1]], dim=1
        )
        tgt_out = tgt

        src_key_padding_mask = src.eq(PAD_IDX)
        tgt_key_padding_mask = tgt_in.eq(PAD_IDX)

        with autocast(device_type=device.type, dtype=amp_dtype):
            logits = model(src, tgt_in, src_key_padding_mask, tgt_key_padding_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            loss = loss / grad_accum_steps

        loss_value = loss.detach()
        if not torch.isfinite(loss_value):
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue

        scaler.scale(loss).backward()

        if (batch_idx + 1) % grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)  # only norm clipping

            batch_step += 1   # controls LR — resets each batch
            global_step += 1  # logging only — never resets
            lr = get_lr(batch_step, total_steps, warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * grad_accum_steps

        if batch_idx % 100 == 0:
            pbar.set_postfix({"loss": f"{loss.item() * grad_accum_steps:.4f}", "lr": f"{lr:.2e}"})

    return total_loss / len(loader), batch_step, global_step, lr

# ============================================================================
# EVALUATION
# ============================================================================
@torch.no_grad()
def evaluate(model, loader, criterion, device, src_stoi, src_itos, tgt_itos,
             max_tgt_len, num_samples=500):
    model.eval()
    total_loss = 0

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    metrics = {
        'cer_scores': [], 'wer_scores': [], 'bleu_scores': [],
        'exact_matches': 0, 'length_accurate': 0,
        'length_errors': defaultdict(list),
    }
    sample_preds = []

    for batch_idx, (src, tgt) in enumerate(tqdm(loader, desc="Evaluating", leave=False)):
        src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)

        B = tgt.size(0)
        tgt_in = torch.cat(
            [torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt[:, :-1]], dim=1
        )
        tgt_out = tgt

        src_key_padding_mask = src.eq(PAD_IDX)
        tgt_key_padding_mask = tgt_in.eq(PAD_IDX)

        with autocast(device_type=device.type, dtype=amp_dtype):
            logits = model(src, tgt_in, src_key_padding_mask, tgt_key_padding_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total_loss += loss.item()

        if len(metrics['cer_scores']) < num_samples:
            for i in range(min(src.size(0), num_samples - len(metrics['cer_scores']))):
                src_text = ids_to_text(src[i].tolist(), src_itos)
                tgt_text = ids_to_text(tgt[i].tolist(), tgt_itos)
                pred_text = greedy_decode(model, src_text, src_stoi, tgt_itos, device, max_tgt_len)

                cer  = compute_cer(pred_text, tgt_text)
                wer  = compute_wer(pred_text, tgt_text)
                bleu = compute_bleu_score(pred_text, tgt_text)

                metrics['cer_scores'].append(cer)
                metrics['wer_scores'].append(wer)
                metrics['bleu_scores'].append(bleu)
                if pred_text == tgt_text:
                    metrics['exact_matches'] += 1
                if compute_length_accuracy(pred_text, tgt_text):
                    metrics['length_accurate'] += 1

                len_bucket = (len(src_text) // 20) * 20
                metrics['length_errors'][len_bucket].append(cer)

                if len(sample_preds) < 3:
                    sample_preds.append((src_text, tgt_text, pred_text, cer, wer, bleu))

    n = len(metrics['cer_scores'])
    return {
        'avg_loss':        total_loss / len(loader),
        'avg_cer':         np.mean(metrics['cer_scores'])  if n else 0.0,
        'avg_wer':         np.mean(metrics['wer_scores'])  if n else 0.0,
        'avg_bleu':        np.mean(metrics['bleu_scores']) if n else 0.0,
        'exact_match_pct': metrics['exact_matches'] / n * 100 if n else 0.0,
        'length_acc_pct':  metrics['length_accurate'] / n * 100 if n else 0.0,
        'cer_scores':      metrics['cer_scores'],
        'wer_scores':      metrics['wer_scores'],
        'bleu_scores':     metrics['bleu_scores'],
        'length_errors':   dict(metrics['length_errors']),
        'sample_preds':    sample_preds,
    }

# ============================================================================
# VISUALIZATION
# ============================================================================
def plot_comprehensive_metrics(history, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 15,
        'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
        'figure.titlesize': 16, 'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'lines.linewidth': 2.0, 'lines.markersize': 5,
    })

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    c_train, c_val = '#0173B2', '#DE8F05'
    c_cer, c_wer, c_bleu = '#029E73', '#CC78BC', '#CA9161'

    fig1 = plt.figure(figsize=(16, 12))
    fig1.suptitle('Incremental Training - Arabizi to Arabic (Fixed Val, 500K Train Chunks)',
                  fontsize=18, fontweight='bold', y=0.995)
    gs = fig1.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    ax1 = fig1.add_subplot(gs[0, 0])
    ax1.plot(epochs, history["train_loss"], label="Training",   color=c_train, marker='o', markevery=max(1, len(epochs)//15))
    ax1.plot(epochs, history["val_loss"],   label="Validation", color=c_val,   marker='s', markevery=max(1, len(epochs)//15))
    ax1.set_xlabel("Epoch", fontweight='bold')
    ax1.set_ylabel("Cross-Entropy Loss", fontweight='bold')
    ax1.set_title("(a) Training and Validation Loss", pad=10)
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2 = fig1.add_subplot(gs[0, 1])
    ax2.plot(epochs, np.array(history["val_cer"]) * 100, label="CER", color=c_cer, marker='D', markevery=max(1, len(epochs)//15))
    best_cer_idx = np.argmin(history["val_cer"])
    ax2.plot(best_cer_idx + 1, history["val_cer"][best_cer_idx] * 100, 'r*', markersize=15,
             label=f'Best: {history["val_cer"][best_cer_idx]*100:.2f}%')
    ax2.set_xlabel("Epoch", fontweight='bold')
    ax2.set_ylabel("Character Error Rate (%)", fontweight='bold')
    ax2.set_title("(b) Character Error Rate", pad=10)
    ax2.legend(); ax2.grid(True, alpha=0.3)

    ax3 = fig1.add_subplot(gs[1, 0])
    ax3.plot(epochs, np.array(history["val_wer"]) * 100, label="WER", color=c_wer, marker='^', markevery=max(1, len(epochs)//15))
    best_wer_idx = np.argmin(history["val_wer"])
    ax3.plot(best_wer_idx + 1, history["val_wer"][best_wer_idx] * 100, 'r*', markersize=15,
             label=f'Best: {history["val_wer"][best_wer_idx]*100:.2f}%')
    ax3.set_xlabel("Epoch", fontweight='bold')
    ax3.set_ylabel("Word Error Rate (%)", fontweight='bold')
    ax3.set_title("(c) Word Error Rate", pad=10)
    ax3.legend(); ax3.grid(True, alpha=0.3)

    ax4 = fig1.add_subplot(gs[1, 1])
    ax4.plot(epochs, np.array(history["val_bleu"]) * 100, label="BLEU", color=c_bleu, marker='p', markevery=max(1, len(epochs)//15))
    best_bleu_idx = np.argmax(history["val_bleu"])
    ax4.plot(best_bleu_idx + 1, history["val_bleu"][best_bleu_idx] * 100, 'r*', markersize=15,
             label=f'Best: {history["val_bleu"][best_bleu_idx]*100:.2f}%')
    ax4.set_xlabel("Epoch", fontweight='bold')
    ax4.set_ylabel("BLEU Score (%)", fontweight='bold')
    ax4.set_title("(d) BLEU Score", pad=10)
    ax4.legend(loc='lower right'); ax4.grid(True, alpha=0.3)

    ax5 = fig1.add_subplot(gs[2, 0])
    ax5.plot(epochs, history["val_exact_match"], label="Exact Match", color='#E8000B', marker='h', markevery=max(1, len(epochs)//15))
    ax5.set_xlabel("Epoch", fontweight='bold')
    ax5.set_ylabel("Exact Match Accuracy (%)", fontweight='bold')
    ax5.set_title("(e) Exact Match Accuracy", pad=10)
    ax5.legend(loc='lower right'); ax5.grid(True, alpha=0.3); ax5.set_ylim(0, 100)

    ax6 = fig1.add_subplot(gs[2, 1])
    if history.get("lr"):
        ax6.plot(epochs, history["lr"], label="Learning Rate", color='#956CB4', marker='o', markevery=max(1, len(epochs)//15))
        ax6.set_xlabel("Epoch", fontweight='bold')
        ax6.set_ylabel("Learning Rate", fontweight='bold')
        ax6.set_title("(f) Learning Rate Schedule", pad=10)
        ax6.legend(); ax6.grid(True, alpha=0.3); ax6.set_yscale('log')

    plt.savefig(save_dir / "training_curves_comprehensive.png", dpi=300, bbox_inches='tight')
    print("✅ Saved: training_curves_comprehensive.png")
    plt.close(fig1)

    fig4, ax = plt.subplots(figsize=(10, 8))
    df_metrics = pd.DataFrame({
        'Train Loss': history['train_loss'], 'Val Loss': history['val_loss'],
        'CER': history['val_cer'], 'WER': history['val_wer'],
        'BLEU': history['val_bleu'],
        'Exact Match': np.array(history['val_exact_match']) / 100,
    })
    sns.heatmap(df_metrics.corr(), annot=True, fmt='.3f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax, vmin=-1, vmax=1)
    ax.set_title('Metric Correlation Matrix', fontsize=16, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(save_dir / "metric_correlations.png", dpi=300, bbox_inches='tight')
    print("✅ Saved: metric_correlations.png")
    plt.close(fig4)

    print(f"\n📊 Visualizations saved to: {save_dir}")

# ============================================================================
# EARLY STOPPING
# ============================================================================
class EarlyStopping:
    """
    Stops training within a batch if CER doesn't improve for `patience` epochs.
    Resets at the start of every new batch (fresh data = fresh chance).
    """
    def __init__(self, patience: int = 2, min_delta: float = 0.0005):
        self.patience   = patience
        self.min_delta  = min_delta  # minimum improvement to count as progress
        self.best_cer   = float('inf')
        self.counter    = 0
        self.should_stop = False

    def reset(self):
        """Call at the start of each new batch."""
        self.best_cer    = float('inf')
        self.counter     = 0
        self.should_stop = False

    def step(self, cer: float) -> bool:
        """Returns True if training should stop for this batch."""
        if cer < self.best_cer - self.min_delta:
            self.best_cer = cer
            self.counter  = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop

# ============================================================================
# PREPROCESSING  (run once — creates val.csv and train.csv)
# ============================================================================
def preprocess_once(src_csv: str, val_csv: str, train_csv: str, val_size: int = 200_000):
    """
    Call this ONCE before training.
    Shuffles the full dataset, saves val.csv and train.csv.
    After this, training always uses the same fixed val set.
    """
    print("📂 Loading full dataset for preprocessing...")
    df = pd.read_csv(src_csv)
    print(f"   Loaded {len(df):,} rows")

    df = df.dropna(subset=["arabizi_new", "arabic_new"])
    df = df[(df["arabizi_new"].str.len() > 0) & (df["arabic_new"].str.len() > 0)]
    df = df[(df["arabizi_new"].str.len() <= 200) & (df["arabic_new"].str.len() <= 200)]
    print(f"   After filtering: {len(df):,} rows")

    print("🔄 Normalizing text...")
    df["arabizi_new"] = df["arabizi_new"].apply(normalize_arabizi)
    df["arabic_new"]  = df["arabic_new"].apply(normalize_arabic)

    print("🎲 Shuffling...")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    val_df   = df.iloc[:val_size]
    train_df = df.iloc[val_size:]

    print(f"💾 Saving val.csv   ({len(val_df):,} rows)  → {val_csv}")
    val_df.to_csv(val_csv, index=False)

    print(f"💾 Saving train.csv ({len(train_df):,} rows) → {train_csv}")
    train_df.to_csv(train_csv, index=False)

    print("✅ Preprocessing complete!")
    return val_df, train_df

# ============================================================================
# VOCAB BUILDER  (RAM-safe: iterates, never joins full strings)
# ============================================================================
def build_vocab(val_df, train_csv, chunk_size=500_000):
    print("\n📚 Building vocabulary (RAM-safe streaming)...")

    src_chars = set()
    tgt_chars = set()

    # from val (already in RAM)
    for s in val_df["arabizi_new"].astype(str): src_chars.update(s)
    for s in val_df["arabic_new"].astype(str):  tgt_chars.update(s)

    # stream through train
    for chunk in pd.read_csv(train_csv, chunksize=chunk_size,
                              usecols=["arabizi_new", "arabic_new"]):
        for s in chunk["arabizi_new"].astype(str): src_chars.update(s)
        for s in chunk["arabic_new"].astype(str):  tgt_chars.update(s)

    src_stoi = {ch: i + 4 for i, ch in enumerate(sorted(src_chars))}
    src_stoi.update({"<pad>": PAD_IDX, "<sos>": SOS_IDX, "<eos>": EOS_IDX, "<unk>": UNK_IDX})

    tgt_stoi = {ch: i + 4 for i, ch in enumerate(sorted(tgt_chars))}
    tgt_stoi.update({"<pad>": PAD_IDX, "<sos>": SOS_IDX, "<eos>": EOS_IDX, "<unk>": UNK_IDX})

    src_itos = {v: k for k, v in src_stoi.items()}
    tgt_itos = {v: k for k, v in tgt_stoi.items()}

    print(f"   Src vocab: {len(src_stoi)}, Tgt vocab: {len(tgt_stoi)}")
    return src_stoi, src_itos, tgt_stoi, tgt_itos

# ============================================================================
# MAIN
# ============================================================================
def main():
    from datetime import datetime

    # ── paths ──────────────────────────────────────────────────────────────
    SRC_CSV   = "translated_trimmed_dataset.csv"
    VAL_CSV   = "val.csv"
    TRAIN_CSV = "train.csv"

    run_name   = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("runs") / f"incremental_{run_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Output directory: {output_dir}")

    # ── config ─────────────────────────────────────────────────────────────
    CONFIG = {
        "D_MODEL":            384,
        "N_HEADS":            6,
        "NUM_ENCODER_LAYERS": 4,
        "NUM_DECODER_LAYERS": 4,
        "FF_DIM":             1536,
        "DROPOUT":            0.1,
        "BATCH_SIZE":         64,
        "GRAD_ACCUM_STEPS":   2,
        "LEARNING_RATE":      1e-4,
        "EPOCHS_PER_BATCH":   5,
        "BATCH_SIZE_DATA":    500_000,   # train rows per batch
        "VAL_SIZE":           200_000,   # fixed val rows (one-time split)
        "MAX_SRC_LEN":        120,
        "MAX_TGT_LEN":        120,
        "NUM_WORKERS":        6,
        "EVAL_SAMPLE_SIZE":   500,       # decoded samples per eval
        "EARLY_STOP_PATIENCE": 3,         # epochs without improvement before stopping a batch
        "EARLY_STOP_MIN_DELTA": 0.0005,   # minimum CER improvement to count as progress
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {device}")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ── STEP 1: preprocess once ────────────────────────────────────────────
    if not Path(VAL_CSV).exists() or not Path(TRAIN_CSV).exists():
        print("\n🔧 Preprocessed files not found — running one-time preprocessing...")
        val_df, _ = preprocess_once(SRC_CSV, VAL_CSV, TRAIN_CSV, CONFIG["VAL_SIZE"])
    else:
        print(f"\n✅ Found {VAL_CSV} and {TRAIN_CSV} — skipping preprocessing")
        val_df = pd.read_csv(VAL_CSV)
        print(f"   Val rows loaded: {len(val_df):,}")

    # ── STEP 2: build vocab ────────────────────────────────────────────────
    src_stoi, src_itos, tgt_stoi, tgt_itos = build_vocab(val_df, TRAIN_CSV, CONFIG["BATCH_SIZE_DATA"])

    # ── STEP 3: fixed val loader (created once, reused every epoch) ────────
    val_ds = ArabiziDataset(val_df, src_stoi, tgt_stoi, CONFIG["MAX_SRC_LEN"], CONFIG["MAX_TGT_LEN"])
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False,
        collate_fn=collate_fn, num_workers=CONFIG["NUM_WORKERS"],
        pin_memory=(CONFIG["NUM_WORKERS"] > 0),
    )
    print(f"\n📊 Fixed val loader: {len(val_loader)} batches ({len(val_ds):,} rows)")

    # ── STEP 4: count train chunks ─────────────────────────────────────────
    train_total = sum(1 for _ in pd.read_csv(TRAIN_CSV, usecols=["arabizi_new"], chunksize=CONFIG["BATCH_SIZE_DATA"]))
    print(f"📊 Train chunks: {train_total} × {CONFIG['BATCH_SIZE_DATA']:,} rows")

    # ── STEP 5: model, optimizer, criterion ───────────────────────────────
    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi), tgt_vocab=len(tgt_stoi),
        d_model=CONFIG["D_MODEL"], n_heads=CONFIG["N_HEADS"],
        num_encoder_layers=CONFIG["NUM_ENCODER_LAYERS"],
        num_decoder_layers=CONFIG["NUM_DECODER_LAYERS"],
        ff_dim=CONFIG["FF_DIM"], dropout=CONFIG["DROPOUT"]
    ).to(device)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["LEARNING_RATE"], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.05)
    scaler    = GradScaler()

    # ── STEP 6: history ────────────────────────────────────────────────────
    global_history = {
        "train_loss": [], "val_loss": [],
        "val_cer": [], "val_wer": [], "val_bleu": [],
        "val_exact_match": [], "val_length_acc": [], "lr": []
    }

    best_cer    = float('inf')
    best_epoch  = 0
    global_epoch = 0
    global_step  = 0

    early_stopping = EarlyStopping(
        patience=CONFIG["EARLY_STOP_PATIENCE"],
        min_delta=CONFIG["EARLY_STOP_MIN_DELTA"]
    )

    print(f"\n{'='*80}")
    print(f"🚀 STARTING INCREMENTAL TRAINING  (Option A — fixed val, streaming train)")
    print(f"   {train_total} train chunks × {CONFIG['EPOCHS_PER_BATCH']} epochs")
    print(f"   Fixed val set: {len(val_ds):,} rows  |  Eval decodes: {CONFIG['EVAL_SAMPLE_SIZE']} samples")
    print(f"{'='*80}\n")

    # ── STEP 7: train loop ─────────────────────────────────────────────────
    for batch_num, train_chunk in enumerate(
            pd.read_csv(TRAIN_CSV, chunksize=CONFIG["BATCH_SIZE_DATA"]), start=1):

        print(f"\n{'='*80}")
        print(f"📦 BATCH {batch_num}/{train_total}  ({len(train_chunk):,} train rows)")
        print(f"{'='*80}\n")

        train_ds = ArabiziDataset(train_chunk, src_stoi, tgt_stoi,
                                  CONFIG["MAX_SRC_LEN"], CONFIG["MAX_TGT_LEN"])
        train_loader = DataLoader(
            train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True,
            collate_fn=collate_fn, num_workers=CONFIG["NUM_WORKERS"],
            pin_memory=(CONFIG["NUM_WORKERS"] > 0),
        )
        print(f"📊 Train loader: {len(train_loader)} mini-batches")

        # fresh LR schedule + fresh early stopping for this batch
        batch_step       = 0
        batch_total_steps = (len(train_loader) // CONFIG["GRAD_ACCUM_STEPS"]) * CONFIG["EPOCHS_PER_BATCH"]
        warmup_steps      = int(0.05 * batch_total_steps)
        print(f"📈 LR schedule: {warmup_steps} warmup / {batch_total_steps} total steps")

        early_stopping.reset()

        for epoch_in_batch in range(1, CONFIG["EPOCHS_PER_BATCH"] + 1):
            global_epoch += 1
            print(f"\n--- Batch {batch_num}, Epoch {epoch_in_batch}/{CONFIG['EPOCHS_PER_BATCH']} "
                  f"(Global Epoch {global_epoch}) ---")

            train_loss, batch_step, global_step, last_lr = train_epoch(
                model, train_loader, optimizer, criterion, device, scaler,
                global_epoch,
                grad_accum_steps=CONFIG["GRAD_ACCUM_STEPS"],
                batch_step=batch_step,
                global_step=global_step,
                total_steps=batch_total_steps,
                warmup_steps=warmup_steps,
                base_lr=CONFIG["LEARNING_RATE"],
            )

            eval_results = evaluate(
                model, val_loader, criterion, device,
                src_stoi, src_itos, tgt_itos,
                CONFIG["MAX_TGT_LEN"], CONFIG["EVAL_SAMPLE_SIZE"]
            )

            # log
            global_history["train_loss"].append(train_loss)
            global_history["val_loss"].append(eval_results['avg_loss'])
            global_history["val_cer"].append(eval_results['avg_cer'])
            global_history["val_wer"].append(eval_results['avg_wer'])
            global_history["val_bleu"].append(eval_results['avg_bleu'])
            global_history["val_exact_match"].append(eval_results['exact_match_pct'])
            global_history["val_length_acc"].append(eval_results['length_acc_pct'])
            global_history["lr"].append(last_lr)

            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {eval_results['avg_loss']:.4f}")
            print(f"  CER:        {eval_results['avg_cer']*100:.2f}%")
            print(f"  WER:        {eval_results['avg_wer']*100:.2f}%")
            print(f"  BLEU:       {eval_results['avg_bleu']*100:.2f}%")
            print(f"  Exact:      {eval_results['exact_match_pct']:.2f}%")
            print(f"  LR:         {last_lr:.2e}")

            if epoch_in_batch == CONFIG["EPOCHS_PER_BATCH"]:
                print("\n  📝 Sample Predictions:")
                for idx, (s, t, p, cer, wer, bleu) in enumerate(eval_results['sample_preds'], 1):
                    print(f"    [{idx}] Src:  {s[:60]}")
                    print(f"        Tgt:  {t[:60]}")
                    print(f"        Pred: {p[:60]}")
                    print(f"        CER={cer:.3f}  WER={wer:.3f}  BLEU={bleu:.3f}\n")

            if eval_results['avg_cer'] < best_cer:
                improvement = best_cer - eval_results['avg_cer']
                best_cer   = eval_results['avg_cer']
                best_epoch = global_epoch
                torch.save({
                    "model_state": model.state_dict(),
                    "config":      CONFIG,
                    "src_stoi":    src_stoi, "src_itos": src_itos,
                    "tgt_stoi":    tgt_stoi, "tgt_itos": tgt_itos,
                    "epoch":       global_epoch, "batch": batch_num,
                    "metrics":     eval_results,
                }, output_dir / "best_model.pt")
                print(f"  ✅ Best model saved! CER: {best_cer*100:.2f}% (↓ {improvement*100:.2f}%)")

            # early stopping check (per batch — resets on next batch)
            if early_stopping.step(eval_results['avg_cer']):
                print(f"  ⏹️  Early stopping: no improvement for {CONFIG['EARLY_STOP_PATIENCE']} epochs in this batch")
                print(f"      Best CER this batch: {early_stopping.best_cer*100:.2f}%")
                break

        # batch checkpoint
        torch.save({
            "model":        model.state_dict(),
            "optimizer":    optimizer.state_dict(),
            "scaler":       scaler.state_dict(),
            "global_epoch": global_epoch,
            "global_step":  global_step,
            "batch_num":    batch_num,
            "history":      global_history,
        }, output_dir / f"checkpoint_batch_{batch_num}.pt")
        print(f"\n💾 Checkpoint saved: batch {batch_num} complete")

    # ── STEP 8: final save + plots ─────────────────────────────────────────
    torch.save({
        "model_state": model.state_dict(),
        "config":      CONFIG,
        "src_stoi":    src_stoi, "src_itos": src_itos,
        "tgt_stoi":    tgt_stoi, "tgt_itos": tgt_itos,
        "epoch":       global_epoch,
    }, output_dir / "final_model.pt")

    print("\n📊 Generating visualizations...")
    plot_comprehensive_metrics(global_history, output_dir / "plots")

    with open(output_dir / "training_history.json", 'w') as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in global_history.items()},
            f, indent=2
        )

    print(f"\n{'='*80}")
    print(f"🎉 TRAINING COMPLETE!")
    print(f"   Total epochs : {global_epoch}")
    print(f"   Best CER     : {best_cer*100:.2f}% at epoch {best_epoch}")
    print(f"   Output dir   : {output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()