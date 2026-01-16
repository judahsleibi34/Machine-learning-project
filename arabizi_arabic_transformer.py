import math
import random
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import numpy as np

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
    """Normalize Arabic text for consistency"""
    text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
    text = text.replace('ى', 'ي')
    text = text.replace('ـ', '')
    text = ' '.join(text.split())
    return text.strip()


def normalize_arabizi(text: str) -> str:
    """Normalize Arabizi text for consistency"""
    text = text.lower().strip()
    result = []
    for i, ch in enumerate(text):
        if i < 2 or ch != text[i-1] or ch != text[i-2]:
            result.append(ch)
    text = ' '.join(''.join(result).split())
    return text


# ============================================================================
# CHARACTER ERROR RATE (CER)
# ============================================================================
def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute edit distance between two strings"""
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
    """Character Error Rate: edit_distance / len(target)"""
    if len(target) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return levenshtein_distance(pred, target) / len(target)


# ============================================================================
# ENCODING & DECODING
# ============================================================================
def encode_text(text: str, stoi: Dict[str, int], max_len: int):
    ids = [stoi.get(ch, UNK_IDX) for ch in str(text)]
    ids = ids[:max_len - 1] + [EOS_IDX]
    return ids


def ids_to_text(ids, itos):
    """Decode IDs to text, stopping at EOS"""
    out = []
    for x in ids:
        x = int(x)
        if x == EOS_IDX:
            break
        if x >= 4:
            out.append(itos.get(x, ""))
    return "".join(out)


# ============================================================================
# MODEL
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
    def __init__(self, src_vocab, tgt_vocab, d_model, n_heads, num_encoder_layers, num_decoder_layers, ff_dim, dropout):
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
        self.out_proj.weight = self.tgt_embed.weight  # weight tying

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
# BEAM SEARCH
# ============================================================================
@torch.no_grad()
def beam_search_decode(model, src_text, src_stoi, tgt_itos, device, max_len: int, beam_size: int = 5):
    """Beam search decoding for better long-sentence quality"""
    model.eval()
    
    src_ids = encode_text(src_text, src_stoi, max_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    
    src_key_padding_mask = src.eq(PAD_IDX)
    src_emb = model.pos_enc(model.src_embed(src) * math.sqrt(model.d_model))
    memory = model.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
    
    beams = [([SOS_IDX], 0.0)]
    
    for step in range(max_len):
        candidates = []
        
        for seq, score in beams:
            if seq[-1] == EOS_IDX:
                candidates.append((seq, score))
                continue
            
            ys = torch.tensor([seq], dtype=torch.long, device=device)
            tgt_emb = model.pos_enc(model.tgt_embed(ys) * math.sqrt(model.d_model))
            tgt_mask = model._generate_square_subsequent_mask(ys.size(1), device)
            
            out = model.decoder(
                tgt_emb, memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=ys.eq(PAD_IDX),
                memory_key_padding_mask=src_key_padding_mask,
            )
            
            logits = model.out_proj(out[:, -1])
            log_probs = torch.log_softmax(logits, dim=-1)
            
            topk_probs, topk_ids = log_probs.topk(beam_size, dim=-1)
            
            for prob, idx in zip(topk_probs[0], topk_ids[0]):
                new_seq = seq + [idx.item()]
                new_score = score + prob.item()
                candidates.append((new_seq, new_score))
        
        beams = sorted(candidates, key=lambda x: x[1] / max(1, len(x[0]) - 1), reverse=True)[:beam_size]
        
        if all(seq[-1] == EOS_IDX for seq, _ in beams):
            break
    
    best_seq = beams[0][0]
    out_tokens = [tgt_itos.get(i, "") for i in best_seq[1:] if i >= 4]
    return "".join(out_tokens)


@torch.no_grad()
def greedy_decode(model, src_text, src_stoi, tgt_itos, device, max_len: int):
    """Fast greedy decoding"""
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
def char_dropout(s, p=0.05):
    """Drop characters randomly to improve robustness"""
    if p == 0:
        return s
    out = []
    for ch in s:
        if ch != " " and random.random() < p:
            continue
        else:
            out.append(ch)
    return "".join(out)


class ArabiziDataset(Dataset):
    def __init__(self, df, src_stoi, tgt_stoi, max_src_len, max_tgt_len, epoch=0):
        self.df = df.reset_index(drop=True)
        self.src_stoi = src_stoi
        self.tgt_stoi = tgt_stoi
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.epoch = epoch

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        src = normalize_arabizi(row["arabizi_new"])
        tgt = normalize_arabic(row["arabic_new"])
        
        # Apply character dropout after epoch 3
        p = 0.0 if self.epoch <= 3 else 0.05
        src = char_dropout(src, p=p)
        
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
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ============================================================================
# TRAINING - OPTIMIZED
# ============================================================================
def train_epoch(model, loader, optimizer, criterion, device, scaler, epoch, total_epochs, 
                grad_accum_steps=1, use_scheduled_sampling=True, global_step=0, 
                total_steps=0, warmup_steps=0, base_lr=1e-4):
    """Optimized training with reduced overhead"""
    model.train()
    total_loss = 0
    optimizer.zero_grad(set_to_none=True)
    
    # Scheduled sampling: max 10%
    if use_scheduled_sampling and epoch > total_epochs // 3:
        ss_ratio = min(0.1, (epoch - total_epochs // 3) / (total_epochs - total_epochs // 3) * 0.1)
    else:
        ss_ratio = 0.0
    
    # Determine dtype once
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    
    pbar = tqdm(loader, desc=f"Epoch {epoch}")
    for batch_idx, (src, tgt) in enumerate(pbar):
        src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
        
        B = tgt.size(0)
        tgt_in = torch.cat(
            [torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt[:, :-1]],
            dim=1
        )
        tgt_out = tgt
        
        src_key_padding_mask = src.eq(PAD_IDX)
        tgt_key_padding_mask = tgt_in.eq(PAD_IDX)
        
        with autocast(device_type=device.type, dtype=amp_dtype):
            # Reduced scheduled sampling frequency for speed
            if use_scheduled_sampling and ss_ratio > 0 and random.random() < 0.2:
                with torch.no_grad():
                    logits_prev = model(src, tgt_in, src_key_padding_mask, tgt_key_padding_mask)
                    sampled_tokens = logits_prev.argmax(dim=-1)
                
                replace_mask = (torch.rand_like(tgt_in.float()) < ss_ratio) & (tgt_in != PAD_IDX)
                replace_mask[:, 0] = False
                tgt_input_mixed = tgt_in.clone()
                tgt_input_mixed[replace_mask] = sampled_tokens[replace_mask]
                
                logits = model(src, tgt_input_mixed, src_key_padding_mask, tgt_key_padding_mask)
            else:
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
            
            torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

            global_step += 1
            lr = get_lr(global_step, total_steps, warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        
        total_loss += loss.item() * grad_accum_steps
        
        # Update progress bar less frequently
        if batch_idx % 10 == 0:
            pbar.set_postfix({"loss": f"{loss.item() * grad_accum_steps:.4f}", "lr": f"{lr:.2e}"})
    
    return total_loss / len(loader), global_step


@torch.no_grad()
def evaluate(model, loader, criterion, device, src_stoi, src_itos, tgt_itos, max_tgt_len, 
             beam_size=5, num_samples=50, use_beam_for_cer=False):
    """Optimized evaluation"""
    model.eval()
    total_loss = 0
    cer_scores = []
    exact_matches = 0
    sample_preds = []
    
    for batch_idx, (src, tgt) in enumerate(tqdm(loader, desc="Evaluating")):
        src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
        
        B = tgt.size(0)
        tgt_in = torch.cat(
            [torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt[:, :-1]],
            dim=1
        )
        tgt_out = tgt
        
        src_key_padding_mask = src.eq(PAD_IDX)
        tgt_key_padding_mask = tgt_in.eq(PAD_IDX)
        
        logits = model(src, tgt_in, src_key_padding_mask, tgt_key_padding_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total_loss += loss.item()
        
        if batch_idx < num_samples // src.size(0) + 1 and len(cer_scores) < num_samples:
            for i in range(min(src.size(0), num_samples - len(cer_scores))):
                src_text = ids_to_text(src[i].tolist(), src_itos)
                tgt_text = ids_to_text(tgt[i].tolist(), tgt_itos)
                
                if use_beam_for_cer:
                    pred_text = beam_search_decode(model, src_text, src_stoi, tgt_itos, device, max_tgt_len, beam_size)
                else:
                    pred_text = greedy_decode(model, src_text, src_stoi, tgt_itos, device, max_tgt_len)
                
                cer = compute_cer(pred_text, tgt_text)
                cer_scores.append(cer)
                
                if pred_text == tgt_text:
                    exact_matches += 1
                
                if len(sample_preds) < 5:
                    sample_preds.append((src_text, tgt_text, pred_text))
    
    avg_loss = total_loss / len(loader)
    avg_cer = sum(cer_scores) / len(cer_scores) if cer_scores else 0.0
    exact_match_pct = exact_matches / len(cer_scores) * 100 if cer_scores else 0.0
    
    return avg_loss, avg_cer, exact_match_pct, sample_preds


# ============================================================================
# PUBLICATION-QUALITY PLOTTING
# ============================================================================
def plot_metrics(history, save_path="training_plots.png"):
    """
    Create publication-quality plots for academic papers.
    Uses professional styling with high DPI, larger fonts, and clear legends.
    """
    # Set publication style
    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.titlesize': 18,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'text.usetex': False,  # Set to True if you have LaTeX installed
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'lines.linewidth': 2.5,
        'lines.markersize': 6,
    })
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('Training Progress - Arabizi to Arabic Translation', 
                 fontsize=18, fontweight='bold', y=0.995)
    
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    
    # Color palette (colorblind-friendly)
    colors = {
        'train': '#0173B2',  # Blue
        'val': '#DE8F05',    # Orange
        'cer': '#029E73',    # Green
        'exact': '#CC78BC',  # Purple
        'lr': '#CA9161'      # Brown
    }
    
    # ============================================================================
    # Plot 1: Training & Validation Loss
    # ============================================================================
    ax1 = axes[0, 0]
    ax1.plot(epochs, history["train_loss"], label="Training Loss", 
             color=colors['train'], marker='o', markevery=max(1, len(epochs)//10),
             linewidth=2.5, markersize=7, markeredgewidth=1.5, markeredgecolor='white')
    ax1.plot(epochs, history["val_loss"], label="Validation Loss", 
             color=colors['val'], marker='s', markevery=max(1, len(epochs)//10),
             linewidth=2.5, markersize=7, markeredgewidth=1.5, markeredgecolor='white')
    
    ax1.set_xlabel("Epoch", fontweight='bold')
    ax1.set_ylabel("Cross-Entropy Loss", fontweight='bold')
    ax1.set_title("(a) Training and Validation Loss", fontsize=14, pad=10)
    ax1.legend(loc='upper right', framealpha=0.95, edgecolor='black', fancybox=True)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(0.5, len(epochs) + 0.5)
    
    # Add minor ticks
    ax1.minorticks_on()
    ax1.tick_params(which='both', direction='in', top=True, right=True)
    
    # ============================================================================
    # Plot 2: Character Error Rate (CER)
    # ============================================================================
    ax2 = axes[0, 1]
    ax2.plot(epochs, np.array(history["val_cer"]) * 100, label="Validation CER", 
             color=colors['cer'], marker='D', markevery=max(1, len(epochs)//10),
             linewidth=2.5, markersize=6, markeredgewidth=1.5, markeredgecolor='white')
    
    ax2.set_xlabel("Epoch", fontweight='bold')
    ax2.set_ylabel("Character Error Rate (%)", fontweight='bold')
    ax2.set_title("(b) Character Error Rate", fontsize=14, pad=10)
    ax2.legend(loc='upper right', framealpha=0.95, edgecolor='black', fancybox=True)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_xlim(0.5, len(epochs) + 0.5)
    
    # Highlight best CER
    best_cer_idx = np.argmin(history["val_cer"])
    best_cer = history["val_cer"][best_cer_idx] * 100
    ax2.plot(best_cer_idx + 1, best_cer, 'r*', markersize=15, 
             markeredgewidth=1.5, markeredgecolor='darkred',
             label=f'Best CER: {best_cer:.2f}%')
    ax2.legend(loc='upper right', framealpha=0.95, edgecolor='black', fancybox=True)
    
    ax2.minorticks_on()
    ax2.tick_params(which='both', direction='in', top=True, right=True)
    
    # ============================================================================
    # Plot 3: Exact Match Accuracy
    # ============================================================================
    ax3 = axes[1, 0]
    ax3.plot(epochs, history["val_exact_match"], label="Exact Match", 
             color=colors['exact'], marker='^', markevery=max(1, len(epochs)//10),
             linewidth=2.5, markersize=7, markeredgewidth=1.5, markeredgecolor='white')
    
    ax3.set_xlabel("Epoch", fontweight='bold')
    ax3.set_ylabel("Exact Match Accuracy (%)", fontweight='bold')
    ax3.set_title("(c) Exact Match Accuracy", fontsize=14, pad=10)
    ax3.legend(loc='lower right', framealpha=0.95, edgecolor='black', fancybox=True)
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.set_xlim(0.5, len(epochs) + 0.5)
    ax3.set_ylim(0, 100)
    
    # Highlight best accuracy
    best_acc_idx = np.argmax(history["val_exact_match"])
    best_acc = history["val_exact_match"][best_acc_idx]
    ax3.plot(best_acc_idx + 1, best_acc, 'r*', markersize=15,
             markeredgewidth=1.5, markeredgecolor='darkred',
             label=f'Best Accuracy: {best_acc:.2f}%')
    ax3.legend(loc='lower right', framealpha=0.95, edgecolor='black', fancybox=True)
    
    ax3.minorticks_on()
    ax3.tick_params(which='both', direction='in', top=True, right=True)
    
    # ============================================================================
    # Plot 4: Learning Rate Schedule
    # ============================================================================
    ax4 = axes[1, 1]
    if "lr" in history and len(history["lr"]) > 0:
        ax4.plot(epochs, history["lr"], label="Learning Rate", 
                 color=colors['lr'], marker='o', markevery=max(1, len(epochs)//10),
                 linewidth=2.5, markersize=7, markeredgewidth=1.5, markeredgecolor='white')
        
        ax4.set_xlabel("Epoch", fontweight='bold')
        ax4.set_ylabel("Learning Rate", fontweight='bold')
        ax4.set_title("(d) Learning Rate Schedule (Cosine Annealing)", fontsize=14, pad=10)
        ax4.legend(loc='upper right', framealpha=0.95, edgecolor='black', fancybox=True)
        ax4.grid(True, alpha=0.3, linestyle='--')
        ax4.set_xlim(0.5, len(epochs) + 0.5)
        ax4.set_yscale('log')  # Log scale for LR
        
        ax4.minorticks_on()
        ax4.tick_params(which='both', direction='in', top=True, right=True)
    
    # Overall adjustments
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    # Save with high DPI for publications
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"📊 Publication-quality plots saved to {save_path} (300 DPI)")
    plt.close()
    
    # Also save individual plots for papers
    save_dir = Path(save_path).parent
    individual_dir = save_dir / "individual_plots"
    individual_dir.mkdir(exist_ok=True)
    
    # Save each plot separately for flexibility in paper layout
    plot_configs = [
        (0, 0, "loss_curves.png", "Training and Validation Loss"),
        (0, 1, "cer_curve.png", "Character Error Rate"),
        (1, 0, "accuracy_curve.png", "Exact Match Accuracy"),
        (1, 1, "lr_schedule.png", "Learning Rate Schedule")
    ]
    
    for row, col, filename, title in plot_configs:
        fig_single = plt.figure(figsize=(8, 6))
        ax = fig_single.add_subplot(111)
        
        # Copy the content from the main plot
        for line in axes[row, col].get_lines():
            ax.plot(line.get_xdata(), line.get_ydata(), 
                   color=line.get_color(), marker=line.get_marker(),
                   linewidth=line.get_linewidth(), markersize=line.get_markersize(),
                   label=line.get_label())
        
        ax.set_xlabel(axes[row, col].get_xlabel(), fontweight='bold')
        ax.set_ylabel(axes[row, col].get_ylabel(), fontweight='bold')
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.legend(loc='best', framealpha=0.95, edgecolor='black', fancybox=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(axes[row, col].get_xlim())
        if axes[row, col].get_yscale() == 'log':
            ax.set_yscale('log')
        
        plt.tight_layout()
        fig_single.savefig(individual_dir / filename, dpi=300, bbox_inches='tight', 
                          facecolor='white', edgecolor='none')
        plt.close(fig_single)
    
    print(f"📊 Individual plots saved to {individual_dir}")


def log_metrics_to_csv(epoch, metrics, log_file="train_log.csv"):
    """Append metrics to CSV log"""
    log_file = str(log_file)
    df = pd.DataFrame([{"epoch": epoch, **metrics}])
    
    if os.path.exists(log_file):
        df.to_csv(log_file, mode='a', header=False, index=False)
    else:
        df.to_csv(log_file, mode='w', header=True, index=False)


# ============================================================================
# MAIN TRAINING
# ============================================================================
def main():
    from datetime import datetime
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("runs") / f"transformer_{run_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Output directory: {output_dir}")
    
    # OPTIMIZED CONFIG
    CONFIG = {
        "D_MODEL": 512,
        "N_HEADS": 8,
        "NUM_ENCODER_LAYERS": 6,
        "NUM_DECODER_LAYERS": 6,
        "FF_DIM": 2048,
        "DROPOUT": 0.1,
        "BATCH_SIZE": 64,
        "GRAD_ACCUM_STEPS": 1,
        "LEARNING_RATE": 8e-5,
        "NUM_EPOCHS": 30,
        "MAX_SRC_LEN": 120,
        "MAX_TGT_LEN": 120,
        "BEAM_SIZE": 5,
        "NUM_WORKERS": 4,
        # Early Stopping
        "EARLY_STOP_PATIENCE": 8,  # Stop if no improvement for 8 epochs
        "EARLY_STOP_MIN_DELTA": 0.0001,  # Minimum improvement to count as progress
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Device: {device}")
    
    # Enable TF32 for faster training on Ampere GPUs
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"✅ Enabled TF32 for faster training")
    
    print("📂 Loading data...")
    df = pd.read_csv("AUTO_FIXED_arabic_arabizi_dataset.csv")
    
    df = df.dropna(subset=["arabizi_new", "arabic_new"])
    df = df[(df["arabizi_new"].str.len() > 0) & (df["arabic_new"].str.len() > 0)]
    df = df[(df["arabizi_new"].str.len() <= 200) & (df["arabic_new"].str.len() <= 200)]
    
    print("🔄 Normalizing text...")
    df["arabizi_new"] = df["arabizi_new"].apply(normalize_arabizi)
    df["arabic_new"] = df["arabic_new"].apply(normalize_arabic)
    
    split_dir = Path("transformer_splits")
    split_dir.mkdir(exist_ok=True)
    train_split_path = split_dir / "train_split.csv"
    val_split_path = split_dir / "val_split.csv"
    
    if train_split_path.exists() and val_split_path.exists():
        print("📂 Loading existing splits...")
        train_df = pd.read_csv(train_split_path)
        val_df = pd.read_csv(val_split_path)
        train_df = train_df.dropna(subset=["arabizi_new", "arabic_new"])
        val_df = val_df.dropna(subset=["arabizi_new", "arabic_new"])
        train_df = train_df[(train_df["arabizi_new"].str.len() > 0) & (train_df["arabic_new"].str.len() > 0)]
        train_df = train_df[(train_df["arabizi_new"].str.len() <= 200) & (train_df["arabic_new"].str.len() <= 200)]
        val_df = val_df[(val_df["arabizi_new"].str.len() > 0) & (val_df["arabic_new"].str.len() > 0)]
        val_df = val_df[(val_df["arabizi_new"].str.len() <= 200) & (val_df["arabic_new"].str.len() <= 200)]
    else:
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)
        
        train_df.to_csv(train_split_path, index=False)
        val_df.to_csv(val_split_path, index=False)
        print(f"💾 Saved splits: {train_split_path} ({len(train_df)}), {val_split_path} ({len(val_df)})")
    
    print("📚 Building vocabularies...")
    train_df["arabizi_new"] = train_df["arabizi_new"].fillna("").astype(str)
    train_df["arabic_new"] = train_df["arabic_new"].fillna("").astype(str)
    val_df["arabizi_new"] = val_df["arabizi_new"].fillna("").astype(str)
    val_df["arabic_new"] = val_df["arabic_new"].fillna("").astype(str)
    
    src_chars = set("".join(train_df["arabizi_new"]))
    tgt_chars = set("".join(train_df["arabic_new"]))
    
    src_stoi = {ch: i + 4 for i, ch in enumerate(sorted(src_chars))}
    src_stoi.update({"<pad>": PAD_IDX, "<sos>": SOS_IDX, "<eos>": EOS_IDX, "<unk>": UNK_IDX})
    
    tgt_stoi = {ch: i + 4 for i, ch in enumerate(sorted(tgt_chars))}
    tgt_stoi.update({"<pad>": PAD_IDX, "<sos>": SOS_IDX, "<eos>": EOS_IDX, "<unk>": UNK_IDX})
    
    src_itos = {v: k for k, v in src_stoi.items()}
    tgt_itos = {v: k for k, v in tgt_stoi.items()}
    
    print(f"  Src vocab: {len(src_stoi)}, Tgt vocab: {len(tgt_stoi)}")
    
    # Datasets
    train_ds = ArabiziDataset(train_df, src_stoi, tgt_stoi, CONFIG["MAX_SRC_LEN"], CONFIG["MAX_TGT_LEN"], epoch=0)
    val_ds = ArabiziDataset(val_df, src_stoi, tgt_stoi, CONFIG["MAX_SRC_LEN"], CONFIG["MAX_TGT_LEN"], epoch=0)
    
    # DataLoaders
    train_loader = DataLoader(
        train_ds, 
        batch_size=CONFIG["BATCH_SIZE"], 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=CONFIG["NUM_WORKERS"],
        pin_memory=True,
        persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=CONFIG["BATCH_SIZE"], 
        shuffle=False, 
        collate_fn=collate_fn,
        num_workers=CONFIG["NUM_WORKERS"],
        pin_memory=True,
        persistent_workers=True
    )
    
    print(f"📊 Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Model
    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi), tgt_vocab=len(tgt_stoi),
        d_model=CONFIG["D_MODEL"], n_heads=CONFIG["N_HEADS"],
        num_encoder_layers=CONFIG["NUM_ENCODER_LAYERS"],
        num_decoder_layers=CONFIG["NUM_DECODER_LAYERS"],
        ff_dim=CONFIG["FF_DIM"], dropout=CONFIG["DROPOUT"]
    ).to(device)
    
    # Initialize model weights
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    print("ℹ️  Skipping torch.compile() (not supported on Windows)")
    
    # Optimizer and criterion
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["LEARNING_RATE"], weight_decay=1e-4)
    for pg in optimizer.param_groups:
        pg["lr"] = 0.0
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.05)
    
    # Scaler for mixed precision
    scaler = GradScaler()
    
    # Calculate total steps for LR scheduling
    total_steps = (len(train_loader) // CONFIG["GRAD_ACCUM_STEPS"]) * CONFIG["NUM_EPOCHS"]
    warmup_steps = int(0.05 * total_steps)
    global_step = 0
    
    # Training history
    history = {
        "train_loss": [], "val_loss": [], "val_cer": [], 
        "val_exact_match": [], "lr": []
    }
    
    best_cer = float('inf')
    
    # Early stopping tracking
    early_stop_counter = 0
    best_epoch = 0
    stopped_early = False
    
    print(f"🚀 Starting training for {CONFIG['NUM_EPOCHS']} epochs...")
    print(f"📈 Total steps: {total_steps}, Warmup steps: {warmup_steps}")
    print(f"⏱️  Early stopping: patience={CONFIG['EARLY_STOP_PATIENCE']}, min_delta={CONFIG['EARLY_STOP_MIN_DELTA']}")
    
    for epoch in range(1, CONFIG["NUM_EPOCHS"] + 1):
        # Update datasets to reflect current epoch for char dropout
        train_ds.epoch = epoch
        val_ds.epoch = epoch
        
        # Train
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler, 
            epoch, CONFIG["NUM_EPOCHS"], CONFIG["GRAD_ACCUM_STEPS"],
            global_step=global_step, total_steps=total_steps, warmup_steps=warmup_steps,
            base_lr=CONFIG["LEARNING_RATE"]
        )
        
        # Validate EVERY epoch for complete curves
        val_loss, val_cer, val_exact_match, sample_preds = evaluate(
            model, val_loader, criterion, device, 
            src_stoi, src_itos, tgt_itos, CONFIG["MAX_TGT_LEN"],
            beam_size=CONFIG["BEAM_SIZE"], use_beam_for_cer=False
        )
        
        # Store metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_cer"].append(val_cer)
        history["val_exact_match"].append(val_exact_match)
        history["lr"].append(get_lr(global_step, total_steps, warmup_steps, CONFIG["LEARNING_RATE"]))
        
        # Log metrics
        log_metrics_to_csv(epoch, {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_cer": val_cer,
            "val_exact_match": val_exact_match,
            "lr": history["lr"][-1]
        }, log_file=output_dir/"train_log.csv")
        
        print(f"\n{'='*70}")
        print(f"Epoch {epoch}/{CONFIG['NUM_EPOCHS']}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Val CER:    {val_cer:.4f}")
        print(f"  Exact Match: {val_exact_match:.2f}%")
        print(f"  LR:         {history['lr'][-1]:.2e}")
        print(f"{'='*70}")
        
        # Print sample predictions (less frequently for speed)
        if epoch <= 5 or epoch % 5 == 0 or epoch == CONFIG["NUM_EPOCHS"]:
            print("\n📝 Sample Predictions:")
            for idx, (src_text, tgt_text, pred_text) in enumerate(sample_preds[:3], 1):
                print(f"\n  [{idx}] Src:  {src_text}")
                print(f"      Tgt:  {tgt_text}")
                print(f"      Pred: {pred_text}")
                print(f"      Match: {'✓' if pred_text == tgt_text else '✗'}")
            print()
        
        # Save best model
        if val_cer < best_cer - CONFIG["EARLY_STOP_MIN_DELTA"]:
            best_cer = val_cer
            best_epoch = epoch
            early_stop_counter = 0  # Reset counter
            torch.save({
                "model_state": model.state_dict(),
                "config": CONFIG,
                "src_stoi": src_stoi,
                "src_itos": src_itos,
                "tgt_stoi": tgt_stoi,
                "tgt_itos": tgt_itos,
                "epoch": epoch,
                "val_cer": val_cer,
            }, output_dir / "best_model.pt")
            print(f"✅ Best model saved! CER: {best_cer:.4f} (improvement: {(val_cer - best_cer):.4f})")
        else:
            early_stop_counter += 1
            print(f"⚠️  No improvement for {early_stop_counter}/{CONFIG['EARLY_STOP_PATIENCE']} epochs (best CER: {best_cer:.4f} at epoch {best_epoch})")
            
            # Check for early stopping
            if early_stop_counter >= CONFIG["EARLY_STOP_PATIENCE"]:
                print(f"\n{'='*70}")
                print(f"🛑 Early stopping triggered!")
                print(f"   No improvement for {CONFIG['EARLY_STOP_PATIENCE']} consecutive epochs")
                print(f"   Best CER: {best_cer:.4f} at epoch {best_epoch}")
                print(f"{'='*70}\n")
                stopped_early = True
                break
        
        # Save checkpoint every 5 epochs
        if epoch % 5 == 0:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "global_step": global_step,
                "epoch": epoch,
                "history": history,
                "config": CONFIG,
                "src_stoi": src_stoi,
                "src_itos": src_itos,
                "tgt_stoi": tgt_stoi,
                "tgt_itos": tgt_itos,
            }, output_dir / f"checkpoint_epoch_{epoch}.pt")
            print(f"💾 Checkpoint saved at epoch {epoch}")
    
    # Final save
    torch.save({
        "model_state": model.state_dict(),
        "config": CONFIG,
        "src_stoi": src_stoi,
        "src_itos": src_itos,
        "tgt_stoi": tgt_stoi,
        "tgt_itos": tgt_itos,
        "epoch": CONFIG["NUM_EPOCHS"],
    }, output_dir / "final_model.pt")
    
    # PLOT ONCE AT THE END - PUBLICATION QUALITY
    print("\n📊 Generating publication-quality plots...")
    plot_metrics(history, save_path=output_dir / "training_plots_full.png")
    
    print(f"\n{'='*70}")
    print(f"🎉 Training completed!")
    if stopped_early:
        print(f"⏱️  Stopped early at epoch {epoch}/{CONFIG['NUM_EPOCHS']}")
    else:
        print(f"✅ Completed all {CONFIG['NUM_EPOCHS']} epochs")
    print(f"📊 Best CER: {best_cer:.4f} (epoch {best_epoch})")
    print(f"📁 All outputs saved in: {output_dir}")
    print(f"📊 Plots saved at:")
    print(f"   - Combined: {output_dir / 'training_plots_full.png'}")
    print(f"   - Individual: {output_dir / 'individual_plots/'}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()