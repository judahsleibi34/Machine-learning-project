"""
Optimized Arabizi→Arabic Transformer with Rule-based Teacher + Seaborn publication plots

What’s improved vs your version:
✅ Faster teacher usage: precompute teacher outputs once (no per-__getitem__ conversion)
✅ Cleaner 2-stage training: train → load best → fine-tune (prevents “peak then collapse”)
✅ Stability: scheduled sampling OFF in fine-tune, smaller LR, optional lower/no char_dropout
✅ Faster data pipeline: persistent workers, pin_memory, non_blocking transfers
✅ Seaborn paper-quality plots: 2x2 panel + individual figures + CSV logging

Run:
  python train_teacher_student_seaborn.py
"""

import math
import os
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

# Seaborn for publication visuals (explicitly requested)
import seaborn as sns
import matplotlib.pyplot as plt

PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


# =============================================================================
# Repro
# =============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


set_seed(42)


# =============================================================================
# Your Rule-based Teacher
# =============================================================================
class ArabiziConverter:
    def __init__(self, dialect: str = "levantine"):
        self.dialect = dialect
        self.BASE_MAP = {
            "b": "ب", "t": "ت", "j": "ج", "d": "د", "r": "ر", "z": "ز", "s": "س",
            "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه",
            "w": "و", "y": "ي", "p": "ب", "c": "ك",
            "v": "ف", "x": "إكس",
            "2": "أ", "3": "ع", "5": "خ", "6": "ط", "7": "ح", "8": "ق", "9": "ص",
        }
        if dialect == "egyptian":
            self.BASE_MAP["g"] = "ج"
        elif dialect == "gulf":
            self.BASE_MAP["g"] = "ق"
        else:
            self.BASE_MAP["g"] = "ج"

        self.COMBO_MAP = {
            "sh": "ش", "ch": "تش", "kh": "خ", "gh": "غ", "th": "ث", "dh": "ذ",
            "ph": "ف", "zh": "ژ", "hi": "هاي",
            "3la": "على", "ma3": "مع", "3am": "عم", "ra7": "راح",
            "2ol": "قول", "2al": "قال", "5alas": "خلص",
            "ba7eb": "بحب", "bukra": "بكرة", "bokra": "بكرة",
            "yom": "يوم", "youm": "يوم", "ba3den": "بعدين", "mafi": "مافي",
            "shu": "شو", "fi": "في",
            "kef": "كيف", "keef": "كيف", "kif": "كيف",
            "shams": "شمس",
        }

        self.WORD_OVERRIDES = {
            "ana": "أنا", "ya": "يا", "ma": "ما",
            "ya3ni": "يعني", "ya3ne": "يعني",
            "salam": "سلام", "mar7aba": "مرحبا",
            "wa7ed": "واحد", "wa7id": "واحد", "tneen": "اتنين", "tnen": "اتنين",
            "tlat": "ثلاثة", "arba3a": "أربعة", "5amse": "خمسة",
            "ktir": "كتير", "kteer": "كتير",
            "shukran": "شكرا", "allah": "الله", "wallah": "والله",
            "inshallah": "إن شاء الله", "inshaallah": "إن شاء الله", "inchallah": "إن شاء الله",
            "yalla": "يلا", "mabrook": "مبروك",
            "kefo": "كيفو", "saba7o": "صباحو", "sba7o": "صباحو",
            "bishara": "بشارة", "sadi2": "صديق", "natoli": "ناتولي",
            "ba3den": "بعدين", "madrase": "مدرسة", "madrasa": "مدرسة",
        }

        self.MAX_COMBO_LEN = max(len(k) for k in self.COMBO_MAP.keys())

    def arabizi_to_arabic(self, text: str) -> str:
        return " ".join(self.map_word(w) for w in str(text).split())

    def map_word(self, word: str) -> str:
        if not word:
            return ""
        orig = word
        w = word.lower()

        if w in self.WORD_OVERRIDES:
            ar = self.WORD_OVERRIDES[w]
            return self._postprocess_word(ar, orig)

        prefix_ar, remainder = self._apply_prefix_rules(w)
        remainder = self._normalize_patterns(remainder)

        suffix_result = self._apply_suffix_rules(remainder)
        if suffix_result is not None:
            return self._postprocess_word(prefix_ar + suffix_result, orig)

        core = self._map_core(remainder)
        return self._postprocess_word(prefix_ar + core, orig)

    def _apply_prefix_rules(self, w: str):
        w = w.lower()
        if (w.startswith("al") or w.startswith("el") or w.startswith("il")) and len(w) > 2:
            return "ال", w[2:]
        if w.startswith("mab7") and len(w) > 4:
            return "ما ", w[2:]
        if w.startswith("ra7") and len(w) > 3:
            return "رح ", w[3:]
        if w.startswith(("7a", "ha")) and len(w) > 2:
            return "ح", w[2:]
        if w.startswith("bi") and len(w) > 2 and w[2] not in ("a", "e", "i", "o", "u"):
            return "ب", w[2:]
        if w.startswith("b") and len(w) > 1 and w[1] not in ("a", "e", "i", "o", "u", "t", "y", "n"):
            return "ب", w[1:]
        if w.startswith("la") and w not in ("la2", "la2a") and len(w) > 2:
            return "ل", w[2:]
        if w.startswith("ya") and len(w) > 2 and w not in ("ya3ni", "ya3ne"):
            return "يا ", w[2:]
        return "", w

    def _normalize_patterns(self, w: str) -> str:
        w = w.lower()
        vowels = "aeiou"
        heavy = "2356789"
        if len(w) == 6 and (w[0] == "b" and w[1] in vowels and w[2] in heavy and w[4] in vowels):
            return "b" + w[2] + w[3] + w[5]
        return w

    def _apply_suffix_rules(self, w: str):
        if not w:
            return None
        w = w.lower()
        vowels = set("aeiou")

        for suf in ("ak", "ek", "ik"):
            if w.endswith(suf) and len(w) > 2:
                base = w[:-2]
                if base and base[-1] in vowels:
                    base = base[:-1]
                return self._map_core(base) + "ك"

        for suf, ar in (("kom", "كم"), ("kon", "كن"), ("hom", "هم"), ("hon", "هن")):
            if w.endswith(suf) and len(w) > 3:
                base = w[:-3]
                if base and base[-1] in vowels:
                    base = base[:-1]
                return self._map_core(base) + ar

        for suf, ar in (("na", "نا"), ("ha", "ها"), ("ni", "ني")):
            if w.endswith(suf) and len(w) > 2:
                return self._map_core(w[:-2]) + ar

        if w.endswith("t") and len(w) > 1:
            return self._map_core(w[:-1]) + "ت"

        return None

    def _postprocess_word(self, ar_word: str, orig_word: str) -> str:
        if not ar_word:
            return ar_word
        w = orig_word.lower()
        if len(w) >= 4 and w[-1] in ("a", "e") and ar_word.endswith("ه"):
            return ar_word[:-1] + "ة"
        return ar_word

    def _map_core(self, w: str) -> str:
        i = 0
        out = ""
        w = w.lower()
        while i < len(w):
            matched = False
            for length in range(self.MAX_COMBO_LEN, 1, -1):
                if i + length <= len(w):
                    chunk = w[i:i + length]
                    if chunk in self.COMBO_MAP:
                        out += self.COMBO_MAP[chunk]
                        i += length
                        matched = True
                        break
            if matched:
                continue

            if i + 1 < len(w):
                pair = w[i:i + 2]
                if pair == "aa":
                    out += "ا"; i += 2; continue
                if pair in ("ee", "ii"):
                    out += "ي"; i += 2; continue
                if pair in ("oo", "ou", "uu"):
                    out += "و"; i += 2; continue

            ch = w[i]
            if ch == "2":
                out += "أ" if i == 0 else "ء"
                i += 1
                continue

            if ch == "a":
                prev = w[i - 1] if i > 0 else ""
                if i == 0 or prev not in "2356789":
                    out += "ا"
                i += 1
                continue

            if ch in ("e", "i", "o", "u"):
                if i == len(w) - 1:
                    out += "ي" if ch in ("e", "i") else "و"
                i += 1
                continue

            out += self.BASE_MAP.get(ch, ch)
            i += 1
        return out


# =============================================================================
# Normalization
# =============================================================================
def normalize_arabic(text: str) -> str:
    text = str(text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ـ", "")
    return " ".join(text.split()).strip()


def normalize_arabizi(text: str) -> str:
    text = str(text).lower().strip()
    # reduce triple repeats: loooool -> lool
    result = []
    for i, ch in enumerate(text):
        if i < 2 or ch != text[i - 1] or ch != text[i - 2]:
            result.append(ch)
    return " ".join("".join(result).split())


# =============================================================================
# CER
# =============================================================================
def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        cur = [i + 1]
        for j, c2 in enumerate(s2):
            ins = prev[j + 1] + 1
            dele = cur[j] + 1
            sub = prev[j] + (c1 != c2)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def compute_cer(pred: str, target: str) -> float:
    if len(target) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return levenshtein_distance(pred, target) / len(target)


# =============================================================================
# Encode / Decode
# =============================================================================
def encode_text(text: str, stoi: Dict[str, int], max_len: int):
    ids = [stoi.get(ch, UNK_IDX) for ch in str(text)]
    ids = ids[: max_len - 1] + [EOS_IDX]
    return ids


def ids_to_text(ids, itos: Dict[int, str]) -> str:
    out = []
    for x in ids:
        x = int(x)
        if x == EOS_IDX:
            break
        if x >= 4:
            out.append(itos.get(x, ""))
    return "".join(out)


# =============================================================================
# Model
# =============================================================================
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
        return self.dropout(x + self.pe[:, : x.size(1)])


class EnhancedTransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model, n_heads, enc_layers, dec_layers, ff_dim, dropout):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD_IDX)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, dec_layers)

        self.out_proj = nn.Linear(d_model, tgt_vocab)
        self.out_proj.weight = self.tgt_embed.weight  # weight tying

    def _subseq_mask(self, sz, device):
        return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, src, tgt, src_key_padding_mask=None, tgt_key_padding_mask=None):
        src_emb = self.pos_enc(self.src_embed(src) * math.sqrt(self.d_model))
        mem = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        tgt_emb = self.pos_enc(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        tgt_mask = self._subseq_mask(tgt.size(1), tgt.device)

        out = self.decoder(
            tgt_emb, mem,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.out_proj(out)


@torch.no_grad()
def greedy_decode(model, src_text, src_stoi, tgt_itos, device, max_len):
    model.eval()
    src_ids = encode_text(src_text, src_stoi, max_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_kpm = src.eq(PAD_IDX)

    src_emb = model.pos_enc(model.src_embed(src) * math.sqrt(model.d_model))
    mem = model.encoder(src_emb, src_key_padding_mask=src_kpm)

    ys = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)
    for _ in range(max_len):
        tgt_emb = model.pos_enc(model.tgt_embed(ys) * math.sqrt(model.d_model))
        tgt_mask = model._subseq_mask(ys.size(1), device)

        out = model.decoder(
            tgt_emb, mem,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=ys.eq(PAD_IDX),
            memory_key_padding_mask=src_kpm,
        )
        next_id = model.out_proj(out[:, -1]).argmax(dim=-1).item()
        if next_id == EOS_IDX:
            break
        ys = torch.cat([ys, torch.tensor([[next_id]], device=device)], dim=1)

    return "".join([tgt_itos.get(i, "") for i in ys[0].tolist()[1:] if i >= 4])


# =============================================================================
# Dataset (optimized teacher use)
# =============================================================================
def char_dropout(s: str, p: float):
    if p <= 0:
        return s
    out = []
    for ch in s:
        if ch != " " and random.random() < p:
            continue
        out.append(ch)
    return "".join(out)


class ArabiziDataset(Dataset):
    """
    Precomputed teacher targets in df["teacher_arabic"] (fast).
    Returns: src_ids, tgt_gt_ids, tgt_teacher_ids
    """
    def __init__(self, df, src_stoi, tgt_stoi, max_src_len, max_tgt_len, epoch=0,
                 teacher_start_epoch=9, teacher_col="teacher_arabic", dropout_after_epoch=3, dropout_p=0.05):
        self.df = df.reset_index(drop=True)
        self.src_stoi = src_stoi
        self.tgt_stoi = tgt_stoi
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.epoch = epoch
        self.teacher_start_epoch = teacher_start_epoch
        self.teacher_col = teacher_col
        self.dropout_after_epoch = dropout_after_epoch
        self.dropout_p = dropout_p

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        src_clean = normalize_arabizi(row["arabizi_new"])
        tgt_gt = normalize_arabic(row["arabic_new"])

        p = 0.0 if self.epoch <= self.dropout_after_epoch else self.dropout_p
        src_aug = char_dropout(src_clean, p=p)

        src_ids = encode_text(src_aug, self.src_stoi, self.max_src_len)
        tgt_gt_ids = encode_text(tgt_gt, self.tgt_stoi, self.max_tgt_len)

        if self.epoch >= self.teacher_start_epoch:
            tgt_teacher = normalize_arabic(row[self.teacher_col])
            tgt_teacher_ids = encode_text(tgt_teacher, self.tgt_stoi, self.max_tgt_len)
        else:
            tgt_teacher_ids = tgt_gt_ids

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_gt_ids, dtype=torch.long),
            torch.tensor(tgt_teacher_ids, dtype=torch.long),
        )


def collate_fn(batch):
    src, gt, tea = zip(*batch)
    sl = [len(x) for x in src]
    gl = [len(x) for x in gt]
    tl = [len(x) for x in tea]

    src_pad = torch.full((len(batch), max(sl)), PAD_IDX, dtype=torch.long)
    gt_pad = torch.full((len(batch), max(gl)), PAD_IDX, dtype=torch.long)
    te_pad = torch.full((len(batch), max(tl)), PAD_IDX, dtype=torch.long)

    for i, (s, g, t) in enumerate(zip(src, gt, tea)):
        src_pad[i, :len(s)] = s
        gt_pad[i, :len(g)] = g
        te_pad[i, :len(t)] = t
    return src_pad, gt_pad, te_pad


# =============================================================================
# LR schedule
# =============================================================================
def get_lr(step, total_steps, warmup_steps, base_lr):
    if step < warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# =============================================================================
# Train/Eval
# =============================================================================
def train_epoch(
    model, loader, optimizer, criterion, device, scaler,
    epoch, global_step, total_steps, warmup_steps, base_lr,
    grad_accum_steps=1,
    teacher_start_epoch=9,
    teacher_beta=0.3,  # weight on teacher CE after start epoch
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    lr = 0.0
    pbar = tqdm(loader, desc=f"Train {epoch}")
    for bi, (src, tgt_gt, tgt_teacher) in enumerate(pbar):
        src = src.to(device, non_blocking=True)
        tgt_gt = tgt_gt.to(device, non_blocking=True)
        tgt_teacher = tgt_teacher.to(device, non_blocking=True)

        B = tgt_gt.size(0)
        tgt_in = torch.cat(
            [torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt_gt[:, :-1]],
            dim=1
        )

        src_kpm = src.eq(PAD_IDX)
        tgt_kpm = tgt_in.eq(PAD_IDX)

        with autocast(device_type=device.type, dtype=amp_dtype):
            logits = model(src, tgt_in, src_kpm, tgt_kpm)
            loss_gt = criterion(logits.reshape(-1, logits.size(-1)), tgt_gt.reshape(-1))

            if epoch >= teacher_start_epoch:
                loss_teacher = criterion(logits.reshape(-1, logits.size(-1)), tgt_teacher.reshape(-1))
                loss = (1 - teacher_beta) * loss_gt + teacher_beta * loss_teacher
            else:
                loss = loss_gt

            loss = loss / grad_accum_steps

        if not torch.isfinite(loss.detach()):
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            continue

        scaler.scale(loss).backward()

        if (bi + 1) % grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

            global_step += 1
            lr = get_lr(global_step, total_steps, warmup_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * grad_accum_steps
        if bi % 20 == 0:
            pbar.set_postfix(loss=f"{loss.item()*grad_accum_steps:.4f}", lr=f"{lr:.2e}")

    return total_loss / max(1, len(loader)), global_step


@torch.no_grad()
def evaluate(model, loader, criterion, device, src_stoi, src_itos, tgt_itos, max_len, num_samples=80):
    model.eval()
    total_loss = 0.0
    cer_scores = []
    exact = 0
    samples = []

    for src, tgt_gt, _ in tqdm(loader, desc="Eval"):
        src = src.to(device, non_blocking=True)
        tgt_gt = tgt_gt.to(device, non_blocking=True)

        B = tgt_gt.size(0)
        tgt_in = torch.cat([torch.full((B, 1), SOS_IDX, device=device, dtype=torch.long), tgt_gt[:, :-1]], dim=1)

        src_kpm = src.eq(PAD_IDX)
        tgt_kpm = tgt_in.eq(PAD_IDX)

        logits = model(src, tgt_in, src_kpm, tgt_kpm)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_gt.reshape(-1))
        total_loss += loss.item()

        if len(cer_scores) < num_samples:
            for i in range(min(B, num_samples - len(cer_scores))):
                src_text = ids_to_text(src[i].tolist(), src_itos)
                tgt_text = ids_to_text(tgt_gt[i].tolist(), tgt_itos)
                pred = greedy_decode(model, src_text, src_stoi, tgt_itos, device, max_len)
                cer = compute_cer(pred, tgt_text)
                cer_scores.append(cer)
                exact += int(pred == tgt_text)
                if len(samples) < 5:
                    samples.append((src_text, tgt_text, pred))

    avg_loss = total_loss / max(1, len(loader))
    avg_cer = float(np.mean(cer_scores)) if cer_scores else 1.0
    exact_pct = (exact / max(1, len(cer_scores))) * 100.0
    return avg_loss, avg_cer, exact_pct, samples


# =============================================================================
# Logging
# =============================================================================
def log_metrics_csv(path: Path, row: dict):
    df = pd.DataFrame([row])
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, mode="w", header=True, index=False)


# =============================================================================
# Seaborn paper plots
# =============================================================================
def set_seaborn_paper_style():
    sns.set_theme(style="whitegrid", context="paper", font="serif")
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.0,
    })


def plot_history_seaborn(history: pd.DataFrame, out_dir: Path, prefix: str):
    """
    Produces:
      - 2x2 combined figure
      - individual plots (loss, cer, exact, lr)
    """
    set_seaborn_paper_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure columns exist
    required = ["epoch", "train_loss", "val_loss", "val_cer", "val_exact", "lr"]
    for c in required:
        if c not in history.columns:
            raise ValueError(f"Missing column in history: {c}")

    # Combined 2x2
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Training Progress — Arabizi → Arabic", y=0.98, fontweight="bold")

    # (a) Loss
    ax = axes[0, 0]
    sns.lineplot(data=history, x="epoch", y="train_loss", ax=ax, label="Train")
    sns.lineplot(data=history, x="epoch", y="val_loss", ax=ax, label="Val")
    ax.set_title("(a) Cross-Entropy Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")

    # (b) CER
    ax = axes[0, 1]
    sns.lineplot(data=history, x="epoch", y=history["val_cer"] * 100.0, ax=ax)
    best_idx = int(history["val_cer"].values.argmin())
    ax.scatter(history.loc[best_idx, "epoch"], history.loc[best_idx, "val_cer"] * 100.0, marker="*", s=180)
    ax.set_title("(b) Validation CER")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CER (%)")

    # (c) Exact Match
    ax = axes[1, 0]
    sns.lineplot(data=history, x="epoch", y="val_exact", ax=ax)
    best_idx = int(history["val_exact"].values.argmax())
    ax.scatter(history.loc[best_idx, "epoch"], history.loc[best_idx, "val_exact"], marker="*", s=180)
    ax.set_title("(c) Exact Match Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)

    # (d) LR
    ax = axes[1, 1]
    sns.lineplot(data=history, x="epoch", y="lr", ax=ax)
    ax.set_yscale("log")
    ax.set_title("(d) Learning Rate Schedule")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR (log)")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / f"{prefix}_paper_2x2.png", bbox_inches="tight")
    plt.close(fig)

    # Individual plots
    def save_single(y, title, ylabel, fname, logy=False):
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        sns.lineplot(data=history, x="epoch", y=y, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        fig.savefig(out_dir / fname, bbox_inches="tight")
        plt.close(fig)

    save_single("train_loss", "Train Loss", "Loss", f"{prefix}_train_loss.png")
    save_single("val_loss", "Val Loss", "Loss", f"{prefix}_val_loss.png")
    # CER in %
    hist2 = history.copy()
    hist2["val_cer_pct"] = hist2["val_cer"] * 100.0
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    sns.lineplot(data=hist2, x="epoch", y="val_cer_pct", ax=ax)
    ax.set_title("Validation CER (%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CER (%)")
    fig.savefig(out_dir / f"{prefix}_val_cer.png", bbox_inches="tight")
    plt.close(fig)

    save_single("val_exact", "Validation Exact Match", "Accuracy (%)", f"{prefix}_val_exact.png")
    save_single("lr", "Learning Rate (log)", "LR", f"{prefix}_lr.png", logy=True)


# =============================================================================
# Main (2-stage: train -> fine-tune)
# =============================================================================
def main():
    from datetime import datetime

    CONFIG = {
        # model
        "D_MODEL": 512,
        "N_HEADS": 8,
        "ENC_LAYERS": 6,
        "DEC_LAYERS": 6,
        "FF_DIM": 2048,
        "DROPOUT": 0.1,

        # data
        "BATCH_SIZE": 64,
        "NUM_WORKERS": 4,
        "MAX_SRC_LEN": 120,
        "MAX_TGT_LEN": 120,

        # stage 1
        "EPOCHS": 30,
        "LR": 8e-5,
        "GRAD_ACCUM": 1,

        # teacher
        "TEACHER_START_EPOCH": 9,
        "TEACHER_BETA": 0.30,
        "DIALECT": "levantine",

        # early stop
        "PATIENCE": 8,
        "MIN_DELTA": 1e-4,

        # stage 2 fine-tune
        "DO_FINETUNE": True,
        "FT_EPOCHS": 10,
        "FT_LR": 2e-5,
        "FT_TEACHER_BETA": 0.40,   # stronger teacher in fine-tune
        "FT_TEACHER_START_EPOCH": 1,  # teacher from start of fine-tune

        # augmentation
        "DROPOUT_AFTER_EPOCH": 3,
        "CHAR_DROPOUT_P": 0.05,
        "FT_CHAR_DROPOUT_P": 0.0,  # stabilize fine-tune (recommended)
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("runs") / f"teacher_student_seaborn_{run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Output:", out_dir)

    # Load data
    df = pd.read_csv("AUTO_FIXED_arabic_arabizi_dataset.csv").dropna(subset=["arabizi_new", "arabic_new"])
    df["arabizi_new"] = df["arabizi_new"].astype(str).apply(normalize_arabizi)
    df["arabic_new"] = df["arabic_new"].astype(str).apply(normalize_arabic)

    # Split
    split_dir = Path("transformer_splits")
    split_dir.mkdir(exist_ok=True)
    train_path = split_dir / "train_split.csv"
    val_path = split_dir / "val_split.csv"
    if train_path.exists() and val_path.exists():
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
    else:
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)

    train_df["arabizi_new"] = train_df["arabizi_new"].astype(str).apply(normalize_arabizi)
    train_df["arabic_new"] = train_df["arabic_new"].astype(str).apply(normalize_arabic)
    val_df["arabizi_new"] = val_df["arabizi_new"].astype(str).apply(normalize_arabizi)
    val_df["arabic_new"] = val_df["arabic_new"].astype(str).apply(normalize_arabic)

    # Precompute teacher targets (fast)
    print("Precomputing teacher outputs...")
    converter = ArabiziConverter(dialect=CONFIG["DIALECT"])

    def rule_teacher(x: str) -> str:
        return normalize_arabic(converter.arabizi_to_arabic(normalize_arabizi(x)))

    train_df["teacher_arabic"] = train_df["arabizi_new"].apply(rule_teacher)
    val_df["teacher_arabic"] = val_df["arabizi_new"].apply(rule_teacher)

    # Vocab (include teacher chars to avoid UNK explosion)
    src_chars = set("".join(train_df["arabizi_new"]))
    tgt_chars = set("".join(train_df["arabic_new"])) | set("".join(train_df["teacher_arabic"]))

    src_stoi = {ch: i + 4 for i, ch in enumerate(sorted(src_chars))}
    src_stoi.update({"<pad>": PAD_IDX, "<sos>": SOS_IDX, "<eos>": EOS_IDX, "<unk>": UNK_IDX})
    tgt_stoi = {ch: i + 4 for i, ch in enumerate(sorted(tgt_chars))}
    tgt_stoi.update({"<pad>": PAD_IDX, "<sos>": SOS_IDX, "<eos>": EOS_IDX, "<unk>": UNK_IDX})
    src_itos = {v: k for k, v in src_stoi.items()}
    tgt_itos = {v: k for k, v in tgt_stoi.items()}

    # Datasets/loaders
    train_ds = ArabiziDataset(
        train_df, src_stoi, tgt_stoi, CONFIG["MAX_SRC_LEN"], CONFIG["MAX_TGT_LEN"],
        epoch=0, teacher_start_epoch=CONFIG["TEACHER_START_EPOCH"],
        dropout_after_epoch=CONFIG["DROPOUT_AFTER_EPOCH"], dropout_p=CONFIG["CHAR_DROPOUT_P"]
    )
    val_ds = ArabiziDataset(
        val_df, src_stoi, tgt_stoi, CONFIG["MAX_SRC_LEN"], CONFIG["MAX_TGT_LEN"],
        epoch=0, teacher_start_epoch=CONFIG["TEACHER_START_EPOCH"],
        dropout_after_epoch=CONFIG["DROPOUT_AFTER_EPOCH"], dropout_p=0.0
    )

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, collate_fn=collate_fn,
        num_workers=CONFIG["NUM_WORKERS"], pin_memory=True,
        persistent_workers=(CONFIG["NUM_WORKERS"] > 0)
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, collate_fn=collate_fn,
        num_workers=CONFIG["NUM_WORKERS"], pin_memory=True,
        persistent_workers=(CONFIG["NUM_WORKERS"] > 0)
    )

    # Model
    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi), tgt_vocab=len(tgt_stoi),
        d_model=CONFIG["D_MODEL"], n_heads=CONFIG["N_HEADS"],
        enc_layers=CONFIG["ENC_LAYERS"], dec_layers=CONFIG["DEC_LAYERS"],
        ff_dim=CONFIG["FF_DIM"], dropout=CONFIG["DROPOUT"]
    ).to(device)

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    # Optional: torch.compile on Linux (skip on Windows)
    if hasattr(torch, "compile") and os.name != "nt":
        try:
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception:
            pass

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.05)
    scaler = GradScaler()

    # ---------------------
    # Stage 1 training
    # ---------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["LR"], weight_decay=1e-4)
    total_steps = (len(train_loader) // max(1, CONFIG["GRAD_ACCUM"])) * CONFIG["EPOCHS"]
    warmup_steps = int(0.05 * total_steps)
    global_step = 0

    best_cer = float("inf")
    best_epoch = 0
    no_improve = 0

    hist_rows = []
    csv_log = out_dir / "stage1_metrics.csv"

    print("Stage 1 training...")
    for epoch in range(1, CONFIG["EPOCHS"] + 1):
        train_ds.epoch = epoch
        val_ds.epoch = epoch

        tr_loss, global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler,
            epoch, global_step, total_steps, warmup_steps, CONFIG["LR"],
            grad_accum_steps=CONFIG["GRAD_ACCUM"],
            teacher_start_epoch=CONFIG["TEACHER_START_EPOCH"],
            teacher_beta=CONFIG["TEACHER_BETA"]
        )
        va_loss, va_cer, va_exact, samples = evaluate(
            model, val_loader, criterion, device, src_stoi, src_itos, tgt_itos,
            max_len=CONFIG["MAX_TGT_LEN"]
        )
        lr_now = get_lr(global_step, total_steps, warmup_steps, CONFIG["LR"])

        row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "val_cer": va_cer, "val_exact": va_exact, "lr": lr_now}
        hist_rows.append(row)
        log_metrics_csv(csv_log, row)

        print(f"Epoch {epoch:02d} | tr {tr_loss:.4f} | va {va_loss:.4f} | cer {va_cer:.4f} | exact {va_exact:.2f}%")

        if va_cer < best_cer - CONFIG["MIN_DELTA"]:
            best_cer = va_cer
            best_epoch = epoch
            no_improve = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "best_cer": best_cer,
                        "src_stoi": src_stoi, "src_itos": src_itos, "tgt_stoi": tgt_stoi, "tgt_itos": tgt_itos,
                        "config": CONFIG}, out_dir / "stage1_best_model.pt")
        else:
            no_improve += 1
            if no_improve >= CONFIG["PATIENCE"]:
                print("Early stopping.")
                break

    hist_df = pd.DataFrame(hist_rows)
    plot_history_seaborn(hist_df, out_dir, prefix="stage1")

    # ---------------------
    # Stage 2 fine-tune
    # ---------------------
    if CONFIG["DO_FINETUNE"]:
        print("Stage 2 fine-tune from best...")
        ckpt = torch.load(out_dir / "stage1_best_model.pt", map_location=device)
        model.load_state_dict(ckpt["model_state"])

        # Stabilize: turn off char_dropout during fine-tune
        train_ds.dropout_p = CONFIG["FT_CHAR_DROPOUT_P"]
        val_ds.dropout_p = 0.0

        optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["FT_LR"], weight_decay=1e-4)
        total_steps = (len(train_loader) // max(1, CONFIG["GRAD_ACCUM"])) * CONFIG["FT_EPOCHS"]
        warmup_steps = int(0.05 * total_steps)
        global_step = 0

        best_cer_ft = float("inf")
        no_improve = 0
        hist_rows = []
        csv_log = out_dir / "stage2_metrics.csv"

        for epoch in range(1, CONFIG["FT_EPOCHS"] + 1):
            # teacher from epoch 1 of finetune
            train_ds.epoch = epoch
            val_ds.epoch = epoch

            tr_loss, global_step = train_epoch(
                model, train_loader, optimizer, criterion, device, scaler,
                epoch, global_step, total_steps, warmup_steps, CONFIG["FT_LR"],
                grad_accum_steps=CONFIG["GRAD_ACCUM"],
                teacher_start_epoch=CONFIG["FT_TEACHER_START_EPOCH"],
                teacher_beta=CONFIG["FT_TEACHER_BETA"]
            )
            va_loss, va_cer, va_exact, _ = evaluate(
                model, val_loader, criterion, device, src_stoi, src_itos, tgt_itos,
                max_len=CONFIG["MAX_TGT_LEN"]
            )
            lr_now = get_lr(global_step, total_steps, warmup_steps, CONFIG["FT_LR"])

            row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "val_cer": va_cer, "val_exact": va_exact, "lr": lr_now}
            hist_rows.append(row)
            log_metrics_csv(csv_log, row)

            print(f"FT {epoch:02d} | tr {tr_loss:.4f} | va {va_loss:.4f} | cer {va_cer:.4f} | exact {va_exact:.2f}%")

            if va_cer < best_cer_ft - CONFIG["MIN_DELTA"]:
                best_cer_ft = va_cer
                no_improve = 0
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "best_cer": best_cer_ft,
                            "src_stoi": src_stoi, "src_itos": src_itos, "tgt_stoi": tgt_stoi, "tgt_itos": tgt_itos,
                            "config": CONFIG}, out_dir / "stage2_best_model.pt")
            else:
                no_improve += 1
                if no_improve >= max(3, CONFIG["PATIENCE"] // 2):
                    print("Fine-tune early stopping.")
                    break

        hist_df = pd.DataFrame(hist_rows)
        plot_history_seaborn(hist_df, out_dir, prefix="stage2_finetune")

    print("Done. Outputs:", out_dir)


if __name__ == "__main__":
    main()
