import os
import math
import random
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

# ====== Seaborn publication plots ======
import seaborn as sns
import matplotlib.pyplot as plt

# ----------------------------
# Special tokens
# ----------------------------
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


# ----------------------------
# Reproducibility
# ----------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

set_seed(42)


# ----------------------------
# Normalization (same as Stage 1)
# ----------------------------
def normalize_arabic(text: str) -> str:
    text = text.replace('أ', 'ا').replace('إ', 'ا').replace('آ', 'ا')
    text = text.replace('ى', 'ي')
    text = text.replace('ـ', '')
    text = ' '.join(text.split())
    return text.strip()

def normalize_arabizi(text: str) -> str:
    text = str(text).lower().strip()
    result = []
    for i, ch in enumerate(text):
        if i < 2 or ch != text[i-1] or ch != text[i-2]:
            result.append(ch)
    text = ' '.join(''.join(result).split())
    return text


# ----------------------------
# Encoding / decoding
# ----------------------------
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


# ----------------------------
# CER (same as Stage 1)
# ----------------------------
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


# ----------------------------
# Model (same architecture)
# ----------------------------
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
    def __init__(self, src_vocab, tgt_vocab, d_model, n_heads,
                 num_encoder_layers, num_decoder_layers, ff_dim, dropout):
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


# ----------------------------
# Rule-based teacher (yours)
# ----------------------------
class ArabiziConverter:
    def __init__(self, dialect: str = "levantine"):
        self.dialect = dialect
        self.BASE_MAP = {
            "b": "ب","t": "ت","j": "ج","d": "د","r": "ر","z": "ز","s": "س",
            "f": "ف","q": "ق","k": "ك","l": "ل","m": "م","n": "ن","h": "ه",
            "w": "و","y": "ي","p": "ب","c": "ك","v": "ف","x": "إكس",
            "2": "أ","3": "ع","5": "خ","6": "ط","7": "ح","8": "ق","9": "ص",
        }
        if dialect == "egyptian":
            self.BASE_MAP["g"] = "ج"
        elif dialect == "gulf":
            self.BASE_MAP["g"] = "ق"
        else:
            self.BASE_MAP["g"] = "ج"

        self.COMBO_MAP = {
            "sh": "ش","ch": "تش","kh": "خ","gh": "غ","th": "ث","dh": "ذ",
            "ph": "ف","zh": "ژ","hi":"هاي",
            "3la": "على","ma3": "مع","3am": "عم","ra7": "راح","2ol": "قول",
            "2al": "قال","5alas": "خلص",
            "ba7eb": "بحب","bukra": "بكرة","bokra": "بكرة","yom": "يوم",
            "youm": "يوم","ba3den": "بعدين","mafi": "مافي","shu": "شو","fi": "في",
            "kef": "كيف","keef": "كيف","kif": "كيف",
            "shams": "شمس",
        }

        self.WORD_OVERRIDES = {
            "ana": "أنا","ya": "يا","ma": "ما",
            "ya3ni": "يعني","ya3ne": "يعني",
            "salam": "سلام","mar7aba": "مرحبا",
            "wa7ed": "واحد","wa7id": "واحد","tneen": "اتنين","tnen": "اتنين",
            "tlat": "ثلاثة","arba3a": "أربعة","5amse": "خمسة",
            "ktir": "كتير","kteer": "كتير",
            "shukran": "شكرا","allah": "الله","wallah": "والله",
            "inshallah": "إن شاء الله","inshaallah": "إن شاء الله","inchallah": "إن شاء الله",
            "yalla": "يلا","mabrook": "مبروك",
            "kefo": "كيفو","saba7o": "صباحو","sba7o": "صباحو","bishara": "بشارة",
            "sadi2": "صديق","natoli": "ناتولي",
            "ba3den": "بعدين","madrase": "مدرسة","madrasa": "مدرسة",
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
            return self._postprocess_word(self.WORD_OVERRIDES[w], orig)

        prefix_ar, remainder = self._apply_prefix_rules(w)
        remainder = self._normalize_patterns(remainder)

        suffix_result = self._apply_suffix_rules(remainder)
        if suffix_result is not None:
            ar = prefix_ar + suffix_result
            return self._postprocess_word(ar, orig)

        core = self._map_core(remainder)
        ar = prefix_ar + core
        return self._postprocess_word(ar, orig)

    def _apply_prefix_rules(self, w: str):
        w = w.lower()
        if (w.startswith("al") or w.startswith("el") or w.startswith("il")) and len(w) > 2:
            return "ال", w[2:]
        if w.startswith("mab7") and len(w) > 4:
            return "ما ", w[2:]
        if w.startswith("ra7") and len(w) > 3:
            return "رح ", w[3:]
        if w.startswith("7a") and len(w) > 2:
            return "ح", w[2:]
        if w.startswith("ha") and len(w) > 2:
            return "ح", w[2:]
        if w.startswith("bi") and len(w) > 2 and w[2] not in ("a","e","i","o","u"):
            return "ب", w[2:]
        if (w.startswith("b") and len(w) > 1 and w[1] not in ("a","e","i","o","u","t","y","n")):
            return "ب", w[1:]
        if w.startswith("la") and w not in ("la2","la2a") and len(w) > 2:
            return "ل", w[2:]
        if w.startswith("ya") and len(w) > 2 and w not in ("ya3ni","ya3ne"):
            return "يا ", w[2:]
        return "", w

    def _normalize_patterns(self, w: str) -> str:
        w = w.lower()
        vowels = "aeiou"
        heavy = "2356789"
        if len(w) == 6:
            if (w[0] == "b" and w[1] in vowels and w[2] in heavy and w[4] in vowels):
                c1 = w[3]; c2 = w[5]
                return "b" + w[2] + c1 + c2
        if len(w) == 7:
            XY = w[:2]
            if (XY in ("bt","by","bn","mn") and w[2] in vowels and w[3] in heavy and w[5] in vowels):
                c1 = w[4]; c2 = w[6]
                return XY + w[3] + c1 + c2
        if len(w) == 5:
            if (w[0] in heavy and w[1] in vowels and w[3] in vowels):
                c1 = w[2]; c2 = w[4]
                return w[0] + c1 + c2
        if len(w) == 5:
            if (w[0] in heavy and w[1] not in vowels and w[2] in vowels and w[3] not in vowels and w[4] == "t"):
                return w[0] + w[1] + w[3] + "t"
        if len(w) == 5:
            if (w[0] == "b" and w[1] in vowels and w[2] in heavy and w[4] in vowels):
                return "b" + w[2] + w[3] + w[4]
        if len(w) == 6:
            XY = w[:2]
            if (XY in ("bt","by","bn","mn") and w[2] in vowels and w[3] in heavy and w[5] in vowels):
                return XY + w[3] + w[4] + w[5]
        return w

    def _apply_suffix_rules(self, w: str):
        if not w:
            return None
        w = w.lower()
        vowels = set("aeiou")
        for suf in ("ak","ek","ik"):
            if w.endswith(suf) and len(w) > 2:
                base = w[:-2]
                if base and base[-1] in vowels:
                    base = base[:-1]
                return self._map_core(base) + "ك"
        for suf, ar in (("kom","كم"),("kon","كن")):
            if w.endswith(suf) and len(w) > 3:
                base = w[:-3]
                if base and base[-1] in vowels:
                    base = base[:-1]
                return self._map_core(base) + ar
        for suf, ar in (("hom","هم"),("hon","هن")):
            if w.endswith(suf) and len(w) > 3:
                base = w[:-3]
                if base and base[-1] in vowels:
                    base = base[:-1]
                return self._map_core(base) + ar
        for suf, ar in (("na","نا"),("ha","ها"),("ni","ني")):
            if w.endswith(suf) and len(w) > 2:
                base = w[:-2]
                return self._map_core(base) + ar
        if w.endswith("ti") and len(w) > 2:
            return self._map_core(w[:-2]) + "تِ"
        if w.endswith("to") and len(w) > 2:
            return self._map_core(w[:-2]) + "توا"
        if w.endswith("t") and len(w) > 1:
            return self._map_core(w[:-1]) + "ت"
        return None

    def _postprocess_word(self, ar_word: str, orig_word: str) -> str:
        if not ar_word:
            return ar_word
        w = orig_word.lower()
        if len(w) >= 4 and w[-1] in ("a","e"):
            if ar_word[-1] == "ه":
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
                    chunk = w[i:i+length]
                    if chunk in self.COMBO_MAP:
                        out += self.COMBO_MAP[chunk]
                        i += length
                        matched = True
                        break
            if matched:
                continue

            ch = w[i]

            if i + 1 < len(w):
                pair = w[i:i+2]
                if pair == "aa":
                    out += "ا"; i += 2; continue
                if pair in ("ee","ii"):
                    out += "ي"; i += 2; continue
                if pair in ("oo","ou","uu"):
                    out += "و"; i += 2; continue

            if ch == "2":
                if i == 0:
                    out += "أ"
                else:
                    next_ch = w[i+1] if i + 1 < len(w) else ""
                    if next_ch in ("e","i"):
                        out += "ئ"
                    elif next_ch in ("o","u"):
                        out += "ؤ"
                    else:
                        out += "ء"
                i += 1
                continue

            if ch == "a":
                prev = w[i-1] if i > 0 else ""
                if i == 0 or prev not in "2356789":
                    out += "ا"
                i += 1
                continue

            if ch in ("e","i","o","u"):
                if i == len(w) - 1:
                    if ch in ("e","i"):
                        out += "ي"
                    elif ch in ("o","u"):
                        out += "و"
                i += 1
                continue

            out += self.BASE_MAP.get(ch, ch)
            i += 1
        return out


# ----------------------------
# Dataset (Stage-2: no char-dropout)
# ----------------------------
class PairDataset(Dataset):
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


# ----------------------------
# Decoding for CER evaluation
# ----------------------------
@torch.no_grad()
def greedy_decode(model, src, src_key_padding_mask, tgt_itos, max_len: int):
    model.eval()
    device = src.device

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


# ----------------------------
# Distillation loss helpers
# ----------------------------
def kl_div_loss(student_logits, teacher_logits, temperature: float):
    # KL( teacher || student ) with temperature
    # Shapes: [B, T, V]
    t = temperature
    s_logp = torch.log_softmax(student_logits / t, dim=-1)
    t_prob = torch.softmax(teacher_logits / t, dim=-1)
    return torch.nn.functional.kl_div(s_logp, t_prob, reduction="batchmean") * (t * t)


# ----------------------------
# Train/eval Stage 2
# ----------------------------
@torch.no_grad()
def build_teacher_logits(converter: ArabiziConverter, src_text: str, tgt_stoi: Dict[str, int], max_len: int, vocab_size: int):
    """
    Build a 'teacher distribution' as one-hot logits over target chars (rule-based output).
    We create logits with large value for teacher token, small for others.
    """
    teacher_text = normalize_arabic(converter.arabizi_to_arabic(src_text))
    teacher_ids = encode_text(teacher_text, tgt_stoi, max_len)
    # convert to logits [T, V]
    logits = torch.full((len(teacher_ids), vocab_size), -8.0, dtype=torch.float32)
    for t, tok in enumerate(teacher_ids):
        tok = int(tok)
        logits[t, tok] = 8.0
    return teacher_ids, logits


@torch.no_grad()
def evaluate(model, loader, criterion, device, tgt_itos, max_tgt_len, max_eval_samples: int = 400):
    model.eval()
    total_loss = 0.0
    cer_scores = []
    exact = 0
    seen = 0

    for src, tgt in tqdm(loader, desc="Eval", leave=False):
        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)

        B = tgt.size(0)
        tgt_in = torch.cat([torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt[:, :-1]], dim=1)

        src_pad = src.eq(PAD_IDX)
        tgt_pad = tgt_in.eq(PAD_IDX)

        logits = model(src, tgt_in, src_pad, tgt_pad)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        total_loss += float(loss.item())

        # CER samples (keep it lightweight)
        for i in range(B):
            if seen >= max_eval_samples:
                break
            pred = greedy_decode(model, src[i:i+1], src_pad[i:i+1], tgt_itos, max_tgt_len)
            gold = ids_to_text(tgt[i].tolist(), tgt_itos)
            c = compute_cer(pred, gold)
            cer_scores.append(c)
            exact += int(pred == gold)
            seen += 1

    avg_loss = total_loss / max(1, len(loader))
    avg_cer = float(np.mean(cer_scores)) if cer_scores else 0.0
    exact_pct = (exact / max(1, len(cer_scores))) * 100.0 if cer_scores else 0.0
    return avg_loss, avg_cer, exact_pct


def stage2_train(
    run_dir: Path,
    stage1_ckpt_path: Path,
    csv_path: Path,
    max_src_len: int = 120,
    max_tgt_len: int = 120,
    batch_size: int = 64,
    num_workers: int = 4,
    epochs: int = 8,
    lr: float = 2e-5,
    alpha_hard: float = 0.6,      # weight of hard CE vs teacher KL
    temperature: float = 2.0,
    label_smoothing: float = 0.03,
    dialect: str = "levantine",
):
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Device:", device)

    # Load stage1 checkpoint (contains vocab + config)
    ckpt = torch.load(stage1_ckpt_path, map_location="cpu")
    config = ckpt.get("config", {}) or {}   # always dict

    src_stoi = ckpt["src_stoi"]
    src_itos = ckpt["src_itos"]
    tgt_stoi = ckpt["tgt_stoi"]
    tgt_itos = ckpt["tgt_itos"]

    # ---- Backward-compatible config mapping (Stage1 -> Stage2 script) ----
    config = dict(config)
    config.setdefault("D_MODEL", 512)
    config.setdefault("N_HEADS", 8)
    config.setdefault("FF_DIM", 2048)
    config.setdefault("DROPOUT", 0.1)

    if "NUM_ENCODER_LAYERS" not in config:
        config["NUM_ENCODER_LAYERS"] = config.get("ENC_LAYERS", 6)
    if "NUM_DECODER_LAYERS" not in config:
        config["NUM_DECODER_LAYERS"] = config.get("DEC_LAYERS", 6)

    print("Stage2 using config:",
          {k: config[k] for k in ["D_MODEL","N_HEADS","NUM_ENCODER_LAYERS","NUM_DECODER_LAYERS","FF_DIM","DROPOUT"]})

    # ✅ Build model + load Stage1 weights
    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi),
        tgt_vocab=len(tgt_stoi),
        d_model=config["D_MODEL"],
        n_heads=config["N_HEADS"],
        num_encoder_layers=config["NUM_ENCODER_LAYERS"],
        num_decoder_layers=config["NUM_DECODER_LAYERS"],
        ff_dim=config["FF_DIM"],
        dropout=config["DROPOUT"],
    ).to(device)

    model.load_state_dict(ckpt["model_state"], strict=True)
    print(f"Loaded Stage-1 best model: {stage1_ckpt_path}")

    # Data
    df = pd.read_csv(csv_path).dropna(subset=["arabizi_new", "arabic_new"])
    df = df[(df["arabizi_new"].astype(str).str.len() > 0) & (df["arabic_new"].astype(str).str.len() > 0)]
    df["arabizi_new"] = df["arabizi_new"].astype(str).apply(normalize_arabizi)
    df["arabic_new"] = df["arabic_new"].astype(str).apply(normalize_arabic)

    # Use same split files if they exist (recommended)
    split_dir = Path("transformer_splits")
    train_split_path = split_dir / "train_split.csv"
    val_split_path = split_dir / "val_split.csv"
    if train_split_path.exists() and val_split_path.exists():
        train_df = pd.read_csv(train_split_path).dropna(subset=["arabizi_new", "arabic_new"])
        val_df = pd.read_csv(val_split_path).dropna(subset=["arabizi_new", "arabic_new"])
    else:
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)

    train_ds = PairDataset(train_df, src_stoi, tgt_stoi, max_src_len, max_tgt_len)
    val_ds = PairDataset(val_df, src_stoi, tgt_stoi, max_src_len, max_tgt_len)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0),
    )

    # Optimizer / loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hard_ce = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=label_smoothing)

    scaler = GradScaler(enabled=torch.cuda.is_available())

    # Teacher
    converter = ArabiziConverter(dialect=dialect)
    vocab_size = len(tgt_stoi)

    # Logging
    history = []
    best_cer = float("inf")

    # AMP dtype
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0

        pbar = tqdm(train_loader, desc=f"Stage2 Train {ep}", leave=True)
        for src, tgt in pbar:
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            B = tgt.size(0)
            tgt_in = torch.cat([torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt[:, :-1]], dim=1)
            src_pad = src.eq(PAD_IDX)
            tgt_pad = tgt_in.eq(PAD_IDX)

            # Build teacher logits per sample (rule-based) -> pad to batch length
            # We compute teacher at text level to keep it faithful to your rules
            # then convert to teacher "logits" distribution
            teacher_logits_batch = []
            maxT = tgt_in.size(1)

            # Convert src ids -> text
            for i in range(B):
                src_text = ids_to_text(src[i].tolist(), src_itos)
                _, tlog = build_teacher_logits(converter, src_text, tgt_stoi, max_len=maxT, vocab_size=vocab_size)
                # pad/truncate to maxT
                if tlog.size(0) < maxT:
                    pad = torch.full((maxT - tlog.size(0), vocab_size), -8.0)
                    tlog = torch.cat([tlog, pad], dim=0)
                else:
                    tlog = tlog[:maxT]
                teacher_logits_batch.append(tlog)

            teacher_logits = torch.stack(teacher_logits_batch, dim=0).to(device)  # [B, T, V]

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                student_logits = model(src, tgt_in, src_pad, tgt_pad)  # [B,T,V]

                # Hard loss vs ground truth
                hard_loss = hard_ce(student_logits.reshape(-1, student_logits.size(-1)), tgt.reshape(-1))

                # Soft distillation loss
                soft_loss = kl_div_loss(student_logits, teacher_logits, temperature=temperature)

                loss = alpha_hard * hard_loss + (1.0 - alpha_hard) * soft_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # Evaluate
        val_loss, val_cer, val_exact = evaluate(model, val_loader, hard_ce, device, tgt_itos, max_tgt_len, max_eval_samples=500)
        row = {
            "epoch": ep,
            "train_loss": total / max(1, len(train_loader)),
            "val_loss": val_loss,
            "val_cer": val_cer,
            "val_exact": val_exact,
            "lr": lr,
            "alpha_hard": alpha_hard,
            "temperature": temperature
        }
        history.append(row)
        print(f"[Stage2] Ep {ep:02d} | tr {row['train_loss']:.4f} | va {val_loss:.4f} | cer {val_cer:.4f} | exact {val_exact:.2f}%")

        # Save last
        torch.save({
            "model_state": model.state_dict(),
            "config": config,
            "src_stoi": src_stoi, "src_itos": src_itos,
            "tgt_stoi": tgt_stoi, "tgt_itos": tgt_itos,
            "stage2_epoch": ep,
            "stage1_source": str(stage1_ckpt_path),
            "history": history
        }, run_dir / "stage2_last.pt")

        # Save best by CER
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "src_stoi": src_stoi, "src_itos": src_itos,
                "tgt_stoi": tgt_stoi, "tgt_itos": tgt_itos,
                "stage2_epoch": ep,
                "best_val_cer": best_cer,
                "stage1_source": str(stage1_ckpt_path),
                "history": history
            }, run_dir / "stage2_best_model.pt")
            print(f"✅ Saved new Stage-2 best: CER={best_cer:.4f}")

        # Log CSV
        pd.DataFrame(history).to_csv(run_dir / "stage2_log.csv", index=False)

    # ---- Seaborn plots (paper style) ----
    dfh = pd.DataFrame(history)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.lineplot(ax=axes[0], data=dfh, x="epoch", y="train_loss", label="train")
    sns.lineplot(ax=axes[0], data=dfh, x="epoch", y="val_loss", label="val")
    axes[0].set_title("Loss (Stage 2)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy / Mixed Loss")

    dfh["val_cer_pct"] = dfh["val_cer"] * 100
    sns.lineplot(ax=axes[1], data=dfh, x="epoch", y="val_cer_pct")
    axes[1].set_title("CER % (Stage 2)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CER (%)")

    sns.lineplot(ax=axes[2], data=dfh, x="epoch", y="val_exact")
    axes[2].set_title("Exact Match % (Stage 2)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Exact (%)")

    plt.tight_layout()
    fig.savefig(run_dir / "stage2_plots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\nDone.")
    print("Stage-2 outputs saved in:", run_dir)
    print(" - stage2_best_model.pt")
    print(" - stage2_last.pt")
    print(" - stage2_log.csv")
    print(" - stage2_plots.png")


if __name__ == "__main__":
    # ====== CHANGE THESE 3 PATHS ONLY ======
    STAGE1_RUN = Path(r"runs\teacher_student_seaborn_20251219_091716")
    RUN_DIR = STAGE1_RUN / "stage2_run"                 # ✅ stage2 outputs here
    STAGE1_BEST = Path(r"runs\teacher_student_seaborn_20251219_091716\stage1_best_model.pt")
    CSV_PATH = Path(r"AUTO_FIXED_arabic_arabizi_dataset.csv")

    assert STAGE1_BEST.exists(), f"Missing: {STAGE1_BEST}"
    assert CSV_PATH.exists(), f"Missing: {CSV_PATH}"

    stage2_train(
        run_dir=RUN_DIR,
        stage1_ckpt_path=STAGE1_BEST,
        csv_path=CSV_PATH,
        max_src_len=120,
        max_tgt_len=120,
        batch_size=64,
        num_workers=4,
        epochs=8,
        lr=2e-5,
        alpha_hard=0.6,
        temperature=2.0,
        label_smoothing=0.03,
        dialect="levantine",
    )
