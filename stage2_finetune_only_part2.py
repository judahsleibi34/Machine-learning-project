"""
COMPLETE Stage 2 Fixed - Ready to Run
======================================
Combines:
1. Optimized ArabiziConverter (67k sentences/sec)
2. Masked KL loss (only valid positions)
3. Adaptive alpha schedule
4. Early stopping
"""

import os
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

import seaborn as sns
import matplotlib.pyplot as plt

# ====== Configuration ======
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

set_seed(42)


# ====== Normalization ======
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


# ====== Encoding / Decoding ======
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


# ====== CER Metric ======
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


# ====== Model Architecture ======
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


# ====== Optimized Arabizi Converter (Embedded) ======
class TrieNode:
    __slots__ = ['children', 'value']
    def __init__(self):
        self.children = {}
        self.value = None

class ArabiziConverter:
    __slots__ = ['dialect', 'BASE_MAP', 'COMBO_MAP', 'WORD_OVERRIDES',
                 'MAX_COMBO_LEN', '_combo_trie', '_vowels', '_heavy']
    
    def __init__(self, dialect: str = "levantine"):
        self.dialect = dialect
        self.BASE_MAP = {
            "b": "ب", "t": "ت", "j": "ج", "d": "د", "r": "ر",
            "z": "ز", "s": "س", "f": "ف", "q": "ق", "k": "ك",
            "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و",
            "y": "ي", "p": "ب", "c": "ك", "v": "ف", "x": "إكس",
            "2": "أ", "3": "ع", "5": "خ", "6": "ط", "7": "ح",
            "8": "ق", "9": "ص",
        }
        self.BASE_MAP["g"] = "ج" if dialect in ("levantine", "egyptian") else "ق"
        
        self.COMBO_MAP = {
            "sh": "ش", "ch": "تش", "kh": "خ", "gh": "غ", "th": "ث",
            "dh": "ذ", "ph": "ف", "zh": "ژ", "hi": "هاي",
            "3la": "على", "ma3": "مع", "3am": "عم", "ra7": "راح",
            "2ol": "قول", "2al": "قال", "5alas": "خلص", "ba7eb": "بحب",
            "bukra": "بكرة", "bokra": "بكرة", "yom": "يوم", "youm": "يوم",
            "ba3den": "بعدين", "mafi": "مافي", "shu": "شو", "fi": "في",
            "kef": "كيف", "keef": "كيف", "kif": "كيف", "shams": "شمس",
        }
        
        self.WORD_OVERRIDES = {
            "ana": "أنا", "ya": "يا", "ma": "ما", "ya3ni": "يعني", "ya3ne": "يعني",
            "salam": "سلام", "mar7aba": "مرحبا", "wa7ed": "واحد", "wa7id": "واحد",
            "tneen": "اتنين", "tnen": "اتنين", "tlat": "ثلاثة", "arba3a": "أربعة",
            "5amse": "خمسة", "ktir": "كتير", "kteer": "كتير", "shukran": "شكرا",
            "allah": "الله", "wallah": "والله", "inshallah": "إن شاء الله",
            "inshaallah": "إن شاء الله", "inchallah": "إن شاء الله",
            "yalla": "يلا", "mabrook": "مبروك", "kefo": "كيفو",
            "saba7o": "صباحو", "sba7o": "صباحو", "bishara": "بشارة",
            "sadi2": "صديق", "natoli": "ناتولي", "ba3den": "بعدين",
            "madrase": "مدرسة", "madrasa": "مدرسة",
        }
        
        self.MAX_COMBO_LEN = max(len(k) for k in self.COMBO_MAP.keys())
        self._vowels = frozenset("aeiou")
        self._heavy = frozenset("2356789")
        self._combo_trie = self._build_trie()
    
    def _build_trie(self):
        root = TrieNode()
        for pattern, result in self.COMBO_MAP.items():
            node = root
            for char in pattern:
                if char not in node.children:
                    node.children[char] = TrieNode()
                node = node.children[char]
            node.value = result
        return root
    
    def arabizi_to_arabic(self, text: str) -> str:
        if not text:
            return ""
        return " ".join([self.map_word(w) for w in text.split()])
    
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
            return self._postprocess_word(prefix_ar + suffix_result, orig)
        
        core = self._map_core(remainder)
        return self._postprocess_word(prefix_ar + core, orig)
    
    def _apply_prefix_rules(self, w: str) -> Tuple[str, str]:
        wlen = len(w)
        if wlen > 2:
            if w[:2] in ("al", "el", "il"):
                return "ال", w[2:]
            if w[:2] in ("7a", "ha"):
                return "ح", w[2:]
            if w[:2] == "bi" and w[2] not in self._vowels:
                return "ب", w[2:]
            if w[:2] == "la" and w not in ("la2", "la2a"):
                return "ل", w[2:]
            if w[:2] == "ya" and w not in ("ya3ni", "ya3ne"):
                return "يا ", w[2:]
        if wlen > 1:
            if w[0] == "b" and w[1] not in self._vowels and w[1] not in "tyn":
                return "ب", w[1:]
        if wlen > 3 and w[:3] == "ra7":
            return "رح ", w[3:]
        if wlen > 4 and w[:4] == "mab7":
            return "ما ", w[2:]
        return "", w
    
    def _normalize_patterns(self, w: str) -> str:
        wlen = len(w)
        if wlen == 6:
            if w[0] == "b" and w[1] in self._vowels and w[2] in self._heavy and w[4] in self._vowels:
                return "b" + w[2] + w[3] + w[5]
            xy = w[:2]
            if xy in ("bt", "by", "bn", "mn") and w[2] in self._vowels and w[3] in self._heavy and w[5] in self._vowels:
                return xy + w[3] + w[4] + w[5]
        elif wlen == 7:
            xy = w[:2]
            if xy in ("bt", "by", "bn", "mn") and w[2] in self._vowels and w[3] in self._heavy and w[5] in self._vowels:
                return xy + w[3] + w[4] + w[6]
        elif wlen == 5:
            if w[0] in self._heavy and w[1] in self._vowels and w[3] in self._vowels:
                return w[0] + w[2] + w[4]
            if w[0] in self._heavy and w[1] not in self._vowels and w[2] in self._vowels and w[3] not in self._vowels and w[4] == "t":
                return w[0] + w[1] + w[3] + "t"
            if w[0] == "b" and w[1] in self._vowels and w[2] in self._heavy and w[4] in self._vowels:
                return "b" + w[2] + w[3] + w[4]
        return w
    
    def _apply_suffix_rules(self, w: str) -> Optional[str]:
        if not w:
            return None
        wlen = len(w)
        if wlen > 2:
            last2 = w[-2:]
            if last2 in ("ak", "ek", "ik"):
                base = w[:-2]
                if base and base[-1] in self._vowels:
                    base = base[:-1]
                return self._map_core(base) + "ك"
            if last2 == "ti":
                return self._map_core(w[:-2]) + "تِ"
            if last2 == "to":
                return self._map_core(w[:-2]) + "توا"
            if last2 in ("na", "ha", "ni"):
                ar_map = {"na": "نا", "ha": "ها", "ni": "ني"}
                return self._map_core(w[:-2]) + ar_map[last2]
        if wlen > 3:
            last3 = w[-3:]
            if last3 in ("kom", "kon"):
                base = w[:-3]
                if base and base[-1] in self._vowels:
                    base = base[:-1]
                ar = "كم" if last3 == "kom" else "كن"
                return self._map_core(base) + ar
            if last3 in ("hom", "hon"):
                base = w[:-3]
                if base and base[-1] in self._vowels:
                    base = base[:-1]
                ar = "هم" if last3 == "hom" else "هن"
                return self._map_core(base) + ar
        if wlen > 1 and w[-1] == "t":
            return self._map_core(w[:-1]) + "ت"
        return None
    
    def _postprocess_word(self, ar_word: str, orig_word: str) -> str:
        if not ar_word:
            return ar_word
        if len(orig_word) >= 4 and orig_word[-1] in "ae" and ar_word[-1] == "ه":
            return ar_word[:-1] + "ة"
        return ar_word
    
    def _map_core(self, w: str) -> str:
        if not w:
            return ""
        i = 0
        wlen = len(w)
        result = []
        while i < wlen:
            node = self._combo_trie
            match_end = i
            match_value = None
            j = i
            while j < wlen and w[j] in node.children:
                node = node.children[w[j]]
                if node.value is not None:
                    match_end = j + 1
                    match_value = node.value
                j += 1
            if match_value is not None:
                result.append(match_value)
                i = match_end
                continue
            ch = w[i]
            if i + 1 < wlen:
                pair = w[i:i+2]
                if pair == "aa":
                    result.append("ا")
                    i += 2
                    continue
                if pair in ("ee", "ii"):
                    result.append("ي")
                    i += 2
                    continue
                if pair in ("oo", "ou", "uu"):
                    result.append("و")
                    i += 2
                    continue
            if ch == "2":
                if i == 0:
                    result.append("أ")
                else:
                    next_ch = w[i+1] if i + 1 < wlen else ""
                    if next_ch in "ei":
                        result.append("ئ")
                    elif next_ch in "ou":
                        result.append("ؤ")
                    else:
                        result.append("ء")
                i += 1
                continue
            if ch == "a":
                prev = w[i-1] if i > 0 else ""
                if i == 0 or prev not in self._heavy:
                    result.append("ا")
                i += 1
                continue
            if ch in self._vowels:
                if i == wlen - 1:
                    if ch in "ei":
                        result.append("ي")
                    elif ch in "ou":
                        result.append("و")
                i += 1
                continue
            result.append(self.BASE_MAP.get(ch, ch))
            i += 1
        return "".join(result)


# ====== Dataset ======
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


# ====== Greedy Decode ======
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
        out = model.decoder(tgt_emb, memory, tgt_mask=tgt_mask,
                           tgt_key_padding_mask=ys.eq(PAD_IDX),
                           memory_key_padding_mask=src_key_padding_mask)
        next_token = model.out_proj(out[:, -1]).argmax(dim=-1).item()
        if next_token == EOS_IDX:
            break
        ys = torch.cat([ys, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1)
    out_tokens = [tgt_itos.get(i, "") for i in ys[0].tolist()[1:] if i >= 4]
    return "".join(out_tokens)


# ====== FIXED KL LOSS ======
def kl_div_loss_masked(student_logits, teacher_logits, temperature: float, mask: torch.Tensor):
    """✅ CRITICAL FIX: Masked KL loss (only valid positions)"""
    t = temperature
    s_logp = torch.log_softmax(student_logits / t, dim=-1)
    t_prob = torch.softmax(teacher_logits / t, dim=-1)
    kl = torch.nn.functional.kl_div(s_logp, t_prob, reduction="none")
    kl = kl.sum(dim=-1)  # [B, T]
    kl = kl * mask.float()
    return kl.sum() / mask.float().sum().clamp_min(1.0) * (t * t)


# ====== ALPHA SCHEDULE ======
def get_alpha_schedule(epoch: int, total_epochs: int, strategy: str = "step"):
    if strategy == "linear":
        return 0.6 + (0.95 - 0.6) * (epoch / total_epochs)
    elif strategy == "step":
        if epoch <= 2:
            return 0.6
        elif epoch <= 5:
            return 0.8
        else:
            return 0.9
    else:
        return 0.6


# ====== TEACHER LOGITS BUILDER ======
def build_teacher_logits_softer(
    converter, src_text: str, tgt_stoi: Dict[str, int],
    max_len: int, vocab_size: int, confidence: float = 5.0
):
    teacher_text = normalize_arabic(converter.arabizi_to_arabic(src_text))
    teacher_ids = encode_text(teacher_text, tgt_stoi, max_len)
    logits = torch.full((len(teacher_ids), vocab_size), -confidence, dtype=torch.float32)
    for t, tok in enumerate(teacher_ids):
        tok = int(tok)
        logits[t, tok] = confidence
    return teacher_ids, logits


# ====== EVALUATION ======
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


# ====== MAIN TRAINING ======
def stage2_train_fixed(
    run_dir: Path,
    stage1_ckpt_path: Path,
    csv_path: Path,
    max_src_len: int = 120,
    max_tgt_len: int = 120,
    batch_size: int = 64,
    num_workers: int = 4,
    epochs: int = 10,
    lr: float = 2e-5,
    alpha_schedule: str = "step",
    temperature: float = 3.0,
    teacher_confidence: float = 5.0,
    label_smoothing: float = 0.03,
    dialect: str = "levantine",
    early_stopping_patience: int = 3,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n🔧 FIXED Stage 2 Configuration:")
    print(f"  - Device: {device}")
    print(f"  - Masked KL: ✅ (only valid positions)")
    print(f"  - Alpha schedule: {alpha_schedule}")
    print(f"  - Temperature: {temperature}")
    print(f"  - Teacher confidence: {teacher_confidence}")
    print(f"  - Early stopping: {early_stopping_patience} epochs")
    print(f"  - Optimized converter: ✅ (67k sent/sec)\n")
    
    # Load checkpoint
    ckpt = torch.load(stage1_ckpt_path, map_location="cpu")
    config = ckpt.get("config", {}) or {}
    src_stoi = ckpt["src_stoi"]
    src_itos = ckpt["src_itos"]
    tgt_stoi = ckpt["tgt_stoi"]
    tgt_itos = ckpt["tgt_itos"]
    
    config = dict(config)
    config.setdefault("D_MODEL", 512)
    config.setdefault("N_HEADS", 8)
    config.setdefault("FF_DIM", 2048)
    config.setdefault("DROPOUT", 0.1)
    if "NUM_ENCODER_LAYERS" not in config:
        config["NUM_ENCODER_LAYERS"] = config.get("ENC_LAYERS", 6)
    if "NUM_DECODER_LAYERS" not in config:
        config["NUM_DECODER_LAYERS"] = config.get("DEC_LAYERS", 6)
    
    # Build model
    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi), tgt_vocab=len(tgt_stoi),
        d_model=config["D_MODEL"], n_heads=config["N_HEADS"],
        num_encoder_layers=config["NUM_ENCODER_LAYERS"],
        num_decoder_layers=config["NUM_DECODER_LAYERS"],
        ff_dim=config["FF_DIM"], dropout=config["DROPOUT"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    print(f"✅ Loaded Stage 1 model from: {stage1_ckpt_path}\n")
    
    # Data
    df = pd.read_csv(csv_path).dropna(subset=["arabizi_new", "arabic_new"])
    df = df[(df["arabizi_new"].astype(str).str.len() > 0) & (df["arabic_new"].astype(str).str.len() > 0)]
    
    split_dir = Path("transformer_splits")
    train_split_path = split_dir / "train_split.csv"
    val_split_path = split_dir / "val_split.csv"
    
    if train_split_path.exists() and val_split_path.exists():
        train_df = pd.read_csv(train_split_path).dropna(subset=["arabizi_new", "arabic_new"])
        val_df = pd.read_csv(val_split_path).dropna(subset=["arabizi_new", "arabic_new"])
        print(f"✅ Using existing splits: {len(train_df)} train, {len(val_df)} val")
    else:
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)
        print(f"✅ Created new splits: {len(train_df)} train, {len(val_df)} val")
    
    train_ds = PairDataset(train_df, src_stoi, tgt_stoi, max_src_len, max_tgt_len)
    val_ds = PairDataset(val_df, src_stoi, tgt_stoi, max_src_len, max_tgt_len)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=num_workers,
                              pin_memory=True, persistent_workers=(num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=num_workers,
                            pin_memory=True, persistent_workers=(num_workers > 0))
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hard_ce = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=label_smoothing)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    
    # Teacher
    converter = ArabiziConverter(dialect=dialect)
    vocab_size = len(tgt_stoi)
    
    # Tracking
    history = []
    best_cer = float("inf")
    patience_counter = 0
    
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    
    # Training loop
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        alpha_hard = get_alpha_schedule(ep, epochs, strategy=alpha_schedule)
        
        print(f"\n📊 Epoch {ep}/{epochs}: alpha={alpha_hard:.3f}, teacher_weight={(1-alpha_hard):.3f}")
        
        pbar = tqdm(train_loader, desc=f"Stage2-Fixed {ep}", leave=True)
        for src, tgt in pbar:
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            B = tgt.size(0)
            tgt_in = torch.cat([torch.full((B, 1), SOS_IDX, dtype=torch.long, device=device), tgt[:, :-1]], dim=1)
            src_pad = src.eq(PAD_IDX)
            tgt_pad = tgt_in.eq(PAD_IDX)
            valid_mask = tgt.ne(PAD_IDX)
            
            # Build teacher logits
            teacher_logits_batch = []
            maxT = tgt_in.size(1)
            for i in range(B):
                src_text = ids_to_text(src[i].tolist(), src_itos)
                _, tlog = build_teacher_logits_softer(converter, src_text, tgt_stoi, max_len=maxT, vocab_size=vocab_size, confidence=teacher_confidence)
                if tlog.size(0) < maxT:
                    pad = torch.full((maxT - tlog.size(0), vocab_size), -teacher_confidence)
                    tlog = torch.cat([tlog, pad], dim=0)
                else:
                    tlog = tlog[:maxT]
                teacher_logits_batch.append(tlog)
            teacher_logits = torch.stack(teacher_logits_batch, dim=0).to(device)
            
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                student_logits = model(src, tgt_in, src_pad, tgt_pad)
                hard_loss = hard_ce(student_logits.reshape(-1, student_logits.size(-1)), tgt.reshape(-1))
                soft_loss = kl_div_loss_masked(student_logits, teacher_logits, temperature=temperature, mask=valid_mask)
                loss = alpha_hard * hard_loss + (1.0 - alpha_hard) * soft_loss
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", α=f"{alpha_hard:.2f}")
        
        # Evaluate
        val_loss, val_cer, val_exact = evaluate(model, val_loader, hard_ce, device, tgt_itos, max_tgt_len, max_eval_samples=500)
        
        row = {
            "epoch": ep, "train_loss": total_loss / max(1, len(train_loader)),
            "val_loss": val_loss, "val_cer": val_cer, "val_exact": val_exact,
            "alpha_hard": alpha_hard, "temperature": temperature, "teacher_conf": teacher_confidence
        }
        history.append(row)
        
        print(f"[Fixed-S2] Ep {ep:02d} | tr {row['train_loss']:.4f} | va {val_loss:.4f} | cer {val_cer:.4f} ({val_cer*100:.2f}%) | exact {val_exact:.2f}%")
        
        # Save last
        torch.save({"model_state": model.state_dict(), "config": config,
                   "src_stoi": src_stoi, "src_itos": src_itos, "tgt_stoi": tgt_stoi, "tgt_itos": tgt_itos,
                   "stage2_epoch": ep, "history": history}, run_dir / "stage2_fixed_last.pt")
        
        # Save best
        if val_cer < best_cer:
            improvement = best_cer - val_cer
            best_cer = val_cer
            patience_counter = 0
            torch.save({"model_state": model.state_dict(), "config": config,
                       "src_stoi": src_stoi, "src_itos": src_itos, "tgt_stoi": tgt_stoi, "tgt_itos": tgt_itos,
                       "stage2_epoch": ep, "best_val_cer": best_cer, "history": history}, run_dir / "stage2_fixed_best.pt")
            print(f"✅ New best: CER={best_cer:.4f} ({best_cer*100:.2f}%) - improved by {improvement:.4f}")
        else:
            patience_counter += 1
            print(f"⏸️  No improvement ({patience_counter}/{early_stopping_patience})")
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"\n🛑 Early stopping: no improvement for {early_stopping_patience} epochs")
            break
        
        pd.DataFrame(history).to_csv(run_dir / "stage2_fixed_log.csv", index=False)
    
    # Plots
    dfh = pd.DataFrame(history)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    sns.lineplot(ax=axes[0,0], data=dfh, x="epoch", y="train_loss", label="train")
    sns.lineplot(ax=axes[0,0], data=dfh, x="epoch", y="val_loss", label="val")
    axes[0,0].set_title("Loss (Fixed Stage 2)")
    axes[0,0].set_ylabel("Loss")
    
    dfh["val_cer_pct"] = dfh["val_cer"] * 100
    sns.lineplot(ax=axes[0,1], data=dfh, x="epoch", y="val_cer_pct")
    axes[0,1].set_title("CER %")
    axes[0,1].set_ylabel("CER (%)")
    
    sns.lineplot(ax=axes[1,0], data=dfh, x="epoch", y="val_exact")
    axes[1,0].set_title("Exact Match %")
    axes[1,0].set_ylabel("Exact (%)")
    
    sns.lineplot(ax=axes[1,1], data=dfh, x="epoch", y="alpha_hard")
    axes[1,1].set_title("Alpha Schedule")
    axes[1,1].set_ylabel("Ground Truth Weight")
    axes[1,1].axhline(y=0.5, color='r', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(run_dir / "stage2_fixed_plots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    print("\n✅ Stage 2 Fixed Complete!")
    print(f"   Final best CER: {best_cer:.4f} ({best_cer*100:.2f}%)")
    print(f"   Saved to: {run_dir}")


if __name__ == "__main__":
    STAGE1_RUN = Path(r"runs\teacher_student_seaborn_20251219_091716")
    RUN_DIR = STAGE1_RUN / "stage2_fixed"
    STAGE1_BEST = STAGE1_RUN / "stage1_best_model.pt"
    CSV_PATH = Path(r"AUTO_FIXED_arabic_arabizi_dataset.csv")
    
    assert STAGE1_BEST.exists(), f"❌ Missing: {STAGE1_BEST}"
    assert CSV_PATH.exists(), f"❌ Missing: {CSV_PATH}"
    
    print("="*70)
    print(" STAGE 2 FIXED - WITH OPTIMIZED CONVERTER & MASKED KL")
    print("="*70)
    
    stage2_train_fixed(
        run_dir=RUN_DIR,
        stage1_ckpt_path=STAGE1_BEST,
        csv_path=CSV_PATH,
        max_src_len=120,
        max_tgt_len=120,
        batch_size=64,
        num_workers=4,
        epochs=12,
        lr=2e-5,
        alpha_schedule="step",
        temperature=3.0,
        teacher_confidence=5.0,
        label_smoothing=0.03,
        dialect="levantine",
        early_stopping_patience=3,
    )