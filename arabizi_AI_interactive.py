"""
ARABIZI → ARABIC MODEL TESTER
==============================
Interactive CLI for testing your trained seq2seq model.

Usage:
    python test_model.py --model path/to/best_model.pt
    python test_model.py --model best_model.pt --mode batch --file samples.txt
    python test_model.py --model best_model.pt --mode eval --csv val.csv --n 200
"""

import argparse
import math
import sys
import time
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import pandas as pd
import numpy as np

# ── optional: rich for nice terminal output ───────────────────────────────────
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    from rich import print as rprint
    from rich.prompt import Prompt
    from rich.text import Text
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    console = None
    print("💡 Tip: pip install rich  →  for a much nicer interface\n")

# ─────────────────────────────────────────────────────────────────────────────
#  Constants (must match training script)
# ─────────────────────────────────────────────────────────────────────────────
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


# ─────────────────────────────────────────────────────────────────────────────
#  Text normalisation  (copy of training-script functions)
# ─────────────────────────────────────────────────────────────────────────────
def normalize_arabic(text: str) -> str:
    if not text or (isinstance(text, float) and math.isnan(text)):
        return ""
    text = str(text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ـ", "")
    return " ".join(text.split()).strip()


def normalize_arabizi(text: str) -> str:
    if not text or (isinstance(text, float) and math.isnan(text)):
        return ""
    text = str(text).lower().strip()
    result = []
    for i, ch in enumerate(text):
        if i < 2 or ch != text[i - 1] or ch != text[i - 2]:
            result.append(ch)
    return " ".join("".join(result).split())


# ─────────────────────────────────────────────────────────────────────────────
#  Metrics
# ─────────────────────────────────────────────────────────────────────────────
def levenshtein(s1, s2):
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev = range(len(s2) + 1)
    for c1 in s1:
        cur = [prev[0] + 1]
        for j, c2 in enumerate(s2):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (c1 != c2)))
        prev = cur
    return prev[-1]


def cer(pred, ref):
    if not ref:
        return 0.0 if not pred else 1.0
    return levenshtein(pred, ref) / len(ref)


def wer(pred, ref):
    p, r = pred.split(), ref.split()
    if not r:
        return 0.0 if not p else 1.0
    return levenshtein(p, r) / len(r)


def bleu(pred, ref, n=4):
    p, r = pred.split(), ref.split()
    if not p or not r:
        return 0.0
    bp = 1.0 if len(p) >= len(r) else math.exp(1 - len(r) / len(p))
    precs = []
    for k in range(1, min(n + 1, len(p) + 1)):
        pg = [tuple(p[i : i + k]) for i in range(len(p) - k + 1)]
        rg = [tuple(r[i : i + k]) for i in range(len(r) - k + 1)]
        if not pg:
            precs.append(0)
            continue
        precs.append(sum(1 for g in pg if g in rg) / len(pg))
    if all(x == 0 for x in precs):
        return 0.0
    return bp * math.exp(sum(math.log(x + 1e-10) for x in precs) / len(precs))


# ─────────────────────────────────────────────────────────────────────────────
#  Model architecture  (identical to training script)
# ─────────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class EnhancedTransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model, n_heads,
                 num_encoder_layers, num_decoder_layers, ff_dim, dropout):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD_IDX)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        enc = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout,
                                         activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_encoder_layers)

        dec = nn.TransformerDecoderLayer(d_model, n_heads, ff_dim, dropout,
                                         activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, num_decoder_layers)
        self.out_proj = nn.Linear(d_model, tgt_vocab)
        self.out_proj.weight = self.tgt_embed.weight

    def _causal_mask(self, sz, device):
        return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)

    def encode(self, src):
        mask = src.eq(PAD_IDX)
        emb = self.pos_enc(self.src_embed(src) * math.sqrt(self.d_model))
        return self.encoder(emb, src_key_padding_mask=mask), mask

    def decode_step(self, ys, memory, src_pad_mask):
        emb = self.pos_enc(self.tgt_embed(ys) * math.sqrt(self.d_model))
        tgt_mask = self._causal_mask(ys.size(1), ys.device)
        out = self.decoder(emb, memory,
                           tgt_mask=tgt_mask,
                           tgt_key_padding_mask=ys.eq(PAD_IDX),
                           memory_key_padding_mask=src_pad_mask)
        return self.out_proj(out)


# ─────────────────────────────────────────────────────────────────────────────
#  Encoding helpers
# ─────────────────────────────────────────────────────────────────────────────
def encode_text(text, stoi, max_len):
    ids = [stoi.get(ch, UNK_IDX) for ch in str(text)]
    return ids[: max_len - 1] + [EOS_IDX]


def ids_to_text(ids, itos):
    out = []
    for x in ids:
        x = int(x)
        if x == EOS_IDX:
            break
        if x >= 4:
            out.append(itos.get(x, ""))
    return "".join(out)


# ─────────────────────────────────────────────────────────────────────────────
#  Decoding strategies
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def greedy_decode(model, src_text, src_stoi, tgt_itos, device, max_len=120):
    model.eval()
    src_ids = encode_text(src_text, src_stoi, max_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    memory, src_pad = model.encode(src)
    ys = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)
    for _ in range(max_len):
        logits = model.decode_step(ys, memory, src_pad)
        nxt = logits[:, -1].argmax(dim=-1).item()
        if nxt == EOS_IDX:
            break
        ys = torch.cat([ys, torch.tensor([[nxt]], device=device)], dim=1)
    return "".join(tgt_itos.get(i, "") for i in ys[0].tolist()[1:] if i >= 4)


@torch.no_grad()
def beam_decode(model, src_text, src_stoi, tgt_itos, device,
                max_len=120, beam_width=5, length_penalty=0.7):
    """Beam search decoder."""
    model.eval()
    src_ids = encode_text(src_text, src_stoi, max_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    memory, src_pad = model.encode(src)

    # beam: (log_prob, token_list)
    beams = [(0.0, [SOS_IDX])]
    completed = []

    for _ in range(max_len):
        candidates = []
        for log_prob, tokens in beams:
            if tokens[-1] == EOS_IDX:
                completed.append((log_prob, tokens))
                continue
            ys = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = model.decode_step(ys, memory, src_pad)
            log_probs = torch.log_softmax(logits[:, -1], dim=-1)[0]
            topk = log_probs.topk(beam_width)
            for lp, idx in zip(topk.values.tolist(), topk.indices.tolist()):
                candidates.append((log_prob + lp, tokens + [idx]))
        candidates.sort(key=lambda x: x[0] / (len(x[1]) ** length_penalty), reverse=True)
        beams = candidates[:beam_width]
        if all(t[-1] == EOS_IDX for _, t in beams):
            completed.extend(beams)
            break

    if not completed:
        completed = beams
    completed.sort(key=lambda x: x[0] / (len(x[1]) ** length_penalty), reverse=True)
    _, best = completed[0]
    return "".join(tgt_itos.get(i, "") for i in best[1:] if i not in (EOS_IDX, SOS_IDX) and i >= 4)


# ─────────────────────────────────────────────────────────────────────────────
#  Checkpoint loader
# ─────────────────────────────────────────────────────────────────────────────
def load_checkpoint(path: str, device: torch.device):
    _p = lambda msg: (console.print(msg) if RICH else print(msg))

    _p(f"[cyan]Loading checkpoint:[/cyan] {path}" if RICH else f"Loading: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)

    cfg      = ckpt["config"]
    src_stoi = ckpt["src_stoi"]
    src_itos = ckpt["src_itos"]
    tgt_stoi = ckpt["tgt_stoi"]
    tgt_itos = ckpt["tgt_itos"]

    # int-key fix (json serialisation converts int keys to str)
    src_itos = {int(k): v for k, v in src_itos.items()}
    tgt_itos = {int(k): v for k, v in tgt_itos.items()}

    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi), tgt_vocab=len(tgt_stoi),
        d_model=cfg["D_MODEL"], n_heads=cfg["N_HEADS"],
        num_encoder_layers=cfg["NUM_ENCODER_LAYERS"],
        num_decoder_layers=cfg["NUM_DECODER_LAYERS"],
        ff_dim=cfg["FF_DIM"], dropout=0.0,          # no dropout at inference
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    epoch   = ckpt.get("epoch", "?")
    metrics = ckpt.get("metrics", {})
    cer_val = metrics.get("avg_cer", None)

    _p(f"[green]✓ Loaded[/green]  epoch={epoch}  "
       f"src_vocab={len(src_stoi)}  tgt_vocab={len(tgt_stoi)}"
       + (f"  best_CER={cer_val*100:.2f}%" if cer_val else "")
       if RICH else
       f"✓ Loaded  epoch={epoch}  src={len(src_stoi)}  tgt={len(tgt_stoi)}"
       + (f"  CER={cer_val*100:.2f}%" if cer_val else ""))

    max_tgt = cfg.get("MAX_TGT_LEN", 120)
    return model, src_stoi, src_itos, tgt_stoi, tgt_itos, max_tgt, cfg


# ─────────────────────────────────────────────────────────────────────────────
#  Pretty helpers
# ─────────────────────────────────────────────────────────────────────────────
def _color_score(val, metric="cer"):
    """Return colored string for rich, plain for no-rich."""
    if metric in ("cer", "wer"):
        c = "green" if val < 0.15 else ("yellow" if val < 0.35 else "red")
    else:  # bleu — higher is better
        c = "green" if val > 0.60 else ("yellow" if val > 0.30 else "red")
    pct = f"{val*100:.1f}%"
    return f"[{c}]{pct}[/{c}]" if RICH else pct


def _hr(char="─", width=70):
    if RICH:
        console.print(f"[dim]{char * width}[/dim]")
    else:
        print(char * width)


def _print(msg):
    if RICH:
        console.print(msg)
    else:
        # strip rich tags
        import re
        print(re.sub(r"\[/?[^\]]+\]", "", msg))


# ─────────────────────────────────────────────────────────────────────────────
#  MODE 1 — interactive REPL
# ─────────────────────────────────────────────────────────────────────────────
def mode_interactive(model, src_stoi, tgt_itos, device, max_tgt, beam=False):
    _hr("═")
    _print("[bold cyan]  INTERACTIVE MODE[/bold cyan]  —  type Arabizi, get Arabic" if RICH
           else "  INTERACTIVE MODE  —  type Arabizi, get Arabic")
    _print("  Commands:  [yellow]quit[/yellow] / [yellow]beam[/yellow] / [yellow]greedy[/yellow] / [yellow]compare[/yellow]" if RICH
           else "  Commands:  quit / beam / greedy / compare")
    _hr("═")

    use_beam = beam
    while True:
        try:
            prompt = f"[{'beam' if use_beam else 'greedy'}] Arabizi > "
            raw = (Prompt.ask(f"\n[bold]{prompt}[/bold]") if RICH
                   else input(f"\n{prompt}"))
        except (EOFError, KeyboardInterrupt):
            _print("\n[dim]Bye![/dim]" if RICH else "\nBye!")
            break

        cmd = raw.strip().lower()
        if cmd in ("quit", "exit", "q"):
            break
        if cmd == "beam":
            use_beam = True
            _print("[green]Switched to beam search[/green]" if RICH else "→ beam search")
            continue
        if cmd == "greedy":
            use_beam = False
            _print("[green]Switched to greedy[/green]" if RICH else "→ greedy")
            continue

        src = normalize_arabizi(raw)
        if not src:
            continue

        t0 = time.perf_counter()

        if cmd == "compare":
            src = normalize_arabizi(
                Prompt.ask("[bold]Input[/bold]") if RICH else input("Input: "))
            g = greedy_decode(model, src, src_stoi, tgt_itos, device, max_tgt)
            b = beam_decode(model, src, src_stoi, tgt_itos, device, max_tgt)
            elapsed = time.perf_counter() - t0
            _hr()
            _print(f"  [dim]Src    :[/dim]  {src}" if RICH else f"  Src    :  {src}")
            _print(f"  [dim]Greedy :[/dim]  [bold]{g}[/bold]" if RICH else f"  Greedy :  {g}")
            _print(f"  [dim]Beam   :[/dim]  [bold cyan]{b}[/bold cyan]" if RICH else f"  Beam   :  {b}")
            _print(f"  [dim]{elapsed*1000:.0f} ms[/dim]" if RICH else f"  {elapsed*1000:.0f} ms")
            continue

        decode_fn = beam_decode if use_beam else greedy_decode
        result = decode_fn(model, src, src_stoi, tgt_itos, device, max_tgt)
        elapsed = time.perf_counter() - t0

        _hr()
        _print(f"  [dim]Src  :[/dim]  {src}" if RICH else f"  Src  :  {src}")
        _print(f"  [bold green]Arabic:[/bold green]  {result}" if RICH else f"  Arabic:  {result}")
        _print(f"  [dim]{elapsed*1000:.0f} ms[/dim]" if RICH else f"  {elapsed*1000:.0f} ms")


# ─────────────────────────────────────────────────────────────────────────────
#  MODE 2 — batch translate from a text file  (one arabizi per line)
# ─────────────────────────────────────────────────────────────────────────────
def mode_batch(model, src_stoi, tgt_itos, device, max_tgt, input_file, beam=False, output_file=None):
    lines = Path(input_file).read_text(encoding="utf-8").splitlines()
    lines = [l.strip() for l in lines if l.strip()]
    _print(f"[cyan]Batch:[/cyan] {len(lines)} lines  ({'beam' if beam else 'greedy'})" if RICH
           else f"Batch: {len(lines)} lines")

    decode_fn = beam_decode if beam else greedy_decode
    results = []

    if RICH:
        with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                      BarColumn(), TextColumn("{task.completed}/{task.total}"),
                      TimeElapsedColumn(), console=console) as prog:
            task = prog.add_task("Translating…", total=len(lines))
            for line in lines:
                src = normalize_arabizi(line)
                pred = decode_fn(model, src, src_stoi, tgt_itos, device, max_tgt)
                results.append((src, pred))
                prog.advance(task)
    else:
        for i, line in enumerate(lines, 1):
            src = normalize_arabizi(line)
            pred = decode_fn(model, src, src_stoi, tgt_itos, device, max_tgt)
            results.append((src, pred))
            print(f"\r  {i}/{len(lines)}", end="", flush=True)
        print()

    # print table
    if RICH:
        tbl = Table(title="Batch Translation Results", show_lines=True)
        tbl.add_column("#",      style="dim", width=4)
        tbl.add_column("Arabizi (normalised)", style="white")
        tbl.add_column("Arabic", style="cyan", justify="right")
        for i, (s, p) in enumerate(results, 1):
            tbl.add_row(str(i), s, p)
        console.print(tbl)
    else:
        _hr()
        for i, (s, p) in enumerate(results, 1):
            print(f"  [{i}] {s}")
            print(f"       → {p}\n")

    if output_file:
        out = Path(output_file)
        with out.open("w", encoding="utf-8") as f:
            for s, p in results:
                f.write(f"{s}\t{p}\n")
        _print(f"[green]✓ Saved to {out}[/green]" if RICH else f"✓ Saved to {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  MODE 3 — eval against a CSV  (arabizi_new / arabic_new columns)
# ─────────────────────────────────────────────────────────────────────────────
def mode_eval(model, src_stoi, src_itos, tgt_stoi, tgt_itos, device,
              max_tgt, csv_path, n_samples=200, beam=False):
    df = pd.read_csv(csv_path).dropna(subset=["arabizi_new", "arabic_new"])
    df = df.sample(min(n_samples, len(df)), random_state=42).reset_index(drop=True)
    _print(f"[cyan]Eval:[/cyan] {len(df)} samples from {csv_path}" if RICH
           else f"Eval: {len(df)} samples")

    decode_fn = beam_decode if beam else greedy_decode
    rows = []

    cer_scores, wer_scores, bleu_scores = [], [], []
    exact, len_acc = 0, 0
    length_errs = defaultdict(list)

    iter_df = df.iterrows()
    if RICH:
        with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                      BarColumn(), TextColumn("{task.completed}/{task.total}"),
                      TimeElapsedColumn(), console=console) as prog:
            task = prog.add_task("Evaluating…", total=len(df))
            for _, row in iter_df:
                src = normalize_arabizi(row["arabizi_new"])
                ref = normalize_arabic(row["arabic_new"])
                pred = decode_fn(model, src, src_stoi, tgt_itos, device, max_tgt)
                _record(src, ref, pred, rows, cer_scores, wer_scores, bleu_scores,
                        length_errs)
                if pred == ref: exact += 1
                if ref and abs(len(pred) - len(ref)) / len(ref) <= 0.2: len_acc += 1
                prog.advance(task)
    else:
        for i, (_, row) in enumerate(iter_df, 1):
            src = normalize_arabizi(row["arabizi_new"])
            ref = normalize_arabic(row["arabic_new"])
            pred = decode_fn(model, src, src_stoi, tgt_itos, device, max_tgt)
            _record(src, ref, pred, rows, cer_scores, wer_scores, bleu_scores, length_errs)
            if pred == ref: exact += 1
            if ref and abs(len(pred) - len(ref)) / len(ref) <= 0.2: len_acc += 1
            print(f"\r  {i}/{len(df)}", end="", flush=True)
        print()

    n = len(cer_scores)
    avg_cer  = np.mean(cer_scores)
    avg_wer  = np.mean(wer_scores)
    avg_bleu = np.mean(bleu_scores)

    # ── Summary ──────────────────────────────────────────────────────────────
    _hr("═")
    if RICH:
        console.print(Panel.fit(
            f"[bold]Evaluation Summary[/bold]  ({n} samples, {'beam' if beam else 'greedy'})\n\n"
            f"  CER         {_color_score(avg_cer,  'cer')}  (↓ lower is better)\n"
            f"  WER         {_color_score(avg_wer,  'wer')}\n"
            f"  BLEU        {_color_score(avg_bleu, 'bleu')}  (↑ higher is better)\n"
            f"  Exact match {exact/n*100:.1f}%\n"
            f"  Length acc  {len_acc/n*100:.1f}%",
            border_style="cyan"
        ))
    else:
        print(f"\n  CER  : {avg_cer*100:.2f}%")
        print(f"  WER  : {avg_wer*100:.2f}%")
        print(f"  BLEU : {avg_bleu*100:.2f}%")
        print(f"  Exact: {exact/n*100:.1f}%")
        print(f"  Len  : {len_acc/n*100:.1f}%\n")

    # ── Per-length breakdown ──────────────────────────────────────────────────
    if length_errs:
        _print("\n[bold]CER by source length bucket[/bold]" if RICH
               else "\nCER by source length bucket:")
        if RICH:
            tbl = Table(show_header=True, header_style="dim")
            tbl.add_column("Len bucket", justify="right")
            tbl.add_column("Samples",   justify="right")
            tbl.add_column("Avg CER",   justify="right")
            for bucket in sorted(length_errs):
                vals = length_errs[bucket]
                avg  = np.mean(vals)
                tbl.add_row(f"{bucket}–{bucket+19}", str(len(vals)),
                            _color_score(avg, "cer"))
            console.print(tbl)
        else:
            for bucket in sorted(length_errs):
                vals = length_errs[bucket]
                print(f"  {bucket:3d}–{bucket+19}: n={len(vals):4d}  CER={np.mean(vals)*100:.1f}%")

    # ── Sample predictions ────────────────────────────────────────────────────
    _print("\n[bold]Sample predictions (first 10):[/bold]" if RICH
           else "\nSample predictions (first 10):")
    if RICH:
        tbl = Table(show_lines=True)
        tbl.add_column("#",    style="dim", width=3)
        tbl.add_column("Arabizi",  max_width=35)
        tbl.add_column("Reference", max_width=30, justify="right")
        tbl.add_column("Prediction", max_width=30, justify="right")
        tbl.add_column("CER", justify="right")
        tbl.add_column("BLEU", justify="right")
        for i, r in enumerate(rows[:10], 1):
            tbl.add_row(str(i), r["src"], r["ref"], r["pred"],
                        _color_score(r["cer"], "cer"),
                        _color_score(r["bleu"], "bleu"))
        console.print(tbl)
    else:
        _hr()
        for i, r in enumerate(rows[:10], 1):
            print(f"  [{i}] {r['src'][:55]}")
            print(f"      Ref : {r['ref'][:55]}")
            print(f"      Pred: {r['pred'][:55]}")
            print(f"      CER={r['cer']*100:.1f}%  WER={r['wer']*100:.1f}%  BLEU={r['bleu']*100:.1f}%\n")

    return {"cer": avg_cer, "wer": avg_wer, "bleu": avg_bleu,
            "exact_pct": exact/n*100, "len_acc_pct": len_acc/n*100}


def _record(src, ref, pred, rows, cer_s, wer_s, bleu_s, len_errs):
    c = cer(pred, ref)
    w = wer(pred, ref)
    b = bleu(pred, ref)
    cer_s.append(c); wer_s.append(w); bleu_s.append(b)
    bucket = (len(src) // 20) * 20
    len_errs[bucket].append(c)
    rows.append({"src": src, "ref": ref, "pred": pred,
                 "cer": c, "wer": w, "bleu": b})


# ─────────────────────────────────────────────────────────────────────────────
#  MODE 4 — quick smoke-test with built-in examples
# ─────────────────────────────────────────────────────────────────────────────
BUILTIN_EXAMPLES = [
    "ana bhibbak ktir ya habibti",
    "shu akhbarak kif hal",
    "yalla bye ba3den",
    "el jaw ktiir helw el yom",
    "ma fi shi a7san min el 3alam",
    "ya3ni enta mesh fahim",
    "tfaddal 3al akl",
    "keefak iza akher marra shiftak",
    "mesh 3arif shu a3mel",
    "bokra b2eja el yom el a7la",
]

def mode_smoke(model, src_stoi, tgt_itos, device, max_tgt):
    _print("\n[bold cyan]Smoke test — built-in examples[/bold cyan]" if RICH
           else "\nSmoke test — built-in examples")
    _hr()

    if RICH:
        tbl = Table(show_lines=True)
        tbl.add_column("Arabizi", style="white")
        tbl.add_column("Arabic",  style="cyan", justify="right")
        tbl.add_column("ms", style="dim", justify="right")
        for ex in BUILTIN_EXAMPLES:
            src = normalize_arabizi(ex)
            t0 = time.perf_counter()
            pred = greedy_decode(model, src, src_stoi, tgt_itos, device, max_tgt)
            ms = (time.perf_counter() - t0) * 1000
            tbl.add_row(src, pred, f"{ms:.0f}")
        console.print(tbl)
    else:
        for ex in BUILTIN_EXAMPLES:
            src = normalize_arabizi(ex)
            t0 = time.perf_counter()
            pred = greedy_decode(model, src, src_stoi, tgt_itos, device, max_tgt)
            ms = (time.perf_counter() - t0) * 1000
            print(f"  {src}")
            print(f"  → {pred}  ({ms:.0f}ms)\n")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
def build_parser():
    p = argparse.ArgumentParser(
        description="Interactive tester for the Arabizi→Arabic seq2seq model",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--model",  required=True, help="Path to .pt checkpoint file")
    p.add_argument("--device", default="auto",
                   help="cuda / cpu / auto (default: auto)")
    p.add_argument("--mode",   default="interactive",
                   choices=["interactive", "batch", "eval", "smoke"],
                   help=(
                       "interactive  — live REPL (default)\n"
                       "batch        — translate lines from --file\n"
                       "eval         — score against --csv\n"
                       "smoke        — quick built-in examples\n"
                   ))
    p.add_argument("--beam",   action="store_true",
                   help="Use beam search instead of greedy")
    p.add_argument("--file",   help="[batch] Input .txt file (one sentence per line)")
    p.add_argument("--output", help="[batch] Where to save tab-separated results")
    p.add_argument("--csv",    help="[eval] CSV with arabizi_new / arabic_new columns")
    p.add_argument("--n",      type=int, default=200,
                   help="[eval] Number of samples to evaluate (default: 200)")
    return p


def main():
    args = build_parser().parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    _print(f"[dim]Device: {device}[/dim]" if RICH else f"Device: {device}")

    # ── load ──────────────────────────────────────────────────────────────────
    model, src_stoi, src_itos, tgt_stoi, tgt_itos, max_tgt, cfg = \
        load_checkpoint(args.model, device)

    # ── dispatch ──────────────────────────────────────────────────────────────
    if args.mode == "interactive":
        mode_interactive(model, src_stoi, tgt_itos, device, max_tgt, beam=args.beam)

    elif args.mode == "batch":
        if not args.file:
            print("ERROR: --mode batch requires --file <input.txt>")
            sys.exit(1)
        mode_batch(model, src_stoi, tgt_itos, device, max_tgt,
                   args.file, beam=args.beam, output_file=args.output)

    elif args.mode == "eval":
        if not args.csv:
            print("ERROR: --mode eval requires --csv <file.csv>")
            sys.exit(1)
        mode_eval(model, src_stoi, src_itos, tgt_stoi, tgt_itos,
                  device, max_tgt, args.csv, n_samples=args.n, beam=args.beam)

    elif args.mode == "smoke":
        mode_smoke(model, src_stoi, tgt_itos, device, max_tgt)


if __name__ == "__main__":
    main()
    

# python arabizi_AI_interactive.py --model runs\incremental_20260219_163815\best_model.pt --mode smoke
# python arabizi_AI_interactive.py --model runs\incremental_20260219_163815\best_model.pt