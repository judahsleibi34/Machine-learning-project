"""
ARABIZI → ARABIC INFERENCE SCRIPT
===================================
Usage:
    python inference.py --model runs/incremental_YYYYMMDD_HHMMSS/best_model.pt
    python inference.py --model best_model.pt --text "ana msh 3aref"
    python inference.py --model best_model.pt --file input.txt --output output.txt
    python inference.py --model best_model.pt --interactive
"""

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd


# ============================================================================
# CONSTANTS
# ============================================================================
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


# ============================================================================
# TEXT NORMALIZATION  (must match training)
# ============================================================================
def normalize_arabizi(text: str) -> str:
    if not text or pd.isna(text):
        return ""
    text = str(text).lower().strip()
    result = []
    for i, ch in enumerate(text):
        if i < 2 or ch != text[i - 1] or ch != text[i - 2]:
            result.append(ch)
    text = " ".join("".join(result).split())
    return text


def normalize_arabic(text: str) -> str:
    """Used only for reference strings — kept for completeness."""
    if not text or pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ـ", "")
    text = " ".join(text.split())
    return text.strip()


# ============================================================================
# ENCODING / DECODING
# ============================================================================
def encode_text(text: str, stoi: dict, max_len: int):
    ids = [stoi.get(ch, UNK_IDX) for ch in str(text)]
    ids = ids[: max_len - 1] + [EOS_IDX]
    return ids


def ids_to_text(ids, itos: dict) -> str:
    out = []
    for x in ids:
        x = int(x)
        if x == EOS_IDX:
            break
        if x >= 4:
            out.append(itos.get(x, ""))
    return "".join(out)


# ============================================================================
# MODEL  (identical to training — do not change)
# ============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class EnhancedTransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab,
        tgt_vocab,
        d_model,
        n_heads,
        num_encoder_layers,
        num_decoder_layers,
        ff_dim,
        dropout,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD_IDX)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_encoder_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_decoder_layers)

        self.out_proj = nn.Linear(d_model, tgt_vocab)
        self.out_proj.weight = self.tgt_embed.weight

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device):
        return torch.triu(
            torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1
        )

    def forward(self, src, tgt, src_key_padding_mask=None, tgt_key_padding_mask=None):
        src_emb = self.pos_enc(self.src_embed(src) * math.sqrt(self.d_model))
        memory = self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        tgt_emb = self.pos_enc(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        tgt_mask = self._generate_square_subsequent_mask(tgt.size(1), tgt.device)
        out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.out_proj(out)


# ============================================================================
# TRANSLATOR CLASS
# ============================================================================
class ArabiziTranslator:
    """
    Load once, call .translate() as many times as you want.

    Example
    -------
    translator = ArabiziTranslator("best_model.pt")
    print(translator.translate("ana msh 3aref"))
    print(translator.translate_batch(["ana msh 3aref", "kif halak"]))
    """

    def __init__(self, model_path: str, device: str = "auto"):
        self.device = self._resolve_device(device)
        print(f"🔧 Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        cfg = checkpoint["config"]
        self.src_stoi = checkpoint["src_stoi"]
        self.src_itos = checkpoint["src_itos"]
        self.tgt_stoi = checkpoint["tgt_stoi"]
        self.tgt_itos = checkpoint["tgt_itos"]
        self.max_tgt_len = cfg.get("MAX_TGT_LEN", 120)
        self.max_src_len = cfg.get("MAX_SRC_LEN", 120)

        # Fix itos keys (JSON loads them as strings, torch saves as ints)
        self.src_itos = {int(k): v for k, v in self.src_itos.items()}
        self.tgt_itos = {int(k): v for k, v in self.tgt_itos.items()}

        self.model = EnhancedTransformerSeq2Seq(
            src_vocab=len(self.src_stoi),
            tgt_vocab=len(self.tgt_stoi),
            d_model=cfg["D_MODEL"],
            n_heads=cfg["N_HEADS"],
            num_encoder_layers=cfg["NUM_ENCODER_LAYERS"],
            num_decoder_layers=cfg["NUM_DECODER_LAYERS"],
            ff_dim=cfg["FF_DIM"],
            dropout=cfg["DROPOUT"],
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        epoch = checkpoint.get("epoch", "?")
        metrics = checkpoint.get("metrics", {})
        cer = metrics.get("avg_cer", None)
        print(f"✅ Model loaded  |  epoch={epoch}  |  "
              f"CER={cer*100:.2f}%" if cer is not None else f"✅ Model loaded  |  epoch={epoch}")

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @torch.no_grad()
    def translate(self, text: str, beam_size: int = 1) -> str:
        """Translate a single Arabizi string to Arabic."""
        src_text = normalize_arabizi(text)
        if not src_text:
            return ""

        if beam_size == 1:
            return self._greedy_decode(src_text)
        else:
            return self._beam_decode(src_text, beam_size)

    def translate_batch(self, texts: list, beam_size: int = 1) -> list:
        """Translate a list of strings. Returns list of Arabic strings."""
        return [self.translate(t, beam_size=beam_size) for t in texts]

    # ── greedy decode ──────────────────────────────────────────────────────
    def _greedy_decode(self, src_text: str) -> str:
        src_ids = encode_text(src_text, self.src_stoi, self.max_src_len)
        src = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        src_key_padding_mask = src.eq(PAD_IDX)

        src_emb = self.model.pos_enc(
            self.model.src_embed(src) * math.sqrt(self.model.d_model)
        )
        memory = self.model.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        ys = torch.tensor([[SOS_IDX]], dtype=torch.long, device=self.device)
        for _ in range(self.max_tgt_len):
            tgt_emb = self.model.pos_enc(
                self.model.tgt_embed(ys) * math.sqrt(self.model.d_model)
            )
            tgt_mask = self.model._generate_square_subsequent_mask(ys.size(1), self.device)
            out = self.model.decoder(
                tgt_emb,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=ys.eq(PAD_IDX),
                memory_key_padding_mask=src_key_padding_mask,
            )
            next_token = self.model.out_proj(out[:, -1]).argmax(dim=-1).item()
            if next_token == EOS_IDX:
                break
            ys = torch.cat(
                [ys, torch.tensor([[next_token]], dtype=torch.long, device=self.device)],
                dim=1,
            )

        return "".join(
            self.tgt_itos.get(i, "") for i in ys[0].tolist()[1:] if i >= 4
        )

    # ── beam decode ────────────────────────────────────────────────────────
    def _beam_decode(self, src_text: str, beam_size: int = 5) -> str:
        src_ids = encode_text(src_text, self.src_stoi, self.max_src_len)
        src = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        src_key_padding_mask = src.eq(PAD_IDX)

        src_emb = self.model.pos_enc(
            self.model.src_embed(src) * math.sqrt(self.model.d_model)
        )
        memory = self.model.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

        # beams: list of (log_prob, token_ids)
        beams = [(0.0, [SOS_IDX])]
        completed = []

        for _ in range(self.max_tgt_len):
            candidates = []
            for log_prob, tokens in beams:
                ys = torch.tensor([tokens], dtype=torch.long, device=self.device)
                tgt_emb = self.model.pos_enc(
                    self.model.tgt_embed(ys) * math.sqrt(self.model.d_model)
                )
                tgt_mask = self.model._generate_square_subsequent_mask(
                    ys.size(1), self.device
                )
                out = self.model.decoder(
                    tgt_emb,
                    memory,
                    tgt_mask=tgt_mask,
                    tgt_key_padding_mask=ys.eq(PAD_IDX),
                    memory_key_padding_mask=src_key_padding_mask,
                )
                log_probs = torch.log_softmax(self.model.out_proj(out[:, -1]), dim=-1)
                topk_lp, topk_ids = log_probs[0].topk(beam_size)
                for lp, tid in zip(topk_lp.tolist(), topk_ids.tolist()):
                    candidates.append((log_prob + lp, tokens + [tid]))

            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = []
            for log_prob, tokens in candidates[: beam_size * 2]:
                if tokens[-1] == EOS_IDX:
                    # length-normalise
                    completed.append((log_prob / max(1, len(tokens)), tokens))
                else:
                    beams.append((log_prob, tokens))
                if len(beams) == beam_size:
                    break

            if not beams:
                break

        if completed:
            completed.sort(key=lambda x: x[0], reverse=True)
            best_tokens = completed[0][1][1:]   # drop SOS
        else:
            best_tokens = beams[0][1][1:]

        return "".join(
            self.tgt_itos.get(i, "") for i in best_tokens if i >= 4 and i != EOS_IDX
        )


# ============================================================================
# CLI
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Arabizi → Arabic translator",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to best_model.pt (or any checkpoint with model_state + config)",
    )
    parser.add_argument(
        "--text", "-t",
        default=None,
        help="Arabizi text to translate (single string)",
    )
    parser.add_argument(
        "--file", "-f",
        default=None,
        help="Input .txt file — one Arabizi sentence per line",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output .txt file for --file mode (default: stdout)",
    )
    parser.add_argument(
        "--beam", "-b",
        type=int,
        default=1,
        help="Beam size: 1 = greedy (fast), 5 = beam search (better quality)",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interactive REPL mode",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run on (default: auto)",
    )

    args = parser.parse_args()

    # ── load model ──────────────────────────────────────────────────────────
    translator = ArabiziTranslator(args.model, device=args.device)
    beam_label = f"beam={args.beam}" if args.beam > 1 else "greedy"
    print(f"🔡 Decode mode: {beam_label}\n")

    # ── single text ─────────────────────────────────────────────────────────
    if args.text:
        result = translator.translate(args.text, beam_size=args.beam)
        print(f"Input : {args.text}")
        print(f"Output: {result}")
        return

    # ── file mode ───────────────────────────────────────────────────────────
    if args.file:
        lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        lines = [l.strip() for l in lines if l.strip()]
        print(f"📄 Translating {len(lines)} lines from {args.file} ...")
        results = []
        for i, line in enumerate(lines, 1):
            out = translator.translate(line, beam_size=args.beam)
            results.append(out)
            print(f"  [{i:>4}/{len(lines)}] {line[:50]!r:52s} → {out[:50]!r}")

        if args.output:
            Path(args.output).write_text("\n".join(results), encoding="utf-8")
            print(f"\n✅ Saved {len(results)} translations → {args.output}")
        return

    # ── interactive mode ────────────────────────────────────────────────────
    if args.interactive or (not args.text and not args.file):
        print("=" * 60)
        print("  Arabizi → Arabic Interactive Translator")
        print("  Type 'quit' or Ctrl-C to exit")
        print("=" * 60)
        while True:
            try:
                user_input = input("\nArabizi> ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n👋 Bye!")
                break
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("👋 Bye!")
                break
            result = translator.translate(user_input, beam_size=args.beam)
            print(f"Arabic > {result}")


if __name__ == "__main__":
    main()