import math
from typing import Dict
import torch
import torch.nn as nn

from arabizi_converter import ArabiziConverter

PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


def encode_text(text: str, stoi: Dict[str, int], max_len: int):
    ids = [stoi.get(ch, UNK_IDX) for ch in str(text)]
    ids = ids[: max_len - 1] + [EOS_IDX]
    return ids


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
        x = x + self.pe[:, : x.size(1)]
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
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))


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

    # skip specials: <pad><sos><eos><unk> => ids >= 4
    out_tokens = [tgt_itos.get(i, "") for i in ys[0].tolist()[1:] if i >= 4]
    return "".join(out_tokens)


def main():
    CKPT_PATH = "enhanced_best.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    cfg = ckpt["config"]

    src_stoi = ckpt["src_stoi"]
    tgt_stoi = ckpt["tgt_stoi"]
    tgt_itos = ckpt["tgt_itos"]

    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi),
        tgt_vocab=len(tgt_stoi),
        d_model=cfg["D_MODEL"],
        n_heads=cfg["N_HEADS"],
        num_encoder_layers=cfg["NUM_ENCODER_LAYERS"],
        num_decoder_layers=cfg["NUM_DECODER_LAYERS"],
        ff_dim=cfg["FF_DIM"],
        dropout=cfg["DROPOUT"],
    ).to(device)

    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    teacher = ArabiziConverter(dialect="levantine")

    print("✅ Interactive Arabizi → Arabic tester")
    print("Type text and press Enter.")
    print("Commands: /q to quit, /t on|off to toggle teacher output\n")

    show_teacher = True

    while True:
        s = input("arabizi> ").strip()
        if not s:
            continue
        if s in ["/q", "/quit", "q", "quit", "exit"]:
            break
        if s.startswith("/t"):
            parts = s.split()
            if len(parts) == 2 and parts[1].lower() in ["on", "off"]:
                show_teacher = (parts[1].lower() == "on")
                print(f"Teacher output: {'ON' if show_teacher else 'OFF'}\n")
            else:
                print("Usage: /t on   or   /t off\n")
            continue

        pred = greedy_decode(model, s, src_stoi, tgt_itos, device, cfg["MAX_TGT_LEN"])
        print(f"model>   {pred}")
        if show_teacher:
            print(f"teacher> {teacher.arabizi_to_arabic(s)}")
        print()

    print("Bye 👋")


if __name__ == "__main__":
    main()

