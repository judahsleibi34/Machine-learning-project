"""
Interactive Arabizi to Arabic Translator
=========================================
Load your trained model and translate in real-time!
"""

import torch
import math
from pathlib import Path
from typing import Dict

# ====== Configuration ======
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3


# ====== Normalization ======
def normalize_arabizi(text: str) -> str:
    text = str(text).lower().strip()
    result = []
    for i, ch in enumerate(text):
        if i < 2 or ch != text[i-1] or ch != text[i-2]:
            result.append(ch)
    text = ' '.join(''.join(result).split())
    return text


# ====== Encoding ======
def encode_text(text: str, stoi: Dict[str, int], max_len: int):
    ids = [stoi.get(ch, UNK_IDX) for ch in str(text)]
    ids = ids[:max_len - 1] + [EOS_IDX]
    return ids


# ====== Model Architecture ======
class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = torch.nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class EnhancedTransformerSeq2Seq(torch.nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model, n_heads,
                 num_encoder_layers, num_decoder_layers, ff_dim, dropout):
        super().__init__()
        self.d_model = d_model
        self.src_embed = torch.nn.Embedding(src_vocab, d_model, padding_idx=PAD_IDX)
        self.tgt_embed = torch.nn.Embedding(tgt_vocab, d_model, padding_idx=PAD_IDX)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        enc_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = torch.nn.TransformerEncoder(enc_layer, num_encoder_layers)

        dec_layer = torch.nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = torch.nn.TransformerDecoder(dec_layer, num_decoder_layers)

        self.out_proj = torch.nn.Linear(d_model, tgt_vocab)
        self.out_proj.weight = self.tgt_embed.weight

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device):
        return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)


# ====== Greedy Decode ======
@torch.no_grad()
def translate_arabizi(model, arabizi_text: str, src_stoi: Dict, tgt_itos: Dict, 
                      device: torch.device, max_len: int = 120):
    """Translate Arabizi text to Arabic"""
    model.eval()
    
    # Normalize and encode
    normalized = normalize_arabizi(arabizi_text)
    src_ids = encode_text(normalized, src_stoi, max_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_pad = src.eq(PAD_IDX)
    
    # Encode source
    src_emb = model.pos_enc(model.src_embed(src) * math.sqrt(model.d_model))
    memory = model.encoder(src_emb, src_key_padding_mask=src_pad)
    
    # Decode
    ys = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)
    for _ in range(max_len):
        tgt_emb = model.pos_enc(model.tgt_embed(ys) * math.sqrt(model.d_model))
        tgt_mask = model._generate_square_subsequent_mask(ys.size(1), device)
        out = model.decoder(tgt_emb, memory, tgt_mask=tgt_mask,
                           tgt_key_padding_mask=ys.eq(PAD_IDX),
                           memory_key_padding_mask=src_pad)
        next_token = model.out_proj(out[:, -1]).argmax(dim=-1).item()
        if next_token == EOS_IDX:
            break
        ys = torch.cat([ys, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1)
    
    # Convert to text
    out_tokens = [tgt_itos.get(i, "") for i in ys[0].tolist()[1:] if i >= 4]
    return "".join(out_tokens)


# ====== Load Model ======
def load_model(checkpoint_path: Path, device: torch.device):
    """Load trained model from checkpoint"""
    print(f"Loading model from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Extract config
    config = ckpt.get("config", {})
    src_stoi = ckpt["src_stoi"]
    tgt_itos = ckpt["tgt_itos"]
    
    # Build model
    model = EnhancedTransformerSeq2Seq(
        src_vocab=len(src_stoi),
        tgt_vocab=len(tgt_itos),
        d_model=config["D_MODEL"],
        n_heads=config["N_HEADS"],
        num_encoder_layers=config["NUM_ENCODER_LAYERS"],
        num_decoder_layers=config["NUM_DECODER_LAYERS"],
        ff_dim=config["FF_DIM"],
        dropout=config["DROPOUT"]
    ).to(device)
    
    # Load weights
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    
    # Print info
    if "best_val_cer" in ckpt:
        print(f"✅ Loaded best model (CER: {ckpt['best_val_cer']:.4f} = {ckpt['best_val_cer']*100:.2f}%)")
        print(f"   From epoch: {ckpt.get('stage2_epoch', 'unknown')}")
    
    return model, src_stoi, tgt_itos


# ====== Interactive Mode ======
def interactive_mode(model, src_stoi, tgt_itos, device):
    """Interactive translation loop"""
    print("\n" + "="*70)
    print("🌟 INTERACTIVE ARABIZI → ARABIC TRANSLATOR 🌟")
    print("="*70)
    print("\nCommands:")
    print("  - Type Arabizi text to translate")
    print("  - Type 'examples' to see example translations")
    print("  - Type 'batch' to translate multiple lines")
    print("  - Type 'quit' or 'exit' to stop")
    print("="*70 + "\n")
    
    # Example sentences
    examples = [
        "marhaba",
        "shu akhbarak",
        "ana ktir mabsout",
        "keefak ya sadeeki",
        "allah ma3ak",
        "yalla bye",
        "shukran kteer",
        "ya3ni ma ba3ref",
        "bokra inshallah",
        "salam 3alaykom"
    ]
    
    while True:
        try:
            user_input = input("\n🔤 Arabizi: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye! Ma3 el saleme!")
                break
            
            elif user_input.lower() == 'examples':
                print("\n📚 Example Translations:")
                print("-" * 50)
                for ex in examples:
                    arabic = translate_arabizi(model, ex, src_stoi, tgt_itos, device)
                    print(f"  {ex:25} → {arabic}")
                print("-" * 50)
                continue
            
            elif user_input.lower() == 'batch':
                print("\n📝 Batch Mode (enter empty line to finish):")
                lines = []
                while True:
                    line = input("   ").strip()
                    if not line:
                        break
                    lines.append(line)
                
                if lines:
                    print("\n📤 Translations:")
                    print("-" * 50)
                    for line in lines:
                        arabic = translate_arabizi(model, line, src_stoi, tgt_itos, device)
                        print(f"  {line:25} → {arabic}")
                    print("-" * 50)
                continue
            
            # Regular translation
            arabic = translate_arabizi(model, user_input, src_stoi, tgt_itos, device)
            print(f"🔠 Arabic:  {arabic}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Ma3 el saleme!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


# ====== Main ======
def main():
    # Configuration
    CHECKPOINT_PATH = Path(r"runs\teacher_student_seaborn_20251219_091716\stage2_fixed\stage2_fixed_best.pt")
    
    # Check if checkpoint exists
    if not CHECKPOINT_PATH.exists():
        print(f"❌ Checkpoint not found: {CHECKPOINT_PATH}")
        print("\nAvailable checkpoints:")
        parent = CHECKPOINT_PATH.parent
        if parent.exists():
            for f in parent.glob("*.pt"):
                print(f"  - {f}")
        return
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    
    # Load model
    model, src_stoi, tgt_itos = load_model(CHECKPOINT_PATH, device)
    
    # Start interactive mode
    interactive_mode(model, src_stoi, tgt_itos, device)


if __name__ == "__main__":
    main()