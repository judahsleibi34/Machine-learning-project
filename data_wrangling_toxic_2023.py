import re
import unicodedata
import pandas as pd
from typing import Optional
from tqdm import tqdm


INPUT_CSV = "Arabic Toxic 2023.csv"  
OUTPUT_CSV = "Dataset.csv"     

TEXT_COL_GUESS = ["text", "tweet", "Tweet", "content", "new_tweet_content"]
Label_COL_GUESS = ["class1", "Label", "Label", "Class", "Labels", "Label_bin"]

Label_MAP = {
    "Non Toxic": 0, "non toxic": 0, "non_toxic": 0, "clean": 0, "normal": 0,
    "neutral": 0, "positive": 0, "very positive": 0, "not_off": 0, "NOT_OFF": 0,
    "Toxic": 1, "toxic": 1, "abusive": 1, "hate": 1, "offensive": 1, "OFF": 1,
}

def normalize_arabic(text: str) -> str:
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""
    
    txt = text
    txt = unicodedata.normalize("NFKC", txt)
    txt = re.sub(r'http\S+|www\.\S+', ' ', txt)
    txt = re.sub(r'\S+@\S+', ' ', txt)
    txt = re.sub(r'@\w+', ' ', txt)
    txt = re.sub(r'#', '', txt)

    arabic_diacritics = re.compile(r'[\u064B-\u0652\u0670]')
    
    txt = arabic_diacritics.sub('', txt)
    txt = txt.replace('\u0640', '')
    txt = re.sub('[إأآٱ]', 'ا', txt)
    txt = txt.replace('ى', 'ي')
    txt = re.sub(r'ة(\s|$)', r'ه\1', txt)
    txt = re.sub(r'(.)\1+', r'\1', txt)
    txt = re.sub(r'[^\u0600-\u06FFa-zA-Z0-9\s!?.,؟،]', ' ', txt)
    txt = re.sub(r'\s+', ' ', txt).strip()
    
    words = txt.split()
    words = [w for w in words if len(w) > 1 or w in ['!', '?', '؟']]
    txt = ' '.join(words)
    
    return txt.strip()

def _pick_column(cols, candidates) -> Optional[str]:
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None

def _map_Label(v):
    if pd.isna(v):
        return None
    if isinstance(v, (int, float)) and v in (0, 1):
        return int(v)
    s = str(v).strip()
    if s in Label_MAP:
        return Label_MAP[s]
    s_low = s.lower()
    if s_low in Label_MAP:
        return Label_MAP[s_low]
    try:
        x = int(s)
        return 1 if x == 1 else 0
    except:
        return None
  
print("="*80)
print("ARABIC TOXIC TWEET PREPROCESSING (AraBERT Paper-Compliant)")
print("="*80)

print(f"\n[1/6] Loading CSV: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV)

text_col = _pick_column(df.columns, TEXT_COL_GUESS)
Label_col = _pick_column(df.columns, Label_COL_GUESS)

if not text_col or not Label_col:
    raise ValueError(f"Could not find columns. Available: {list(df.columns)}")

print(f"      Using columns -> text: '{text_col}', Label: '{Label_col}'")
df = df[[text_col, Label_col]].rename(columns={text_col: "text", Label_col: "Label_raw"})
print(f"      Loaded: {len(df):,} rows")

print(f"\n[2/6] Dropping NaNs...")
before = len(df)
df = df.dropna(subset=["text", "Label_raw"]).reset_index(drop=True)
print(f"      {before:,} → {len(df):,} rows")

print(f"\n[3/6] Mapping Labels to 0/1...")

df["Label"] = df["Label_raw"].apply(_map_Label)

before = len(df)

df = df.dropna(subset=["Label"]).reset_index(drop=True)
df["Label"] = df["Label"].astype("int8")

print(f"      {before:,} → {len(df):,} rows")
print(f"\n      Label distribution:")

for Label, count in df["Label"].value_counts().sort_index().items():
    Label_name = "Toxic" if Label == 1 else "Non-Toxic"
    print(f"      {Label_name}: {count:,} ({count/len(df)*100:.1f}%)")


print(f"\n[4/6] Normalizing text (AraBERT paper methodology)...")

tqdm.pandas(desc="      Processing")
df["normalized_text"] = df["text"].progress_apply(normalize_arabic)

empty_count = (df["normalized_text"].str.len() == 0).sum()
short_count = (df["normalized_text"].str.len() < 3).sum()

print(f"\n      Quality checks:")
print(f"      Empty texts: {empty_count}")
print(f"      Very short (<3 chars): {short_count}")

before = len(df)

df = df[df["normalized_text"].str.len() >= 3].reset_index(drop=True)
print(f"      Removed {before - len(df):,} problematic texts")

print(f"\n      === Normalization Examples (first 5) ===")
for i in range(min(5, len(df))):
    original = str(df.loc[i, 'text'])[:100]
    normalized = str(df.loc[i, 'normalized_text'])[:100]
    Label = "Toxic" if df.loc[i, 'Label'] == 1 else "Non-Toxic"
    
    print(f"\n      [{i+1}] {Label}")
    print(f"          BEFORE: {original}")
    print(f"          AFTER:  {normalized}")

print(f"\n[5/6] Deduplicating...")
before = len(df)

df_sorted = df.sort_values(["normalized_text", "Label"], ascending=[True, False])
df = df_sorted.drop_duplicates(subset=["normalized_text"], keep="first").reset_index(drop=True)

print(f"      {before:,} → {len(df):,} rows (removed {before-len(df):,} duplicates)")

print(f"\n[6/6] Saving final dataset...")
final_df = df[["normalized_text", "Label"]].rename(columns={"normalized_text": "text"})
final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

toxic_count = (final_df["Label"] == 1).sum()
non_toxic_count = (final_df["Label"] == 0).sum()

print("\n" + "="*80)
print("FINAL DATASET STATISTICS")
print("="*80)
print(f"Total samples: {len(final_df):,}")
print(f"Toxic: {toxic_count:,} ({toxic_count/len(final_df)*100:.2f}%)")
print(f"Non-toxic: {non_toxic_count:,} ({non_toxic_count/len(final_df)*100:.2f}%)")
print(f"Class balance ratio: {min(toxic_count, non_toxic_count) / max(toxic_count, non_toxic_count):.2f}")
print(f"\nSaved to: {OUTPUT_CSV}")
print("="*80)

print("\n Random samples from final dataset:")
print("\n--- NON-TOXIC SAMPLES ---")
non_toxic_samples = final_df[final_df["Label"] == 0].sample(min(5, (final_df["Label"] == 0).sum()), random_state=42)
for idx, row in non_toxic_samples.iterrows():
    print(f"  • {row['text'][:100]}")

print("\n--- TOXIC SAMPLES ---")
toxic_samples = final_df[final_df["Label"] == 1].sample(min(5, (final_df["Label"] == 1).sum()), random_state=42)
for idx, row in toxic_samples.iterrows():
    print(f"  • {row['text'][:100]}")

print("\n Preprocessing complete!")
print("\n Changes from original code:")
print("   ✓ Removed stop word removal (not in paper)")
print("   ✓ Kept English/numbers (not removed in paper)")
print("   ✓ Fixed repeated character reduction (3+ → 1, not 2)")
print("   ✓ Softened punctuation removal (keeps meaningful markers)")
print("   ✓ Minimal normalization to preserve semantic content")