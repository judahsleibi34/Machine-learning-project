# import pandas as pd
# import re

# df = pd.read_csv('final_dataset_super_cleaned.csv')

# ARABIC_NORM_MAP = {
#     "أ": "ا",
#     "إ": "ا",
#     "آ": "ا",
#     "ى": "ي",
#     "ئ": "ي",
#     "ؤ": "و",
#     "ة": "ه",
# }

# def normalize_arabic(text):
#     for k, v in ARABIC_NORM_MAP.items():
#         text = text.replace(k, v)
#     return text

# EMOJI_PATTERN = re.compile(
#     "[" 
#     "\U0001F600-\U0001F64F"  
#     "\U0001F300-\U0001F5FF"  
#     "\U0001F680-\U0001F6FF"  
#     "\U0001F1E0-\U0001F1FF"  
#     "]+",
#     flags=re.UNICODE
# )

# def remove_emojis(text):
#     return EMOJI_PATTERN.sub("", text)

# def clean_arabic(text):
#     if pd.isna(text): return text

#     text = remove_emojis(text)
#     text = normalize_arabic(text)
#     text = re.sub(r"[^0-9\u0600-\u06FF\s]", " ", text)
#     text = re.sub(r"\s+", " ", text).strip()
    
#     return text


# def clean_arabizi(text):
#     if pd.isna(text): return text

#     text = remove_emojis(text)
#     text = re.sub(r"[\u0600-\u06FF]", " ", text)
#     text = re.sub(r"[^A-Za-z0-9\s]", " ", text)
#     text = re.sub(r"\s+", " ", text).strip().lower()
    
#     return text

# df["arabic_new"] = df["arabic_new"].astype(str).apply(clean_arabic)
# df["arabizi_new"] = df["arabizi_new"].astype(str).apply(clean_arabizi)


# df = df[(df["arabic_new"].str.len() > 1) & (df["arabizi_new"].str.len() > 1)]
# df = df[~df["arabic_new"].str.fullmatch(r"[0-9\s]+")]
# df = df[~df["arabizi_new"].str.fullmatch(r"[0-9\s]+")]

# df = df.reset_index(drop=True)
# df.to_csv("FINAL_CLEANED_DATASET.csv", index=False)

# print("Cleaning complete!")
# print(df.head())
# print(df.shape)


import pandas as pd
import re

# ====== CONFIG ======
INPUT_PATH = "translated_arabic_arabizi_advance_cleaning_dataset.csv"
OUTPUT_PATH = "translated_arabic_arabizi_flagged_for_manual_review.csv"

ARABIC_COL = "arabic_new"
ARABIZI_COL = "arabizi_new"

# ====== REGEX / HELPERS ======
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
DIGITS_SPACE_RE = re.compile(r"^[0-9\s]+$")

EMOJI_PATTERN = re.compile(
    "[" 
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "]+",
    flags=re.UNICODE
)

def has_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(str(text)))

def has_latin(text: str) -> bool:
    return bool(LATIN_RE.search(str(text)))

def has_emoji(text: str) -> bool:
    return bool(EMOJI_PATTERN.search(str(text)))

def is_digits_and_spaces_only(text: str) -> bool:
    return bool(DIGITS_SPACE_RE.fullmatch(str(text)))


def main():
    print("=" * 60)
    print(f"[LOAD] Reading dataset from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)
    print(f"[INFO] Shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")
    print("=" * 60)

    if ARABIC_COL not in df.columns or ARABIZI_COL not in df.columns:
        raise ValueError(
            f"Expected columns '{ARABIC_COL}' and '{ARABIZI_COL}' to exist. "
            f"Found: {list(df.columns)}"
        )

    # Ensure strings
    df[ARABIC_COL] = df[ARABIC_COL].astype(str)
    df[ARABIZI_COL] = df[ARABIZI_COL].astype(str)

    # ====== BASIC STATS COLUMNS ======
    print("[STEP] Adding diagnostic columns...")

    df["len_ar"] = df[ARABIC_COL].str.len()
    df["len_az"] = df[ARABIZI_COL].str.len()

    df["has_ar_in_ar"] = df[ARABIC_COL].apply(has_arabic)
    df["has_ar_in_az"] = df[ARABIZI_COL].apply(has_arabic)

    df["has_lat_in_ar"] = df[ARABIC_COL].apply(has_latin)
    df["has_lat_in_az"] = df[ARABIZI_COL].apply(has_latin)

    df["has_emoji_ar"] = df[ARABIC_COL].apply(has_emoji)
    df["has_emoji_az"] = df[ARABIZI_COL].apply(has_emoji)

    df["digits_spaces_only_ar"] = df[ARABIC_COL].apply(is_digits_and_spaces_only)
    df["digits_spaces_only_az"] = df[ARABIZI_COL].apply(is_digits_and_spaces_only)

    # ====== SUSPICIOUS FLAGS ======
    # You can tweak these rules if you want.

    # Arabic side suspicious if:
    #  - no Arabic chars, OR
    #  - contains Latin, OR
    #  - extremely short, OR
    #  - only digits/spaces, OR
    #  - has emojis
    df["flag_suspicious_arabic"] = (
        (~df["has_ar_in_ar"]) |
        (df["has_lat_in_ar"]) |
        (df["len_ar"] <= 1) |
        (df["digits_spaces_only_ar"]) |
        (df["has_emoji_ar"])
    )

    # Arabizi side suspicious if:
    #  - contains Arabic chars, OR
    #  - no Latin at all (Arabizi should generally have Latin letters), OR
    #  - extremely short, OR
    #  - only digits/spaces, OR
    #  - has emojis
    df["flag_suspicious_arabizi"] = (
        (df["has_ar_in_az"]) |
        (~df["has_lat_in_az"]) |
        (df["len_az"] <= 1) |
        (df["digits_spaces_only_az"]) |
        (df["has_emoji_az"])
    )

    # Row-level flag if either side is suspicious
    df["flag_suspicious_row"] = df["flag_suspicious_arabic"] | df["flag_suspicious_arabizi"]

    # ====== SUMMARY ======
    total_rows = len(df)
    n_suspicious = df["flag_suspicious_row"].sum()
    n_susp_ar = df["flag_suspicious_arabic"].sum()
    n_susp_az = df["flag_suspicious_arabizi"].sum()

    print("\n[STATS] Inspection summary:")
    print(f"  Total rows: {total_rows:,}")
    print(f"  Suspicious rows (any side): {n_suspicious:,}")
    print(f"  Suspicious Arabic side: {n_susp_ar:,}")
    print(f"  Suspicious Arabizi side: {n_susp_az:,}")
    print(f"  -> {n_suspicious / total_rows * 100:.2f}% of rows flagged")
    print("=" * 60)

    # ====== SAVE FOR MANUAL REVIEW ======
    print(f"[SAVE] Writing annotated dataset (with flags) to:\n  {OUTPUT_PATH}")
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n[HINT] How to use this file:")
    print("  - Open it in Excel / LibreOffice / pandas notebook")
    print("  - Filter rows where 'flag_suspicious_row' == True")
    print("  - Fix 'arabic_new' / 'arabizi_new' manually for those rows")
    print("  - Do NOT delete rows unless you really want to — just correct them.")
    print("=" * 60)


if __name__ == '__main__':
    main()

