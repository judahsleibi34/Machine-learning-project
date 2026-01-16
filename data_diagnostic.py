import pandas as pd
import re

INPUT_PATH = "translated_arabic_arabizi_advance_cleaning_dataset.csv"
OUTPUT_PATH = "translated_arabic_arabizi_flagged.csv"

ARABIC_COL = "arabic_new"
ARABIZI_COL = "arabizi_new"

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
DIGITS_SPACE_RE = re.compile(r"^[0-9\s]+$")

EMOJI_PATTERN = re.compile(
    "[" 
    "\U0001F600-\U0001F64F"  
    "\U0001F300-\U0001F5FF"  
    "\U0001F680-\U0001F6FF" 
    "\U0001F1E0-\U0001F1FF"  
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

    df[ARABIC_COL] = df[ARABIC_COL].astype(str)
    df[ARABIZI_COL] = df[ARABIZI_COL].astype(str)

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

    df["flag_suspicious_arabic"] = (
        (~df["has_ar_in_ar"]) |
        (df["has_lat_in_ar"]) |
        (df["len_ar"] <= 1) |
        (df["digits_spaces_only_ar"]) |
        (df["has_emoji_ar"])
    )

    df["flag_suspicious_arabizi"] = (
        (df["has_ar_in_az"]) |
        (~df["has_lat_in_az"]) |
        (df["len_az"] <= 1) |
        (df["digits_spaces_only_az"]) |
        (df["has_emoji_az"])
    )

    df["flag_suspicious_row"] = df["flag_suspicious_arabic"] | df["flag_suspicious_arabizi"]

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
