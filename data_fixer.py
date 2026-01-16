import pandas as pd
import re
from arabic_converter import DynamicArabiziConverter

INPUT = "translated_arabic_arabizi_flagged.csv"
OUTPUT_AUTO = "AUTO_FIXED_arabic_arabizi_dataset.csv"
OUTPUT_MANUAL = "REQUIRES_MANUAL_FIX.csv"

ARABIC_NORM_MAP = {
    "أ": "ا", "إ": "ا", "آ": "ا",
    "ى": "ي", "ئ": "ي", "ؤ": "و",
    "ة": "ه",
}

def normalize_arabic(text):
    for k, v in ARABIC_NORM_MAP.items():
        text = text.replace(k, v)
    return text

def clean_arabic(text):
    if not isinstance(text, str): return ""
    text = re.sub(r"[^\u0600-\u06FF0-9\s]", " ", text) 
    text = normalize_arabic(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def clean_arabizi(text):
    if not isinstance(text, str): return ""
    text = re.sub(r"[\u0600-\u06FF]", " ", text) 
    text = re.sub(r"[^A-Za-z0-9\s]", " ", text)  
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

arabizi_converter = DynamicArabiziConverter(
    dialect="egyptian",
    vowel_mode="smart",
    al_style="assimilated",
    use_numbers=True,
)

def regenerate_arabizi(arabic_text):
    try:
        return arabizi_converter.convert(arabic_text)
    except:
        return ""

def fix_row(ar, az):
    needs_manual = False

    ar_clean = clean_arabic(ar)
    az_clean = clean_arabizi(az)

    if re.search(r"[\u0600-\u06FF]", az):
        az_clean = regenerate_arabizi(ar_clean)

    if len(az_clean) < 2:
        az_clean = regenerate_arabizi(ar_clean)

    if len(ar_clean) < 2:
        needs_manual = True

    if len(az_clean) < 2:
        needs_manual = True

    return ar_clean, az_clean, needs_manual

df = pd.read_csv(INPUT)
print(f"Loaded {df.shape[0]} rows...")

fixed_rows = []
manual_rows = []

for i, row in df.iterrows():
    ar = row["arabic_new"]
    az = row["arabizi_new"]

    ar_fixed, az_fixed, needs_manual = fix_row(ar, az)

    new_row = row.copy()
    new_row["arabic_new"] = ar_fixed
    new_row["arabizi_new"] = az_fixed

    if needs_manual:
        manual_rows.append(new_row)
    else:
        fixed_rows.append(new_row)

df_fixed = pd.DataFrame(fixed_rows)
df_manual = pd.DataFrame(manual_rows)

df_fixed.to_csv(OUTPUT_AUTO, index=False, encoding="utf-8-sig")
df_manual.to_csv(OUTPUT_MANUAL, index=False, encoding="utf-8-sig")

print("Auto-fix complete!")
print(f"Saved automatically repaired dataset → {OUTPUT_AUTO}")
print(f"Saved rows needing manual fix → {OUTPUT_MANUAL}")
