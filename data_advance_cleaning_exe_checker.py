import pandas as pd
import re
import regex
import unicodedata

# ==============================
#  MAIN CONFIG
# ==============================

INPUT_FILE  = "final_dataset_super_cleaned.csv"
OUTPUT_FILE = "final_arabizi2arabic_cleaned.csv"

# Arabic Unicode blocks
ARABIC_PATTERN = r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]'

# Emojis (So = Symbol, Other)
EMOJI_RE = regex.compile(r'\p{So}+', flags=regex.UNICODE)

# URL detection
URL_RE = re.compile(r'(http\S+|www\.\S+|\S+\.(com|net|org|info|io|gov))')

# Digits + latin
LATIN_RE = re.compile(r'[A-Za-z]+')

# ==============================
#  CLEANING FUNCTIONS
# ==============================

def clean_arabizi(text):
    """Clean Arabizi column."""
    text = str(text)

    # Remove URLs
    text = URL_RE.sub('', text)

    # Remove emojis
    text = EMOJI_RE.sub('', text)

    # Remove Arabic letters from Arabizi
    text = re.sub(ARABIC_PATTERN, '', text)

    # Remove weird Unicode categories
    text = ''.join(c for c in text 
                   if unicodedata.category(c)[0] != 'C'
                   and c not in ['\u200b','\u200c','\u200d','\ufeff'])

    # Normalize punctuation spacing
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s+([.,!?])', r'\1', text)

    return text


def clean_arabic(text):
    """Clean Arabic column for training."""
    text = str(text)

    # Remove URLs
    text = URL_RE.sub('', text)

    # Remove emojis
    text = EMOJI_RE.sub('', text)

    # Remove Latin words from Arabic text
    text = LATIN_RE.sub('', text)

    # No control chars
    text = ''.join(c for c in text 
                   if unicodedata.category(c)[0] != 'C')

    # Keep only Arabic + punctuation
    text = re.sub(r'[^\u0600-\u06FF\s.,!?؛؟]', '', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s+([.,!?؟])', r'\1', text)

    return text


# ==============================
#  VALIDATION HELPERS
# ==============================

def is_valid_arabizi(text):
    """Arabizi must contain Latin + numbers only."""
    text = str(text)
    return bool(re.search(r'[A-Za-z0-9]', text))


def is_valid_arabic(text):
    """Arabic must contain Arabic letters."""
    text = str(text)
    return bool(re.search(ARABIC_PATTERN, text))


# ==============================
#  MAIN PIPELINE
# ==============================

print("Loading dataset...")
df = pd.read_csv(INPUT_FILE)
df = df[['arabizi_new', 'arabic_new']]   # keep only relevant columns
print("Rows loaded:", len(df))

# Clean columns
df['arabizi_new'] = df['arabizi_new'].apply(clean_arabizi)
df['arabic_new']  = df['arabic_new'].apply(clean_arabic)

print("Filtering invalid rows...")

# Remove empty after cleaning
df = df[(df['arabizi_new'].str.strip() != '') &
        (df['arabic_new'].str.strip()  != '')]

# Ensure both sides contain valid script
df = df[df['arabizi_new'].apply(is_valid_arabizi)]
df = df[df['arabic_new'].apply(is_valid_arabic)]

# Remove outliers (too long)
MAX_LEN = 256  # best for transformers
df = df[(df['arabizi_new'].str.len() <= MAX_LEN) &
        (df['arabic_new'].str.len()  <= MAX_LEN)]

# Drop duplicates
df = df.drop_duplicates(subset=['arabizi_new', 'arabic_new'])

# Reset index
df = df.reset_index(drop=True)

print("Final dataset size:", len(df))
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
print("Saved cleaned dataset →", OUTPUT_FILE)

print("\nCleaning completed successfully!")
