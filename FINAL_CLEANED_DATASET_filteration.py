import pandas as pd
import re
from typing import Tuple

def is_arabic_text(text: str, min_arabic_ratio: float = 0.7) -> bool:
    if not text or len(text) < 2:
        return False
    
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF' or c == ' ')
    return arabic_chars / len(text) >= min_arabic_ratio


def is_latin_text(text: str, min_latin_ratio: float = 0.7) -> bool:
    if not text or len(text) < 2:
        return False
    
    latin_chars = sum(1 for c in text if ('a' <= c.lower() <= 'z') or c.isdigit() or c == ' ')
    return latin_chars / len(text) >= min_latin_ratio


def has_english_words(text: str) -> bool:
    english_words = {
        'the', 'is', 'are', 'was', 'were', 'have', 'has', 'had',
        'will', 'would', 'could', 'should', 'can', 'may', 'might',
        'about', 'after', 'before', 'because', 'through', 'during',
        'pink', 'look', 'great', 'very', 'much', 'some', 'many',
        'people', 'time', 'year', 'way', 'day', 'thing', 'world',
        'make', 'take', 'come', 'see', 'know', 'get', 'give',
        'hello', 'goodbye', 'please', 'thank', 'sorry', 'yes', 'no'
    }
    
    words = text.lower().split()
    english_count = sum(1 for w in words if w in english_words)
    
    if len(words) > 0 and english_count / len(words) > 0.3:
        return True
    
    return False

def length_similarity_check(arabizi: str, arabic: str, max_ratio: float = 3.0) -> bool:
    if not arabizi or not arabic:
        return False
    
    len_arabizi = len(arabizi)
    len_arabic = len(arabic)
    
    if len_arabizi == 0 or len_arabic == 0:
        return False
    
    ratio = max(len_arabizi, len_arabic) / min(len_arabizi, len_arabic)
    return ratio <= max_ratio


def has_minimal_content(text: str, min_len: int = 3, min_words: int = 1) -> bool:
    if not text:
        return False
    
    text = text.strip()
    
    if len(text) < min_len:
        return False

    words = text.split()
    if len(words) < min_words:
        return False
    
    return True


def has_repeated_chars(text: str, max_repeat: int = 5) -> bool:
    if not text:
        return False
    
    pattern = r'(.)\1{' + str(max_repeat) + r',}'
    return bool(re.search(pattern, text))


def is_valid_pair(arabizi: str, arabic: str) -> Tuple[bool, str]:
    arabizi = str(arabizi).strip()
    arabic = str(arabic).strip()
    
    if not has_minimal_content(arabizi) or not has_minimal_content(arabic):
        return False, "insufficient_content"
    
    if not is_arabic_text(arabic, min_arabic_ratio=0.8):
        return False, "arabic_not_arabic_script"
    
    if not is_latin_text(arabizi, min_latin_ratio=0.8):
        return False, "arabizi_not_latin_script"
    
    if has_english_words(arabizi):
        return False, "contains_english_words"
    
    if not length_similarity_check(arabizi, arabic, max_ratio=3.0):
        return False, "length_mismatch"
    
    if has_repeated_chars(arabizi) or has_repeated_chars(arabic):
        return False, "repeated_characters"
    
    arabizi_unique = len(set(arabizi.replace(' ', '')))
    arabic_unique = len(set(arabic.replace(' ', '')))
    
    if arabizi_unique < 3 or arabic_unique < 3:
        return False, "too_few_unique_chars"
    
    return True, "valid"


def filter_dataset(input_csv: str, output_csv: str):
    print("="*70)
    print(" FILTERING MISALIGNED PAIRS")
    print("="*70)
    
    print(f"\n Loading: {input_csv}")
    df = pd.read_csv(input_csv)
    
    original_count = len(df)
    print(f"✓ Loaded {original_count:,} rows")
    
    rejection_reasons = {}
    valid_indices = []
    
    print(f"\n Validating pairs...")
    for idx, row in df.iterrows():
        arabizi = row.get('arabizi_new', '')
        arabic = row.get('arabic_new', '')
        
        is_valid, reason = is_valid_pair(arabizi, arabic)
        
        if is_valid:
            valid_indices.append(idx)
        else:
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
        
        if (idx + 1) % 10000 == 0:
            print(f"  Processed {idx+1:,}/{original_count:,} rows...", end='\r')
    
    print(f"  Processed {original_count:,}/{original_count:,} rows... Done!")
    
    filtered_df = df.iloc[valid_indices].copy()
    
    print(f"\n  Removing duplicates...")
    before_dedup = len(filtered_df)
    filtered_df = filtered_df.drop_duplicates(subset=['arabizi_new', 'arabic_new'])
    after_dedup = len(filtered_df)
    duplicates_removed = before_dedup - after_dedup
    
    # Statistics
    removed_count = original_count - len(filtered_df)
    kept_percentage = (len(filtered_df) / original_count) * 100
    
    print(f"\n FILTERING RESULTS:")
    print(f"   Original rows:     {original_count:,}")
    print(f"   Valid rows:        {len(filtered_df):,}")
    print(f"   Removed rows:      {removed_count:,}")
    print(f"   Duplicates removed: {duplicates_removed:,}")
    print(f"   Kept percentage:   {kept_percentage:.2f}%")
    
    print(f"\n Rejection Reasons:")
    for reason, count in sorted(rejection_reasons.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / original_count) * 100
        print(f"   {reason:30s}: {count:6,} ({percentage:5.2f}%)")
    
    print(f"\n Saving filtered dataset...")
    filtered_df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"✓ Saved to: {output_csv}")
    
    print(f"\n Sample of valid pairs:")
    print("-" * 70)
    for _, row in filtered_df.head(10).iterrows():
        arabizi = row['arabizi_new']
        arabic = row['arabic_new']
        print(f"  {arabizi:30s} → {arabic}")
    
    print("\n" + "="*70)
    print(" FILTERING COMPLETE")
    print("="*70)
    
    return filtered_df, rejection_reasons


def analyze_filtered_dataset(csv_path: str):
    print("\n" + "="*70)
    print(" FINAL QUALITY ANALYSIS")
    print("="*70)
    
    df = pd.read_csv(csv_path)
    
    print(f"\nDataset size: {len(df):,} rows")
    
    arabizi_lengths = df['arabizi_new'].str.len()
    arabic_lengths = df['arabic_new'].str.len()
    
    print(f"\n Length Statistics:")
    print(f"   Arabizi - Mean: {arabizi_lengths.mean():.1f}, Median: {arabizi_lengths.median():.1f}")
    print(f"   Arabic  - Mean: {arabic_lengths.mean():.1f}, Median: {arabic_lengths.median():.1f}")
    
    all_arabic = ''.join(df['arabic_new'].astype(str))
    char_counts = {}
    for char in all_arabic:
        if char != ' ':
            char_counts[char] = char_counts.get(char, 0) + 1
    
    total_chars = len(all_arabic.replace(' ', ''))
    
    print(f"\n Top 15 Arabic Characters:")
    print(f"   {'Char':<6} {'Count':<12} {'Freq %':<10}")
    print("   " + "-"*30)
    
    sorted_chars = sorted(char_counts.items(), key=lambda x: x[1], reverse=True)
    for char, count in sorted_chars[:15]:
        freq = (count / total_chars) * 100
        print(f"   {char:<6} {count:<12,} {freq:<10.2f}")
    

    max_freq = sorted_chars[0][1] / total_chars
    if max_freq > 0.15:
        print(f"\n  Warning: Most frequent character appears {max_freq*100:.2f}% of the time")
        print(f"   Consider further cleaning if this seems too high")
    else:
        print(f"\n Character distribution looks balanced (max freq: {max_freq*100:.2f}%)")
    
    print(f"\n Random sample validation:")
    sample = df.sample(min(5, len(df)))
    for _, row in sample.iterrows():
        print(f"   {row['arabizi_new']:30s} → {row['arabic_new']}")


if __name__ == "__main__":
    
    INPUT_FILE = "FINAL_CLEANED_dataset.csv"
    OUTPUT_FILE = "FINAL_FILTERED_dataset.csv"
    
    print("Starting dataset filtering pipeline...\n")
    
    try:
        filtered_df, reasons = filter_dataset(INPUT_FILE, OUTPUT_FILE)
        analyze_filtered_dataset(OUTPUT_FILE)
        
        print(f"\n{'='*70}")
        print(f" SUCCESS! Your dataset is ready for training.")
        print(f" Final dataset: {OUTPUT_FILE}")
        print(f" Total examples: {len(filtered_df):,}")
        print(f"{'='*70}")
        
    except FileNotFoundError:
        print(f" Error: Could not find '{INPUT_FILE}'")
        print(f"   Make sure the file exists in the current directory")
    except Exception as e:
        print(f" Error: {e}")
        import traceback
        traceback.print_exc()