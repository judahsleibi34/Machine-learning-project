import pandas as pd
import unicodedata
import re
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

def clean_text(text):

    if pd.isna(text):
        return text
    
    text = str(text)
    
    format_chars = [
        '\u200b', '\u200c', '\u200d', '\u200e', '\u200f',
        '\ufeff', '\u202a', '\u202b', '\u202c', '\u202d', '\u202e'
    ]
    for char in format_chars:
        text = text.replace(char, '')
    
    text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C' 
                   or char in ['\n', '\t'])
    
    text = unicodedata.normalize('NFC', text)
    
    text = ''.join(char for char in text 
                   if unicodedata.category(char) not in ['Co', 'Cs', 'Cn'])
    
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n+', '\n', text)
    
    text = text.strip()

    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'\[\s*\]', '', text)
    text = re.sub(r'"\s*"', '', text)
    text = re.sub(r"'\s*'", '', text)
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = re.sub(r'([.,!?;:])\1+', r'\1', text)
    
    return text.strip()


def remove_problematic_scripts(text, keep_chinese=False):

    if pd.isna(text):
        return text, False
    
    text = str(text)
    has_issue = False
    
    if re.search(r'[\u4E00-\u9FFF]', text):
        has_issue = True
        if not keep_chinese:
            text = re.sub(r'[\u4E00-\u9FFF]+', '', text)
            text = re.sub(r' +', ' ', text).strip()
    
    return text, has_issue

def clean_row_parallel(args):

    idx, row, columns_to_clean, remove_chinese = args
    cleaned_row = row.copy()
    has_issues = False
    
    for col in columns_to_clean:
        if col in row.index:
            cleaned_text = clean_text(row[col])
            cleaned_text, issue = remove_problematic_scripts(cleaned_text, keep_chinese=not remove_chinese)
            
            if issue:
                has_issues = True
            
            cleaned_row[col] = cleaned_text
    
    return idx, cleaned_row, has_issues


def clean_dataset_parallel(df, columns_to_clean, remove_chinese_rows=True, n_jobs=None):
    if n_jobs is None:
        n_jobs = cpu_count()
    
    print(f"\nCleaning dataset with {n_jobs} CPU cores...")
    print(f"Columns to clean: {columns_to_clean}")
    print(f"Remove Chinese characters: {remove_chinese_rows}")
    
    args = [(idx, row, columns_to_clean, remove_chinese_rows) 
            for idx, row in df.iterrows()]
    
    with Pool(processes=n_jobs) as pool:
        results = list(tqdm(
            pool.imap(clean_row_parallel, args, chunksize=1000),
            total=len(args),
            desc="Cleaning rows"
        ))
    
    cleaned_rows = []
    problematic_indices = []
    
    for idx, cleaned_row, has_issues in results:
        cleaned_rows.append(cleaned_row)
        if has_issues:
            problematic_indices.append(idx)
    
    cleaned_df = pd.DataFrame(cleaned_rows)
    
    return cleaned_df, problematic_indices


def validate_cleaning(original_df, cleaned_df):
    print("\n" + "="*80)
    print("VALIDATION REPORT")
    print("="*80)
    
    print(f"\nOriginal rows: {len(original_df)}")
    print(f"Cleaned rows: {len(cleaned_df)}")
    print(f"Rows removed: {len(original_df) - len(cleaned_df)}")
    
    print(f"\nNull values in original: {original_df.isnull().sum().sum()}")
    print(f"Null values in cleaned: {cleaned_df.isnull().sum().sum()}")
    
    for col in cleaned_df.columns:
        if cleaned_df[col].dtype == 'object':
            empty_count = (cleaned_df[col].str.strip() == '').sum()
            if empty_count > 0:
                print(f"Empty strings in '{col}': {empty_count}")
    
    print("\nCharacter count comparison:")
    for col in cleaned_df.select_dtypes(include=['object']).columns:
        orig_chars = original_df[col].str.len().sum()
        clean_chars = cleaned_df[col].str.len().sum()
        removed = orig_chars - clean_chars
        removed_pct = (removed / orig_chars * 100) if orig_chars > 0 else 0
        print(f"  {col}: {removed:,} characters removed ({removed_pct:.2f}%)")


def check_remaining_issues(df, columns_to_check):
    print("\n" + "="*80)
    print("REMAINING ISSUES CHECK")
    print("="*80)
    
    for col in columns_to_check:
        format_chars = 0
        chinese_chars = 0
        control_chars = 0
        
        for text in df[col]:
            if pd.isna(text):
                continue
            text = str(text)
            
            if any(c in text for c in ['\u200b', '\u200c', '\u200d', '\u200e', '\u200f', '\ufeff']):
                format_chars += 1
            
            if re.search(r'[\u4E00-\u9FFF]', text):
                chinese_chars += 1
            
            if any(unicodedata.category(c).startswith('C') and c not in ['\n', '\t'] for c in text):
                control_chars += 1
        
        print(f"\n{col}:")
        print(f"  Rows with format characters: {format_chars}")
        print(f"  Rows with Chinese characters: {chinese_chars}")
        print(f"  Rows with control characters: {control_chars}")
        
        if format_chars == 0 and chinese_chars == 0 and control_chars == 0:
            print(f"Column is clean!")


def main():
    INPUT_FILE = 'translated_arabic_arabizi_cleaned_dataset.csv'
    OUTPUT_FILE = 'translated_arabic_arabizi_advance_cleaning_dataset.csv'
    PROBLEMATIC_FILE = 'removed_problematic_rows.csv'
    
    COLUMNS_TO_CLEAN = ['arabic_new', 'arabizi_new']
    REMOVE_CHINESE_ROWS = False  
    REMOVE_ROWS_WITH_CHINESE = True  
    
    print("="*80)
    print("COMPREHENSIVE DATA CLEANING")
    print("="*80)
    
    print(f"\nLoading data from '{INPUT_FILE}'...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    
    original_df = df.copy()
    
    cleaned_df, problematic_indices = clean_dataset_parallel(
        df, 
        COLUMNS_TO_CLEAN,
        remove_chinese_rows=REMOVE_CHINESE_ROWS,
        n_jobs=cpu_count()
    )
    
    if REMOVE_ROWS_WITH_CHINESE and problematic_indices:
        print(f"\n Found {len(problematic_indices)} rows with Chinese characters")
        print("Removing these rows completely...")
        

        problematic_df = df.iloc[problematic_indices]
        problematic_df.to_csv(PROBLEMATIC_FILE, index=False)
        print(f"Saved problematic rows to '{PROBLEMATIC_FILE}'")
        
        cleaned_df = cleaned_df.drop(problematic_indices).reset_index(drop=True)
    
    print("\nRemoving empty rows...")
    before_empty_removal = len(cleaned_df)
    for col in COLUMNS_TO_CLEAN:
        cleaned_df = cleaned_df[cleaned_df[col].str.strip() != '']
    after_empty_removal = len(cleaned_df)
    print(f"Removed {before_empty_removal - after_empty_removal} empty rows")
    
    validate_cleaning(original_df, cleaned_df)
    
    check_remaining_issues(cleaned_df, COLUMNS_TO_CLEAN)
    
    print(f"\n{'='*80}")
    print("SAVING CLEANED DATASET")
    print(f"{'='*80}")
    cleaned_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n Saved cleaned dataset to '{OUTPUT_FILE}'")
    print(f"Final dataset size: {len(cleaned_df)} rows")
    print(f"Rows removed: {len(original_df) - len(cleaned_df)} ({(len(original_df) - len(cleaned_df))/len(original_df)*100:.2f}%)")
    

    print(f"\n{'='*80}")
    print("CLEANING COMPLETE!")
    print(f"{'='*80}")
    print(f"\nFiles created:")
    print(f"  1. {OUTPUT_FILE} - Clean dataset ({len(cleaned_df)} rows)")
    
    if REMOVE_ROWS_WITH_CHINESE and problematic_indices:
        print(f"  2. {PROBLEMATIC_FILE} - Removed rows ({len(problematic_indices)} rows)")
        
    print(f"\nCleaning operations performed:")
    print(f"  ✓ Removed invisible format characters (ZWS, RTL marks, etc.)")
    print(f"  ✓ Removed control characters")
    print(f"  ✓ Normalized Unicode (NFC)")
    print(f"  ✓ Removed unusual Unicode categories")
    print(f"  ✓ Fixed multiple spaces and newlines")
    print(f"  ✓ Cleaned punctuation spacing")
    print(f"  ✓ Removed empty brackets and quotes")
    
    if REMOVE_ROWS_WITH_CHINESE:
        print(f"  ✓ Removed rows with Chinese characters")
    print(f"  ✓ Removed empty rows")


if __name__ == "__main__":
    main()
    