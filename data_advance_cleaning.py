import pandas as pd
import unicodedata
import re
from collections import Counter
from multiprocessing import Pool, cpu_count
import numpy as np
from tqdm import tqdm

def analyze_row(args):
    idx, text, col_name = args
    
    result = {
        'row': idx,
        'column': col_name,
        'has_issues': False,
        'control_chars': [],
        'unusual_unicode': [],
        'scripts': set()
    }
    
    if pd.isna(text):
        return result
    
    text_str = str(text)
    
    control_chars = [c for c in text_str if unicodedata.category(c).startswith('C')]
    if control_chars:
        result['control_chars'] = control_chars
        result['has_issues'] = True
        result['text_preview'] = text_str[:100]
    
    unusual = []
    for c in text_str:
        cat = unicodedata.category(c)
        if cat in ['Cf', 'Cs', 'Co', 'Cn']:
            unusual.append((c, cat, unicodedata.name(c, 'UNKNOWN')))
    
    if unusual:
        result['unusual_unicode'] = unusual[:10]  
        result['has_issues'] = True
        result['text_preview'] = text_str[:100]
    
    scripts = set()
    for c in text_str:
        if re.match(r'[a-zA-Z]', c):
            scripts.add('Latin')
        elif re.match(r'[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]', c):
            scripts.add('Arabic')
        elif re.match(r'[\u4E00-\u9FFF]', c):
            scripts.add('Chinese')
        elif re.match(r'\d', c):
            scripts.add('Digit')
    
    result['scripts'] = scripts
    if len(scripts) > 2 and 'Chinese' in scripts:
        result['has_issues'] = True
        result['text_preview'] = text_str[:100]
    
    return result


def analyze_characters_parallel(df, columns_to_check, n_jobs=None):
    if n_jobs is None:
        n_jobs = cpu_count()
    
    print(f"Using {n_jobs} CPU cores for parallel processing")
    
    results = {}
    
    for col in columns_to_check:
        print(f"\n{'='*60}")
        print(f"Analyzing column: {col}")
        print(f"{'='*60}")
        
        args = [(idx, text, col) for idx, text in enumerate(df[col])]
        
        with Pool(processes=n_jobs) as pool:
            row_results = list(tqdm(
                pool.imap(analyze_row, args, chunksize=1000),
                total=len(args),
                desc=f"Processing {col}"
            ))
        
        col_results = {
            'null_values': df[col].isna().sum(),
            'control_chars': [],
            'unusual_unicode': [],
            'mixed_scripts': []
        }
        
        for res in row_results:
            if res['has_issues']:
                if res['control_chars']:
                    col_results['control_chars'].append({
                        'row': res['row'],
                        'chars': res['control_chars'],
                        'text_preview': res.get('text_preview', '')
                    })
                if res['unusual_unicode']:
                    col_results['unusual_unicode'].append({
                        'row': res['row'],
                        'chars': res['unusual_unicode'],
                        'text_preview': res.get('text_preview', '')
                    })
                if len(res['scripts']) > 2 and 'Chinese' in res['scripts']:
                    col_results['mixed_scripts'].append({
                        'row': res['row'],
                        'scripts': res['scripts'],
                        'text_preview': res.get('text_preview', '')
                    })
        
        print(f"\nNull values: {col_results['null_values']}")
        print(f"Rows with control characters: {len(col_results['control_chars'])}")
        print(f"Rows with unusual Unicode: {len(col_results['unusual_unicode'])}")
        print(f"Rows with mixed scripts (including Chinese): {len(col_results['mixed_scripts'])}")
        
        if col_results['control_chars']:
            print("\nFirst 5 rows with control characters:")
            for item in col_results['control_chars'][:5]:
                print(f"  Row {item['row']}: {repr(item['chars'])} in '{item['text_preview']}'")
        
        if col_results['unusual_unicode']:
            print("\nFirst 5 rows with unusual Unicode:")
            for item in col_results['unusual_unicode'][:5]:
                print(f"  Row {item['row']}: {item['chars'][:3]} in '{item['text_preview']}'")
        
        if col_results['mixed_scripts']:
            print("\nFirst 5 rows with mixed scripts:")
            for item in col_results['mixed_scripts'][:5]:
                print(f"  Row {item['row']}: Scripts: {item['scripts']}")
                print(f"    Text: '{item['text_preview']}'")
        
        results[col] = col_results
    
    return results

def count_characters_parallel(args):
    texts = args
    all_chars = []
    for text in texts:
        if pd.notna(text):
            all_chars.extend(list(str(text)))
    return Counter(all_chars)


def get_character_statistics_parallel(df, columns_to_check, n_jobs=None):
    if n_jobs is None:
        n_jobs = cpu_count()
    
    for col in columns_to_check:
        print(f"\n{'='*60}")
        print(f"Character Statistics for: {col}")
        print(f"{'='*60}")
        
        data = df[col].dropna().values
        chunks = np.array_split(data, n_jobs * 4)  
        
        with Pool(processes=n_jobs) as pool:
            chunk_counters = list(tqdm(
                pool.imap(count_characters_parallel, chunks),
                total=len(chunks),
                desc=f"Counting characters in {col}"
            ))
        
        char_counts = Counter()
        for counter in chunk_counters:
            char_counts.update(counter)
        
        print(f"\nTotal unique characters: {len(char_counts)}")
        print(f"Total character count: {sum(char_counts.values())}")
        
        print("\nTop 20 most common characters:")
        for char, count in char_counts.most_common(20):
            cat = unicodedata.category(char)
            name = unicodedata.name(char, 'UNKNOWN')
            print(f"  '{char}' (U+{ord(char):04X}): {count:6d} times - {cat} - {name}")

def find_problematic_row(args):
    idx, text = args
    
    problematic_categories = {
        'Cc': 'Control characters',
        'Cf': 'Format characters',
        'Cs': 'Surrogate characters',
        'Co': 'Private use',
        'Cn': 'Unassigned'
    }
    
    if pd.isna(text):
        return None
    
    text_str = str(text)
    issues = []
    
    for c in text_str:
        cat = unicodedata.category(c)
        if cat in problematic_categories:
            issues.append((c, cat, problematic_categories[cat]))
    
    if issues:
        return {
            'row': idx,
            'text_preview': text_str[:80],
            'issues': issues
        }
    return None


def find_problematic_characters_parallel(df, columns_to_check, n_jobs=None):
    if n_jobs is None:
        n_jobs = cpu_count()
    
    for col in columns_to_check:
        print(f"\n{'='*60}")
        print(f"Problematic Characters in: {col}")
        print(f"{'='*60}")
        
        args = [(idx, text) for idx, text in enumerate(df[col])]
        
        with Pool(processes=n_jobs) as pool:
            results = list(tqdm(
                pool.imap(find_problematic_row, args, chunksize=1000),
                total=len(args),
                desc=f"Finding issues in {col}"
            ))
        
        problematic_rows = [r for r in results if r is not None]
        
        if problematic_rows:
            print(f"\nFound {len(problematic_rows)} rows with problematic characters")
            print("\nShowing first 10 examples:")
            for item in problematic_rows[:10]:
                print(f"\nRow {item['row']}:")
                print(f"  Text preview: '{item['text_preview']}'")
                for char, cat, desc in item['issues'][:5]:  # Show first 5 issues
                    print(f"  - Character: {repr(char)} (U+{ord(char):04X}) - {desc}")
        else:
            print("\nNo problematic characters found!")


if __name__ == "__main__":
    print("Loading dataset...")
    df = pd.read_csv('miss_translated_arabic_arabizi_cleaned_dataset.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    df.columns = df.columns.str.replace("'", "")

    columns_to_check = ['arabic_new', 'arabizi_new']
    
    n_cores = cpu_count()
    print(f"\nAvailable CPU cores: {n_cores}")
    print(f"Using {n_cores} cores for parallel processing\n")
    
    print("\n" + "="*80)
    print("1. DETAILED CHARACTER ANALYSIS (PARALLEL)")
    print("="*80)
    results = analyze_characters_parallel(df, columns_to_check, n_jobs=n_cores)
    
    print("\n" + "="*80)
    print("2. CHARACTER STATISTICS (PARALLEL)")
    print("="*80)
    get_character_statistics_parallel(df, columns_to_check, n_jobs=n_cores)
    
    print("\n" + "="*80)
    print("3. PROBLEMATIC CHARACTERS SEARCH (PARALLEL)")
    print("="*80)
    find_problematic_characters_parallel(df, columns_to_check, n_jobs=n_cores)
    
    print("\n" + "="*80)
    print("4. EXPORTING PROBLEMATIC ROWS")
    print("="*80)
    
    all_problematic_indices = set()
    for col, col_results in results.items():
        for item in col_results['control_chars']:
            all_problematic_indices.add(item['row'])
        for item in col_results['unusual_unicode']:
            all_problematic_indices.add(item['row'])
    
    if all_problematic_indices:
        problematic_df = df.iloc[list(all_problematic_indices)]
        output_file = 'problematic_rows.csv'
        problematic_df.to_csv(output_file, index=False)
        print(f"Exported {len(problematic_df)} problematic rows to '{output_file}'")
    else:
        print("No problematic rows to export!")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)