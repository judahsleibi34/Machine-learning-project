"""
DIAGNOSTIC: Find out WHY some rows still have Arabic after conversion
"""

import pandas as pd
import re


def has_arabic_script(text):
    """Check if text contains Arabic Unicode"""
    if pd.isna(text) or not text:
        return False
    return bool(re.search(r'[\u0600-\u06FF]', str(text)))


def diagnose_arabic_leakage(csv_file="translated_full_dataset_FIXED.csv", sample_size=100):
    """
    Check why Arabic script is in the dataset
    """
    
    print("="*80)
    print("DIAGNOSTIC: Why is there Arabic in the data?")
    print("="*80)
    
    # Load a sample
    print(f"\nLoading first {sample_size:,} rows...")
    df = pd.read_csv(csv_file, nrows=sample_size)
    
    print(f"Columns: {list(df.columns)}")
    print(f"Loaded: {len(df):,} rows\n")
    
    # Check each column for Arabic
    print("="*80)
    print("CHECKING EACH COLUMN FOR ARABIC SCRIPT")
    print("="*80)
    
    for col in df.columns:
        if df[col].dtype == 'object':  # Text columns only
            has_arabic_count = df[col].apply(has_arabic_script).sum()
            pct = (has_arabic_count / len(df)) * 100
            
            if has_arabic_count > 0:
                print(f"\n{col}: {has_arabic_count}/{len(df)} ({pct:.1f}%) have Arabic")
                
                # Show a sample
                sample_with_arabic = df[df[col].apply(has_arabic_script)][col].head(3)
                for i, text in enumerate(sample_with_arabic, 1):
                    print(f"  Example {i}: {str(text)[:100]}")
    
    # Focus on arabizi_new column
    print("\n" + "="*80)
    print("DETAILED CHECK: arabizi_new column")
    print("="*80)
    
    if 'arabizi_new' in df.columns:
        arabizi_with_arabic = df[df['arabizi_new'].apply(has_arabic_script)]
        
        print(f"\nFound {len(arabizi_with_arabic)} rows with Arabic in arabizi_new")
        
        if len(arabizi_with_arabic) > 0:
            print("\n" + "-"*80)
            print("SAMPLE PROBLEMATIC ROWS:")
            print("-"*80)
            
            for idx, row in arabizi_with_arabic.head(10).iterrows():
                print(f"\nRow {idx}:")
                print(f"  is_english: {row.get('is_english', 'N/A')}")
                print(f"  is_arabic:  {row.get('is_arabic', 'N/A')}")
                print(f"  is_arabizi: {row.get('is_arabizi', 'N/A')}")
                print(f"  text:       {str(row.get('text', ''))[:80]}")
                print(f"  arabic_new: {str(row.get('arabic_new', ''))[:80]}")
                print(f"  arabizi_new: {str(row.get('arabizi_new', ''))[:80]}")
                
                # Find the Arabic characters
                arabizi = str(row.get('arabizi_new', ''))
                arabic_chars = [char for char in arabizi if '\u0600' <= char <= '\u06FF']
                print(f"  Arabic chars found: {arabic_chars[:10]}")
    
    # Check if Arabic is coming from the source
    print("\n" + "="*80)
    print("HYPOTHESIS TEST")
    print("="*80)
    
    if 'arabic_new' in df.columns and 'arabizi_new' in df.columns:
        # Are rows where arabizi_new has Arabic the same rows where arabic_new has Arabic?
        arabizi_has_arabic = df['arabizi_new'].apply(has_arabic_script)
        arabic_has_arabic = df['arabic_new'].apply(has_arabic_script)
        
        same_source = (arabizi_has_arabic & arabic_has_arabic).sum()
        
        print(f"\nRows where arabic_new has Arabic: {arabic_has_arabic.sum()}")
        print(f"Rows where arabizi_new has Arabic: {arabizi_has_arabic.sum()}")
        print(f"Rows where BOTH have Arabic: {same_source}")
        
        if same_source == arabizi_has_arabic.sum():
            print("\n✅ HYPOTHESIS: arabizi_new Arabic is COPIED FROM arabic_new!")
            print("   The converter is NOT being run on these rows")
            print("   OR the arabic_new column itself contains mixed Arabic/Latin")
        else:
            print("\n⚠️  HYPOTHESIS: Converter is creating Arabic somehow")
    
    # Check the actual conversion
    print("\n" + "="*80)
    print("TEST CONVERSION ON PROBLEMATIC ROWS")
    print("="*80)
    
    # Import the fixed converter
    from standalone_repair import FixedArabiziConverter
    converter = FixedArabiziConverter(dialect='egyptian')
    
    if 'arabic_new' in df.columns and 'arabizi_new' in df.columns:
        problematic = df[df['arabizi_new'].apply(has_arabic_script)].head(5)
        
        for idx, row in problematic.iterrows():
            arabic_text = str(row['arabic_new'])
            current_arabizi = str(row['arabizi_new'])
            
            print(f"\n--- Row {idx} ---")
            print(f"Input (arabic_new):  {arabic_text[:100]}")
            print(f"Current (arabizi_new): {current_arabizi[:100]}")
            
            # Test conversion
            test_result = converter.convert(arabic_text)
            print(f"Test convert result:   {test_result[:100]}")
            
            # Check if test result has Arabic
            if has_arabic_script(test_result):
                print("  ❌ Converter STILL produces Arabic!")
                
                # Find unmapped chars
                arabic_chars = [char for char in arabic_text if '\u0600' <= char <= '\u06FF']
                unique_chars = list(set(arabic_chars))
                print(f"  Unique Arabic chars in input: {unique_chars[:20]}")
            else:
                print("  ✅ Converter produces clean output")
                print("  → Problem: arabizi_new was NOT converted properly in pipeline")


if __name__ == "__main__":
    diagnose_arabic_leakage()