"""
CLEAN YOUR ARABIZI DATASET
Removes inconsistencies and filters to reasonable lengths
"""

import pandas as pd
import numpy as np
from collections import Counter
from tqdm import tqdm

def clean_dataset(input_csv="FINAL_FILTERED_dataset.csv", 
                  output_csv="CLEANED_dataset.csv",
                  max_length=50):
    """
    Clean the dataset by:
    1. Removing very long sequences (>max_length chars)
    2. Handling inconsistent mappings (keep most common translation)
    3. Removing duplicates
    4. Basic text normalization
    """
    
    print("="*70)
    print("🧹 DATASET CLEANING PIPELINE")
    print("="*70)
    
    # Load data
    print(f"\n📂 Loading: {input_csv}")
    df = pd.read_csv(input_csv)
    initial_size = len(df)
    print(f"✓ Loaded {initial_size:,} rows")
    
    # Step 1: Remove very long sequences
    print(f"\n✂️  Step 1: Filtering by length (max={max_length} chars)")
    df['arabizi_len'] = df['arabizi_new'].astype(str).str.len()
    df['arabic_len'] = df['arabic_new'].astype(str).str.len()
    
    df_filtered = df[
        (df['arabizi_len'] >= 3) & 
        (df['arabizi_len'] <= max_length) &
        (df['arabic_len'] >= 3) & 
        (df['arabic_len'] <= max_length)
    ].copy()
    
    print(f"   Removed: {initial_size - len(df_filtered):,} rows")
    print(f"   Remaining: {len(df_filtered):,} rows")
    
    # Step 2: Handle inconsistent mappings
    print(f"\n🔧 Step 2: Resolving inconsistent mappings")
    
    # For each arabizi word, keep only the MOST COMMON arabic translation
    mapping_counts = df_filtered.groupby(['arabizi_new', 'arabic_new']).size().reset_index(name='count')
    
    # Get the most common translation for each arabizi word
    most_common = mapping_counts.loc[
        mapping_counts.groupby('arabizi_new')['count'].idxmax()
    ]
    
    # Create a clean mapping dictionary
    clean_mapping = dict(zip(most_common['arabizi_new'], most_common['arabic_new']))
    
    # Apply the clean mapping
    df_filtered['arabic_clean'] = df_filtered['arabizi_new'].map(clean_mapping)
    
    # Remove rows where mapping failed
    df_filtered = df_filtered[df_filtered['arabic_clean'].notna()].copy()
    
    # Check how many inconsistencies were resolved
    inconsistent_before = df_filtered.groupby('arabizi_new')['arabic_new'].nunique()
    inconsistent_count = (inconsistent_before > 1).sum()
    
    print(f"   Resolved {inconsistent_count:,} inconsistent mappings")
    print(f"   Remaining: {len(df_filtered):,} rows")
    
    # Step 3: Remove exact duplicates
    print(f"\n🗑️  Step 3: Removing duplicates")
    before_dedup = len(df_filtered)
    df_filtered = df_filtered.drop_duplicates(subset=['arabizi_new', 'arabic_clean'])
    print(f"   Removed: {before_dedup - len(df_filtered):,} duplicate rows")
    print(f"   Remaining: {len(df_filtered):,} rows")
    
    # Step 4: Basic normalization
    print(f"\n✨ Step 4: Text normalization")
    
    # Remove leading/trailing spaces
    df_filtered['arabizi_new'] = df_filtered['arabizi_new'].str.strip()
    df_filtered['arabic_clean'] = df_filtered['arabic_clean'].str.strip()
    
    # Remove rows with empty strings
    df_filtered = df_filtered[
        (df_filtered['arabizi_new'].str.len() > 0) &
        (df_filtered['arabic_clean'].str.len() > 0)
    ]
    
    print(f"   Remaining: {len(df_filtered):,} rows")
    
    # Create final clean dataset
    df_clean = df_filtered[['arabizi_new', 'arabic_clean']].copy()
    df_clean.columns = ['arabizi', 'arabic']
    
    # Sort by length (train on short sequences first)
    df_clean['len'] = df_clean['arabizi'].str.len()
    df_clean = df_clean.sort_values('len').drop('len', axis=1)
    
    # Save
    print(f"\n💾 Saving cleaned dataset to: {output_csv}")
    df_clean.to_csv(output_csv, index=False)
    print(f"✓ Saved {len(df_clean):,} clean rows")
    
    # Summary statistics
    print(f"\n{'='*70}")
    print(f"📊 CLEANING SUMMARY")
    print(f"{'='*70}")
    print(f"   Initial rows:     {initial_size:,}")
    print(f"   Final rows:       {len(df_clean):,}")
    print(f"   Reduction:        {(1 - len(df_clean)/initial_size)*100:.1f}%")
    print(f"   Avg arabizi len:  {df_clean['arabizi'].str.len().mean():.1f} chars")
    print(f"   Avg arabic len:   {df_clean['arabic'].str.len().mean():.1f} chars")
    print(f"{'='*70}")
    
    # Show samples
    print(f"\n📝 SAMPLE CLEANED DATA (10 examples):")
    for idx, row in df_clean.sample(min(10, len(df_clean))).iterrows():
        print(f"   {row['arabizi']:30s} → {row['arabic']}")
    
    print(f"\n✅ Dataset cleaned successfully!")
    print(f"💡 Now update your training script to use: {output_csv}")
    print(f"   Change: CSV_PATH = '{output_csv}'")
    print(f"   And use columns: 'arabizi' and 'arabic'\n")
    
    return df_clean


def analyze_cleaned_dataset(csv_path="CLEANED_dataset.csv"):
    """Quick analysis of the cleaned dataset"""
    
    print(f"\n{'='*70}")
    print(f"📊 CLEANED DATASET ANALYSIS")
    print(f"{'='*70}")
    
    df = pd.read_csv(csv_path)
    
    print(f"\n✓ Total rows: {len(df):,}")
    
    # Check for remaining inconsistencies
    inconsistent = df.groupby('arabizi')['arabic'].nunique()
    still_inconsistent = (inconsistent > 1).sum()
    
    print(f"✓ Inconsistent mappings: {still_inconsistent}")
    
    if still_inconsistent > 0:
        print(f"\n⚠️  WARNING: Still have {still_inconsistent} inconsistent mappings")
        print(f"   Top 5 examples:")
        for arabizi in inconsistent[inconsistent > 1].head().index:
            variants = df[df['arabizi'] == arabizi]['arabic'].unique()
            print(f"      '{arabizi}' → {variants[:3]}")
    
    # Length stats
    df['arabizi_len'] = df['arabizi'].str.len()
    df['arabic_len'] = df['arabic'].str.len()
    
    print(f"\n📏 Length Statistics:")
    print(f"   Arabizi: min={df['arabizi_len'].min()}, max={df['arabizi_len'].max()}, mean={df['arabizi_len'].mean():.1f}")
    print(f"   Arabic:  min={df['arabic_len'].min()}, max={df['arabic_len'].max()}, mean={df['arabic_len'].mean():.1f}")
    
    # Character vocabulary
    arabizi_chars = set(''.join(df['arabizi']))
    arabic_chars = set(''.join(df['arabic']))
    
    print(f"\n🔤 Vocabulary:")
    print(f"   Arabizi chars: {len(arabizi_chars)}")
    print(f"   Arabic chars:  {len(arabic_chars)}")
    
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    # Clean the dataset
    df_clean = clean_dataset(
        input_csv="FINAL_FILTERED_dataset.csv",
        output_csv="CLEANED_dataset.csv",
        max_length=50  # Only keep sequences <= 50 chars
    )
    
    # Analyze the cleaned data
    analyze_cleaned_dataset("CLEANED_dataset.csv")
    
    print("\n" + "="*70)
    print("🎯 NEXT STEPS:")
    print("="*70)
    print("1. Use the cleaned dataset: CLEANED_dataset.csv")
    print("2. Update your training script:")
    print("   - CSV_PATH = 'CLEANED_dataset.csv'")
    print("   - Column names: 'arabizi' and 'arabic'")
    print("3. Run training with the pure transformer model I gave you")
    print("4. You should see MUCH better results now!")
    print("="*70 + "\n")