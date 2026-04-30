import pandas as pd
import numpy as np

df = pd.read_csv('translated_full_dataset_FIXED.csv')

TOTAL         = len(df)
TARGET        = TOTAL // 3

ARABIC_HAVE   = df['is_arabic'].sum()
ARABIZI_HAVE  = df['is_arabizi'].sum()

ARABIC_NEED   = TARGET - ARABIC_HAVE
ARABIZI_NEED  = TARGET - ARABIZI_HAVE

print(f"Target per class : {TARGET:,}")
print(f"Need to swap → Arabic  : {ARABIC_NEED:,}")
print(f"Need to swap → Arabizi : {ARABIZI_NEED:,}")

english_idx = df[df['is_english'] == 1].index.tolist()
np.random.shuffle(english_idx)

arabic_swap_idx  = english_idx[:ARABIC_NEED]
arabizi_swap_idx = english_idx[ARABIC_NEED: ARABIC_NEED + ARABIZI_NEED]

df.loc[arabic_swap_idx, 'text']       = df.loc[arabic_swap_idx, 'arabic_new']
df.loc[arabic_swap_idx, 'is_english'] = 0
df.loc[arabic_swap_idx, 'is_arabic']  = 1
df.loc[arabic_swap_idx, 'is_arabizi'] = 0

df.loc[arabizi_swap_idx, 'text']       = df.loc[arabizi_swap_idx, 'arabizi_new']
df.loc[arabizi_swap_idx, 'is_english'] = 0
df.loc[arabizi_swap_idx, 'is_arabic']  = 0
df.loc[arabizi_swap_idx, 'is_arabizi'] = 1

print("\nFinal class distribution:")
print(f"  English : {df['is_english'].sum():,}")
print(f"  Arabic  : {df['is_arabic'].sum():,}")
print(f"  Arabizi : {df['is_arabizi'].sum():,}")
print(f"  Total   : {len(df):,}")

df.to_csv('XGBoost_dataset.csv', index=False)
print("\nSaved to XGBoost_dataset.csv")