# import re
# import unicodedata
# from typing import Union, List, Optional, Dict
# import pandas as pd
# from tqdm import tqdm


# class ArabicNormalizer:
#     def __init__(
#         self,
#         remove_urls: bool = True,
#         remove_emails: bool = True,
#         remove_mentions: bool = True,
#         remove_hashtags: bool = True,
#         remove_diacritics: bool = True,
#         remove_tatweel: bool = True,
#         normalize_alef: bool = True,
#         normalize_alif_maqsura: bool = True,
#         normalize_ta_marbuta: bool = True,
#         reduce_repeated_chars: bool = True,
#         min_token_length: int = 2,
#         keep_english: bool = True,
#         keep_numbers: bool = True,
#         verbose: bool = False
#     ):
#         self.remove_urls = remove_urls
#         self.remove_emails = remove_emails
#         self.remove_mentions = remove_mentions
#         self.remove_hashtags = remove_hashtags
#         self.remove_diacritics = remove_diacritics
#         self.remove_tatweel = remove_tatweel
#         self.normalize_alef = normalize_alef
#         self.normalize_alif_maqsura = normalize_alif_maqsura
#         self.normalize_ta_marbuta = normalize_ta_marbuta
#         self.reduce_repeated_chars = reduce_repeated_chars
#         self.min_token_length = min_token_length
#         self.keep_english = keep_english
#         self.keep_numbers = keep_numbers
#         self.verbose = verbose
        

#         self.diacritics_pattern = re.compile(r'[\u064B-\u0652\u0670]')
#         self.url_pattern = re.compile(r'http\S+|www\.\S+')
#         self.email_pattern = re.compile(r'\S+@\S+')
#         self.mention_pattern = re.compile(r'@\w+')
#         self.hashtag_pattern = re.compile(r'#')
        
#         allowed_chars = r'\u0600-\u06FF\s!?.,؟،'
#         if self.keep_english:
#             allowed_chars += 'a-zA-Z'
#         if self.keep_numbers:
#             allowed_chars += '0-9'
#         self.char_filter_pattern = re.compile(f'[^{allowed_chars}]')
    
#     def normalize(self, text: Union[str, None]) -> str:
#         if not isinstance(text, str) or len(text.strip()) == 0:
#             return ""
        
#         txt = text
        
#         txt = unicodedata.normalize("NFKC", txt)
        
#         if self.remove_urls:
#             txt = self.url_pattern.sub(' ', txt)
        
#         if self.remove_emails:
#             txt = self.email_pattern.sub(' ', txt)
        
#         if self.remove_mentions:
#             txt = self.mention_pattern.sub(' ', txt)
        
#         if self.remove_hashtags:
#             txt = self.hashtag_pattern.sub('', txt)
        
#         if self.remove_diacritics:
#             txt = self.diacritics_pattern.sub('', txt)
            
#         if self.remove_tatweel:
#             txt = txt.replace('\u0640', '')
        
#         if self.normalize_alef:
#             txt = re.sub('[إأآٱ]', 'ا', txt)

#         if self.normalize_alif_maqsura:
#             txt = txt.replace('ى', 'ي')
        
#         if self.normalize_ta_marbuta:
#             txt = re.sub(r'ة(\s|$)', r'ه\1', txt)
        

#         if self.reduce_repeated_chars:
#             txt = re.sub(r'(.)\1+', r'\1', txt)
        
#         txt = self.char_filter_pattern.sub(' ', txt)
        
#         txt = re.sub(r'\s+', ' ', txt).strip()
        
#         if self.min_token_length > 1:
#             words = txt.split()
#             words = [w for w in words if len(w) >= self.min_token_length or w in ['!', '?', '؟']]
#             txt = ' '.join(words)
        
#         return txt.strip()
    
#     def normalize_batch(self, texts: List[str], show_progress: bool = True) -> List[str]:
#         if show_progress:
#             return [self.normalize(text) for text in tqdm(texts, desc="Normalizing")]
#         return [self.normalize(text) for text in texts]
    
#     def normalize_dataframe(
#         self,
#         df: pd.DataFrame,
#         text_column: str,
#         output_column: Optional[str] = None,
#         inplace: bool = False
#     ) -> pd.DataFrame:

#         if not inplace:
#             df = df.copy()
        
#         if output_column is None:
#             output_column = f"{text_column}_normalized"
        
#         if self.verbose:
#             print(f"Normalizing column '{text_column}' -> '{output_column}'")
        
#         tqdm.pandas(desc="Normalizing")
#         df[output_column] = df[text_column].progress_apply(self.normalize)
        
#         return df

# def _pick_column(cols: List[str], candidates: List[str]) -> Optional[str]:
#     lower = {c.lower(): c for c in cols}
#     for cand in candidates:
#         if cand.lower() in lower:
#             return lower[cand.lower()]
#     return None

# def preprocess_arabic_dataset(
#     input_csv: str,
#     output_csv: str,
#     text_col_candidates: Optional[List[str]] = None,
#     label_col_candidates: Optional[List[str]] = None,
#     min_text_length: int = 3,
#     normalizer_config: Optional[Dict] = None
# ) -> pd.DataFrame:


#     if text_col_candidates is None:
#         text_col_candidates = ["text", "tweet", "Tweet", "content", "new_tweet_content"]
    
#     if label_col_candidates is None:
#         label_col_candidates = ["class1", "Label", "label", "Class", "Labels", "Label_bin"]
    
#     print("=" * 80)
#     print("ARABIC TEXT PREPROCESSING PIPELINE")
#     print("=" * 80)
    
#     # 1. Load CSV
#     print(f"\n[1/6] Loading CSV: {input_csv}")
#     df = pd.read_csv(input_csv)
    
#     text_col = _pick_column(df.columns.tolist(), text_col_candidates)
#     label_col = _pick_column(df.columns.tolist(), label_col_candidates)
    
#     if not text_col or not label_col:
#         print(f"\n❌ ERROR: Could not find text or label columns!")
#         print(f"Available columns: {list(df.columns)}")
#         print(f"Looking for text columns: {text_col_candidates}")
#         print(f"Looking for label columns: {label_col_candidates}")
#         raise ValueError("Could not identify text and label columns")
    
#     print(f"      ✓ Using text column: '{text_col}'")
#     print(f"      ✓ Using label column: '{label_col}'")
#     df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label_raw"})
#     print(f"      ✓ Loaded: {len(df):,} rows")
    
#     print(f"\n[2/6] Dropping missing values...")
#     before = len(df)
#     df = df.dropna(subset=["text", "label_raw"]).reset_index(drop=True)
#     print(f"      {before:,} → {len(df):,} rows")
    
#     print(f"\n[4/6] Normalizing Arabic text...")
#     config = normalizer_config or {}
#     normalizer = ArabicNormalizer(**config)
    
#     tqdm.pandas(desc="      Processing")
#     df["normalized_text"] = df["text"].progress_apply(normalizer.normalize)
    
#     empty_count = (df["normalized_text"].str.len() == 0).sum()
#     short_count = (df["normalized_text"].str.len() < min_text_length).sum()
    
#     print(f"\n      Quality checks:")
#     print(f"      Empty texts: {empty_count}")
#     print(f"      Very short (<{min_text_length} chars): {short_count}")
    
#     before = len(df)
#     df = df[df["normalized_text"].str.len() >= min_text_length].reset_index(drop=True)
#     print(f"      Removed {before - len(df):,} problematic texts")
    
#     print(f"\n      === Normalization Examples ===")
#     for i in range(min(3, len(df))):
#         original = str(df.loc[i, 'text'])[:80]
#         normalized = str(df.loc[i, 'normalized_text'])[:80]
#         label = "Toxic" if df.loc[i, 'label'] == 1 else "Non-Toxic"
#         print(f"\n      [{i+1}] {label}")
#         print(f"          BEFORE: {original}")
#         print(f"          AFTER:  {normalized}")
    
#     print(f"\n[5/6] Deduplicating...")
#     before = len(df)
#     df_sorted = df.sort_values(["normalized_text", "label"], ascending=[True, False])
#     df = df_sorted.drop_duplicates(subset=["normalized_text"], keep="first").reset_index(drop=True)
#     print(f"      {before:,} → {len(df):,} rows (removed {before-len(df):,} duplicates)")
    
#     print(f"\n[6/6] Saving final dataset...")
#     final_df = df[["normalized_text", "label"]].rename(columns={"normalized_text": "text"})
#     final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    
#     toxic_count = (final_df["label"] == 1).sum()
#     non_toxic_count = (final_df["label"] == 0).sum()
    
#     print("\n" + "=" * 80)
#     print("FINAL DATASET STATISTICS")
#     print("=" * 80)
#     print(f"Total samples: {len(final_df):,}")
#     print(f"Toxic: {toxic_count:,} ({toxic_count/len(final_df)*100:.2f}%)")
#     print(f"Non-toxic: {non_toxic_count:,} ({non_toxic_count/len(final_df)*100:.2f}%)")
#     print(f"Class balance ratio: {min(toxic_count, non_toxic_count) / max(toxic_count, non_toxic_count):.2f}")
#     print(f"\nSaved to: {output_csv}")
#     print("=" * 80)
    
#     print("\n📝 Random samples from final dataset:")
#     print("\n--- NON-TOXIC SAMPLES ---")
#     if non_toxic_count > 0:
#         non_toxic_samples = final_df[final_df["label"] == 0].sample(min(5, non_toxic_count), random_state=42)
#         for idx, row in non_toxic_samples.iterrows():
#             print(f"  • {row['text'][:100]}")
    
#     print("\n--- TOXIC SAMPLES ---")
#     if toxic_count > 0:
#         toxic_samples = final_df[final_df["label"] == 1].sample(min(5, toxic_count), random_state=42)
#         for idx, row in toxic_samples.iterrows():
#             print(f"  • {row['text'][:100]}")
    
#     print("\n✅ Preprocessing complete!")
    
#     return final_df


# if __name__ == "__main__":
    
#     result_df = preprocess_arabic_dataset(
#         input_csv='arabic_dataset.csv',
#         output_csv='arabic_dataset_normalized.csv',
#         min_text_length=3
#     )
    
#     print("\n" + "=" * 80)
#     print("✅ All examples complete!")
#     print("\nTo use this code:")
#     print("1. Save this file as 'arabic_normalizer.py'")
#     print("2. Run: python arabic_normalizer.py")
#     print("3. Or import: from arabic_normalizer import ArabicNormalizer, preprocess_arabic_dataset")
#     print("=" * 80)


import re
import unicodedata
from typing import Union, List, Optional, Dict
import pandas as pd
from tqdm import tqdm


class ArabicNormalizer:
    def __init__(
        self,
        remove_urls: bool = True,
        remove_emails: bool = True,
        remove_mentions: bool = True,
        remove_hashtags: bool = True,
        remove_diacritics: bool = True,
        remove_tatweel: bool = True,
        normalize_alef: bool = True,
        normalize_alif_maqsura: bool = True,
        normalize_ta_marbuta: bool = True,
        reduce_repeated_chars: bool = True,
        min_token_length: int = 2,
        keep_english: bool = True,
        keep_numbers: bool = True,
        verbose: bool = False
    ):
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_mentions = remove_mentions
        self.remove_hashtags = remove_hashtags
        self.remove_diacritics = remove_diacritics
        self.remove_tatweel = remove_tatweel
        self.normalize_alef = normalize_alef
        self.normalize_alif_maqsura = normalize_alif_maqsura
        self.normalize_ta_marbuta = normalize_ta_marbuta
        self.reduce_repeated_chars = reduce_repeated_chars
        self.min_token_length = min_token_length
        self.keep_english = keep_english
        self.keep_numbers = keep_numbers
        self.verbose = verbose
        
        self.diacritics_pattern = re.compile(r'[\u064B-\u0652\u0670]')
        self.url_pattern = re.compile(r'http\S+|www\.\S+')
        self.email_pattern = re.compile(r'\S+@\S+')
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#')
        
        allowed_chars = r'\u0600-\u06FF\s!?.,؟،'
        if self.keep_english:
            allowed_chars += 'a-zA-Z'
        if self.keep_numbers:
            allowed_chars += '0-9'
        self.char_filter_pattern = re.compile(f'[^{allowed_chars}]')
    
    def normalize(self, text: Union[str, None]) -> str:
        if not isinstance(text, str) or len(text.strip()) == 0:
            return ""
        
        txt = text
        
        txt = unicodedata.normalize("NFKC", txt)
        
        if self.remove_urls:
            txt = self.url_pattern.sub(' ', txt)
        
        if self.remove_emails:
            txt = self.email_pattern.sub(' ', txt)
        
        if self.remove_mentions:
            txt = self.mention_pattern.sub(' ', txt)
        
        if self.remove_hashtags:
            txt = self.hashtag_pattern.sub('', txt)
        
        if self.remove_diacritics:
            txt = self.diacritics_pattern.sub('', txt)
            
        if self.remove_tatweel:
            txt = txt.replace('\u0640', '')
        
        if self.normalize_alef:
            txt = re.sub('[إأآٱ]', 'ا', txt)

        if self.normalize_alif_maqsura:
            txt = txt.replace('ى', 'ي')
        
        if self.normalize_ta_marbuta:
            txt = re.sub(r'ة(\s|$)', r'ه\1', txt)
        
        if self.reduce_repeated_chars:
            txt = re.sub(r'(.)\1+', r'\1', txt)
        
        txt = self.char_filter_pattern.sub(' ', txt)
        
        txt = re.sub(r'\s+', ' ', txt).strip()
        
        if self.min_token_length > 1:
            words = txt.split()
            words = [w for w in words if len(w) >= self.min_token_length or w in ['!', '?', '؟']]
            txt = ' '.join(words)
        
        return txt.strip()
    
    def normalize_batch(self, texts: List[str], show_progress: bool = True) -> List[str]:
        if show_progress:
            return [self.normalize(text) for text in tqdm(texts, desc="Normalizing")]
        return [self.normalize(text) for text in texts]
    
    def normalize_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str,
        output_column: Optional[str] = None,
        inplace: bool = False
    ) -> pd.DataFrame:
        if not inplace:
            df = df.copy()
        
        if output_column is None:
            output_column = f"{text_column}_normalized"
        
        if self.verbose:
            print(f"Normalizing column '{text_column}' -> '{output_column}'")
        
        tqdm.pandas(desc="Normalizing")
        df[output_column] = df[text_column].progress_apply(self.normalize)
        
        return df


def preprocess_arabic_dataset(
    input_csv: str,
    output_csv: str,
    text_column: str = "text",
    min_text_length: int = 3,
    normalizer_config: Optional[Dict] = None
) -> pd.DataFrame:
    
    print("=" * 80)
    print("ARABIC TEXT PREPROCESSING PIPELINE")
    print("=" * 80)
    
    print(f"\n[1/5] Loading CSV: {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"      ✓ Loaded: {len(df):,} rows")
    
    print(f"\n[2/5] Dropping missing values...")
    before = len(df)
    df = df.dropna(subset=[text_column]).reset_index(drop=True)
    print(f"      {before:,} → {len(df):,} rows")
    
    print(f"\n[3/5] Normalizing Arabic text...")
    config = normalizer_config or {}
    normalizer = ArabicNormalizer(**config)
    
    tqdm.pandas(desc="      Processing")
    df["normalized_text"] = df[text_column].progress_apply(normalizer.normalize)
    
    empty_count = (df["normalized_text"].str.len() == 0).sum()
    short_count = (df["normalized_text"].str.len() < min_text_length).sum()
    
    print(f"\n      Quality checks:")
    print(f"      Empty texts: {empty_count}")
    print(f"      Very short (<{min_text_length} chars): {short_count}")
    
    before = len(df)
    df = df[df["normalized_text"].str.len() >= min_text_length].reset_index(drop=True)
    print(f"      Removed {before - len(df):,} problematic texts")
    
    print(f"\n      === Normalization Examples ===")
    for i in range(min(3, len(df))):
        original = str(df.loc[i, text_column])[:80]
        normalized = str(df.loc[i, 'normalized_text'])[:80]
        print(f"\n      [{i+1}]")
        print(f"          BEFORE: {original}")
        print(f"          AFTER:  {normalized}")
    
    print(f"\n[4/5] Deduplicating...")
    before = len(df)
    df = df.drop_duplicates(subset=["normalized_text"], keep="first").reset_index(drop=True)
    print(f"      {before:,} → {len(df):,} rows (removed {before-len(df):,} duplicates)")
    
    print(f"\n[5/5] Saving final dataset...")
    final_df = df[["normalized_text"]].rename(columns={"normalized_text": "text"})
    final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    
    print("\n" + "=" * 80)
    print("FINAL DATASET STATISTICS")
    print("=" * 80)
    print(f"Total samples: {len(final_df):,}")
    print(f"\nSaved to: {output_csv}")
    print("=" * 80)
    
    print("\n📝 Random samples from final dataset:")
    sample_count = min(5, len(final_df))
    if sample_count > 0:
        samples = final_df.sample(sample_count, random_state=42)
        for idx, row in samples.iterrows():
            print(f"  • {row['text'][:100]}")
    
    print("\n✅ Preprocessing complete!")
    
    return final_df


if __name__ == "__main__":
    result_df = preprocess_arabic_dataset(
        input_csv='arabic_dataset.csv',
        output_csv='arabic_dataset_normalized.csv',
        text_column='text',
        min_text_length=3
    )