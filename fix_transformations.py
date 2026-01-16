import pandas as pd
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional
from threading import Lock
import json
import os
import torch

os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import warnings
warnings.filterwarnings('ignore')

import sys

def mock_list_repo_tree(self, *args, **kwargs):
    if len(args) > 0 and 'additional_chat_templates' in str(args):
        return iter([])
    return iter([])

import huggingface_hub.hf_api
huggingface_hub.hf_api.HfApi.list_repo_tree = mock_list_repo_tree

try:
    from huggingface_hub.utils import _pagination
    original_paginate = _pagination.paginate
    
    def safe_paginate(*args, **kwargs):
        try:
            return original_paginate(*args, **kwargs)
        except Exception as e:
            error_msg = str(e)
            if 'additional_chat_templates' in error_msg or '404' in error_msg:
                return iter([])
            raise
    
    _pagination.paginate = safe_paginate
except Exception as e:
    print(f"[WARN] Could not patch paginate: {e}")

try:
    from transformers.utils import hub as transformers_hub
    
    def mock_list_repo_templates(*args, **kwargs):
        """Return empty list for chat templates"""
        return []
    
    transformers_hub.list_repo_templates = mock_list_repo_templates
except Exception as e:
    print(f"[WARN] Could not patch transformers.utils.hub: {e}")

from transformers import (
    MBartForConditionalGeneration, 
    MBart50TokenizerFast, 
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    MarianMTModel,
    MarianTokenizer
)

ARABIC_RE = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]')
LATIN_RE = re.compile(r'[A-Za-z]')

def has_arabic(text) -> bool:
    """Check if text contains Arabic characters."""
    return isinstance(text, str) and bool(ARABIC_RE.search(text))

def has_latin(text) -> bool:
    """Check if text contains Latin characters."""
    return isinstance(text, str) and bool(LATIN_RE.search(text))

class AccurateTranslator:
    def __init__(self):
        print("[INIT] Loading Arabic-English translation model...")
        
        try:
            print("[INIT] Loading Helsinki-NLP/opus-mt-ar-en...")
            self.ar2en_tokenizer = MarianTokenizer.from_pretrained(
                "Helsinki-NLP/opus-mt-ar-en",
                use_auth_token=False
            )
            self.ar2en_model = MarianMTModel.from_pretrained(
                "Helsinki-NLP/opus-mt-ar-en",
                use_auth_token=False
            )
            print("[INIT] ✓ Arabic->English model loaded")
            
            print("[INIT] Loading Helsinki-NLP/opus-mt-en-ar...")
            self.en2ar_tokenizer = MarianTokenizer.from_pretrained(
                "Helsinki-NLP/opus-mt-en-ar",
                use_auth_token=False
            )
            self.en2ar_model = MarianMTModel.from_pretrained(
                "Helsinki-NLP/opus-mt-en-ar",
                use_auth_token=False
            )
            print("[INIT] ✓ English->Arabic model loaded")
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.ar2en_model = self.ar2en_model.to(self.device)
            self.en2ar_model = self.en2ar_model.to(self.device)
            
            if self.device == "cuda":
                self.ar2en_model = self.ar2en_model.half()
                self.en2ar_model = self.en2ar_model.half()
                print("[INIT] ✓ FP16 mixed precision enabled")
            
            print(f"[INIT] Using device: {self.device}")
            print("[INIT] Translation setup complete!")
            self.model_type = "helsinki"
            
        except Exception as e:
            print(f"[ERROR] Helsinki models failed: {e}")
            print("[INFO] Trying mBART as backup...")
            self._try_mbart()
    
    def _try_mbart(self):
        try:
            model_name = "facebook/mbart-large-50-many-to-many-mmt"
            
            print("[INFO] Attempting mBART tokenizer...")
            self.tokenizer = MBart50TokenizerFast.from_pretrained(
                model_name,
                use_auth_token=False,
                trust_remote_code=False,
            )
            
            print("[INFO] Attempting mBART model...")
            self.model = MBartForConditionalGeneration.from_pretrained(
                model_name,
                use_auth_token=False,
                trust_remote_code=False,
            )
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                self.model = self.model.half()
            
            print(f"[INIT] ✓ mBART loaded on {self.device}")
            self.model_type = "mbart"
            
        except Exception as e:
            print(f"[FATAL] All translation models failed to load: {e}")
            print("\n" + "="*60)
            print("SOLUTION: Downgrade transformers library")
            print("="*60)
            print("Run this command:")
            print("  pip install transformers==4.35.0")
            print("="*60)
            raise RuntimeError("Cannot load any translation models")
    
    def translate_batch_gpu(self, texts: List[str], direction: str = "ar2en", max_length: int = 512) -> List[str]:
        if not texts or not isinstance(texts, list):
            return texts
        
        valid_indices = [i for i, text in enumerate(texts) if text and isinstance(text, str)]
        valid_texts = [texts[i] for i in valid_indices]
        
        if not valid_texts:
            return texts
        
        try:
            if self.model_type == "helsinki":
                if direction == "ar2en":
                    tokenizer = self.ar2en_tokenizer
                    model = self.ar2en_model
                else:
                    tokenizer = self.en2ar_tokenizer
                    model = self.en2ar_model
                
                inputs = tokenizer(
                    valid_texts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=True
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_length=max_length,
                        num_beams=1,  
                        early_stopping=True
                    )
                
                results = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                
            else:  
                if direction == "ar2en":
                    self.tokenizer.src_lang = "ar_AR"
                    forced_bos_token_id = self.tokenizer.lang_code_to_id["en_XX"]
                else:
                    self.tokenizer.src_lang = "en_XX"
                    forced_bos_token_id = self.tokenizer.lang_code_to_id["ar_AR"]
                
                encoded = self.tokenizer(
                    valid_texts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=True
                )
                
                if self.device == "cuda":
                    encoded = {k: v.cuda() for k, v in encoded.items()}
                
                with torch.no_grad():
                    generated_tokens = self.model.generate(
                        **encoded,
                        forced_bos_token_id=forced_bos_token_id,
                        max_length=max_length,
                        num_beams=1,
                        early_stopping=True
                    )
                
                results = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            
            full_results = texts.copy()
            for i, idx in enumerate(valid_indices):
                full_results[idx] = results[i]
            
            return full_results
            
        except Exception as e:
            print(f"[ERROR] Batch translation failed: {e}")
            return texts
    
    def ar2en_batch(self, texts: List[str], max_length: int = 512) -> List[str]:
        return self.translate_batch_gpu(texts, direction="ar2en", max_length=max_length)
    
    def en2ar_batch(self, texts: List[str], max_length: int = 512) -> List[str]:
        return self.translate_batch_gpu(texts, direction="en2ar", max_length=max_length)

class DatasetFixer:
    def __init__(
        self,
        input_path: str = "miss_translated_arabic_arabizi_dataset.csv",
        output_path: str = "miss_translated_arabic_arabizi_dataset_fixed_translations.csv",
        batch_size: int = 32,
        checkpoint_interval: int = 1000,
    ):
        self.input_path = input_path
        self.output_path = output_path
        self.checkpoint_path = output_path.replace('.csv', '_checkpoint.csv')
        self.progress_path = output_path.replace('.csv', '_progress.json')
        self.batch_size = batch_size
        self.checkpoint_interval = checkpoint_interval

        print(f"[INFO] Batch size: {batch_size} texts per GPU call")
        print(f"[INFO] Checkpoint every {checkpoint_interval} translations")

        # Initialize offline translator
        self.translator = AccurateTranslator()
        
        # Thread-safe translation cache
        self._translation_cache = {}
        self._cache_lock = Lock()
        
        # Statistics
        self._stats = {
            'cache_hits': 0,
            'translations': 0,
            'total_processed': 0,
        }
        
        # Load progress if exists
        self._load_progress()

    def _load_progress(self):
        """Load progress from previous run if exists."""
        if os.path.exists(self.progress_path):
            try:
                with open(self.progress_path, 'r', encoding='utf-8') as f:
                    progress = json.load(f)
                    self._translation_cache = progress.get('cache', {})
                    print(f"[INFO] Loaded {len(self._translation_cache):,} cached translations")
            except Exception as e:
                print(f"[WARN] Could not load progress: {e}")
    
    def _save_progress(self):
        """Save current progress."""
        try:
            with open(self.progress_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'cache': self._translation_cache,
                    'stats': self._stats
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[WARN] Could not save progress: {e}")

    def translate_parallel_batch(self, texts: List[str], direction: str = "ar2en") -> List[str]:
        """Process translations in GPU batches with progress tracking."""
        if not texts:
            return []

        # Deduplicate and track indices
        unique_texts = []
        text_to_indices = {}
        
        for idx, text in enumerate(texts):
            if text not in text_to_indices:
                text_to_indices[text] = []
                unique_texts.append(text)
            text_to_indices[text].append(idx)

        # Check cache
        uncached_texts = []
        uncached_indices = []
        
        with self._cache_lock:
            for i, text in enumerate(unique_texts):
                if text in self._translation_cache:
                    self._stats['cache_hits'] += 1
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)

        saved = len(texts) - len(unique_texts)
        cached = len(unique_texts) - len(uncached_texts)
        
        if saved > 0:
            print(f"[TRANS] Deduplication saved {saved:,} translations")
        if cached > 0:
            print(f"[TRANS] Cache hits: {cached:,}")

        # Process uncached texts in batches
        total_uncached = len(uncached_texts)
        
        if total_uncached > 0:
            print(f"[TRANS] Processing {total_uncached:,} unique texts in batches of {self.batch_size}")
            
            start_time = time.time()
            
            for batch_start in range(0, total_uncached, self.batch_size):
                batch_end = min(batch_start + self.batch_size, total_uncached)
                batch = uncached_texts[batch_start:batch_end]
                batch_num = batch_start // self.batch_size + 1
                total_batches = (total_uncached + self.batch_size - 1) // self.batch_size
                
                # GPU batch translation
                if direction == "ar2en":
                    translations = self.translator.ar2en_batch(batch)
                else:
                    translations = self.translator.en2ar_batch(batch)
                
                # Cache results
                with self._cache_lock:
                    for i, translation in enumerate(translations):
                        original_text = batch[i]
                        self._translation_cache[original_text] = translation
                        self._stats['translations'] += 1
                    
                    # Checkpoint
                    if self._stats['translations'] % self.checkpoint_interval == 0:
                        self._save_progress()
                
                # Progress update
                completed = batch_end
                pct = (completed * 100) // total_uncached
                elapsed = time.time() - start_time
                rate = completed / (elapsed/60) if elapsed > 0 else 0
                eta_min = (total_uncached - completed) / rate if rate > 0 else 0
                
                print(f"[TRANS] Batch {batch_num}/{total_batches} | "
                      f"{completed}/{total_uncached} ({pct}%) | "
                      f"{rate:.1f} texts/min | ETA: {eta_min:.1f}min")
            
            # Final statistics
            total_time = time.time() - start_time
            print(f"\n[STATS] Total time: {total_time/60:.1f} minutes")
            print(f"[STATS] Speed: {total_uncached/(total_time/60):.1f} texts/min")

        # Reconstruct results with cached + new translations
        results = [None] * len(texts)
        with self._cache_lock:
            for text, indices in text_to_indices.items():
                translation = self._translation_cache.get(text, text)
                for idx in indices:
                    results[idx] = translation

        return results

    def convert_to_arabizi_batch(self, arabic_texts: List[str]) -> List[str]:
        """Convert Arabic texts to Arabizi - placeholder."""
        # If you have an ArabiziConverter, implement it here
        # For now, return the original texts
        return arabic_texts

    def _create_detection_masks(self, df: pd.DataFrame) -> tuple:
        """Create language detection masks."""
        text_str = df["text"].astype(str)
        
        if {"is_english", "is_arabizi", "is_arabic"}.issubset(df.columns):
            english_mask = df["is_english"] == 1
            arabic_mask = df["is_arabic"] == 1
            arabizi_mask = df["is_arabizi"] == 1
        else:
            has_arabic_vec = text_str.apply(has_arabic)
            has_latin_vec = text_str.apply(has_latin)
            
            english_mask = has_latin_vec & ~has_arabic_vec
            arabic_mask = has_arabic_vec & ~has_latin_vec
            arabizi_mask = ~arabic_mask & ~english_mask & has_latin_vec

        print(f"[MASK] English: {english_mask.sum():,}")
        print(f"[MASK] Arabic: {arabic_mask.sum():,}")
        print(f"[MASK] Arabizi: {arabizi_mask.sum():,}")
        
        return english_mask, arabic_mask, arabizi_mask

    def _fix_english_translations(self, df: pd.DataFrame, english_mask: pd.Series) -> None:
        """Fix English rows where Arabic translation failed."""
        arabic_new_str = df["arabic_new"].astype(str)
        arabic_has_arabic = arabic_new_str.apply(has_arabic)
        
        failed_mask = english_mask & ~arabic_has_arabic
        count = failed_mask.sum()
        
        print(f"[FIX-EN] Failed English translations: {count:,}")
        
        if count == 0:
            return
        
        texts = df.loc[failed_mask, "text"].astype(str).tolist()
        
        print("[FIX-EN] Re-translating...")
        start = time.time()
        arabic_fixed = self.translate_parallel_batch(texts, direction="en2ar")
        elapsed = time.time() - start
        print(f"[FIX-EN] Completed in {elapsed/60:.1f} minutes")
        
        df.loc[failed_mask, "arabic_new"] = arabic_fixed
        
        print("[FIX-EN] Regenerating Arabizi...")
        arabizi_fixed = self.convert_to_arabizi_batch(arabic_fixed)
        df.loc[failed_mask, "arabizi_new"] = arabizi_fixed

    def _fix_arabizi_with_arabic(self, df: pd.DataFrame) -> None:
        """Fix Arabizi fields that contain Arabic characters."""
        arabic_new_str = df["arabic_new"].astype(str)
        arabizi_new_str = df["arabizi_new"].astype(str)
        
        arabic_has_arabic = arabic_new_str.apply(has_arabic)
        arabizi_has_arabic = arabizi_new_str.apply(has_arabic)
        
        fix_mask = arabizi_has_arabic & arabic_has_arabic
        count = fix_mask.sum()
        
        print(f"[FIX-AZ] Arabizi with Arabic chars: {count:,}")
        
        if count == 0:
            return
        
        print("[FIX-AZ] Regenerating Arabizi from Arabic...")
        arabic_source = df.loc[fix_mask, "arabic_new"].astype(str).tolist()
        fixed_arabizi = self.convert_to_arabizi_batch(arabic_source)
        df.loc[fix_mask, "arabizi_new"] = fixed_arabizi

    def _fix_truncated_translations(self, df: pd.DataFrame) -> None:
        """Fix suspiciously truncated Arabic translations."""
        text_str = df["text"].astype(str)
        arabic_str = df["arabic_new"].astype(str)
        
        text_len = text_str.str.len()
        arabic_len = arabic_str.str.len()
        arabic_has_arabic = arabic_str.apply(has_arabic)
        
        truncated_mask = (text_len >= 20) & (arabic_len <= 2) & ~arabic_has_arabic
        count = truncated_mask.sum()
        
        print(f"[FIX-TRUNC] Truncated translations: {count:,}")
        
        if count == 0:
            return
        
        texts = df.loc[truncated_mask, "text"].astype(str).tolist()
        
        print("[FIX-TRUNC] Re-translating...")
        arabic_fixed = self.translate_parallel_batch(texts, direction="en2ar")
        df.loc[truncated_mask, "arabic_new"] = arabic_fixed
        
        print("[FIX-TRUNC] Regenerating Arabizi...")
        arabizi_fixed = self.convert_to_arabizi_batch(arabic_fixed)
        df.loc[truncated_mask, "arabizi_new"] = arabizi_fixed

    def fix(self) -> None:
        """Execute all fixes on the dataset with resumability."""
        print(f"[LOAD] Reading: {self.input_path}")
        start_time = time.time()
        
        try:
            df = pd.read_csv(self.input_path)
            
            required_cols = {"text", "arabic_new", "arabizi_new"}
            if not required_cols.issubset(df.columns):
                raise ValueError(f"Missing columns: {required_cols - set(df.columns)}")
            
            print(f"[INFO] Loaded {len(df):,} rows")
            
            english_mask, _, _ = self._create_detection_masks(df)
            
            print("\n" + "="*60)
            print("PHASE 1: Fixing English translations")
            print("="*60)
            self._fix_english_translations(df, english_mask)
            
            print("\n" + "="*60)
            print("PHASE 2: Fixing Arabizi with Arabic characters")
            print("="*60)
            self._fix_arabizi_with_arabic(df)
            
            print("\n" + "="*60)
            print("PHASE 3: Fixing truncated translations")
            print("="*60)
            self._fix_truncated_translations(df)
            
            print(f"\n[SAVE] Writing to: {self.output_path}")
            df.to_csv(self.output_path, index=False)
            df.to_csv(self.checkpoint_path, index=False)
            self._save_progress()
            
            elapsed = time.time() - start_time
            print(f"\n{'='*60}")
            print(f"[DONE] Completed in {elapsed/60:.1f} minutes")
            print(f"{'='*60}")
            
        except KeyboardInterrupt:
            print("\n[INTERRUPT] Progress saved, can resume")
            raise
        except Exception as e:
            print(f"\n[ERROR] {e}")
            self._save_progress()
            raise

if __name__ == "__main__":
    print("="*60)
    print("Dataset Fixer - GPU Batch Translation")
    print("="*60)
    print("Optimized for RTX 4060 8GB VRAM")
    print("Primary: Helsinki-NLP/opus-mt models (MarianMT)")
    print("Fallback: facebook/mbart-large-50-many-to-many-mmt")
    print("Configuration:")
    print("  - Batch size: 32 texts per GPU call")
    print("  - FP16 mixed precision enabled")
    print("  - Checkpoint: every 1000 translations")
    print("  - Expected speed: 500-1000 texts/min")
    print("="*60)
    print()
    
    fixer = DatasetFixer(
        input_path="final_processed_dataset_cleaned.csv",
        output_path="final_processed_dataset_fixed.csv",
        batch_size=32,  
        checkpoint_interval=1000,
    )
    
    try:
        fixer.fix()
    except KeyboardInterrupt:
        print("\n[EXIT] Can resume by running again")
    except Exception as e:
        print(f"\n[EXIT] Error: {e}")