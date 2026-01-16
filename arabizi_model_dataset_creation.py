import pandas as pd
from arabizi_converter import ArabiziConverter
from arabic_converter import DynamicArabiziConverter
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from functools import lru_cache
import os
import torch
import re

os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import warnings
warnings.filterwarnings('ignore')

import huggingface_hub.hf_api
def mock_list_repo_tree(self, *args, **kwargs):
    if len(args) > 0 and 'additional_chat_templates' in str(args):
        return iter([])
    return iter([])
huggingface_hub.hf_api.HfApi.list_repo_tree = mock_list_repo_tree

from transformers import (
    MBartForConditionalGeneration, 
    MBart50TokenizerFast,
    MarianMTModel,
    MarianTokenizer
)


class HuggingFaceTranslator:
    """Hugging Face translation engine - replaces Google Translate"""
    
    def __init__(self):
        print("[INIT] Loading translation models from Hugging Face...")
        
        try:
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
            self.en2ar_model = self.en2ar_model.to(self.device)
            
            if self.device == "cuda":
                self.en2ar_model = self.en2ar_model.half()
                print("[INIT] ✓ FP16 mixed precision enabled")
            
            print(f"[INIT] Using device: {self.device}")
            print("[INIT] Translation setup complete!")
            self.model_type = "helsinki"
            
        except Exception as e:
            print(f"[ERROR] Helsinki model failed: {e}")
            print("[INFO] Trying mBART as backup...")
            self._try_mbart()
    
    def _try_mbart(self):
        try:
            model_name = "facebook/mbart-large-50-many-to-many-mmt"
            
            self.tokenizer = MBart50TokenizerFast.from_pretrained(
                model_name,
                use_auth_token=False,
                trust_remote_code=False,
            )
            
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
            raise RuntimeError("Cannot load any translation models")
    
    def translate_batch(self, texts: list, max_length: int = 512) -> list:
        """Translate batch of English texts to Arabic"""
        if not texts or not isinstance(texts, list):
            return texts
        
        valid_indices = [i for i, text in enumerate(texts) if text and isinstance(text, str)]
        valid_texts = [texts[i] for i in valid_indices]
        
        if not valid_texts:
            return texts
        
        try:
            if self.model_type == "helsinki":
                inputs = self.en2ar_tokenizer(
                    valid_texts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=True
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.en2ar_model.generate(
                        **inputs,
                        max_length=max_length,
                        num_beams=1,
                        early_stopping=True
                    )
                
                results = self.en2ar_tokenizer.batch_decode(outputs, skip_special_tokens=True)
                
            else:  # mBART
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


class dataset_creator:
    
    def __init__(self, batch_size=32):
        self.dataset = "combined_dataset.csv"
        self.arabizi_to_arabic = ArabiziConverter()
        self.arabic_to_arabizi = DynamicArabiziConverter()
        self.batch_size = batch_size
        
        # Initialize Hugging Face translator instead of Google Translate
        print("\n" + "="*60)
        print("INITIALIZING HUGGING FACE TRANSLATION")
        print("="*60)
        self.translator = HuggingFaceTranslator()
        print("="*60 + "\n")
        
        # Cache for translations
        self._translation_cache = {}

    def translate_parallel_smart(self, texts, max_workers=10):
        """Translate using Hugging Face models with GPU batching"""
        unique_texts = list(set(texts))
        text_to_idx = {text: [] for text in unique_texts}
        
        for idx, text in enumerate(texts):
            text_to_idx[text].append(idx)
        
        print(f"      Unique texts: {len(unique_texts):,} (saving {len(texts) - len(unique_texts):,} duplicate calls)")
        
        results = [None] * len(texts)
        
        # Process in batches using GPU
        total_batches = (len(unique_texts) + self.batch_size - 1) // self.batch_size
        start_time = time.time()
        
        for batch_num, i in enumerate(range(0, len(unique_texts), self.batch_size), 1):
            batch_texts = unique_texts[i:i + self.batch_size]
            
            # Check cache first
            uncached_texts = []
            uncached_indices = []
            for j, text in enumerate(batch_texts):
                if text in self._translation_cache:
                    translation = self._translation_cache[text]
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i + j)
            
            # Translate uncached texts
            if uncached_texts:
                translations = self.translator.translate_batch(uncached_texts)
                
                # Cache results
                for k, text in enumerate(uncached_texts):
                    self._translation_cache[text] = translations[k]
            
            # Map translations back to original indices
            for j, text in enumerate(batch_texts):
                translation = self._translation_cache[text]
                for idx in text_to_idx[text]:
                    results[idx] = translation
            
            # Progress update
            completed = min(i + self.batch_size, len(unique_texts))
            pct = (completed * 100) // len(unique_texts)
            elapsed = time.time() - start_time
            rate = completed / (elapsed/60) if elapsed > 0 else 0
            
            if batch_num % 10 == 0 or batch_num == total_batches:
                print(f"      Progress: {completed}/{len(unique_texts)} ({pct}%) | "
                      f"Batch {batch_num}/{total_batches} | {rate:.1f} texts/min")
        
        total_time = time.time() - start_time
        print(f"      ✓ Completed in {total_time:.1f}s ({total_time/len(unique_texts):.3f}s per unique text)")
        
        return results

    def convert_to_arabizi_batch(self, arabic_texts):
        results = []
        for i, text in enumerate(arabic_texts):
            results.append(self.arabic_to_arabizi.convert(text))
            if (i + 1) % 5000 == 0:
                print(f"      Progress: {i+1}/{len(arabic_texts)} ({(i+1)*100//len(arabic_texts)}%)")
        return results

    def process_dataset(self):
        print("Loading dataset...")
        df = pd.read_csv(self.dataset)
        print(f"Total rows: {len(df):,}")
        
        arabizi_count = (df["is_arabizi"] == 1).sum()
        english_count = (df["is_english"] == 1).sum()
        arabic_count = (df["is_arabic"] == 1).sum()
        
        print(f"\nBreakdown:")
        print(f"  Arabizi: {arabizi_count:,}")
        print(f"  English: {english_count:,}")
        print(f"  Arabic:  {arabic_count:,}")
        
        df["arabic_new"] = df["text"]
        df["arabizi_new"] = df["text"]
        
        # Process Arabizi
        arabizi_mask = df["is_arabizi"] == 1
        if arabizi_mask.any():
            print(f"\n{'='*60}")
            print(f"[1/3] Processing Arabizi: {arabizi_mask.sum():,} rows")
            print(f"{'='*60}")
            
            arabizi_texts = df.loc[arabizi_mask, "text"].tolist()
            unique_arabizi = list(set(arabizi_texts))
            print(f"    Unique texts: {len(unique_arabizi):,}")
            
            arabizi_to_arabic_map = {}
            for i, text in enumerate(unique_arabizi):
                arabizi_to_arabic_map[text] = self.arabizi_to_arabic.arabizi_to_arabic(text)
                if (i + 1) % 1000 == 0:
                    print(f"      Progress: {i+1}/{len(unique_arabizi)}")
            
            df.loc[arabizi_mask, "arabic_new"] = df.loc[arabizi_mask, "text"].map(arabizi_to_arabic_map)
            print(f"  ✓ Completed")
        
        # Process English - NOW USING HUGGING FACE
        english_mask = df["is_english"] == 1
        if english_mask.any():
            print(f"\n{'='*60}")
            print(f"[2/3] Processing English: {english_mask.sum():,} rows")
            print(f"{'='*60}")
            
            print("  Step 1: English → Arabic (Hugging Face GPU batching)")
            english_texts = df.loc[english_mask, "text"].tolist()
            
            start_time = time.time()
            arabic_translations = self.translate_parallel_smart(english_texts)
            elapsed = time.time() - start_time
            
            df.loc[english_mask, "arabic_new"] = arabic_translations
            print(f"  ✓ Translated in {elapsed:.1f}s ({elapsed/len(set(english_texts)):.3f}s per unique text)")
            
            print("  Step 2: Arabic → Arabizi")
            arabizi_results = self.convert_to_arabizi_batch(arabic_translations)
            df.loc[english_mask, "arabizi_new"] = arabizi_results
            print(f"  ✓ Completed")
        
        # Process Arabic
        arabic_mask = df["is_arabic"] == 1
        if arabic_mask.any():
            print(f"\n{'='*60}")
            print(f"[3/3] Processing Arabic: {arabic_mask.sum():,} rows")
            print(f"{'='*60}")
            
            arabic_texts = df.loc[arabic_mask, "text"].tolist()
            unique_arabic = list(set(arabic_texts))
            print(f"    Unique texts: {len(unique_arabic):,}")
            
            arabic_to_arabizi_map = {}
            for i, text in enumerate(unique_arabic):
                arabic_to_arabizi_map[text] = self.arabic_to_arabizi.convert(text)
                if (i + 1) % 1000 == 0:
                    print(f"      Progress: {i+1}/{len(unique_arabic)}")
            
            df.loc[arabic_mask, "arabizi_new"] = df.loc[arabic_mask, "text"].map(arabic_to_arabizi_map)
            print(f"  ✓ Completed")
        
        # Save results
        print(f"\n{'='*60}")
        print("Saving final dataset...")
        output_file = "translated_combined_dataset.csv"
        df.to_csv(output_file, index=False)
        
        print(f"✓ Saved: {output_file}")
        print(f"  Total rows: {len(df):,}")
        print(f"{'='*60}")


if __name__ == "__main__":
    print("="*60)
    print("Dataset Creator - Hugging Face Translation")
    print("="*60)
    print("Using: Helsinki-NLP/opus-mt-en-ar (MarianMT)")
    print("Fallback: facebook/mbart-large-50-many-to-many-mmt")
    print("GPU acceleration enabled (if available)")
    print("="*60)
    print()
    
    run = dataset_creator(batch_size=32)
    run.process_dataset()