import pandas as pd
import re
import time
import os
import json
from pathlib import Path
from multiprocessing import Pool, cpu_count
from arabizi_converter import ArabiziConverter as ArabiziToArabicConverter

os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'

import warnings
warnings.filterwarnings('ignore')

import ctranslate2
import sentencepiece as spm


_arabizi_converter = None

def _init_arabizi_worker():
    global _arabizi_converter
    from arabizi_converter import ArabiziConverter
    _arabizi_converter = ArabiziConverter(dialect='egyptian')

def convert_arabizi_worker(text):
    return _arabizi_converter.convert(text)


class CTranslate2Translator:
    def __init__(self, inter_threads=4, max_batch_size=12288):
        print(f"\n{'='*80}")
        print("LOADING CTRANSLATE2 - ULTIMATE OPTIMIZED")
        print(f"{'='*80}")
        
        model_path = Path("ct2-opus-mt-en-ar")
        
        print(f"\nModel directory contents:")
        for f in sorted(model_path.glob("*")):
            print(f"  {f.name}")
        
        self.translator = ctranslate2.Translator(
            str(model_path),
            device="cuda",
            compute_type="float16",
            inter_threads=inter_threads,
            intra_threads=1
        )
        
        self.max_batch_size = max_batch_size
        
        sp_candidates = [
            model_path / "source.spm",
            model_path / "spm.model",
            model_path / "sentencepiece.model",
        ]
        
        sp_model = None
        for candidate in sp_candidates:
            if candidate.exists():
                sp_model = candidate
                break
        
        if sp_model:
            self.sp = spm.SentencePieceProcessor(model_file=str(sp_model))
            print(f"✓ Using SentencePiece: {sp_model.name} (FAST)")
            self.use_sp = True
        else:
            from transformers import MarianTokenizer
            self.tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ar", use_fast=True)
            self.use_sp = False
            print(f"⚠️  SentencePiece not found, using MarianTokenizer (slower)")
        
        print(f"✓ Device: CUDA FP16")
        print(f"✓ Inter threads: {inter_threads}")
        print(f"✓ Max batch size (tokens): {max_batch_size}")
        print(f"{'='*80}\n")
    
    def translate_batch(self, texts):
        if self.use_sp:
            source_tokens = [self.sp.encode(text, out_type=str) for text in texts]
        else:
            batch = self.tokenizer(texts, padding=True, truncation=True, max_length=512)
            source_tokens = [
                self.tokenizer.convert_ids_to_tokens(ids) 
                for ids in batch["input_ids"]
            ]
        
        results = self.translator.translate_batch(
            source_tokens,
            beam_size=1,
            batch_type="tokens",
            max_batch_size=self.max_batch_size,
            max_decoding_length=512
        )
        
        if self.use_sp:
            return [self.sp.decode(r.hypotheses[0]) for r in results]
        else:
            output_ids = [
                self.tokenizer.convert_tokens_to_ids(r.hypotheses[0]) 
                for r in results
            ]
            return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)


class DatasetCleaner:
    @staticmethod
    def clean_text(text):
        if not isinstance(text, str):
            return ""
        text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
        text = re.sub(r'[^\w\s\u0600-\u06FF]', ' ', text)
        text = ' '.join(text.split())
        return text.strip()
    
    @staticmethod
    def is_valid_text(text):
        if not text or not isinstance(text, str):
            return False
        text_clean = text.strip()
        word_count = len(text_clean.split())
        return 10 <= len(text_clean) <= 500 and word_count >= 3


class StreamingDatasetCreator:
    def __init__(self, chunk_size=100000, inter_threads=4, max_batch_size=12288):
        self.dataset = "combined_dataset.csv"
        self.output_dir = Path("output_shards")
        self.output_dir.mkdir(exist_ok=True)
        self.progress_file = "progress.json"
        self.chunk_size = chunk_size
        
        self.arabizi_to_arabic = ArabiziToArabicConverter(dialect="levantine")
        
        from arabizi_converter import ArabiziConverter
        self.arabic_to_arabizi = ArabiziConverter(dialect='egyptian')
        
        self.translator = CTranslate2Translator(inter_threads=inter_threads, max_batch_size=max_batch_size)
        self.cleaner = DatasetCleaner()
        
        self.n_workers = max(1, cpu_count() - 2)
    
    def load_progress(self):
        if Path(self.progress_file).exists():
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except:
                return {'last_chunk': -1, 'completed_chunks': []}
        return {'last_chunk': -1, 'completed_chunks': []}
    
    def save_progress(self, chunk_idx):
        progress = self.load_progress()
        progress['last_chunk'] = chunk_idx
        if chunk_idx not in progress['completed_chunks']:
            progress['completed_chunks'].append(chunk_idx)
        
        tmp_file = self.progress_file + ".tmp"
        with open(tmp_file, 'w') as f:
            json.dump(progress, f)
        os.replace(tmp_file, self.progress_file)
    
    def chunk_is_done(self, chunk_idx):
        done_marker = self.output_dir / f"chunk_{chunk_idx:04d}.done"
        return done_marker.exists()
    
    def mark_chunk_done(self, chunk_idx):
        done_marker = self.output_dir / f"chunk_{chunk_idx:04d}.done"
        done_marker.write_text("ok")
    
    def translate_batch_streaming(self, texts, batch_size=2048):
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            results.extend(self.translator.translate_batch(batch))
            
            if i % 10000 == 0 and i > 0:
                import gc
                gc.collect()
        
        return results
    
    def convert_arabizi_parallel(self, texts):
        if len(texts) < 10000:
            return [self.arabic_to_arabizi.convert(t) for t in texts]
        
        with Pool(self.n_workers, initializer=_init_arabizi_worker) as pool:
            results = pool.map(convert_arabizi_worker, texts, chunksize=2000)
        
        return results
    
    def process_chunk(self, chunk_df, chunk_idx):
        print(f"\n{'='*80}")
        print(f"CHUNK {chunk_idx} ({len(chunk_df):,} rows)")
        print(f"{'='*80}")
        
        print("  Cleaning...")
        chunk_df = chunk_df.dropna(subset=['text'])
        chunk_df['text'] = chunk_df['text'].apply(self.cleaner.clean_text)
        chunk_df = chunk_df[chunk_df['text'].apply(self.cleaner.is_valid_text)]
        chunk_df = chunk_df.drop_duplicates(subset=['text']).reset_index(drop=True)
        print(f"  After cleaning: {len(chunk_df):,} rows")
        
        if len(chunk_df) == 0:
            return None, None
        
        chunk_df['arabic_new'] = chunk_df['text']
        chunk_df['arabizi_new'] = chunk_df['text']
        
        arabizi_mask = chunk_df['is_arabizi'] == 1
        if arabizi_mask.any():
            print(f"  Arabizi: {arabizi_mask.sum():,}")
            texts = chunk_df.loc[arabizi_mask, 'text'].tolist()
            chunk_df.loc[arabizi_mask, 'arabic_new'] = [
                self.arabizi_to_arabic.arabizi_to_arabic(t) for t in texts
            ]
        
        english_mask = chunk_df['is_english'] == 1
        if english_mask.any():
            print(f"  English→Arabic: {english_mask.sum():,}")
            start = time.time()
            
            texts = chunk_df.loc[english_mask, 'text'].tolist()
            arabic_translations = self.translate_batch_streaming(texts)
            chunk_df.loc[english_mask, 'arabic_new'] = arabic_translations
            
            elapsed = time.time() - start
            rate = len(texts) / (elapsed/60) if elapsed > 0 else 0
            print(f"    {elapsed:.1f}s ({rate:.0f}/min)")
            
            print(f"  Arabic→Arabizi: {english_mask.sum():,}")
            start = time.time()
            arabizi_results = self.convert_arabizi_parallel(arabic_translations)
            chunk_df.loc[english_mask, 'arabizi_new'] = arabizi_results
            elapsed = time.time() - start
            print(f"    {elapsed:.1f}s")
            
            del texts, arabic_translations, arabizi_results
        
        arabic_mask = chunk_df['is_arabic'] == 1
        if arabic_mask.any():
            print(f"  Arabic→Arabizi: {arabic_mask.sum():,}")
            start = time.time()
            texts = chunk_df.loc[arabic_mask, 'text'].tolist()
            arabizi_results = self.convert_arabizi_parallel(texts)
            chunk_df.loc[arabic_mask, 'arabizi_new'] = arabizi_results
            elapsed = time.time() - start
            print(f"    {elapsed:.1f}s")
            
            del texts, arabizi_results
        
        arabizi_pairs = None
        if arabizi_mask.any():
            arabizi_pairs = chunk_df[arabizi_mask][['text', 'arabic_new']].copy()
            arabizi_pairs.columns = ['arabizi', 'arabic']
        
        return chunk_df, arabizi_pairs
    
    def process_full_dataset(self):
        print("="*80)
        print("ULTIMATE PRODUCTION PIPELINE")
        print("CTranslate2 + Token batching + Parallel + Resumable + Streaming")
        print("="*80)
        
        progress = self.load_progress()
        last_completed = progress['last_chunk']
        
        print(f"\nChunk size: {self.chunk_size:,}")
        print(f"Arabizi workers: {self.n_workers}")
        
        if last_completed >= 0:
            print(f"⚠️  RESUMING from chunk {last_completed + 1}")
        
        final_csv = "translated_full_dataset.csv"
        pairs_csv = "arabizi_to_arabic_full_pairs.csv"
        
        chunk_idx = 0
        start_time = time.time()
        
        for chunk in pd.read_csv(self.dataset, chunksize=self.chunk_size):
            if self.chunk_is_done(chunk_idx):
                print(f"\n✓ Chunk {chunk_idx} already done (skipping)")
                chunk_idx += 1
                continue
            
            processed_chunk, arabizi_pairs = self.process_chunk(chunk, chunk_idx)
            
            if processed_chunk is not None and len(processed_chunk) > 0:
                output_file = self.output_dir / f"chunk_{chunk_idx:04d}.parquet"
                processed_chunk.to_parquet(output_file, index=False, compression='snappy')
                
                final_exists = Path(final_csv).exists()
                processed_chunk.to_csv(
                    final_csv,
                    mode='a' if final_exists else 'w',
                    header=not final_exists,
                    index=False
                )
                
                if arabizi_pairs is not None and len(arabizi_pairs) > 0:
                    pairs_exists = Path(pairs_csv).exists()
                    arabizi_pairs.to_csv(
                        pairs_csv,
                        mode='a' if pairs_exists else 'w',
                        header=not pairs_exists,
                        index=False
                    )
                
                self.mark_chunk_done(chunk_idx)
                self.save_progress(chunk_idx)
                
                print(f"  ✓ Saved chunk {chunk_idx}")
                
                del processed_chunk, arabizi_pairs
                import gc
                gc.collect()
            
            chunk_idx += 1
        
        total_time = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"✓✓✓ COMPLETE in {total_time/3600:.1f} hours ✓✓✓")
        print(f"{'='*80}")
        print(f"Output files:")
        print(f"  • {final_csv}")
        print(f"  • {pairs_csv}")
        print(f"  • output_shards/ (parquet chunks)")
        
        if Path(self.progress_file).exists():
            os.remove(self.progress_file)
        print("\n✓ Cleanup done")


if __name__ == "__main__":
    creator = StreamingDatasetCreator(
        chunk_size=100000,
        inter_threads=4,
        max_batch_size=12288
    )
    creator.process_full_dataset()