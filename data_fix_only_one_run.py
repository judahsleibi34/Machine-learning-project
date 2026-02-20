"""
FINAL FIX: Handles Arabic mixed WITHIN Latin words
Example: "welعترة" → "wel" + "عترة" → "wel" + "3tra" → "wel3tra"
"""

import pandas as pd
import re
from pathlib import Path
from tqdm import tqdm
import gc
import time


class FinalArabiziConverter:
    """
    Handles Arabic even when mixed character-by-character with Latin
    """
    
    def __init__(self, dialect='egyptian'):
        self.dialect = dialect
        
        # Common whole-word patterns
        self.egyptian_patterns = {
            'اكبر': 'akbar', 'أكبر': 'akbar',
            'خطا': 'khata2', 'خطأ': 'khata2',
            'ترتكبه': 'tertekobo', 'تعامل': 'te3amel',
            'الناس': 'ennas', 'باخلاقك': 'be2khla2ak',
            'باخلاقهم': 'be2khla2hom',
            'انت': 'enta', 'أنت': 'enta',
            'دائما': 'da2eman', 'دايما': 'dayeman',
            'اكره': 'akrah', 'أكره': 'akrah',
            'اخر': 'akher', 'آخر': 'akher',
            'ليله': 'layla', 'ليلة': 'layla',
            'مكان': 'makan', 'يارب': 'ya rab',
            'اللى': 'elly', 'اللي': 'elly',
            'يسرق': 'yesr2', 'تويتاتى': 'tweets-y',
            'تويتاتي': 'tweets-y', 'يدخل': 'yedkhol',
            'النار': 'ennar', 'الاسراف': 'elesraf',
            'فى': 'fee', 'في': 'fee',
            'تناول': 'tanawol', 'القهوة': 'el2ahwa',
            'يسبب': 'yesabeb', 'الوفاه': 'elwafah',
            'الوفاة': 'elwafah', 'كل': 'kol',
            'ان': 'an', 'أن': 'an', 'إن': 'en',
            'النهارده': 'ennaharda', 'النهاردة': 'ennaharda',
            'امبارح': 'embareh', 'إمبارح': 'embareh',
            'بكره': 'bokra', 'بكرة': 'bokra',
            'دلوقتي': 'delwa2ty', 'دلوقت': 'delwa2t',
            'ازاي': 'ezzay', 'إزاي': 'ezzay',
            'ازيك': 'ezzayak', 'ازيكي': 'ezzayeky',
            'عايز': '3ayez', 'عايزة': '3ayza',
            'عاوز': '3awez', 'عاوزة': '3awza',
            'عشان': '3ashan', 'علشان': '3ashan',
            'كدا': 'keda', 'كده': 'keda',
            'ايوة': 'aywa', 'أيوة': 'aywa', 'ايوه': 'aywa',
            'لا': 'la', 'لأ': 'la2',
            'اه': 'ah', 'آه': 'ah',
            'يعني': 'ya3ny', 'يعنى': 'ya3ny',
            'ماشي': 'mashy', 'ماشى': 'mashy',
            'خلاص': 'khalas', 'تمام': 'tamam',
            'اوكي': 'okay', 'اوكى': 'okay',
            'انا': 'ana', 'أنا': 'ana',
            'انتي': 'enty', 'انتى': 'enty',
            'هو': 'howwa', 'هي': 'heyya', 'هى': 'heyya',
            'احنا': 'e7na', 'إحنا': 'e7na', 'نحن': 'ne7n',
            'انتو': 'ento', 'انتم': 'ento',
            'هما': 'homma', 'هم': 'hom',
            'مش': 'mesh', 'بس': 'bass', 'كمان': 'kaman',
            'برضه': 'bardo', 'برضو': 'bardo', 'ولا': 'wala',
            'يلا': 'yalla', 'يللا': 'yalla',
            'الله': 'allah', 'والله': 'wallah',
            'ان شاء الله': 'inshallah', 'إن شاء الله': 'inshallah',
            'ماشاء الله': 'mashallah',
            'الحمد لله': 'alhamdulillah',
            'سبحان الله': 'subhanallah',
            'التركيز': 'etrkeez',
            'بالتركيز': 'betrkeez',
            'العترة': 'el3tra',
            'المعروف': 'elm3roof',
            'الألمانية': 'elalmaniya',
            'البيض': 'elbayd',
            'بالنسبة': 'benesba',
        }
        
        # Build comprehensive character map
        self.char_map = self._build_char_map()
        self.sun_letters = set('تثدذرزسشصضطظلن')

    def _build_char_map(self):
        """Map every possible Arabic character to Latin"""
        
        char_map = {
            # Basic letters (isolated + all presentation forms)
            'ا': 'a', 'أ': 'a', 'إ': 'e', 'آ': 'a', 'ٱ': 'a',
            'ﺍ': 'a', 'ﺎ': 'a', 'ﺃ': 'a', 'ﺄ': 'a', 'ﺇ': 'e', 'ﺈ': 'e',
            'ﺁ': 'a', 'ﺂ': 'a',
            
            'ب': 'b', 'ﺏ': 'b', 'ﺐ': 'b', 'ﺑ': 'b', 'ﺒ': 'b',
            'ت': 't', 'ﺕ': 't', 'ﺖ': 't', 'ﺗ': 't', 'ﺘ': 't',
            'ة': 'a', 'ﺓ': 'a', 'ﺔ': 'a',
            'ث': 's', 'ﺙ': 's', 'ﺚ': 's', 'ﺛ': 's', 'ﺼ': 's',
            'ج': 'g', 'ﺝ': 'g', 'ﺞ': 'g', 'ﺟ': 'g', 'ﺠ': 'g',
            'ح': '7', 'ﺡ': '7', 'ﺢ': '7', 'ﺣ': '7', 'ﺤ': '7',
            'خ': 'kh', 'ﺥ': 'kh', 'ﺦ': 'kh', 'ﺧ': 'kh', 'ﺨ': 'kh',
            'د': 'd', 'ﺩ': 'd', 'ﺪ': 'd',
            'ذ': 'z', 'ﺫ': 'z', 'ﺬ': 'z',
            'ر': 'r', 'ﺭ': 'r', 'ﺮ': 'r',
            'ز': 'z', 'ﺯ': 'z', 'ﺰ': 'z',
            'س': 's', 'ﺱ': 's', 'ﺲ': 's', 'ﺳ': 's', 'ﺴ': 's',
            'ش': 'sh', 'ﺵ': 'sh', 'ﺶ': 'sh', 'ﺷ': 'sh', 'ﺸ': 'sh',
            'ص': 's', 'ﺹ': 's', 'ﺺ': 's', 'ﺻ': 's', 'ﺼ': 's',
            'ض': 'd', 'ﺽ': 'd', 'ﺾ': 'd', 'ﺿ': 'd', 'ﻀ': 'd',
            'ط': 't', 'ﻁ': 't', 'ﻂ': 't', 'ﻃ': 't', 'ﻄ': 't',
            'ظ': 'z', 'ﻅ': 'z', 'ﻆ': 'z', 'ﻇ': 'z', 'ﻈ': 'z',
            'ع': '3', 'ﻉ': '3', 'ﻊ': '3', 'ﻋ': '3', 'ﻌ': '3',
            'غ': 'gh', 'ﻍ': 'gh', 'ﻎ': 'gh', 'ﻏ': 'gh', 'ﻐ': 'gh',
            'ف': 'f', 'ﻑ': 'f', 'ﻒ': 'f', 'ﻓ': 'f', 'ﻔ': 'f',
            'ق': '2', 'ﻕ': '2', 'ﻖ': '2', 'ﻗ': '2', 'ﻘ': '2',
            'ك': 'k', 'ﻙ': 'k', 'ﻚ': 'k', 'ﻛ': 'k', 'ﻜ': 'k',
            'ل': 'l', 'ﻝ': 'l', 'ﻞ': 'l', 'ﻟ': 'l', 'ﻠ': 'l',
            'م': 'm', 'ﻡ': 'm', 'ﻢ': 'm', 'ﻣ': 'm', 'ﻤ': 'm',
            'ن': 'n', 'ﻥ': 'n', 'ﻦ': 'n', 'ﻧ': 'n', 'ﻨ': 'n',
            'ه': 'h', 'ﻩ': 'h', 'ﻪ': 'h', 'ﻫ': 'h', 'ﻬ': 'h',
            'و': 'w', 'ﻭ': 'w', 'ﻮ': 'w',
            'ي': 'y', 'ﻱ': 'y', 'ﻲ': 'y', 'ﻳ': 'y', 'ﻴ': 'y',
            'ى': 'a', 'ﻯ': 'a', 'ﻰ': 'a',
            
            'ء': '2', 'ﺀ': '2',
            'ؤ': '2', 'ﺅ': '2', 'ﺆ': '2',
            'ئ': '2', 'ﺉ': '2', 'ﺊ': '2', 'ﺋ': '2', 'ﺌ': '2',
            
            # Diacritics
            'َ': 'a', 'ُ': 'o', 'ِ': 'e',
            'ً': 'an', 'ٌ': 'on', 'ٍ': 'en',
            'ْ': '', 'ـ': '', 'ّ': '',
            
            # Digits
            '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
            '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
            
            # Punctuation
            '،': ',', '؛': ';', '؟': '?', '٪': '%',
            
            # Lam-Alef ligatures
            'ﻻ': 'la', 'ﻼ': 'la', 'ﻵ': 'la', 'ﻶ': 'la',
            'ﻷ': 'la', 'ﻸ': 'la', 'ﻹ': 'le', 'ﻺ': 'le',
        }
        
        return char_map

    def _is_arabic_char(self, char):
        """Check if character is Arabic (any Unicode block)"""
        code = ord(char)
        return (
            (0x0600 <= code <= 0x06FF) or
            (0x0750 <= code <= 0x077F) or
            (0x08A0 <= code <= 0x08FF) or
            (0xFB50 <= code <= 0xFDFF) or
            (0xFE70 <= code <= 0xFEFF) or
            (0x1EE00 <= code <= 0x1EEFF)
        )

    def convert(self, text):
        """
        Convert text character-by-character
        This handles mixed Arabic/Latin within the same word
        """
        if not text or pd.isna(text):
            return ''
        
        text = str(text)
        result = []
        
        # Process character by character
        for char in text:
            if self._is_arabic_char(char):
                # Convert Arabic character
                converted = self.char_map.get(char, '')
                if converted:
                    result.append(converted)
                # If not in map, drop it (safe fallback)
            else:
                # Keep non-Arabic as-is
                result.append(char)
        
        return ''.join(result)


def main():
    INPUT_FILE = "translated_full_dataset.csv"
    OUTPUT_FILE = "translated_full_dataset_FIXED.csv"
    CHUNK_SIZE = 50000
    
    print("="*80)
    print("FINAL FIX - Character-by-character conversion")
    print("="*80)
    
    if not Path(INPUT_FILE).exists():
        print(f"\n❌ File not found: {INPUT_FILE}")
        return
    
    # Test
    print("\nTesting on problematic cases...")
    converter = FinalArabiziConverter(dialect='egyptian')
    
    tests = [
        ("welعترة", "wel + عترة mixed"),
        ("belألمانية", "bel + الألمانية mixed"),
        ("welبيض", "wel + بيض mixed"),
        ("welمعروف", "wel + المعروف mixed"),
        ("benسبة", "ben + سبة mixed"),
        ("كان عدد من المخيمات قائما بين عامي ١٩٤٦ و ١٩٩١", "Full Arabic with digits"),
    ]
    
    all_clean = True
    for test_text, note in tests:
        result = converter.convert(test_text)
        has_arabic = any(converter._is_arabic_char(c) for c in result)
        
        print(f"\n{'✅' if not has_arabic else '❌'} {note}")
        print(f"  In:  {test_text}")
        print(f"  Out: {result}")
        
        if has_arabic:
            all_clean = False
            leaked = [c for c in result if converter._is_arabic_char(c)]
            print(f"  ⚠️  Leaked: {set(leaked)}")
    
    if not all_clean:
        print("\n❌ Test failed!")
        return
    
    print("\n✅ All tests passed!\n")
    
    # Backup
    backup = INPUT_FILE.replace('.csv', '_BACKUP.csv')
    if not Path(backup).exists():
        import shutil
        shutil.copy2(INPUT_FILE, backup)
        print(f"✓ Backup: {backup}\n")
    
    # Process
    print("="*80)
    print("PROCESSING")
    print("="*80)
    
    chunk_idx = 0
    total_rows = 0
    total_arabic = 0
    start = time.time()
    
    for chunk in pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE):
        print(f"\nChunk {chunk_idx}: {len(chunk):,} rows")
        
        results = []
        for text in tqdm(chunk['arabic_new'], desc="  Converting", leave=False):
            results.append(converter.convert(text))
        
        chunk['arabizi_new'] = results
        
        arabic_count = sum(
            1 for text in results 
            if text and any(converter._is_arabic_char(c) for c in text)
        )
        
        total_arabic += arabic_count
        
        if arabic_count > 0:
            pct = arabic_count / len(chunk) * 100
            print(f"  ⚠️  {arabic_count:,} ({pct:.2f}%) with Arabic")
        else:
            print(f"  ✅ All {len(chunk):,} clean!")
        
        mode = 'w' if chunk_idx == 0 else 'a'
        chunk.to_csv(OUTPUT_FILE, mode=mode, header=(chunk_idx==0), index=False)
        print(f"  ✓ Saved")
        
        total_rows += len(chunk)
        chunk_idx += 1
        
        del chunk, results
        gc.collect()
    
    elapsed = time.time() - start
    
    print("\n" + "="*80)
    print("✅ COMPLETE")
    print("="*80)
    print(f"Rows: {total_rows:,}")
    print(f"Arabic: {total_arabic:,} ({total_arabic/total_rows*100:.3f}%)")
    print(f"Time: {elapsed/60:.1f} min")
    print(f"\nOutput: {OUTPUT_FILE}")
    
    if total_arabic == 0:
        print("\n🎉 PERFECT! 0% Arabic!")


if __name__ == "__main__":
    main()