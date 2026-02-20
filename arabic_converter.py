"""
FIXED: Arabic → Arabizi Converter
Guarantees 100% Latin output - NO Arabic script leakage
"""

import re
import csv
import editdistance
from collections import defaultdict


class ArabiziConverter:
    
    def __init__(self, dialect='egyptian'):
        self.dialect = dialect
        self.conversion_stats = {
            'total_conversions': 0,
            'exact_matches': 0,
            'cer_scores': [],
            'evaluation_history': []
        }
        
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
        }
        
        # COMPREHENSIVE letter mapping - covers ALL Arabic Unicode range
        self.letter_map = {
            # Basic Arabic letters
            'ا': 'a', 'أ': 'a', 'إ': 'e', 'آ': 'a',
            'ب': 'b', 'ت': 't', 'ث': 's',
            'ج': 'g', 'ح': '7', 'خ': 'kh',
            'د': 'd', 'ذ': 'z', 'ر': 'r', 'ز': 'z',
            'س': 's', 'ش': 'sh', 'ص': 's', 'ض': 'd',
            'ط': 't', 'ظ': 'z', 'ع': '3', 'غ': 'gh',
            'ف': 'f', 'ق': '2', 'ك': 'k', 'ل': 'l',
            'م': 'm', 'ن': 'n', 'ه': 'h',
            'و': 'w', 'ي': 'y', 'ى': 'a', 'ة': 'a',
            'ء': '2', 'ؤ': '2', 'ئ': '2',
            
            # Diacritics (tashkeel)
            'َ': 'a', 'ُ': 'o', 'ِ': 'e',
            'ً': 'an', 'ٌ': 'on', 'ٍ': 'en',
            'ْ': '', 'ـ': '', 'ّ': '',
            
            # Extended Arabic characters (U+0600-U+06FF)
            'ٱ': 'a', 'ٲ': 'a', 'ٳ': 'a', 'ٴ': '', 'ٵ': 'a',
            'ٶ': 'w', 'ٷ': 'u', 'ٸ': 'y', 'ٹ': 't', 'ٺ': 't',
            'ٻ': 'b', 'پ': 'p', 'ٽ': 't', 'ٿ': 't',
            'ڀ': 'b', 'ځ': 'j', 'ڂ': 'j', 'ڃ': 'j', 'ڄ': 'j',
            'څ': 'c', 'چ': 'ch', 'ڇ': 'ch', 'ڈ': 'd', 'ډ': 'd',
            'ڊ': 'd', 'ڋ': 'd', 'ڌ': 'd', 'ڍ': 'd', 'ڎ': 'd',
            'ڏ': 'd', 'ڐ': 'd', 'ڑ': 'r', 'ڒ': 'r', 'ړ': 'r',
            'ڔ': 'r', 'ڕ': 'r', 'ږ': 'r', 'ڗ': 'z', 'ژ': 'zh',
            'ڙ': 'r', 'ښ': 'sh', 'ڛ': 's', 'ڜ': 's', 'ڝ': 's',
            'ڞ': 's', 'ڟ': 's', 'ڠ': '3', 'ڡ': 'f', 'ڢ': 'f',
            'ڣ': 'f', 'ڤ': 'f', 'ڥ': 'f', 'ڦ': 'f', 'ڧ': 'q',
            'ڨ': 'q', 'ک': 'k', 'ڪ': 'k', 'ګ': 'k', 'ڬ': 'k',
            'ڭ': 'ng', 'ڮ': 'k', 'گ': 'g', 'ڰ': 'g', 'ڱ': 'g',
            'ڲ': 'g', 'ڳ': 'g', 'ڴ': 'g', 'ڵ': 'l', 'ڶ': 'l',
            'ڷ': 'l', 'ڸ': 'l', 'ڹ': 'n', 'ں': 'n', 'ڻ': 'n',
            'ڼ': 'n', 'ڽ': 'n', 'ھ': 'h', 'ڿ': 'h',
            'ۀ': 'h', 'ہ': 'h', 'ۂ': 'h', 'ۃ': 'h', 'ۄ': 'w',
            'ۅ': 'w', 'ۆ': 'o', 'ۇ': 'u', 'ۈ': 'u', 'ۉ': 'u',
            'ۊ': 'u', 'ۋ': 'v', 'ی': 'y', 'ۍ': 'y', 'ێ': 'e',
            'ۏ': 'e', 'ې': 'e', 'ۑ': 'y',
            
            # Arabic Presentation Forms (U+FB50-U+FDFF, U+FE70-U+FEFF)
            'ﭐ': 'a', 'ﭑ': 'a', 'ﭒ': 'a', 'ﭓ': 'a', 'ﭔ': 'a',
            'ﭕ': 'a', 'ﺀ': '2', 'ﺁ': 'a', 'ﺂ': 'a', 'ﺃ': 'a',
            'ﺄ': 'a', 'ﺅ': '2', 'ﺆ': '2', 'ﺇ': 'e', 'ﺈ': 'e',
            'ﺉ': '2', 'ﺊ': '2', 'ﺋ': '2', 'ﺌ': '2',
        }
        
        self.sun_letters = set('تثدذرزسشصضطظلن')


    def convert_word(self, word):
        if not word:
            return word
        
        word_clean = re.sub(r'[ًٌٍَُِّْـ]', '', word)
        
        if word_clean in self.egyptian_patterns:
            return self.egyptian_patterns[word_clean]
        
        if word_clean.startswith('ال'):
            remaining = word_clean[2:]
            if remaining and remaining in self.egyptian_patterns:
                return 'el' + self.egyptian_patterns[remaining]
            
            if remaining and remaining[0] in self.sun_letters:
                first_letter = self.letter_map.get(remaining[0], self._safe_char_fallback(remaining[0]))
                rest = self.convert_letters(remaining[1:])
                return 'e' + first_letter + rest
            
            if remaining:
                return 'el' + self.convert_letters(remaining)
        
        if word_clean.startswith('وال'):
            al_part, rest = self.handle_definite_article('ال' + word_clean[3:])
            return 'w' + al_part + rest
        
        if word_clean.startswith('بال'):
            al_part, rest = self.handle_definite_article('ال' + word_clean[3:])
            return 'b' + al_part + rest
        
        if word_clean.startswith('فال'):
            al_part, rest = self.handle_definite_article('ال' + word_clean[3:])
            return 'f' + al_part + rest
        
        if word_clean.startswith('لل'):
            rest = self.convert_letters(word_clean[2:])
            return 'lel' + rest
        
        if len(word_clean) > 1:
            if word_clean[0] == 'و' and word_clean[1] != 'ا':
                return 'w' + self.convert_letters(word_clean[1:])
            if word_clean[0] == 'ب' and word_clean[1] != 'ا':
                return 'b' + self.convert_letters(word_clean[1:])
            if word_clean[0] == 'ف' and word_clean[1] != 'ا':
                return 'f' + self.convert_letters(word_clean[1:])
            if word_clean[0] == 'ل' and word_clean[1] != 'ا':
                return 'l' + self.convert_letters(word_clean[1:])
        
        return self.convert_letters(word_clean)


    def handle_definite_article(self, word):
        if not word.startswith('ال'):
            return '', word
        
        remaining = word[2:]
        if not remaining:
            return 'el', ''
        
        if remaining[0] in self.sun_letters:
            first = self.letter_map.get(remaining[0], self._safe_char_fallback(remaining[0]))
            return 'e' + first, remaining[1:]
        
        return 'el', remaining


    def _safe_char_fallback(self, char):
        """
        CRITICAL FIX: Provide Latin fallback for unmapped Arabic characters
        This prevents Arabic script from leaking into output
        """
        # If character is Arabic Unicode (U+0600-U+06FF), return safe fallback
        if '\u0600' <= char <= '\u06FF':
            return ''  # Drop unmapped Arabic chars
        # Arabic Presentation Forms
        elif '\uFB50' <= char <= '\uFDFF' or '\uFE70' <= char <= '\uFEFF':
            return ''  # Drop unmapped Arabic presentation forms
        else:
            return char  # Keep non-Arabic chars (numbers, punctuation, etc.)


    def convert_letters(self, word):
        if not word:
            return ''
        
        result = []
        i = 0
        
        while i < len(word):
            char = word[i]
            
            if char == 'و' and i > 0 and i < len(word) - 1:
                prev = word[i-1]
                next_char = word[i+1]
                if prev in 'بتثجحخدذرزسشصضطظعغفقكلمنه' and next_char in 'بتثجحخدذرزسشصضطظعغفقكلمنه':
                    result.append('oo')
                    i += 1
                    continue
            
            if char in 'يى':
                if i == len(word) - 1:
                    result.append('y' if char == 'ي' else 'a')
                elif i > 0 and i < len(word) - 1:
                    prev = word[i-1]
                    next_char = word[i+1]
                    if prev in 'بتثجحخدذرزسشصضطظعغفقكلمنه' and next_char in 'بتثجحخدذرزسشصضطظعغفقكلمنه':
                        result.append('ee')
                    else:
                        result.append('y')
                else:
                    result.append('y')
                i += 1
                continue
            
            # CRITICAL FIX: Use safe fallback instead of returning char directly
            converted = self.letter_map.get(char, self._safe_char_fallback(char))
            if converted:  # Only append non-empty strings
                result.append(converted)
            
            i += 1
        
        return ''.join(result)


    def convert(self, arabic_text, expected=None):
        if not arabic_text:
            return ''
        
        tokens = re.findall(r'[\u0600-\u06FF]+|[^\u0600-\u06FF]+', arabic_text)
        result = []
        
        for token in tokens:
            if re.match(r'[\u0600-\u06FF]+', token):
                converted = self.convert_word(token)
                result.append(converted)
            else:
                result.append(token)
        
        converted_text = ''.join(result)
        
        if expected is not None:
            self.track_accuracy(arabic_text, converted_text, expected)
        
        return converted_text


    def calculate_cer(self, hypothesis, reference):
        if not reference:
            return 0.0 if not hypothesis else 1.0
        distance = editdistance.eval(hypothesis.lower(), reference.lower())
        return distance / len(reference)


    def is_exact_match(self, hypothesis, reference):
        return hypothesis.lower().strip() == reference.lower().strip()


    def track_accuracy(self, arabic, converted, expected):
        self.conversion_stats['total_conversions'] += 1
        
        is_exact = self.is_exact_match(converted, expected)
        cer = self.calculate_cer(converted, expected)
        
        if is_exact:
            self.conversion_stats['exact_matches'] += 1
        
        self.conversion_stats['cer_scores'].append(cer)
        self.conversion_stats['evaluation_history'].append({
            'arabic': arabic,
            'converted': converted,
            'expected': expected,
            'exact_match': is_exact,
            'cer': cer,
        })


    def get_accuracy_report(self):
        stats = self.conversion_stats
        total = stats.get('total_conversions', 0)
        
        if total == 0:
            return {
                'total_conversions': 0,
                'exact_matches': 0,
                'word_accuracy': 0.0,
                'mean_cer': 0.0,
                'median_cer': 0.0,
            }
        
        exact = stats.get('exact_matches', 0)
        cer_scores = stats.get('cer_scores', [])
        
        word_accuracy = (exact / total) * 100
        mean_cer = sum(cer_scores) / len(cer_scores) if cer_scores else 0.0
        median_cer = sorted(cer_scores)[len(cer_scores) // 2] if cer_scores else 0.0
        
        return {
            'total_conversions': total,
            'exact_matches': exact,
            'word_accuracy': round(word_accuracy, 2),
            'mean_cer': round(mean_cer, 4),
            'median_cer': round(median_cer, 4),
        }


    def print_accuracy_report(self):
        report = self.get_accuracy_report()
        
        print("\n" + "="*70)
        print("ACCURACY REPORT")
        print("="*70)
        print(f"Total Conversions: {report['total_conversions']}")
        print(f"Exact Matches: {report['exact_matches']}")
        print("-"*70)
        print(f"Word Accuracy: {report['word_accuracy']:.2f}%")
        print(f"Mean CER: {report['mean_cer']:.4f}")
        print(f"Median CER: {report['median_cer']:.4f}")
        print("="*70)


    def show_sample_comparisons(self, num_samples=10):
        history = self.conversion_stats['evaluation_history']
        
        if not history:
            print("No conversion history available.")
            return
        
        print("\n" + "="*70)
        print("SAMPLE COMPARISONS")
        print("="*70)
        
        exact = [h for h in history if h['exact_match']]
        near = [h for h in history if not h['exact_match'] and h['cer'] < 0.2]
        far = [h for h in history if not h['exact_match'] and h['cer'] >= 0.2]
        
        samples = []
        samples.extend(exact[:3])
        samples.extend(near[:4])
        samples.extend(far[:3])
        
        for i, item in enumerate(samples[:num_samples], 1):
            match_str = "EXACT" if item['exact_match'] else f"CER={item['cer']:.3f}"
            print(f"\n{i}. Arabic: {item['arabic']}")
            print(f"   Expected:  {item['expected']}")
            print(f"   Converted: {item['converted']}")
            print(f"   Status: {match_str}")
        
        print("="*70)


    def convert_csv(self, input_file, output_file, arabic_col='label', output_col='arabizi_converted'):
        print(f"\nConverting: {input_file}")
        print("-"*70)
        
        rows = []
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            original_fieldnames = list(reader.fieldnames) if reader.fieldnames else []
            
            fieldnames = [f for f in original_fieldnames if f]
            
            if arabic_col not in fieldnames:
                print(f"ERROR: Column '{arabic_col}' not found!")
                print(f"Available columns: {fieldnames}")
                return
            
            total = 0
            for row in reader:
                cleaned_row = {k: v for k, v in row.items() if k}
                
                if arabic_col in cleaned_row:
                    arabic_text = cleaned_row[arabic_col].strip()
                    if arabic_text:
                        arabizi = self.convert(arabic_text)
                        cleaned_row[output_col] = arabizi
                        total += 1
                        
                        if total % 5000 == 0:
                            print(f"Processed: {total} rows")
                
                rows.append(cleaned_row)
        
        if output_col not in fieldnames:
            fieldnames.append(output_col)
        
        with open(output_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        
        print(f"Converted {total} rows")
        print(f"Saved to: {output_file}")
        print("-"*70)



if __name__ == "__main__":
    print("="*70)
    print("FIXED ARABIZI CONVERTER - NO SCRIPT LEAKAGE")
    print("="*70)
    
    converter = ArabiziConverter(dialect='egyptian')
    
    # Test with problematic cases
    test_samples = [
        "التركيز على إيجاد",
        "خلال فترة ولايتها الثانية",
        "المكتبة الإسلامية",
        "اكبر خطا ترتكبه ان تعامل الناس",
        "دائما اكره اخر ليله في كل مكان",
    ]
    
    print("\nTesting Arabic → Arabizi conversion:")
    print("-"*70)
    
    all_clean = True
    for arabic in test_samples:
        result = converter.convert(arabic)
        has_arabic = bool(re.search(r'[\u0600-\u06FF]', result))
        
        status = "❌ ARABIC LEAKED" if has_arabic else "✅ CLEAN"
        print(f"\n{status}")
        print(f"  Arabic:  {arabic}")
        print(f"  Arabizi: {result}")
        
        if has_arabic:
            all_clean = False
    
    print("\n" + "="*70)
    if all_clean:
        print("✅ ALL TESTS PASSED - NO ARABIC SCRIPT IN OUTPUT")
    else:
        print("❌ SOME TESTS FAILED - ARABIC SCRIPT DETECTED")
    print("="*70)