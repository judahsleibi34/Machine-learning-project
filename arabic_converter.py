import re
import json
import csv
from typing import Dict, List, Tuple, Optional, Set
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher

class DynamicArabiziConverter:
    def __init__(self, use_numbers=True, use_capitals=False, dialect='egyptian', 
                 vowel_mode='smart', al_style='assimilated', learning_mode=True):

        self.use_numbers = use_numbers
        self.use_capitals = use_capitals
        self.dialect = dialect
        self.vowel_mode = vowel_mode
        self.al_style = al_style
        self.learning_mode = learning_mode
        
        self.conversion_stats = {
            'total_conversions': 0,
            'exact_matches': 0,
            'partial_matches': 0,
            'mismatches': 0,
            'accuracy_history': []
        }
        
        self.learned_words = {}  
        self.learned_patterns = {}  
        self.correction_frequency = defaultdict(int)  

        self.sun_letters = 'تثدذرزسشصضطظلن'
        self.moon_letters = 'أءابجحخعغفقكمهوي'
        self.emphatic_letters = 'صضطظ'
        self.consonants = 'بتثجحخدذرزسشصضطظعغفقكلمنهوي'
        self.long_vowels = 'اوي'
        self.short_vowels = 'َُِ'
        
        self._init_pattern_rules()
    
    def _init_pattern_rules(self):
        self.pattern_rules = {
            'النهارده': 'ennaharda',
            'النهاردة': 'ennaharda',
            'امبارح': 'embareh',
            'بكره': 'bokra',
            'بكرة': 'bokra',
            'دلوقتي': 'delwa2ty',
            'دلوقت': 'delwa2t',
            'ازاي': 'ezzay',
            'ازيك': 'ezzayak',
            'ازيكي': 'ezzayeky',
            'عايز': '3ayez',
            'عايزة': '3ayza',
            'عاوز': '3awez',
            'عاوزة': '3awza',
            'عشان': '3ashan',
            'علشان': '3ashan',
            'كدا': 'keda',
            'كده': 'keda',
            'ايوة': 'aywa',
            'أيوة': 'aywa',
            'لا': 'la',
            'اه': 'ah',
            'ايوه': 'aywa',
            'يعني': 'ya3ny',
            'يعنى': 'ya3ny',
            'ماشي': 'mashy',
            'ماشى': 'mashy',
            'خلاص': 'khalas',
            'تمام': 'tamam',
            'اوكي': 'okay',
            'اوكى': 'okay',
            'انا': 'ana',
            'انت': 'enta',
            'انتي': 'enty',
            'انتى': 'enty',
            'هو': 'howwa',
            'هي': 'heyya',
            'هى': 'heyya',
            'احنا': 'e7na',
            'نحن': 'ne7n',
            'انتو': 'ento',
            'هما': 'homma',
            'هم': 'hom',
            'الله': 'allah',
            'والله': 'wallah',
            'يارب': 'ya rab',
            'ان شاء الله': 'inshallah',
            'ماشاء الله': 'mashallah',
            'الحمد لله': 'alhamdulillah',
            'سبحان الله': 'subhanallah',
            'مش': 'mesh',
            'بس': 'bass',
            'كمان': 'kaman',
            'برضه': 'bardo',
            'برضو': 'bardo',
            'ولا': 'wala',
            'يلا': 'yalla',
            'يللا': 'yalla',
        }
    
    def calculate_similarity(self, str1: str, str2: str) -> float:
        return SequenceMatcher(None, str1.lower(), str2.lower()).ratio()
    
    def _get_letter_category(self, char: str) -> str:
        if char in self.sun_letters:
            return 'sun'
        elif char in self.moon_letters:
            return 'moon'
        elif char in self.emphatic_letters:
            return 'emphatic'
        elif char in self.consonants:
            return 'consonant'
        elif char in self.long_vowels:
            return 'long_vowel'
        elif char in self.short_vowels:
            return 'short_vowel'
        elif char in 'ًٌٍّْـ':
            return 'diacritic'
        else:
            return 'other'
    
    def _convert_single_letter(self, char: str, context: Dict) -> str:
        if char in 'ءأإآؤئ':
            if self.use_numbers:
                if context.get('position') == 'start':
                    return ''
                return '2'
            return "'"
        
        emphatic_map = {'ص': 's', 'ض': 'd', 'ط': 't', 'ظ': 'z'}
        if char in emphatic_map:
            return emphatic_map[char]
        
        if char == 'ع':
            return '3' if self.use_numbers else '3'
        if char == 'غ':
            return 'gh'
        
        if char == 'ح':
            return '7' if self.use_numbers else '7'
        if char == 'خ':
            return 'kh'

        if char == 'ق':
            if self.dialect in ['egyptian', 'levantine']:
                return '2' if self.use_numbers else '2'
            elif self.dialect == 'gulf':
                return 'g'
            return 'q'
        
        if char == 'ج':
            if self.dialect == 'egyptian':
                return 'g'
            elif self.dialect == 'gulf':
                return 'y'
            return 'j'
        
        if char in 'ثذظ':
            if self.dialect == 'egyptian':
                mapping = {'ث': 's', 'ذ': 'z', 'ظ': 'z'}
                return mapping[char]
            mapping = {'ث': 'th', 'ذ': 'dh', 'ظ': 'dh'}
            return mapping[char]
        
        if char == 'ا':
            prev = context.get('prev_char', '')
            if prev == 'ل' and context.get('is_after_al'):
                return ''
            if context.get('position') == 'start':
                return 'a'
            if prev in self.consonants:
                return 'a'
            return 'a'
        
        if char == 'و':
            prev = context.get('prev_char', '')
            next_char = context.get('next_char', '')
            if prev in self.consonants and next_char in self.consonants:
                return 'oo'
            if context.get('position') == 'start' or prev in self.long_vowels:
                return 'w'
            return 'w'
        
        if char in 'يى':
            prev = context.get('prev_char', '')
            position = context.get('position', '')
            next_char = context.get('next_char', '')
            
            if position == 'end':
                if char == 'ى':
                    return 'a'
                if prev in self.consonants:
                    return 'y'
                return 'y'
            
            if prev in self.consonants and next_char in self.consonants:
                return 'ee'
            return 'y'
        
        if char == 'ة':
            return 'a'
        
        if char in 'َُِ':
            mapping = {'َ': 'a', 'ُ': 'o', 'ِ': 'e'}
            return mapping[char]
        
        if char in 'ًٌٍ':
            mapping = {'ً': 'an', 'ٌ': 'on', 'ٍ': 'en'}
            return mapping[char]
        
        if char in 'ْـّ':
            return ''
        
        basic_map = {
            'ب': 'b', 'ت': 't', 'د': 'd', 'ر': 'r', 'ز': 'z',
            'س': 's', 'ش': 'sh', 'ف': 'f', 'ك': 'k', 'ل': 'l',
            'م': 'm', 'ن': 'n', 'ه': 'h'
        }
        return basic_map.get(char, char)
    
    def _handle_definite_article(self, word: str) -> Tuple[str, str, bool]:
        """Handle definite article (ال)."""
        if not word.startswith('ال'):
            return '', word, False
        
        remaining = word[2:]
        if not remaining:
            return 'el', '', False
        
        first_letter = remaining[0]
        is_sun = first_letter in self.sun_letters
        
        if is_sun:
            if self.al_style == 'assimilated':
                context = {'position': 'start', 'prev_char': '', 
                          'next_char': remaining[1] if len(remaining) > 1 else ''}
                converted = self._convert_single_letter(first_letter, context)
                return 'e' + converted, remaining[1:], True
            elif self.al_style == 'hyphenated':
                return 'el-', remaining, True
            else:
                return 'el', remaining, True
        
        if self.al_style == 'hyphenated':
            return 'el-', remaining, False
        return 'el', remaining, False
    
    def _handle_prefixes(self, word: str) -> Tuple[str, str]:
        if word.startswith('وال'):
            al_part, remaining, is_sun = self._handle_definite_article('ال' + word[3:])
            return 'w' + al_part, remaining
        
        if word.startswith('بال'):
            al_part, remaining, is_sun = self._handle_definite_article('ال' + word[3:])
            return 'b' + al_part, remaining
        
        if word.startswith('فال'):
            al_part, remaining, is_sun = self._handle_definite_article('ال' + word[3:])
            return 'f' + al_part, remaining
        
        if word.startswith('لل'):
            return 'lel', word[2:]
        
        if len(word) > 1:
            if word[0] == 'و' and word[1] != 'ا':
                return 'w', word[1:]
            if word[0] == 'ف' and word[1] != 'ا':
                return 'f', word[1:]
            if word[0] == 'ب' and word[1] != 'ا':
                return 'b', word[1:]
            if word[0] == 'ل' and word[1] != 'ا':
                return 'l', word[1:]
        
        return '', word
    
    def _handle_suffixes(self, word: str) -> Tuple[str, str]:
        suffix_patterns = [
            ('هما', 'homa'), ('كما', 'koma'), ('هم', 'hom'), ('هن', 'hen'),
            ('كم', 'kom'), ('كن', 'kon'), ('نا', 'na'), ('ها', 'ha'),
            ('ني', 'ny'), ('ين', 'een'), ('ون', 'oon'), ('ات', 'at'),
            ('ية', 'eya'), ('ه', 'o'), ('ك', 'ak'),
        ]
        
        for ar_suffix, en_suffix in suffix_patterns:
            if word.endswith(ar_suffix) and len(word) > len(ar_suffix) + 1:
                return word[:-len(ar_suffix)], en_suffix
        
        return word, ''
    
    def _build_context(self, word: str, position: int, is_after_al: bool = False) -> Dict:
        context = {
            'prev_char': word[position - 1] if position > 0 else '',
            'next_char': word[position + 1] if position < len(word) - 1 else '',
            'word_position': position,
            'is_after_al': is_after_al,
        }
        
        if position == 0:
            context['position'] = 'start'
        elif position == len(word) - 1:
            context['position'] = 'end'
        else:
            context['position'] = 'middle'
        
        return context
    
    def _apply_vowel_insertion(self, text: str) -> str:
        if self.vowel_mode == 'minimal':
            return text
        
        result = []
        i = 0
        vowels = 'aeiouy'
        
        while i < len(text):
            result.append(text[i])
            if self.vowel_mode == 'smart' and i < len(text) - 1:
                current = text[i]
                next_char = text[i + 1]
                
                if (current.isalpha() and current.lower() not in vowels and
                    next_char.isalpha() and next_char.lower() not in vowels and
                    current not in '23' and next_char not in '237'):
                    if current in 'bfklmnt' and next_char in 'tkdshrlmnbf':
                        result.append('e')
            i += 1
        
        return ''.join(result)
    
    def convert_word(self, word: str) -> str:
        if not word:
            return word
        
        if not any(c in 'ءأإآؤئابتثجحخدذرزسشصضطظعغفقكلمنهويىةًٌٍَُِّْـ' for c in word):
            return word
        
        if word in self.learned_words:
            return self.learned_words[word]
        
        if word in self.pattern_rules:
            return self.pattern_rules[word]
        
        original_word = word
        
        al_prefix, word, is_sun = self._handle_definite_article(word)

        if not al_prefix:
            prefix, word = self._handle_prefixes(word)
        else:
            prefix = ''
        
        word, suffix = self._handle_suffixes(word)
        
        result = []
        i = 0
        while i < len(word):
            char = word[i]
            
            if i < len(word) - 1 and word[i + 1] == 'ّ':
                context = self._build_context(word, i, is_sun)
                converted = self._convert_single_letter(char, context)
                if converted:
                    result.append(converted + converted)
                i += 2
                continue
            
            context = self._build_context(word, i, is_sun)
            converted = self._convert_single_letter(char, context)
            if converted:
                result.append(converted)
            i += 1
        
        main_word = ''.join(result)
  
        if self.vowel_mode != 'minimal':
            main_word = self._apply_vowel_insertion(main_word)

        final = al_prefix + prefix + main_word + suffix
        return final if final else original_word
    
    def convert(self, arabic_text: str, expected: str = None) -> str:
        """Convert Arabic text to Arabizi with optional accuracy tracking."""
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
            self._track_accuracy(arabic_text, converted_text, expected)
        
        return converted_text
    
    def _track_accuracy(self, arabic: str, converted: str, expected: str):
        self.conversion_stats['total_conversions'] += 1
        
        converted_norm = converted.lower().strip()
        expected_norm = expected.lower().strip()
        
        similarity = self.calculate_similarity(converted_norm, expected_norm)
        
        if similarity >= 0.95:  
            self.conversion_stats['exact_matches'] += 1
            match_type = 'exact'
        elif similarity >= 0.70: 
            self.conversion_stats['partial_matches'] += 1
            match_type = 'partial'
        else:
            self.conversion_stats['mismatches'] += 1
            match_type = 'mismatch'
        
        total = self.conversion_stats['total_conversions']
        exact = self.conversion_stats['exact_matches']
        partial = self.conversion_stats['partial_matches']
        
        exact_accuracy = (exact / total) * 100
        combined_accuracy = ((exact + partial) / total) * 100
        
        self.conversion_stats['accuracy_history'].append({
            'arabic': arabic,
            'converted': converted,
            'expected': expected,
            'similarity': similarity,
            'match_type': match_type,
            'running_exact_accuracy': exact_accuracy,
            'running_combined_accuracy': combined_accuracy
        })
        
        if self.learning_mode and similarity < 0.95:
            self._learn_from_correction(arabic, expected)
    
    def _learn_from_correction(self, arabic: str, expected: str):
        arabic_words = re.findall(r'[\u0600-\u06FF]+', arabic)
        expected_words = expected.split()
        
        if len(arabic_words) == 1 and len(expected_words) == 1:
            word = arabic_words[0]
            translation = expected_words[0]
            
            self.correction_frequency[word] += 1
            
            if self.correction_frequency[word] >= 2:
                self.learned_words[word] = translation
    
    def get_accuracy_report(self) -> Dict:
        stats = self.conversion_stats
        total = stats.get('total_conversions', 0)
        
        if total == 0:
            return {
                'total_conversions': 0,
                'exact_matches': 0,
                'partial_matches': 0,
                'mismatches': 0,
                'exact_accuracy': 0.0,
                'combined_accuracy': 0.0,
                'learned_words_count': 0,
                'message': 'No conversions tracked yet'
            }
        
        exact = stats.get('exact_matches', 0)
        partial = stats.get('partial_matches', 0)
        mismatches = stats.get('mismatches', 0)
        
        exact_accuracy = (exact / total) * 100
        combined_accuracy = ((exact + partial) / total) * 100
        
        return {
            'total_conversions': total,
            'exact_matches': exact,
            'partial_matches': partial,
            'mismatches': mismatches,
            'exact_accuracy': round(exact_accuracy, 2),
            'combined_accuracy': round(combined_accuracy, 2),
            'learned_words_count': len(self.learned_words)
        }
    
    def print_accuracy_report(self):
        report = self.get_accuracy_report()
        
        print("\n" + "="*70)
        print("ACCURACY REPORT")
        print("="*70)
        print(f"Total Conversions: {report['total_conversions']}")
        print(f"Exact Matches: {report['exact_matches']}")
        print(f"Partial Matches: {report['partial_matches']}")
        print(f"Mismatches: {report['mismatches']}")
        print("-"*70)
        print(f"Exact Match Accuracy: {report['exact_accuracy']:.2f}%")
        print(f"Combined Accuracy (Exact + Partial): {report['combined_accuracy']:.2f}%")
        print(f"Learned Words: {report['learned_words_count']}")
        print("="*70)
    
    def show_sample_comparisons(self, num_samples=10):
        """Show sample conversions with expected vs actual."""
        history = self.conversion_stats['accuracy_history']
        
        if not history:
            print("No conversion history available.")
            return
        
        print("\n" + "="*70)
        print("SAMPLE COMPARISONS")
        print("="*70)
        
        exact = [h for h in history if h['match_type'] == 'exact']
        partial = [h for h in history if h['match_type'] == 'partial']
        mismatch = [h for h in history if h['match_type'] == 'mismatch']
        
        samples = []
        samples.extend(exact[:3])
        samples.extend(partial[:3])
        samples.extend(mismatch[:4])
        
        for i, item in enumerate(samples[:num_samples], 1):
            print(f"\n{i}. Arabic: {item['arabic']}")
            print(f"   Expected:  {item['expected']}")
            print(f"   Converted: {item['converted']}")
            print(f"   Similarity: {item['similarity']:.2%} ({item['match_type']})")
        
        print("="*70)
    
    def convert_csv_and_save(self, input_file: str, output_file: str, 
                            arabic_col='label', output_col='arabizi_converted'):
        print(f"\nConverting CSV: {input_file}")
        print("-"*70)
        
        rows = []
        fieldnames = []
        
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames) if reader.fieldnames else []
            
            print(f"Input columns: {fieldnames}")
            
            if arabic_col not in fieldnames:
                print(f"ERROR: Column '{arabic_col}' not found!")
                print(f"Available columns: {fieldnames}")
                return
            
            total = 0
            for row in reader:
                if arabic_col in row:
                    arabic_text = row[arabic_col].strip()
                    if arabic_text:
                        arabizi = self.convert(arabic_text)
                        row[output_col] = arabizi
                        total += 1
                        
                        if total % 1000 == 0:
                            print(f"Converted: {total} rows")
                
                rows.append(row)
        
        if output_col not in fieldnames:
            fieldnames.append(output_col)
        
        with open(output_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        
        print(f"✓ Converted {total} rows")
        print(f"✓ Saved to: {output_file}")
        print("-"*70)
    
    def evaluate_on_dataset(self, csv_file: str, arabic_col='label', 
                          expected_col='arabizi_rules'):
        print(f"\nEvaluating on dataset: {csv_file}")
        print("-"*70)

        self.conversion_stats = {
            'total_conversions': 0,
            'exact_matches': 0,
            'partial_matches': 0,
            'mismatches': 0,
            'accuracy_history': []
        }
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            print(f"First line of CSV: {first_line[:200]}")
            
            if ',' in first_line:
                delimiter = ','
                print("Detected delimiter: comma (,)")
            elif '\t' in first_line:
                delimiter = '\t'
                print("Detected delimiter: tab")
            else:
                delimiter = ','
                print("Using default delimiter: comma (,)")
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            rows = list(reader)
        
        if not rows:
            print("ERROR: No rows found in CSV file")
            return
        
        actual_columns = list(rows[0].keys())
        print(f"CSV Columns found: {actual_columns}")
        print(f"Number of columns: {len(actual_columns)}")
        print(f"Looking for columns: arabic='{arabic_col}', expected='{expected_col}'")
        print(f"Found {len(rows)} rows in dataset")
        print("-"*70)
        
        if expected_col not in actual_columns:
            print(f"⚠ WARNING: '{expected_col}' column not found!")
            print(f"This CSV only has Arabic text, no ground truth Arabizi.")
            print(f"Use convert_csv_and_save() to generate Arabizi translations.")
            print(f"Or provide a CSV with both '{arabic_col}' and '{expected_col}' columns.")
            return
        
        processed = 0
        skipped = 0
        
        for idx, row in enumerate(rows, 1):
            if arabic_col not in row or expected_col not in row:
                skipped += 1
                continue
            
            arabic = row[arabic_col].strip()
            expected = row[expected_col].strip()
            
            if arabic and expected:
                self.convert(arabic, expected)
                processed += 1
                
                if processed % 1000 == 0:
                    print(f"Processed: {processed}/{len(rows)}")
        
        print(f"✓ Completed: {processed}/{len(rows)} rows processed")
        if skipped > 0:
            print(f"⚠ Skipped: {skipped} rows (missing data)")
        print("-"*70)
        
        self.print_accuracy_report()
        self.show_sample_comparisons(num_samples=15)

if __name__ == "__main__":
    converter = DynamicArabiziConverter(
        dialect='egyptian',
        vowel_mode='smart',
        al_style='assimilated',
        use_numbers=True,
        learning_mode=True
    )
    
    print("="*70)
    print("DYNAMIC ARABIZI CONVERTER WITH ACCURACY TRACKING")
    print("="*70)
    
    test_samples = [
        ('اكبر خطا ترتكبه ان تعامل الناس باخلاقك انت مش باخلاقهم هما', 
         'akeber kehta tertekebo an t3amel enas bakehla2ak enta mesh bakehla2hom homma'),
        ('دائما اكره اخر ليله في كل مكان', 
         'da2ma akero akehr leelo fee kel mekan'),
        ('يارب اللى يسرق تويتاتى يدخل النار',
         'ya rab elee eesr2 tooeetata eedkehl enar'),
    ]
    
    print("\nTesting on sample data...")
    for arabic, expected in test_samples:
        converted = converter.convert(arabic, expected)
    
    converter.print_accuracy_report()
    
    print("\n" + "="*70)
    print("CONVERTING ARABIC CSV TO ARABIZI")
    print("="*70)
    try:
        converter.convert_csv_and_save(
            input_file='arabizi_core.csv',
            output_file='arabizi_converted_output.csv',
            arabic_col='label',
            output_col='arabizi_converted'
        )
        print("\n✓ Conversion complete!")
        print("✓ Check 'arabizi_converted_output.csv' for results")
    except FileNotFoundError:
        print("\nDataset file 'arabizi_core.csv' not found.")
    except Exception as e:
        print(f"\nError during conversion: {e}")
    
