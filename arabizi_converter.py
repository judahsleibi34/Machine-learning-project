import re
import csv
from typing import List, Tuple, Dict, Set
from collections import defaultdict, Counter
import math


class CharacterNGramLM:
    
    def __init__(self, n=4):
        self.n = n
        self.ngram_counts = defaultdict(int)
        self.context_counts = defaultdict(int)
        self.vocab = set()
    
    def train(self, texts: List[str]):
        for text in texts:
            text = text.strip()
            if not text:
                continue
            
            self.vocab.update(text)
            padded = '^' * (self.n - 1) + text + '$'
            
            for i in range(len(padded) - self.n + 1):
                ngram = padded[i:i + self.n]
                context = ngram[:-1]
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
    
    def score(self, text: str) -> float:
        if not text:
            return float('-inf')
        
        padded = '^' * (self.n - 1) + text + '$'
        log_prob = 0.0
        
        for i in range(len(padded) - self.n + 1):
            ngram = padded[i:i + self.n]
            context = ngram[:-1]
            
            ngram_count = self.ngram_counts.get(ngram, 0)
            context_count = self.context_counts.get(context, 0)
            
            if context_count == 0:
                prob = 1e-10
            else:
                prob = (ngram_count + 1) / (context_count + len(self.vocab))
            
            log_prob += math.log(prob)
        
        return log_prob


class WordFrequencyLexicon:
    
    def __init__(self):
        self.word_freq = Counter()
        self.total = 0
    
    def train(self, texts: List[str]):
        for text in texts:
            words = text.split()
            for word in words:
                self.word_freq[word] += 1
                self.total += 1
    
    def score(self, word: str) -> float:
        count = self.word_freq.get(word, 0)
        if count == 0:
            return math.log(1e-10)
        return math.log((count + 1) / (self.total + len(self.word_freq)))


class ArabiziConverter:
    
    def __init__(self, dialect: str = "levantine", use_candidate_ranking: bool = False):
        
        self.dialect = dialect
        self.use_candidate_ranking = use_candidate_ranking
        
        self.char_lm = CharacterNGramLM(n=4) if use_candidate_ranking else None
        self.word_freq = WordFrequencyLexicon() if use_candidate_ranking else None
        
        self.learned_overrides = defaultdict(Counter)
        self.locked_overrides = {}
        self.min_observations = 5
        self.min_confidence = 0.70
        
        self.BASE_MAP = {
            "b": "ب", "t": "ت", "j": "ج", "d": "د", "r": "ر",
            "z": "ز", "s": "س", "f": "ف", "q": "ق", "k": "ك",
            "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و",
            "y": "ي", "p": "ب", "c": "ك", "v": "ف",
            "2": "أ", "3": "ع", "5": "خ", "6": "ط",
            "7": "ح", "8": "ق", "9": "ص",
        }
        
        if dialect == "egyptian":
            self.BASE_MAP["g"] = "ج"
        elif dialect == "gulf":
            self.BASE_MAP["g"] = "ق"
        else:
            self.BASE_MAP["g"] = "ج"
        
        self.COMBO_MAP = {
            "sh": "ش", "ch": "تش", "kh": "خ", "gh": "غ",
            "th": "ث", "dh": "ذ", "ph": "ف", "zh": "ژ",
            "hi": "هاي",
            
            "3la": "على", "ma3": "مع", "3am": "عم",
            "ra7": "راح", "2ol": "قول", "2al": "قال",
            "5alas": "خلص", "ba7eb": "بحب", "bukra": "بكرة",
            "bokra": "بكرة", "yom": "يوم", "youm": "يوم",
            "ba3den": "بعدين", "mafi": "مافي", "shu": "شو",
            "fi": "في", "kef": "كيف", "keef": "كيف",
            "kif": "كيف", "shams": "شمس",
        }
        
        self.WORD_OVERRIDES = {
            "ana": "أنا", "ya": "يا", "ma": "ما",
            "ya3ni": "يعني", "ya3ne": "يعني",
            "salam": "سلام", "mar7aba": "مرحبا",
            "wa7ed": "واحد", "wa7id": "واحد",
            "tneen": "اتنين", "tnen": "اتنين",
            "tlat": "ثلاثة", "arba3a": "أربعة", "5amse": "خمسة",
            "ktir": "كتير", "kteer": "كتير",
            "shukran": "شكرا", "allah": "الله",
            "wallah": "والله", "inshallah": "إن شاء الله",
            "inshaallah": "إن شاء الله", "inchallah": "إن شاء الله",
            "yalla": "يلا", "mabrook": "مبروك",
            "kefo": "كيفو", "saba7o": "صباحو", "sba7o": "صباحو",
            "bishara": "بشارة", "sadi2": "صديق", "natoli": "ناتولي",
            "ba3den": "بعدين", "madrase": "مدرسة", "madrasa": "مدرسة",
        }
        
        self.MAX_COMBO_LEN = max(len(k) for k in self.COMBO_MAP.keys())
        
        self.stats = {
            'total_conversions': 0,
            'with_candidates': 0,
            'avg_candidates': 0.0,
        }
    
    
    def preprocess_text(self, text: str) -> str:
        text = re.sub(r'([!?.,;:؟،])', r' \1 ', text)
        text = re.sub(r'[:;=][)D(]+', ' ', text)
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
        text = text.lower()
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    
    def train_language_models(self, arabic_texts: List[str]):
        if not self.use_candidate_ranking:
            return
        
        if self.char_lm:
            self.char_lm.train(arabic_texts)
        
        if self.word_freq:
            self.word_freq.train(arabic_texts)
    
    
    def add_combo(self, pattern: str, result: str):
        pattern = pattern.lower()
        self.COMBO_MAP[pattern] = result
        self.MAX_COMBO_LEN = max(self.MAX_COMBO_LEN, len(pattern))
    
    def add_word_override(self, word: str, result: str):
        word = word.lower()
        self.WORD_OVERRIDES[word] = result
    
    
    def learn_from_correction(self, arabizi_word: str, arabic_word: str):
        arabizi_word = arabizi_word.lower()
        
        self.learned_overrides[arabizi_word][arabic_word] += 1
        
        total_obs = sum(self.learned_overrides[arabizi_word].values())
        
        if total_obs >= self.min_observations:
            most_common = self.learned_overrides[arabizi_word].most_common(1)[0]
            top_candidate, top_count = most_common
            
            if top_count / total_obs >= self.min_confidence:
                self.locked_overrides[arabizi_word] = top_candidate
    
    
    def arabizi_to_arabic(self, text: str, return_all_candidates: bool = False) -> str:
        text = self.preprocess_text(text)
        words = text.split()
        
        if not self.use_candidate_ranking or not return_all_candidates:
            return " ".join(self.map_word(w) for w in words)
        
        all_word_candidates = []
        for word in words:
            candidates = self.generate_word_candidates(word)
            all_word_candidates.append(candidates)
        
        best_sequence = self.beam_search(all_word_candidates, beam_size=5)
        return " ".join(best_sequence)
    
    
    def beam_search(self, word_candidates_list: List[List[str]], beam_size: int = 5) -> List[str]:
        if not word_candidates_list:
            return []
        
        if not self.char_lm:
            return [candidates[0] for candidates in word_candidates_list]
        
        beam = [([], 0.0)]
        
        for candidates in word_candidates_list:
            new_beam = []
            
            for sequence, score in beam:
                for candidate in candidates[:beam_size]:
                    new_sequence = sequence + [candidate]
                    
                    sentence = " ".join(new_sequence)
                    new_score = self.char_lm.score(sentence)
                    
                    if self.word_freq:
                        new_score += self.word_freq.score(candidate) * 0.3
                    
                    new_beam.append((new_sequence, new_score))
            
            new_beam.sort(key=lambda x: x[1], reverse=True)
            beam = new_beam[:beam_size]
        
        return beam[0][0] if beam else [c[0] for c in word_candidates_list]
    
    
    def generate_word_candidates(self, word: str, max_candidates: int = 5) -> List[str]:
        if not word:
            return [""]
        
        word_lower = word.lower()
        
        if word_lower in self.locked_overrides:
            return [self.locked_overrides[word_lower]]
        
        if word_lower in self.WORD_OVERRIDES:
            return [self.WORD_OVERRIDES[word_lower]]
        
        candidates = set()
        
        base = self.map_word(word)
        candidates.add(base)
        
        attached = self.map_word_attached_clitics(word)
        candidates.add(attached)
        
        split = self.map_word_split_clitics(word)
        candidates.add(split)
        
        for variant in self.generate_vowel_variants(word):
            converted = self.map_word(variant)
            candidates.add(converted)
        
        for variant in self.generate_hamza_variants(word):
            converted = self.map_word(variant)
            candidates.add(converted)
        
        for variant in self.generate_taa_marbouta_variants(word):
            converted = self.map_word(variant)
            candidates.add(converted)
        
        candidates_list = list(candidates)
        
        if self.char_lm and len(candidates_list) > 1:
            scored = [(c, self.char_lm.score(c)) for c in candidates_list]
            scored.sort(key=lambda x: x[1], reverse=True)
            return [c for c, _ in scored[:max_candidates]]
        
        return candidates_list[:max_candidates]
    
    
    def generate_vowel_variants(self, word: str) -> List[str]:
        variants = [word]
        
        for old, new in [('a', 'e'), ('e', 'i'), ('o', 'u')]:
            if old in word:
                variants.append(word.replace(old, new, 1))
        
        return variants[:3]
    
    def generate_hamza_variants(self, word: str) -> List[str]:
        variants = [word]
        
        if '2' in word:
            variants.append(word.replace('2', 'a', 1))
            variants.append(word.replace('2', '', 1))
        
        return variants
    
    def generate_taa_marbouta_variants(self, word: str) -> List[str]:
        variants = [word]
        
        if word.endswith('a') or word.endswith('e'):
            variants.append(word + 'h')
            variants.append(word[:-1] + 't')
        
        return variants
    
    
    def map_word_attached_clitics(self, word: str) -> str:
        return self.map_word(word)
    
    def map_word_split_clitics(self, word: str) -> str:
        w = word.lower()
        
        prefixes = ['al', 'el', 'bi', 'b', 'la', 'ya']
        for prefix in prefixes:
            if w.startswith(prefix) and len(w) > len(prefix) + 1:
                prefix_ar = self._convert_prefix(prefix)
                rest = w[len(prefix):]
                rest_ar = self.map_word(rest)
                return prefix_ar + " " + rest_ar
        
        return self.map_word(word)
    
    def _convert_prefix(self, prefix: str) -> str:
        prefix_map = {
            'al': 'ال', 'el': 'ال', 'bi': 'ب',
            'b': 'ب', 'la': 'ل', 'ya': 'يا'
        }
        return prefix_map.get(prefix, prefix)
    
    
    def map_word(self, word: str) -> str:
        if not word:
            return ""
        
        orig = word
        w = word.lower()
        
        if w in self.locked_overrides:
            ar = self.locked_overrides[w]
            return self._postprocess_word(ar, orig)
        
        if w in self.WORD_OVERRIDES:
            ar = self.WORD_OVERRIDES[w]
            return self._postprocess_word(ar, orig)
        
        prefix_ar, remainder = self._apply_prefix_rules(w)
        remainder = self._normalize_patterns(remainder)
        
        suffix_result = self._apply_suffix_rules(remainder)
        if suffix_result is not None:
            ar = prefix_ar + suffix_result
            return self._postprocess_word(ar, orig)
        
        core = self._map_core(remainder)
        ar = prefix_ar + core
        
        return self._postprocess_word(ar, orig)
    
    
    def _apply_prefix_rules(self, w: str):
        w = w.lower()
        
        if (w.startswith("al") or w.startswith("el") or w.startswith("il")) and len(w) > 2:
            return "ال", w[2:]
        
        if w.startswith("mab7") and len(w) > 4:
            return "ما ", w[2:]
        
        if w.startswith("ra7") and len(w) > 3:
            return "رح ", w[3:]
        
        if w.startswith("7a") and len(w) > 2:
            return "ح", w[2:]
        if w.startswith("ha") and len(w) > 2:
            return "ح", w[2:]
        
        if w.startswith("bi") and len(w) > 2 and w[2] not in ("a", "e", "i", "o", "u"):
            return "ب", w[2:]
        
        if (w.startswith("b") and len(w) > 1 and 
            w[1] not in ("a", "e", "i", "o", "u", "t", "y", "n")):
            return "ب", w[1:]
        
        if w.startswith("la") and w not in ("la2", "la2a") and len(w) > 2:
            return "ل", w[2:]
        
        if w.startswith("ya") and len(w) > 2 and w not in ("ya3ni", "ya3ne"):
            return "يا ", w[2:]
        
        return "", w
    
    
    def _normalize_patterns(self, w: str) -> str:
        w = w.lower()
        vowels = "aeiou"
        heavy = "2356789"
        
        if len(w) == 6:
            if (w[0] == "b" and w[1] in vowels and w[2] in heavy and w[4] in vowels):
                c1 = w[3]
                c2 = w[5]
                return "b" + w[2] + c1 + c2
        
        if len(w) == 7:
            XY = w[:2]
            if (XY in ("bt", "by", "bn", "mn") and w[2] in vowels and 
                w[3] in heavy and w[5] in vowels):
                c1 = w[4]
                c2 = w[6]
                return XY + w[3] + c1 + c2
        
        if len(w) == 5:
            if (w[0] in heavy and w[1] in vowels and w[3] in vowels):
                c1 = w[2]
                c2 = w[4]
                return w[0] + c1 + c2
        
        if len(w) == 5:
            if (w[0] in heavy and w[1] not in vowels and w[2] in vowels and 
                w[3] not in vowels and w[4] == "t"):
                return w[0] + w[1] + w[3] + "t"
        
        if len(w) == 5:
            if (w[0] == "b" and w[1] in vowels and w[2] in heavy and w[4] in vowels):
                return "b" + w[2] + w[3] + w[4]
        
        if len(w) == 6:
            XY = w[:2]
            if (XY in ("bt", "by", "bn", "mn") and w[2] in vowels and 
                w[3] in heavy and w[5] in vowels):
                return XY + w[3] + w[4] + w[5]
        
        return w
    
    
    def _apply_suffix_rules(self, w: str):
        if not w:
            return None
        
        w = w.lower()
        vowels = set("aeiou")
        
        for suf in ("ak", "ek", "ik"):
            if w.endswith(suf) and len(w) > 2:
                base = w[:-2]
                if base and base[-1] in vowels:
                    base = base[:-1]
                base_ar = self._map_core(base)
                return base_ar + "ك"
        
        for suf, ar in (("kom", "كم"), ("kon", "كن")):
            if w.endswith(suf) and len(w) > 3:
                base = w[:-3]
                if base and base[-1] in vowels:
                    base = base[:-1]
                base_ar = self._map_core(base)
                return base_ar + ar
        
        for suf, ar in (("hom", "هم"), ("hon", "هن")):
            if w.endswith(suf) and len(w) > 3:
                base = w[:-3]
                if base and base[-1] in vowels:
                    base = base[:-1]
                base_ar = self._map_core(base)
                return base_ar + ar
        
        for suf, ar in (("na", "نا"), ("ha", "ها"), ("ni", "ني")):
            if w.endswith(suf) and len(w) > 2:
                base = w[:-2]
                base_ar = self._map_core(base)
                return base_ar + ar
        
        if w.endswith("ti") and len(w) > 2:
            base = w[:-2]
            base_ar = self._map_core(base)
            return base_ar + "تِ"
        
        if w.endswith("to") and len(w) > 2:
            base = w[:-2]
            base_ar = self._map_core(base)
            return base_ar + "توا"
        
        if w.endswith("t") and len(w) > 1:
            base = w[:-1]
            base_ar = self._map_core(base)
            return base_ar + "ت"
        
        return None
    
    
    def _postprocess_word(self, ar_word: str, orig_word: str) -> str:
        if not ar_word:
            return ar_word
        
        w = orig_word.lower()
        
        if len(w) >= 4 and w[-1] in ("a", "e"):
            if ar_word[-1] == "ه":
                return ar_word[:-1] + "ة"
        
        return ar_word
    
    
    def _map_core(self, w: str) -> str:
        i = 0
        out = ""
        w = w.lower()
        
        while i < len(w):
            matched = False
            
            for length in range(self.MAX_COMBO_LEN, 1, -1):
                if i + length <= len(w):
                    chunk = w[i:i+length]
                    if chunk in self.COMBO_MAP:
                        out += self.COMBO_MAP[chunk]
                        i += length
                        matched = True
                        break
            
            if matched:
                continue
            
            ch = w[i]
            
            if i + 1 < len(w):
                pair = w[i:i+2]
                if pair == "aa":
                    out += "ا"
                    i += 2
                    continue
                if pair in ("ee", "ii"):
                    out += "ي"
                    i += 2
                    continue
                if pair in ("oo", "ou", "uu"):
                    out += "و"
                    i += 2
                    continue
            
            if ch == "2":
                if i == 0:
                    out += "أ"
                else:
                    next_ch = w[i+1] if i + 1 < len(w) else ""
                    if next_ch in ("e", "i"):
                        out += "ئ"
                    elif next_ch in ("o", "u"):
                        out += "ؤ"
                    else:
                        out += "ء"
                i += 1
                continue
            
            if ch == "a":
                prev = w[i-1] if i > 0 else ""
                if i == 0 or prev not in "2356789":
                    out += "ا"
                i += 1
                continue
            
            if ch in ("e", "i", "o", "u"):
                if i == len(w) - 1:
                    if ch in ("e", "i"):
                        out += "ي"
                    elif ch in ("o", "u"):
                        out += "و"
                i += 1
                continue
            
            out += self.BASE_MAP.get(ch, ch)
            i += 1
        
        return out
    
    
    def convert_csv(self, input_file: str, output_file: str, 
                   arabizi_col: str = 'arabizi', output_col: str = 'arabic_converted'):
        
        print(f"\nConverting: {input_file}")
        print("-" * 70)
        
        rows = []
        with open(input_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames) if reader.fieldnames else []
            
            fieldnames = [f for f in fieldnames if f]
            
            if arabizi_col not in fieldnames:
                print(f"ERROR: Column '{arabizi_col}' not found!")
                print(f"Available: {fieldnames}")
                return
            
            total = 0
            for row in reader:
                cleaned_row = {k: v for k, v in row.items() if k}
                
                if arabizi_col in cleaned_row:
                    arabizi_text = cleaned_row[arabizi_col].strip()
                    if arabizi_text:
                        arabic = self.arabizi_to_arabic(arabizi_text)
                        cleaned_row[output_col] = arabic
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
        print("-" * 70)


if __name__ == "__main__":
    
    print("="*70)
    print("ARABIZI TO ARABIC CONVERTER")
    print("With Candidate Generation & Language Model Ranking")
    print("="*70)
    
    converter = ArabiziConverter(dialect="levantine", use_candidate_ranking=False)
    
    tests = [
        "kefo rubee saba7o",
        "kefo rubee sba7o",
        "shukran ktir",
        "3la ba3den ma3ak",
        "salam ya sadi2",
        "mar7aba keefak",
        "ma b7eb",
        "mab7ebak",
        "b7ebak",
        "ra7 rou7",
        "ba3raf",
        "baraf",
        "bta3raf",
        "bte3raf",
        "2emak",
        "ma3ak",
        "bya3raf",
        "bna3raf",
        "mna3raf",
        "3arab",
        "3aref",
        "3arif",
        "7aket",
        "3reft",
        "3raft",
        "ba7ki",
        "bta7ki",
        "bte7ki",
        "bya7ki",
        "bna7ki",
        "mna7ki",
        "ba3mel",
        "bta3mel",
        "alshams",
        "elbeit",
        "wa7ed",
        "tneen",
        "madrase",
        "madrasa",
        "yalla",
        "inshallah",
    ]
    
    print("\nBasic Mode (No Candidate Ranking):")
    print("-"*70)
    for t in tests:
        result = converter.arabizi_to_arabic(t)
        print(f"{t:<20} -> {result}")
    
    
    print("\n" + "="*70)
    print("CANDIDATE RANKING MODE")
    print("="*70)
    
    converter_advanced = ArabiziConverter(dialect="levantine", use_candidate_ranking=True)
    
    sample_arabic_texts = [
        "كيفو ربيع صباحو",
        "شكرا كتير",
        "على بعدين معاك",
        "سلام يا صديق",
        "مرحبا كيفك",
        "ما بحب",
        "ما بحبك",
        "بحبك",
        "راح روح",
    ]
    
    print("\nTraining language model on Arabic samples...")
    converter_advanced.train_language_models(sample_arabic_texts)
    
    print("\nTesting with candidate ranking:")
    print("-"*70)
    
    test_arabizi = ["ba7ki", "b7ebak", "keefak", "ma3ak", "inshallah"]
    
    for arabizi in test_arabizi:
        candidates = converter_advanced.generate_word_candidates(arabizi)
        best = converter_advanced.arabizi_to_arabic(arabizi, return_all_candidates=True)
        
        print(f"\nArabizi: {arabizi}")
        print(f"Candidates: {candidates[:3]}")
        print(f"Best: {best}")