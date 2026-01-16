class ArabiziConverter:
    def __init__(self, dialect: str = "levantine"):

        self.dialect = dialect

        self.BASE_MAP = {
            "b": "ب",
            "t": "ت",
            "j": "ج",
            "d": "د",
            "r": "ر",
            "z": "ز",
            "s": "س",
            "f": "ف",
            "q": "ق",
            "k": "ك",
            "l": "ل",
            "m": "م",
            "n": "ن",
            "h": "ه",
            "w": "و",
            "y": "ي",
            "p": "ب",
            "c": "ك",

            "v": "ف",       
            "x": "إكس",     

            "2": "أ",       
            "3": "ع",
            "5": "خ",
            "6": "ط",
            "7": "ح",
            "8": "ق",
            "9": "ص",
        }

        if dialect == "egyptian":
            self.BASE_MAP["g"] = "ج"
        elif dialect == "gulf":
            self.BASE_MAP["g"] = "ق"
        else:  
            self.BASE_MAP["g"] = "ج"

     
        self.COMBO_MAP = {
  
            "sh": "ش",
            "ch": "تش",  
            "kh": "خ",
            "gh": "غ",
            "th": "ث",
            "dh": "ذ",
            "ph": "ف",
            "zh": "ژ",    
            "hi":"هاي",


            "3la": "على",
            "ma3": "مع",
            "3am": "عم",
            "ra7": "راح",
            "2ol": "قول",
            "2al": "قال",
            "5alas": "خلص",

            "ba7eb": "بحب",
            "bukra": "بكرة",
            "bokra": "بكرة",
            "yom": "يوم",
            "youm": "يوم",
            "ba3den": "بعدين",
            "mafi": "مافي",
            "shu": "شو",
            "fi": "في",

            "kef": "كيف",
            "keef": "كيف",
            "kif": "كيف",
            
            "shams": "شمس",
        }

        self.WORD_OVERRIDES = {
            
            "ana": "أنا",
            "ya": "يا",
            "ma": "ما",

            "ya3ni": "يعني",
            "ya3ne": "يعني",

            "salam": "سلام",
            "mar7aba": "مرحبا",

            "wa7ed": "واحد",
            "wa7id": "واحد",
            "tneen": "اتنين",
            "tnen": "اتنين",
            "tlat": "ثلاثة",
            "arba3a": "أربعة",
            "5amse": "خمسة",

            "ktir": "كتير",
            "kteer": "كتير",

            "shukran": "شكرا",
            "allah": "الله",
            "wallah": "والله",
            "inshallah": "إن شاء الله",
            "inshaallah": "إن شاء الله",
            "inchallah": "إن شاء الله",
            "yalla": "يلا",
            "mabrook": "مبروك",

    
            "kefo": "كيفو",
            "saba7o": "صباحو",
            "sba7o": "صباحو",
            "bishara": "بشارة",
            "sadi2": "صديق",
            "natoli": "ناتولي",

            "ba3den": "بعدين",
            "madrase": "مدرسة",
            "madrasa": "مدرسة",
        }

        
        self.MAX_COMBO_LEN = max(len(k) for k in self.COMBO_MAP.keys())

    def add_combo(self, pattern: str, result: str):
        """Add or override a combo at runtime (phoneme-level)."""
        pattern = pattern.lower()
        self.COMBO_MAP[pattern] = result
        self.MAX_COMBO_LEN = max(self.MAX_COMBO_LEN, len(pattern))

    def add_word_override(self, word: str, result: str):
        """Add or override a whole-word mapping at runtime."""
        word = word.lower()
        self.WORD_OVERRIDES[word] = result

    def arabizi_to_arabic(self, text: str) -> str:
        return " ".join(self.map_word(w) for w in text.split())

    def map_word(self, word: str) -> str:
        if not word:
            return ""

        orig = word
        w = word.lower()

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
        
        if (w.startswith("b")
            and len(w) > 1
            and w[1] not in ("a", "e", "i", "o", "u", "t", "y", "n")):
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
            if (w[0] == "b"
                and w[1] in vowels
                and w[2] in heavy
                and w[4] in vowels):
                c1 = w[3]
                c2 = w[5]
                return "b" + w[2] + c1 + c2

        if len(w) == 7:
            XY = w[:2]
            if (XY in ("bt", "by", "bn", "mn")
                and w[2] in vowels
                and w[3] in heavy
                and w[5] in vowels):
                c1 = w[4]
                c2 = w[6]
                return XY + w[3] + c1 + c2

        if len(w) == 5:
            if (w[0] in heavy
                and w[1] in vowels
                and w[3] in vowels):
                c1 = w[2]
                c2 = w[4]
                return w[0] + c1 + c2

        if len(w) == 5:
            if (w[0] in heavy
                and w[1] not in vowels
                and w[2] in vowels
                and w[3] not in vowels
                and w[4] == "t"):
                return w[0] + w[1] + w[3] + "t"

        if len(w) == 5:
            if (w[0] == "b"
                and w[1] in vowels
                and w[2] in heavy
                and w[4] in vowels):
                return "b" + w[2] + w[3] + w[4]

        if len(w) == 6:
            XY = w[:2]
            if (XY in ("bt", "by", "bn", "mn")
                and w[2] in vowels
                and w[3] in heavy
                and w[5] in vowels):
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

if __name__ == "__main__":
    converter = ArabiziConverter()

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

    for t in tests:
        print(t, "->", converter.arabizi_to_arabic(t))
