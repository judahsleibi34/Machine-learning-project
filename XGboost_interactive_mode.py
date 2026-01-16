import xgboost as xgb
import pickle
from scipy.sparse import hstack
from datetime import datetime
import os
import re
import numpy as np
from arabizi_converter import ArabiziConverter
from deep_translator import GoogleTranslator

class LanguageDetectorCLI:
    def __init__(self):
        print("="*70)
        print("LANGUAGE DETECTOR: Arabic - English - Arabizi")
        print("="*70)
        print("\nLoading model and vectorizers...")

        self.load_models()
        self.language_map = {0: 'Arabic', 1: 'English', 2: 'Arabizi'}
        self.converter = ArabiziConverter()
        self.history = []

        print("Model loaded successfully!\n")
    
    def load_models(self):
        try:
            self.model = xgb.Booster()
            self.model.load_model('fine_tunned_models/optimized_language_classifier.json')

            with open('fine_tunned_models/optimized_word_vectorizer.pkl', 'rb') as f:
                self.word_vectorizer = pickle.load(f)

            with open('fine_tunned_models/optimized_char_vectorizer.pkl', 'rb') as f:
                self.char_vectorizer = pickle.load(f)



        except Exception as e:
            print(f"Error loading model: {e}")
            exit(1)
    
    def predict_language(self, text):
        text_word = self.word_vectorizer.transform([text])
        text_char = self.char_vectorizer.transform([text])
        combined = hstack([text_word, text_char])
        dmat = xgb.DMatrix(combined)
        pred = self.model.predict(dmat)
        return self.language_map[int(np.argmax(pred[0]))]

    def predict_word_map(self, text):
        tokens = re.findall(r'\w+|\S', text)

        words = []
        indexes = []
        languages = []

        for idx, token in enumerate(tokens):
            clean_token = token.strip()
            if not clean_token:
                continue

            word_vec = self.word_vectorizer.transform([clean_token])
            char_vec = self.char_vectorizer.transform([clean_token])
            combined = hstack([word_vec, char_vec])

            if re.match(r'^[^\w]+$', clean_token):
                lang = "Other"
            else:
                dmat = xgb.DMatrix(combined)
                pred = self.model.predict(dmat)
                lang = self.language_map[int(np.argmax(pred[0]))]

            words.append(token)
            indexes.append(idx)
            languages.append(lang)

        return {
            "words": words,
            "indexes": indexes,
            "languages": languages
        }

    def translate(self, word):
        try:
            return GoogleTranslator(source='en', target='ar').translate(word)
        except:
            return word

    def process_word_flows(self, words, languages):
        main_list = []
        translator_list = []
        converter_list = []

        for word, lang in zip(words, languages):
            if lang == "Arabic":
                main_list.append(word)
            elif lang == "English":
                translator_list.append(word)
                main_list.append(self.translate(word))
            elif lang == "Arabizi":
                converter_list.append(word)
                main_list.append(self.converter.map_word(word))
            else:
                main_list.append(word)

        return {
            "main": main_list,
            "translator": translator_list,
            "converter": converter_list
        }

    def display_sentence_result(self, text, language):
        print("\n" + "─"*70)
        print(f"Text: {text}")
        print(f"Sentence Language: {language}")
        print(f"Time: {datetime.now().strftime('%H:%M:%S')}")
        print("─"*70 + "\n")

    def show_menu(self):
        print("Commands: 'q' to quit | 'clear' to clear screen | type any text\n")

    def clear_screen(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        print("="*70)
        print("🌍 LANGUAGE DETECTOR - Arabic / English / Arabizi")
        print("="*70 + "\n")

    def list_to_sentence(self, words):
        text = " ".join(words)
        text = re.sub(r"\s+([?.!,])", r"\1", text)
        return text
    
    def run(self):
        self.show_menu()

        while True:
            try:
                user_input = input("Enter text: ").strip()

                if not user_input:
                    print("Please type something.\n")
                    continue

                if user_input.lower() in ("q", "quit", "exit"):
                    print("\n Goodbye!\n")
                    break

                if user_input.lower() in ("clear", "cls"):
                    self.clear_screen()
                    self.show_menu()
                    continue

                language = self.predict_language(user_input)
                self.display_sentence_result(user_input, language)

                word_map = self.predict_word_map(user_input)
                words = word_map["words"]
                indexes = word_map["indexes"]
                languages = word_map["languages"]

                print("Word-by-word analysis:")
                for w, i, l in zip(words, indexes, languages):
                    print(f"{i:>2} | {w:<12} → {l}")

                flows = self.process_word_flows(words, languages)

                print("\n Processing Results:")
                print("→ Main List:      ", flows["main"])
                print("→ English List:", flows["translator"])
                print("→ Arabizi List: ", flows["converter"])

                # FIXED HERE
                print(self.list_to_sentence(flows["main"]))
                print()

            except KeyboardInterrupt:
                print("\n\n Goodbye!\n")
                break

            except Exception as e:
                print(f" Error: {e}\n")


def main():
    app = LanguageDetectorCLI()
    app.run()


if __name__ == "__main__":
    main()
