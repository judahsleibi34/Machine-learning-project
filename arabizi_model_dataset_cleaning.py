import pandas as pd
import re
import html
from arabic_converter import DynamicArabiziConverter

class DataCleaning:
    def __init__(self, dataset_path="translated_arabic_arabizi_dataset.csv"):
        self.dataset = dataset_path
        self.data_frame = None
        self.arabic_regex = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]')
        self.arabic_to_arabizi = DynamicArabiziConverter(
            dialect="egyptian",
            vowel_mode="smart",
            al_style="assimilated",
            use_numbers=True,
            learning_mode=False,
        )

    def load_data(self):
        print("=" * 60)
        print("Loading dataset...")
        self.data_frame = pd.read_csv(self.dataset)
        
        self.data_frame.columns = (
            self.data_frame.columns.str.strip().str.replace("'", "")
        )
        
        print(f"Initial shape: {self.data_frame.shape}")
        print(f"Columns: {list(self.data_frame.columns)}")
        print("=" * 60)
        return self

    def fill_missing_arabizi(self):
        print("Filling missing or empty arabizi_new from arabic_new...")
        
        if "arabic_new" not in self.data_frame.columns:
            print("Missing arabic_new column, skipping fill_missing_arabizi")
            print("=" * 60)
            
            return self
        
        if "arabizi_new" not in self.data_frame.columns:
            self.data_frame["arabizi_new"] = ""
            
        mask_missing = self.data_frame["arabizi_new"].isna() | (
            self.data_frame["arabizi_new"].astype(str).str.strip() == ""
        )
        
        mask_source_ok = self.data_frame["arabic_new"].notna() & (
            self.data_frame["arabic_new"].astype(str).str.strip() != ""
        )
        
        mask = mask_missing & mask_source_ok
        rows_to_fill = mask.sum()
        
        print(f"Rows to fill: {rows_to_fill}")
        
        if rows_to_fill > 0:
            arabic_source = self.data_frame.loc[mask, "arabic_new"].astype(str)
            self.data_frame.loc[mask, "arabizi_new"] = arabic_source.apply(
                self.arabic_to_arabizi.convert
            )
            
        print("arabizi_new filling completed")
        print("=" * 60)
        
        return self

    def remove_duplicates_and_nulls(self):
        print("Removing duplicates and null values...")
        initial_rows = len(self.data_frame)
        
        if "text" in self.data_frame.columns:
            print("Dropping column: text")
            self.data_frame.drop(columns=["text"], inplace=True)
        
        cols_to_drop = ["Unnamed: 0", "is_arabic", "is_english", "is_arabizi"]
        existing_cols = [col for col in cols_to_drop if col in self.data_frame.columns]
        
        if existing_cols:
            self.data_frame = self.data_frame.drop(columns=existing_cols)
            
        self.data_frame.dropna(inplace=True)
        text_columns = ["text", "arabic_new", "arabizi_new"]
        available_cols = [col for col in text_columns if col in self.data_frame.columns]
        
        if available_cols:
            self.data_frame.drop_duplicates(subset=available_cols, inplace=True)
        removed_rows = initial_rows - len(self.data_frame)
        
        print(f"Removed {removed_rows} rows")
        print(f"Current shape: {self.data_frame.shape}")
        print("=" * 60)
        return self

    def clean_text(self, text):
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        text = text.replace("\\n", " ").replace("\n", " ")
        text = text.replace("\\t", " ").replace("\t", " ")
        text = re.sub(r"^RT\s+@\w+:?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"http\S+|https\S+", "", text)
        text = re.sub(r"www\.\S+", "", text)
        text = re.sub(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "", text)
        text = re.sub(r"\S+@\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#\w+", "", text)
        text = html.unescape(text)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"ðŸ[^\s]{1,3}", "", text)
        text = text.replace("�", "")
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        
        return text

    def apply_text_cleaning(self):
        print("Applying comprehensive text cleaning...")
        text_columns = ["text", "arabic_new", "arabizi_new"]
        
        for col in text_columns:
            if col in self.data_frame.columns:
                print(f"  Cleaning column: {col}")
                self.data_frame[col] = self.data_frame[col].astype(str).apply(
                    self.clean_text
                )
                
        print("Text cleaning completed")
        print("=" * 60)
        return self

    def remove_empty_texts(self):
        print("Removing empty or whitespace-only entries...")
        initial_rows = len(self.data_frame)
        
        if "arabic_new" in self.data_frame.columns:
            self.data_frame = self.data_frame[
                (self.data_frame["arabic_new"].str.strip() != "")
                & (self.data_frame["arabic_new"].str.len() > 0)
            ]
            
        if "arabizi_new" in self.data_frame.columns:
            self.data_frame = self.data_frame[
                (self.data_frame["arabizi_new"].str.strip() != "")
                & (self.data_frame["arabizi_new"].str.len() > 0)
            ]
            
        removed_rows = initial_rows - len(self.data_frame)
        
        print(f"Removed {removed_rows} empty entries")
        print(f"Current shape: {self.data_frame.shape}")
        print("=" * 60)
        
        return self

    def remove_short_texts(self, min_length=5):
        print(f"Removing texts shorter than {min_length} characters...")
        initial_rows = len(self.data_frame)
        
        if "arabic_new" in self.data_frame.columns:
            self.data_frame = self.data_frame[
                self.data_frame["arabic_new"].str.len() >= min_length
            ]
            
        if "arabizi_new" in self.data_frame.columns:
            self.data_frame = self.data_frame[
                self.data_frame["arabizi_new"].str.len() >= min_length
            ]
            
        removed_rows = initial_rows - len(self.data_frame)
        print(f"Removed {removed_rows} short entries")
        print(f"Current shape: {self.data_frame.shape}")
        print("=" * 60)
        
        return self

    def remove_non_linguistic_content(self):
        print("Removing non-linguistic content...")
        initial_rows = len(self.data_frame)

        def is_valid_text(text, require_arabic=False):
            if pd.isna(text) or not isinstance(text, str) or len(text) < 3:
                return False
            
            alphanumeric_ratio = sum(
                c.isalnum() or c.isspace() for c in text
            ) / len(text)
            
            if alphanumeric_ratio <= 0.5:
                return False
            
            if require_arabic and not self.arabic_regex.search(text):
                return False
            
            return True

        mask = pd.Series(True, index=self.data_frame.index)
        if "arabic_new" in self.data_frame.columns:
            mask &= self.data_frame["arabic_new"].apply(
                lambda x: is_valid_text(x, True)
            )
            
        if "arabizi_new" in self.data_frame.columns:
            mask &= self.data_frame["arabizi_new"].apply(is_valid_text)
        self.data_frame = self.data_frame[mask]
        
        removed_rows = initial_rows - len(self.data_frame)
        
        print(f"Removed {removed_rows} non-linguistic entries")
        print(f"Current shape: {self.data_frame.shape}")
        print("=" * 60)
        
        return self

    def reset_index(self):
        self.data_frame.reset_index(drop=True, inplace=True)
        return self

    def display_sample(self, n=10):
        print("Sample of cleaned data:")
        print(self.data_frame.head(n))
        print("=" * 60)
        
        return self

    def save_cleaned_data(self, output_path="translated_arabic_arabizi_cleaned_dataset.csv"):
        print(f"Saving cleaned data to {output_path}...")
        self.data_frame.to_csv(output_path, index=False, encoding="utf-8")
        
        print(f"Final shape: {self.data_frame.shape}")
        print("Data saved successfully!")
        print("=" * 60)
        
        return self

    def get_statistics(self):
        print("Dataset Statistics:")
        print(f"Total rows: {len(self.data_frame)}")
        print(f"Total columns: {len(self.data_frame.columns)}")
        print("\nColumn info:")
        
        for col in self.data_frame.columns:
            print(f"  {col}: {self.data_frame[col].notna().sum()} non-null values")
            
        if "arabic_new" in self.data_frame.columns:
            print("\nSample text lengths (arabic_new):")
            print(f"  Min: {self.data_frame['arabic_new'].str.len().min()}")
            print(f"  Max: {self.data_frame['arabic_new'].str.len().max()}")
            print(f"  Mean: {self.data_frame['arabic_new'].str.len().mean():.2f}")
            
        print("=" * 60)
        return self

if __name__ == "__main__":
    cleaner = DataCleaning("translated_arabic_arabizi_dataset.csv")
    (
        cleaner.load_data()
        .fill_missing_arabizi()
        .remove_duplicates_and_nulls()
        .apply_text_cleaning()
        .remove_empty_texts()
        .remove_short_texts(min_length=5)
        .remove_non_linguistic_content()
        .reset_index()
        .display_sample(10)
        .get_statistics()
        .save_cleaned_data("translated_arabic_arabizi_cleaned_dataset.csv")
    )
