import pandas as pd
from pathlib import Path

RAW_PATH = Path("translated_combined_dataset.csv")
CLEANED_PATH = Path("translated_arabic_arabizi_dataset.csv")
OUTPUT_PATH = Path("translated_arabic_arabizi_dataset.csv")  

EXPECTED_RAW_COLS = [
    "Unnamed: 0",
    "text",
    "is_arabic",
    "is_english",
    "is_arabizi",
    "arabic_new",
    "arabizi_new",
]

CLEANED_COLS = [
    "Unnamed: 0",
    "text",
    "arabic_new",
    "arabizi_new",
]

def load_csv_safe(path: Path, what: str) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[WARN] {what} file not found: {path}")
        return None
    print(f"[INFO] Loading {what} from: {path}")
    df = pd.read_csv(path)
    print(f"[INFO] {what} shape: {df.shape}")
    print(f"[INFO] {what} columns: {list(df.columns)}")
    print("-" * 60)
    return df


def main():
    print("=" * 60)
    print("   FIX / VERIFY PROCESSED DATASETS")
    print("=" * 60)

    raw_df = load_csv_safe(RAW_PATH, "RAW dataset (with flags)")
    cleaned_df = load_csv_safe(CLEANED_PATH, "EXISTING CLEANED dataset (no flags)")

    if raw_df is None:
        print("[ERROR] RAW dataset is missing. Cannot proceed.")
        return

    print("[STEP] Checking RAW dataset columns...")
    missing_raw_cols = [c for c in EXPECTED_RAW_COLS if c not in raw_df.columns]
    extra_raw_cols = [c for c in raw_df.columns if c not in EXPECTED_RAW_COLS]

    if missing_raw_cols:
        print(f"[WARN] RAW dataset is missing expected columns: {missing_raw_cols}")
    else:
        print("[OK] RAW dataset has all expected columns.")

    if extra_raw_cols:
        print(f"[INFO] RAW dataset has extra columns: {extra_raw_cols}")
    print("-" * 60)

    print("[STEP] Building a NEW cleaned dataset from RAW...")
    for col in CLEANED_COLS:
        if col not in raw_df.columns:
            raise ValueError(f"[ERROR] RAW dataset is missing required column: {col}")

    new_cleaned = raw_df[CLEANED_COLS].copy()
    print(f"[INFO] New cleaned shape: {new_cleaned.shape}")
    print("-" * 60)

    if cleaned_df is not None:
        print("[STEP] Comparing EXISTING CLEANED with NEW cleaned...")
        
        common_cols = [c for c in CLEANED_COLS if c in cleaned_df.columns]
        if not common_cols:
            print("[WARN] Existing cleaned file doesn't share expected columns. Skipping detailed comparison.")
        else:
            same_shape = (
                cleaned_df.shape[0] == new_cleaned.shape[0]
                and len(common_cols) == len(CLEANED_COLS)
            )

            if not same_shape:
                print("[WARN] Shape mismatch between existing and new cleaned datasets.")
                print(f"       Existing: {cleaned_df.shape}, New: {new_cleaned.shape}")
            
            else:
                diff_mask = (cleaned_df[common_cols] != new_cleaned[common_cols])
                any_diff = diff_mask.any().any()
                
                if not any_diff:
                    print("[OK] Existing cleaned file matches the NEW cleaned data (for common columns).")
                
                else:
                    diff_rows = diff_mask.any(axis=1).sum()
                    print(f"[WARN] Found {diff_rows} rows with differences between existing and new cleaned datasets.")
        
        print("-" * 60)
        
    else:
        print("[INFO] No existing cleaned file found. Only creating a new one.")
        print("-" * 60)

    print(f"[STEP] Saving canonical cleaned dataset to: {OUTPUT_PATH}")
    new_cleaned.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print("[DONE] Saved fixed/standardized cleaned dataset.")
    print("=" * 60)
    print("Suggested next step:")
    print(f"  - Use {OUTPUT_PATH.name} as your main 'cleaned' dataset going forward.")
    print("=" * 60)

if __name__ == "__main__":
    main()
