import pandas as pd 
from data_normalization_generalPurpose import preprocess_arabic_dataset


def load_and_process_english():
    english_1 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\train_english.csv")
    english_1 = english_1.drop(['identity_hate', 'toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'id'], axis=1)
    english_1 = english_1.rename({"comment_text": "text"}, axis=1)

    english_2 = pd.read_csv(
        r"D:\Master\Machine learning\Project\dataset\english_dataset.csv",
        encoding='utf-8-sig', engine='python', on_bad_lines='skip')
    english_2 = english_2.drop(['label', 'is_english'], axis=1)

    english_3 = pd.read_csv(
        r"D:\Master\Machine learning\Project\dataset\words.txt",
        header=None, names=["text"], sep="\t", engine="python",
        encoding="utf-8-sig", on_bad_lines="skip")

    english_4 = pd.read_csv(
        r"D:\Master\Machine learning\Project\dataset\wikisent2.txt",
        header=None, names=["text"], sep="\t", engine="python",
        encoding="utf-8-sig", on_bad_lines="skip")

    english = pd.concat([english_1, english_2, english_3, english_4], ignore_index=True)
    english = english.dropna()
    english = english.drop_duplicates()
    english[["is_arabic", "is_english", "is_arabizi"]] = [0, 1, 0]
    
    print(f"English dataset loaded: {len(english):,} rows")
    return english


def load_and_process_arabic():
    arabic_1 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\train_arabic.csv")
    arabic_1 = arabic_1.drop(['Class'], axis=1).rename({"Tweet": "text"}, axis=1)

    arabic_2 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\arabic_dataset_2000_unique.csv")
    arabic_2 = arabic_2.drop(['label', 'is_english'], axis=1)

    arabic_3 = pd.read_csv(
        r"D:\Master\Machine learning\Project\dataset\L-HSAB.txt",
        sep="\t", encoding="utf-8", engine="python")
    arabic_3 = arabic_3.drop(['Class'], axis=1).rename({"Tweet": "text"}, axis=1)

    arabic_4 = pd.read_csv("Arabic Toxic 2023.csv")
    arabic_4 = arabic_4.drop(['class1'], axis=1)

    arabic_5 = pd.read_csv("arabizi_core.csv")
    arabic_5 = arabic_5.drop(['Unnamed: 0'], axis=1).rename({"label": "text"}, axis=1)

    arabic = pd.concat([arabic_1, arabic_2, arabic_3, arabic_4, arabic_5], ignore_index=True)
    
    print(f"\n{'='*80}\nARABIC TEXT PREPROCESSING\n{'='*80}")
    arabic.to_csv("arabic_dataset_temp.csv", index=False)
    arabic_norm = preprocess_arabic_dataset(
        input_csv='arabic_dataset_temp.csv',
        output_csv='arabic_dataset_normalized_temp.csv',
        min_text_length=3)
    
    arabic_norm = arabic_norm.dropna()
    arabic_norm = arabic_norm.drop_duplicates()
    arabic_norm[["is_arabic", "is_english", "is_arabizi"]] = [1, 0, 0]
    
    print(f"Arabic dataset processed: {len(arabic_norm):,} rows")
    return arabic_norm


def load_and_process_arabizi():
    arabizi_1 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\Arabizi-Dailect-Train.csv")
    arabizi_1 = arabizi_1.drop(['label'], axis=1).rename({"Tweet": "text"}, axis=1)

    arabizi_2 = pd.read_csv("arabizi_converted_output.csv")
    arabizi_2 = arabizi_2.drop(columns=['label', 'Unnamed: 0'], axis=1)
    arabizi_2 = arabizi_2.rename({"arabizi_converted": "text"}, axis=1)

    arabizi = pd.concat([arabizi_1, arabizi_2], ignore_index=True)
    arabizi = arabizi.dropna()
    arabizi = arabizi.drop_duplicates()
    arabizi[["is_arabic", "is_english", "is_arabizi"]] = [0, 0, 1]
    
    print(f"Arabizi dataset loaded: {len(arabizi):,} rows")
    return arabizi


print("="*80)
print("DATASET CREATION PIPELINE")
print("="*80)

english = load_and_process_english()
arabic = load_and_process_arabic()
arabizi = load_and_process_arabizi()

print(f"\n{'='*80}\nCOMBINING DATASETS\n{'='*80}")
combined_dataset = pd.concat([arabic, english, arabizi], ignore_index=True)
combined_dataset = combined_dataset.sample(frac=1, random_state=42).reset_index(drop=True)
combined_dataset = combined_dataset.drop_duplicates()

print(f"\n{'='*80}\nFINAL DATASET STATISTICS\n{'='*80}")
print(f"Total rows: {len(combined_dataset):,}")
print(f"Total size: {combined_dataset.size:,}")
print(f"Memory usage: {combined_dataset.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
print(f"\nLanguage distribution:")
print(f"  Arabic:  {combined_dataset['is_arabic'].sum():,}")
print(f"  English: {combined_dataset['is_english'].sum():,}")
print(f"  Arabizi: {combined_dataset['is_arabizi'].sum():,}")

print(f"\n{'='*80}\nSAMPLE ROWS\n{'='*80}")
print(combined_dataset.head(10))

combined_dataset.to_csv("combined_dataset.csv", index=False)
print(f"\n{'='*80}\nDataset saved to: combined_dataset.csv\n{'='*80}")