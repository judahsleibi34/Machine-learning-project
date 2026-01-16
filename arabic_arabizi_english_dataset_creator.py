import pandas as pd 
from data_normalization_generalPurpose import preprocess_arabic_dataset

# English: 
english_1 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\train_english.csv")
english_1 = english_1.drop(['identity_hate', 'toxic', 'severe_toxic', 'obscene', 'obscene', 'id', 'threat', 'insult'], axis=1)
english_1 = english_1.rename({"comment_text": "text"}, axis=1)

print(english_1.head(5))
print("==" * 60)
print(english_1.info())

print("==" * 60)

english_2 = pd.read_csv(
    r"D:\Master\Machine learning\Project\dataset\english_dataset.csv",
    encoding='utf-8-sig', engine='python', on_bad_lines='skip')
    
english_2 = english_2.drop(['label', 'is_english'], axis=1)

print(english_2.head(5))
print("==" * 60)
print(english_2.info())

print("==" * 60)

english = pd.concat([english_1, english_2], ignore_index=True)
english["is_arabic"]  = 0
english["is_english"] = 1
english["is_arabizi"] = 0

english.to_csv("english_dataset.csv", index=False)

print("English dataset is concated and ready to be used!")
print("==" * 60)

# Arabic 
arabic_1 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\train_arabic.csv")
arabic_1 = arabic_1.drop(['Class'], axis=1)
arabic_1 = arabic_1.rename({"Tweet": "text"}, axis=1)
print(arabic_1.head(5))
print("==" * 60)
print(arabic_1.info())

print("==" * 60)

arabic_2 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\arabic_dataset_2000_unique.csv")
arabic_2 = arabic_2.drop(['label','is_english'], axis=1)
print(arabic_2.head(5))
print("==" * 60)
print(arabic_2.info())

print("==" * 60)

arabic_3 = pd.read_csv(r"D:\Master\Machine learning\Project\dataset\L-HSAB.txt",
    sep="\t", encoding="utf-8", engine="python"
)

arabic_3 = arabic_3.drop(['Class'], axis=1)
arabic_3 = arabic_3.rename({"Tweet": "text"}, axis=1)
print(arabic_3.head(5))
print("==" * 60)
print(arabic_3.info())

print("==" * 60)

arabic_4 = pd.read_csv("Arabic Toxic 2023.csv")
arabic_4 = arabic_4.drop(['class1'], axis=1)

print(arabic_4.head(5))
print("==" * 60)
print(arabic_4.info())
print("==" * 60)

print("==" * 60)

arabic_5 = pd.read_csv("arabizi_core.csv")
arabic_5 = arabic_5.drop(['Unnamed: 0'], axis=1)
arabic_5 = arabic_5.rename({"label": "text"}, axis=1)

print("Fifth dataset")
print(arabic_5.head(5))
print("==" * 60)
print(arabic_5.info())
print("==" * 60)

print("Len: " +str(len(arabic_1)))
print("Len: " +str(len(arabic_2)))
print("Len: " +str(len(arabic_3)))
print("Len: " +str(len(arabic_4)))
print("Len: " +str(len(arabic_5)))


arabic = pd.concat([arabic_1, arabic_2, arabic_3, arabic_4, arabic_5], ignore_index=True)

print("Normalziating the dataset")
arabic.to_csv("arabic_dataset.csv", index=False)
result_df = preprocess_arabic_dataset(
        input_csv='arabic_dataset.csv',
        output_csv='arabic_dataset_normalized.csv',
        min_text_length=3
    )

arabic_norm = pd.read_csv("arabic_dataset_normalized.csv")

arabic_norm["is_arabic"]  = 1
arabic_norm["is_english"] = 0
arabic_norm["is_arabizi"] = 0

arabic_norm.to_csv("arabic_dataset.csv", index=False)

print("Size of the dataset: " +str((arabic_norm.size)))

print("Arabic dataset is concated and ready to be used!")
print("==" * 60)

# Arabizi
arabizi_1 = pd.read_csv("D:\Master\Machine learning\Project\dataset\\Arabizi-Dailect-Train.csv")
arabizi_1 = arabizi_1.drop(['label'], axis=1)
arabizi_1 = arabizi_1.rename({"Tweet": "text"}, axis=1)
print(arabizi_1.head(1))
print("==" * 60)
print(arabizi_1.info())

arabizi_2 = pd.read_csv("arabizi_converted_output.csv")
arabizi_2 = arabizi_2.drop(columns=['label', 'Unnamed: 0'], axis=1)
arabizi_2 = arabizi_2.rename({"arabizi_converted": "text"}, axis=1)
print(arabizi_2.head(1))
print("==" * 60)
print(arabizi_2.info())

arabizi = pd.concat([arabizi_1, arabizi_2], ignore_index=True)
arabizi["is_arabic"]  = 0
arabizi["is_english"] = 0
arabizi["is_arabizi"] = 1
arabizi.to_csv("arabizi_dataset.csv", index=False)

print("Arabizi dataset is concated and ready to be used!")
print("==" * 60)

print("Length of the Arabic dataset: " +str(len(arabic_norm)))
print("Length of the English dataset: " +str(len(english)))
print("Length of the Arabizi dataset: " +str(len(arabizi)))

print("==" * 60)

print("Nan values count -Arabic: " +str(arabic_norm.isna().sum()))
print("Nan values count -English: " +str(english.isna().sum()))
print("Nan values count -Arabizi: " +str(arabizi.isna().sum()))

print("==" * 60)

print("Duplicates values count -Arabic: " +str(arabic_norm.duplicated().sum()))
print("Duplicates values count -English: " +str(english.duplicated().sum()))
print("Duplicates values count -Arabizi: " +str(arabizi.duplicated().sum()))

print("==" * 60)

combined_dataset = pd.concat([arabic_norm, english, arabizi], ignore_index=True)
print("==" * 60)
print("Combined dataset created")

combined_dataset = combined_dataset.sample(frac=1, random_state=42).reset_index(drop=True)
combined_dataset = combined_dataset.drop_duplicates()

print("==" * 60)
print("All duplicates are droped: ")
print("==" * 60)

print(combined_dataset.head(10))
print("Size of the dataset: " +str((combined_dataset.size)))
print("==" * 60)

print(combined_dataset.info())

print("==" * 60)
combined_dataset.to_csv("combined_dataset.csv")
print("Dataset saved..")