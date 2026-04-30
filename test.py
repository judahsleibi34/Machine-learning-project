import pandas as pd 

df = pd.read_csv("translated_full_dataset_FIXED.csv")
print(df.describe())
print(df.size)
print(df.info())

print("Arabic: ", df['is_arabic'].sum())
print("Arabizi: ", df['is_arabizi'].sum())
print("English: ", df['is_english'].sum())

print("arabizi_new: ", df['arabizi_new'].sum())
print("arabic_new: ", df['arabic_new'].sum())