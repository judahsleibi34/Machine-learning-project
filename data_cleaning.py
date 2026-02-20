import pandas as pd 

df = pd.read_csv("translated_full_dataset_FIXED.csv")

print(df.columns)

df.drop(columns=["text","is_arabic","is_english","is_arabizi"], inplace=True)

print("=="*60)
print(df.columns)
print(df.info)
df.to_csv("translated_trimmed_dataset.csv")