import pandas as pd 

dataframe = pd.read_excel(r"D:\Master\Machine learning\Project\dataset\\arabizi_core_dataset.xlsx")

dataframe = dataframe.drop(columns=['Year', 'Source'])
dataframe = dataframe.rename(columns={'Text':'label'})
dataframe = dataframe[dataframe['label'].str.contains(r'[\u0600-\u06FF]', regex=True)]

print(dataframe.head(10))
print("==" * 60)

print(dataframe.info())
print("==" * 60)

print("Nan values count: " +str(dataframe.isna().sum()))
print("Duplicates values count: " +str(dataframe.isna().sum()))
print("==" * 60)

dataframe.to_csv("arabizi_core.csv")
print("Dataset saved sucsessulty")