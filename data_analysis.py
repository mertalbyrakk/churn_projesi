import pandas as pd

data = pd.read_csv("data/BankChurners.csv")

print("Satır ve sütun sayısı:")
print(data.shape)

print("\nSütun adları:")
print(data.columns.tolist())

print("\nİlk 5 kayıt:")
print(data.head())

print("\nVeri tipleri:")
print(data.dtypes)

print("\nBoş değer sayıları:")
print(data.isnull().sum())

print("\nTarget dağılımı:")
print(data["Attrition_Flag"].value_counts())

print("\nTarget yüzdeleri:")
print(data["Attrition_Flag"].value_counts(normalize=True) * 100)