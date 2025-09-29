import pandas as pd
# Dataset'i oku
df = pd.read_csv("C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Updated.csv")

print(df["Residence_PUMA"].value_counts())


# Örnek: Residence_PUMA sütunu olan veri seti
# df = pd.read_csv("veri.csv")  # senin veri setin

# 1. PUMA kodlarına göre tehlike sıralaması (en az tehlikeli → en tehlikeli)
# Katsayı 1.0'dan başlıyor
puma_risk_mapping = {
    7 : 1.0,
    3 : 2.0,
    2 : 3.0,
    23: 4.0,
    15: 5.0,
    16: 6.0,
    25: 7.0,
    9 : 8.0,
    24: 9.0,
    8 : 10.0,
    11: 11.0,
    20: 12.0,
    6 : 13.0,
    4 : 14.0,
    21: 15.0,
    18: 16.0,
    17: 17.0,
    12: 18.0,
    13: 19.0,
    22: 20.0,
    5 : 21.0,
    1 : 22.0,
}

# 2. Yeni sütunu ekle
df["Neighborhood_Risk_Score"] = df["Residence_PUMA"].map(puma_risk_mapping)

# 3. Sonuç
print(df[["Residence_PUMA", "Neighborhood_Risk_Score"]].head())