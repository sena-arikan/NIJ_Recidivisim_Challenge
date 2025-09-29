import pandas as pd
# Dataset'i oku
df = pd.read_csv("C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Updated.csv")

print(df["Supervision_Level_First"].isna().sum())

risk_distribution = (
    df.groupby(["Supervision_Level_First", "Supervision_Risk_Score_First"])
      .size()
      .reset_index(name="Adet")
      .sort_values(["Supervision_Level_First", "Supervision_Risk_Score_First"])
)

print(risk_distribution)

# Cinsiyet - Level dağılımı (adet)
counts = pd.crosstab(df["Gender"], df["Supervision_Level_First"])
print("Adet tablosu:\n", counts)

# Oran tablosu (satır bazında yüzde)
ratios = pd.crosstab(df["Gender"], df["Supervision_Level_First"], normalize="index") * 100
print("\nOran tablosu (%):\n", ratios.round(2))


# 3. Çete üyeliği ile seviye arasındaki adet tablosu
adet_tablosu = pd.crosstab(df["Gang_Affiliated"], df["Supervision_Level_First"])

# 4. Oran tablosu (satır bazında %)
oran_tablosu = pd.crosstab(df["Gang_Affiliated"], df["Supervision_Level_First"], normalize="index") * 100

# 5. Çıktıları yazdır
print("Çete Üyeliği - Seviye Adet Tablosu:\n")
print(adet_tablosu)

print("\nÇete Üyeliği - Seviye Oran Tablosu (%):\n")
print(oran_tablosu.round(2))

result = df.groupby(["Supervision_Level_First", "Recidivism_Within_3years"]).size().reset_index(name="Count")

print(result)

# Gruplama: Level + Offense
result = df.groupby(["Supervision_Level_First", "Prison_Offense"]).size().unstack(fill_value=0)

# Tabloyu göster
print(result)


df.loc[
    (df["Supervision_Risk_Score_First"].isin([6, 7, 8])),
    "Supervision_Level_First"
] = "High"

df.loc[
    (df["Supervision_Risk_Score_First"].isin([9,10])),
    "Supervision_Level_First"
] = "Specialized"

df.loc[
    (df["Supervision_Risk_Score_First"].isin([1,2,3,4,5])),
    "Supervision_Level_First"
] = "Standard"


print(df["Supervision_Level_First"].isna().sum())


# True / False dağılımlarını risk skoruna göre say
distribution = df.groupby(["Supervision_Risk_Score_First", "Recidivism_Within_3years"]).size().unstack(fill_value=0)

print(distribution)

# Risk skorunu çete üyeliğine göre gruplandır
gang_risk = df.groupby(["Supervision_Risk_Score_First","Gang_Affiliated"]).size().unstack(fill_value=0)

print(gang_risk)



# 1. Çete üyesi ve risk skoru olanların ortalamasını al
mean_score = df.loc[
    (df["Gang_Affiliated"] == True) & (df["Supervision_Risk_Score_First"] > 6),
    "Supervision_Risk_Score_First"
].mean()

# 2. Ortalamayı en yakın tam sayıya yuvarla
mean_score_rounded = round(mean_score)

print("Yuvarlanmış Ortalama Risk Skoru:", mean_score_rounded)

# 3. Çete üyesi ve risk skoru NaN olan yerlere bu yuvarlanmış değeri yaz
df.loc[
    (df["Gang_Affiliated"] == True) & (df["Supervision_Risk_Score_First"].isna()),
    "Supervision_Risk_Score_First"
] = float(mean_score_rounded)   # 3.0, 4.0 gibi görünmesi için float'a çevirdik



# 1. Çete üyesi değil ve risk skoru < 6 olanların ortalamasını al
mean_score = df.loc[
    (df["Gang_Affiliated"] == False) & (df["Supervision_Risk_Score_First"] < 7),
    "Supervision_Risk_Score_First"
].mean()

# 2. Ortalamayı en yakın tam sayıya yuvarla
mean_score_rounded = round(mean_score)

print("Yuvarlanmış Ortalama Risk Skoru:", mean_score_rounded)

# 3. Çete üyesi değil ve risk skoru NaN olan yerlere bu yuvarlanmış değeri yaz
df.loc[
    (df["Gang_Affiliated"] == False) & (df["Supervision_Risk_Score_First"].isna()),
    "Supervision_Risk_Score_First"
] = float(mean_score_rounded)   # 3.0, 4.0 gibi görünmesi için float'a çevirdik

print(df["Supervision_Risk_Score_First"].isna().sum())

print(df["Supervision_Level_First"].isna().sum())

print(df["Age_at_Entry"].value_counts())
