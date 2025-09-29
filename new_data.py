import pandas as pd
import numpy as np


# Dataset'i oku
df = pd.read_csv("C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset.csv")


#****uyuşturucuları topla****


# 43-46. sütun indexleri: 42, 43, 44, 45
drug_cols = [42, 43, 44, 45,]
drug_col_names = df.columns[drug_cols]

# Her bir sütuna ayrı ayrı map uygula
for col in drug_col_names:
    df[col] = df[col].map(lambda x: 1 if x > 0 else 0)

# Yeni sütun: toplam kullanılan uyuşturucu sayısı
num_drugs_used = df[drug_col_names].sum(axis=1)
# Yeni sütunu eski 43. sütunun yerine ekle
df.insert(42, "Num_Drugs_Used", num_drugs_used)


#******mahkumiyetleri topla******


sucturlerii = [
    'Prior_Conviction_Episodes_Felony',
    'Prior_Conviction_Episodes_Misd',
    'Prior_Conviction_Episodes_Viol',
    'Prior_Conviction_Episodes_Prop',
    'Prior_Conviction_Episodes_Drug',
    'Prior_Conviction_Episodes_PPViolationCharges',
    'Prior_Conviction_Episodes_DomesticViolenceCharges',
    'Prior_Conviction_Episodes_GunCharges',
]

# Kaç farklı türden suçtan işlem görmüş (0 olmayan sütunları say)
df['Num_Distinct_Conviction_Crime_Types'] = df[sucturlerii].apply(
    lambda row: sum((x != 0) and pd.notna(x) for x in row),
    axis=1
)
# Yeni sütunu 12. indexe taşı
new_col = 'Num_Distinct_Conviction_Crime_Types'
target_index = 21
cols = df.columns.tolist()
cols.insert(target_index, cols.pop(cols.index(new_col)))
df = df[cols]


#*****gözaltıları topla*****


# 8 sabıka türünü içeren sütun listesi
sucturleri = [
    'Prior_Arrest_Episodes_Felony',
    'Prior_Arrest_Episodes_Misd',
    'Prior_Arrest_Episodes_Violent',
    'Prior_Arrest_Episodes_Drug',
    'Prior_Arrest_Episodes_PPViolationCharges',
    'Prior_Arrest_Episodes_DVCharges',
    'Prior_Arrest_Episodes_GunCharges',
    'Prior_Arrest_Episodes_Property',
]

# Kaç farklı türden suçtan işlem görmüş (0 olmayan sütunları say)
df['Num_Distinct_Arrest_Crime_Types'] = df[sucturleri].apply(
    lambda row: sum((x != 0) and pd.notna(x) for x in row),
    axis=1
)
# Yeni sütunu 12. indexe taşı
new_col = 'Num_Distinct_Arrest_Crime_Types'
target_index = 12
cols = df.columns.tolist()
cols.insert(target_index, cols.pop(cols.index(new_col)))
df = df[cols]


#*****silinecekler****


df.drop(columns=[
    'DrugTests_THC_Positive',
    'DrugTests_Cocaine_Positive',
    'DrugTests_Meth_Positive',
    'DrugTests_Other_Positive',
    'Recidivism_Arrest_Year1',
    'Recidivism_Arrest_Year2',
    'Recidivism_Arrest_Year3',

], inplace=True)


#*****jobs_per_year*****


mean_jobs = df[
    (df['Jobs_Per_Year'] >= 2) &
    (df['Jobs_Per_Year'] < 4) &
    (df['Recidivism_Within_3years'] == False)
]['Jobs_Per_Year'].mean()
mean_jobs_rounded = round(mean_jobs, 8)

df['Jobs_Per_Year'] = df['Jobs_Per_Year'].fillna(mean_jobs_rounded)


#******employed******


mean_employed_false = df[df["Recidivism_Within_3years"] == False]["Percent_Days_Employed"].mean()

df["Percent_Days_Employed"] = df["Percent_Days_Employed"].fillna(mean_employed_false).round(10)


#*****gang*****


df.loc[
    (df['Gang_Affiliated'].isna()) &
    (df['Supervision_Risk_Score_First'] < 5) &
    (df['Recidivism_Within_3years'] == False),
    'Gang_Affiliated'
] = False

df.loc[
    (df['Gang_Affiliated'].isna()) &
    (df['Recidivism_Within_3years'] == True),
    'Gang_Affiliated'
] = True

df.loc[
    (df['Gang_Affiliated'].isna()) &
    (df['Prison_Offense'].isin(['Drug', 'Other', 'Violent/Sex'])),
    'Gang_Affiliated'
] = False

df.loc[
    (df['Gang_Affiliated'].isna()) &
    (df['Delinquency_Reports'] == '0'),
    'Gang_Affiliated'
] = True


df.loc[
    df['Gang_Affiliated'].isna(),
    'Gang_Affiliated'
] = False

remaining_na = df[df['Gang_Affiliated'].isna()]

offense_counts = remaining_na['Prison_Offense'].value_counts(dropna=False)



#*****prison*****




# Şartları belirle ve eksik değerlere "Property" yaz
df.loc[
    df["Prison_Offense"].isna() &
    (df["Gender"] == "F") &
    (df["Gang_Affiliated"] == True),
    "Prison_Offense"
] = "Property"


# Ortak filtre: kadın, suç türü eksik, çete üyesi değil veya NaN, risk skoru 1-10 arası
mask = (
    (df["Gender"] == "F") &
    (df["Prison_Offense"].isna()) &
    ((df["Gang_Affiliated"] == False) | (df["Gang_Affiliated"].isna())) &
    (df["Supervision_Risk_Score_First"].between(1, 10))
)

# Risk skoru 1-2: Others
df.loc[mask & df["Supervision_Risk_Score_First"].isin([1, 2]), "Prison_Offense"] = "Other"

# Risk skoru 3-7: Drug
df.loc[mask & df["Supervision_Risk_Score_First"].between(3, 7), "Prison_Offense"] = "Drug"

# Risk skoru 8-10: Violent/Non-Sex
df.loc[mask & df["Supervision_Risk_Score_First"].between(8, 10), "Prison_Offense"] = "Violent/Non-Sex"

mask = (
    df['Gender'] == 'M') & \
    (df['Recidivism_Within_3years'] == True) & \
    (df['Gang_Affiliated'] == True) & \
    (df['Prison_Offense'].isna())


random_offenses = np.random.choice(['Property', 'Violent/Non-Sex'], size=mask.sum())


df.loc[mask, 'Prison_Offense'] = random_offenses



mask = (
    (df["Gender"] == "M") &
    (df["Gang_Affiliated"] == False) &
    (df["Prison_Offense"].isna())
)


df.loc[mask & df["Supervision_Risk_Score_First"].isin([1, 2, 3]), "Prison_Offense"] = "Violent/Sex"


df.loc[mask & df["Supervision_Risk_Score_First"].isin([7, 8, 9, 10]), "Prison_Offense"] = "Property"

df.loc[mask & df["Supervision_Risk_Score_First"].isin([5]), "Prison_Offense"] = "Drug"

df.loc[mask & df["Supervision_Risk_Score_First"].isin([6]), "Prison_Offense"] = "Violent/Non-Sex"

df.loc[mask & df["Supervision_Risk_Score_First"].isin([4]), "Prison_Offense"] = "Violent/Sex"


mask = (
    (df["Gender"] == "M") &
    (df["Gang_Affiliated"] == True) &
    (df["Recidivism_Within_3years"] == False) &
    (df["Prison_Offense"].isna())
)


df.loc[mask & (df["Supervision_Risk_Score_First"].isin([9, 10])), "Prison_Offense"] = "Other"
df.loc[mask & (df["Supervision_Risk_Score_First"] == 8), "Prison_Offense"] = "Property"
df.loc[mask & (df["Supervision_Risk_Score_First"] == 7), "Prison_Offense"] = "Violent/Non-Sex"
df.loc[mask & (df["Supervision_Risk_Score_First"] == 5), "Prison_Offense"] = "Violent/Sex"
df.loc[mask & (~df["Supervision_Risk_Score_First"].isin([5, 7, 8, 9, 10])), "Prison_Offense"] = "Drug"

df.loc[df["Prison_Offense"].isna(), "Prison_Offense"] = "Property"



#********risk_score******



# 1. Çete üyesi değil ve risk skoru < 6 olanların ortalamasını al
mean_score = df.loc[
    (df["Gang_Affiliated"] == True) & (df["Supervision_Risk_Score_First"] > 6),
    "Supervision_Risk_Score_First"
].mean()

# 2. Ortalamayı en yakın tam sayıya yuvarla
mean_score_rounded = round(mean_score)


# 3. Çete üyesi değil ve risk skoru NaN olan yerlere bu yuvarlanmış değeri yaz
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

# 3. Çete üyesi değil ve risk skoru NaN olan yerlere bu yuvarlanmış değeri yaz
df.loc[
    (df["Gang_Affiliated"] == False) & (df["Supervision_Risk_Score_First"].isna()),
    "Supervision_Risk_Score_First"
] = float(mean_score_rounded)   # 3.0, 4.0 gibi görünmesi için float'a çevirdik



#******level_first*****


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



#********drug*******



def outlier_thresholds(dataframe, col_name, q1=0.25, q3=0.75):
    quartile1 = dataframe[col_name].quantile(q1)
    quartile3 = dataframe[col_name].quantile(q3)
    interquartile_range = quartile3 - quartile1
    up_limit = quartile3 + 1.5 * interquartile_range
    low_limit = quartile1 - 1.5 * interquartile_range
    return low_limit, up_limit

# 1. Outlier eşikleri hesapla
low_limit, up_limit = outlier_thresholds(df, "Avg_Days_per_DrugTest")

# 2. Winsorizing (uç değerleri sınırla)
df["Avg_Days_per_DrugTest"] = df["Avg_Days_per_DrugTest"].clip(lower=low_limit, upper=up_limit)

# 3. Eksik değerleri doldurma (medyan)
median_value = df["Avg_Days_per_DrugTest"].median()
formatted_median = float(str(median_value)[:10])
df["Avg_Days_per_DrugTest"] = df["Avg_Days_per_DrugTest"].fillna(formatted_median)



#********çevre_risk*******



puma_risk_mapping = {
    14 : 1.0,
    13 : 2.0,
    23 : 3.0,
    10 : 4.0,
    9  : 5.0,
    21 : 6.0,
    15 : 7.0,
    1  : 8.0,
    24 : 9.0,
    22 : 10.0,
    25 : 11.0,
    18 : 12.0,
    16 : 13.0,
    11 : 14.0,
    2  : 15.0,
    12 : 16.0,
    19 : 17.0,
    6  : 18.0,
    5  : 19.0,
    7  : 20.0,
    20 : 21.0,
    3  : 22.0,
    4  : 23.0,
    8  : 24.0,
    17 : 25.0,
}

# 2. Yeni sütunu ekle
df["Neighborhood_Risk_Score"] = df["Residence_PUMA"].map(puma_risk_mapping)



#*******hapse_giriş_yaş******



import numpy as np


# 1. Age aralıklarını parse et
def parse_age(age_str):
    if pd.isna(age_str):
        return (np.nan, np.nan)
    if "or older" in age_str:
        num = int(age_str.split()[0])
        return (num, np.inf)  # 48 or more → (48, ∞)
    else:
        low, high = map(int, age_str.split('-'))
        return (low, high)


# 2. Prison years parse et
def parse_prison(prison_str):
    if pd.isna(prison_str):
        return (np.nan, np.nan)
    if "Less than" in prison_str:
        num = int(prison_str.split()[2])
        return (0, num)  # less than 1 → (0,1)
    elif "More than" in prison_str:
        num = int(prison_str.split()[2])
        return (num + 1, np.inf)  # more than 3 → (4,∞)
    elif "Greater than" in prison_str:
        # "greater than 2 to 3 years" → aslında 2-3 arası
        return (2, 3)
    else:
        nums = [int(x) for x in prison_str.split()[0].split('-')]
        return (nums[0], nums[1])


# 3. Hapse giriş yaşı hesapla
def calc_entry_age(row):
    rel_min, rel_max = parse_age(row["Age_at_Release"])
    pris_min, pris_max = parse_prison(row["Prison_Years"])

    if np.isnan(rel_min) or np.isnan(pris_min):
        return np.nan

    entry_min = rel_min - pris_max if pris_max != np.inf else rel_min - pris_min
    entry_max = rel_max - pris_min

    # Negatif yaş çıkarsa 0'a sabitle
    entry_min = max(0, entry_min)

    if entry_max == np.inf:
        return f"{int(entry_min)} or older"
    else:
        return f"{int(entry_min)}-{int(entry_max)}"


# Yeni sütun datasetine ekleniyor
df["Age_at_Entry"] = df.apply(calc_entry_age, axis=1)



#*******bağımlılık_derecesi********



# ---- Num_Drugs_Used bağımlılık seviyeleri ----
def map_num_drugs(val):
    if val in [0]:
        return "Low"
    elif val in [1, 2]:
        return "Medium"
    elif val in [3, 4]:
        return "High"
    else:
        return np.nan

# ---- Avg_Days_per_DrugTest bağımlılık seviyeleri ----
def map_days_level(series):
    min_val, max_val = series.min(), series.max()
    bins = np.linspace(min_val, max_val, 4)  # 3 eşit parça
    labels = ["Low", "Medium", "High"]
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)

# ---- İki seviyeyi birleştirme kuralları ----
def combine_levels(x, y):
    if x == y:
        return x
    elif {"Low", "High"} == {x, y}:
        return "Medium"
    elif {"Low", "Medium"} == {x, y}:
        return "Medium"
    elif {"Medium", "High"} == {x, y}:
        return "High"
    elif {"Low", "Low"} == {x, y}:
        return "Low"
    elif {"Medium", "Medium"} == {x, y}:
        return "Medium"
    elif {"High", "High"} == {x, y}:
        return "High"
    else:
        return np.nan

# ---- Ana hesaplama (sadece level_of_dependence bırakır) ----
def calculate_dependence(df):
    temp_drug_level = df["Num_Drugs_Used"].apply(map_num_drugs)
    temp_days_level = map_days_level(df["Avg_Days_per_DrugTest"])
    df["Level_of_Dependence"] = [
        combine_levels(d, t) for d, t in zip(temp_drug_level, temp_days_level)
    ]
    return df

df = calculate_dependence(df)

# Dosyayı kaydet
df.to_csv("C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Updated.csv", index=False)
