import pandas as pd

# Dataset'i oku
df = pd.read_csv("C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Updated.csv")

#ID sıralama

df["ID"] = range(1, len(df) + 1)

#Gender

df["Gender"] = df["Gender"].map({"M": 0, "F": 1})

#RACE

df["Race"] = df["Race"].map({"BLACK": 0, "WHITE": 1})

#AGE

age_mapping = {
    "18-22": 1,
    "23-27": 2,
    "28-32": 3,
    "33-37": 4,
    "38-42": 5,
    "43-47": 6,
    "48 or older": 7
}

df["Age_at_Release"] = df["Age_at_Release"].map(age_mapping)

#LEVEL

level_mapping = {
    "Standard": 1,
    "Specialized": 2,
    "High": 3
}

df["Supervision_Level_First"] = df["Supervision_Level_First"].map(level_mapping)

#EDUCATİON

education_mapping = {
    "Less than HS diploma": 1,
    "High School Diploma": 2,
    "At least some college": 3
}

df["Education_Level"] = df["Education_Level"].map(education_mapping)

#DEPENDENTS

dependents_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3 or more": 3
}

df["Dependents"] = df["Dependents"].map(dependents_mapping)

#PRİSON_OFFENSE

df['Prison_Offense'] = df['Prison_Offense'].replace({
    'Property': 1,
    'Violent/Non-Sex': 2,
    'Drug': 3,
    'Other': 4,
    'Violent/Sex': 5
})

#PRİSON_YEAR

df['Prison_Years'] = df['Prison_Years'].replace({
    'Less than 1 year': 1,
    '1-2 years': 2,
    'Greater than 2 to 3 years': 3,
    'More than 3 years': 4
})

#ARRESTLER

felony_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10 or more": 10,
}

df["Prior_Arrest_Episodes_Felony"] = df["Prior_Arrest_Episodes_Felony"].map(felony_mapping)


misd_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6 or more": 6
}

df["Prior_Arrest_Episodes_Misd"] = df["Prior_Arrest_Episodes_Misd"].map(misd_mapping)

violent_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3 or more": 3
}

df["Prior_Arrest_Episodes_Violent"] = df["Prior_Arrest_Episodes_Violent"].map(violent_mapping)

property_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5 or more": 5
}

df["Prior_Arrest_Episodes_Property"] = df["Prior_Arrest_Episodes_Property"].map(property_mapping)

drug_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5 or more": 5
}

df["Prior_Arrest_Episodes_Drug"] = df["Prior_Arrest_Episodes_Drug"].map(drug_mapping)

Charges_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5 or more": 5
}

df["Prior_Arrest_Episodes_PPViolationCharges"] = df["Prior_Arrest_Episodes_PPViolationCharges"].map(Charges_mapping)

#MAHKUMİYET

Felony_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3 or more": 3
}

df["Prior_Conviction_Episodes_Felony"] = df["Prior_Conviction_Episodes_Felony"].map(Felony_mapping)

misd_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4 or more": 4
}

df["Prior_Conviction_Episodes_Misd"] = df["Prior_Conviction_Episodes_Misd"].map(misd_mapping)

prop_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3 or more": 3
}

df["Prior_Conviction_Episodes_Prop"] = df["Prior_Conviction_Episodes_Prop"].map(prop_mapping)

Drug_mapping = {
    "0": 0,
    "1": 1,
    "2 or more": 2
}

df["Prior_Conviction_Episodes_Drug"] = df["Prior_Conviction_Episodes_Drug"].map(Drug_mapping)

#DELİNQUENCY_REPORTS

df['Delinquency_Reports'] = df['Delinquency_Reports'].replace("4 or more", 4)

#PROGRAM_ATTENDANCES

df['Program_Attendances'] = df['Program_Attendances'].replace("10 or more", 10)

#PROGRAM_UNEXCUSED_ABSENCES

df['Program_UnexcusedAbsences'] = df['Program_UnexcusedAbsences'].replace("3 or more", 3)

#RESİDENCE_CHANGES

df['Residence_Changes'] = df['Residence_Changes'].replace("3 or more", 3)

#AGE_AT_ENTRY

age_at_mapping = {
    "14-28":1,
    "16-21":1,
    "15-20":1,
    "17-22":1,
    "19-23":1,
    "22-27":2,
    "21-26":2,
    "24-28":2,
    "20-25":2,
    "25-30":2,
    "29-33":3,
    "31-36":3,
    "32-37":3,
    "27-32":3,
    "26-31":3,
    "30-35":3,
    "34-38":3,
    "44 or older":4,
    "36-41":4,
    "37-42":4,
    "39-43":4,
    "41-46":4,
    "42-47":4,
    "40-45":4,
    "35-40":4,
    "45 or older":5,
    "46 or older":5,
    "47 or older":5

}

df["Age_at_Entry"] = df["Age_at_Entry"].map(age_at_mapping)

#DEPENDENCE

depend_mapping = {
    "Low": 1,
    "Medium": 2,
    "High": 3
}

df["Level_of_Dependence"] = df["Level_of_Dependence"].map(depend_mapping)

# Sadece bool (True/False) tipindeki sütunları seç ve 0/1'e çevir
bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)



# Güncellenmiş veri setini aynı dosya üzerine kaydet (kalıcı hale gelir)
df.to_csv("C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Encod_Update.csv", index=False)

