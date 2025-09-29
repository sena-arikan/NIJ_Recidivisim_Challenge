import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# Dataseti oku
df = pd.read_csv(r"C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Encod_Update.csv")

# Hedef değişken
target_column = "Recidivism_Within_3years"

# Kullanılmayan sütunları çıkar
drop_columns = ["ID", "Training_Sample", target_column]

# X ve y ayır
X = df.drop(columns=drop_columns)
y = df[target_column]

# Eksik değerleri doldur
X = X.fillna(0)

# Kategorik değişkenleri sayısallaştır
X = pd.get_dummies(X)

# Eğitim ve test seti
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Modelleri tanımla
models = {
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "LightGBM": lgb.LGBMClassifier(random_state=42),
    "CatBoost": CatBoostClassifier(verbose=0, random_state=42)
}

# Performansları saklamak için liste
results = []

# Modelleri eğit ve değerlendir
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred)
    })

# DataFrame oluştur
results_df = pd.DataFrame(results)

# Grafiği çiz
plt.figure(figsize=(10,6))
results_df_melt = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
sns.barplot(x="Model", y="Score", hue="Metric", data=results_df_melt)
plt.title("Modellerin Performans Karşılaştırması")
plt.ylim(0, 1)
plt.ylabel("Skor")
plt.show()
