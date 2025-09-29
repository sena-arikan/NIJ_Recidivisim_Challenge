import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Dataseti oku
df = pd.read_csv(r"C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Encod_Update.csv")

# Hedef değişken
target_column = "Recidivism_Within_3years"

# Kullanılmayan sütunları çıkar
drop_columns = ["ID", "Training_Sample", target_column]

# Bağımsız (X) ve bağımlı (y) değişkenleri ayır
X = df.drop(columns=drop_columns)
y = df[target_column]

# Eksik değerleri doldur (gerekirse)
X = X.fillna(0)

# Kategorik değişkenleri sayısallaştır
X = pd.get_dummies(X)

# Eğitim ve test setine ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Random Forest modelini tanımla
rf = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42)

# Modeli eğit
rf.fit(X_train, y_train)

# Tahmin yap
y_pred = rf.predict(X_test)

# Başarıyı ölç
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Feature importance (hangi değişkenler önemli?)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:\n", importances.head(10))

# Tüm feature’lar için grafiği oluştur
plt.figure(figsize=(12, len(importances)*0.25))  # yüksekliği feature sayısına göre ayarladık
sns.barplot(x=importances.values, y=importances.index, palette="viridis")
plt.title("Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.xlim(0, 0.3)  # burayı ekledik
plt.tight_layout()
plt.show()
