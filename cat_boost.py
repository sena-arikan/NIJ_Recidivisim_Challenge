import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.metrics import classification_report
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


# Dataset'i oku
df = pd.read_csv("C:/Users/Sena/Desktop/Yarisma/dataset/NIJ_s_Recidivism_Challenge_Full_Dataset_Updated.csv")

# Hedef ve bağımsız değişkenleri ayır
X = df.drop(columns=["Recidivism_Within_3years", "ID", "Training_Sample"])
y = df["Recidivism_Within_3years"]

# Train-test ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def bool_to_str(df):
    df = df.copy()
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(str)
    return df

bool_transformer = FunctionTransformer(bool_to_str)

pipe = Pipeline([
    ("bool_to_str", bool_transformer),
    ("model", CatBoostClassifier(verbose=0, random_seed=42))
])


# Kategorik sütunlar
cat_features = X_train.select_dtypes(include=["object", "bool"]).columns.tolist()

cv_scores = cross_val_score(
    pipe.set_params(model__cat_features=cat_features),
    X_train, y_train, cv=3, scoring="accuracy"
)


print(f"Mean CV Accuracy (Base Model): {cv_scores.mean():.4f}")

# -------------------------------
# 2. Hızlı Hiperparametre Optimizasyonu (RandomizedSearch)
# -------------------------------
param_dist = {
    "model__depth": np.arange(4, 11),
    "model__learning_rate": np.linspace(0.01, 0.2, 5),
    "model__iterations": [200, 400, 600],
    "model__l2_leaf_reg": [1, 3, 5, 7, 9]
}


random_search = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=param_dist,
    n_iter=10,        # sadece 10 kombinasyon dene → hızlı
    scoring="accuracy",
    cv=3,
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)
print("\nEn iyi parametreler:", random_search.best_params_)
print("En iyi CV Skoru: {:.4f}".format(random_search.best_score_))

# -------------------------------
# 3. En iyi model ile final test sonucu
# -------------------------------
best_model = random_search.best_estimator_
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print("\nTest Seti Classification Report:")
print(classification_report(y_test, y_pred))

print("\nTest Seti Classification Report:")
print(classification_report(y_test, y_pred))

all_preds = best_model.predict(X)

# Orijinal dataframe'e yeni sütun ekle
df["Predicted_Recidivism_Within_3years"] = all_preds

# CSV olarak kaydet
df.to_csv("C:/Users/Sena/Desktop/Proje/datasets/NIJ_s_Recidivism_Full_Dataset_with_Predicted.csv", index=False)

print("Tahminler veri setine eklendi ve 'dataset_with_predictions.csv' olarak kaydedildi.")



