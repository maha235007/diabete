# train_model.py
"""
Script d'entraînement pour recréer les modèles avec la version actuelle de sklearn
"""

import pandas as pd
import numpy as np
import pickle
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_PATH = Path("data/diabetes.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

# =============================================================================
# CHARGEMENT DES DONNÉES
# =============================================================================
print("📊 Chargement des données...")
df = pd.read_csv(DATA_PATH)

print(f"✅ Shape: {df.shape}")
print(f"📋 Colonnes: {list(df.columns)}")

# =============================================================================
# PRÉTRAITEMENT
# =============================================================================
print("\n⚙️ Prétraitement...")

# Features et Target
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Gestion des valeurs zéro aberrantes
zero_features = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
X[zero_features] = X[zero_features].replace(0, np.nan)

# Imputation avec la médiane
for col in zero_features:
    X[col].fillna(X[col].median(), inplace=True)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📈 Train: {X_train.shape}, Test: {X_test.shape}")

# =============================================================================
# SCALING
# =============================================================================
print("\n⚖️ Standardisation...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Sauvegarder le scaler
scaler_path = MODEL_DIR / "scaler.pkl"
with open(scaler_path, "wb") as file:
    pickle.dump(scaler, file)
print(f"✅ Scaler sauvegardé: {scaler_path}")

# =============================================================================
# ENTRAÎNEMENT DU MODÈLE
# =============================================================================
print("\n🤖 Entraînement du modèle...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)
print("✅ Entraînement terminé!")

# =============================================================================
# ÉVALUATION
# =============================================================================
print("\n📊 Évaluation...")

y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-Diabétique', 'Diabétique']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =============================================================================
# SAUVEGARDE DU MODÈLE
# =============================================================================
print("\n💾 Sauvegarde du modèle...")

# Option 1: Pickle (compatible avec votre app.py actuel)
model_path_pickle = MODEL_DIR / "diabetes-prediction-rfc-model.pkl"
with open(model_path_pickle, "wb") as file:
    pickle.dump(model, file)
print(f"✅ Modèle sauvegardé (pickle): {model_path_pickle}")

# Option 2: Joblib (RECOMMANDÉ pour sklearn - plus efficace)
model_path_joblib = MODEL_DIR / "diabetes-prediction-rfc-model.joblib"
joblib.dump(model, model_path_joblib)
print(f"✅ Modèle sauvegardé (joblib): {model_path_joblib}")

# =============================================================================
# TEST DE CHARGEMENT
# =============================================================================
print("\n🧪 Test de chargement...")

try:
    with open(model_path_pickle, "rb") as file:
        test_model = pickle.load(file)
    test_pred = test_model.predict(X_test_scaled[:1])
    print(f"✅ Chargement pickle réussi! Prédiction test: {test_pred}")
except Exception as e:
    print(f"❌ Erreur pickle: {e}")

try:
    test_model = joblib.load(model_path_joblib)
    test_pred = test_model.predict(X_test_scaled[:1])
    print(f"✅ Chargement joblib réussi! Prédiction test: {test_pred}")
except Exception as e:
    print(f"❌ Erreur joblib: {e}")

# =============================================================================
# IMPORTANCE DES FEATURES
# =============================================================================
print("\n📈 Importance des Features:")
feature_names = X.columns.tolist()
importances = model.feature_importances_

for name, imp in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
    print(f"   {name}: {imp:.4f}")

print("\n" + "=" * 60)
print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
print("=" * 60)