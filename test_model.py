# test_models.py
"""
Script de test pour valider le chargement et le fonctionnement 
des modèles de prédiction du diabète.
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_DIR = Path("model")
SCALER_PATH = MODEL_DIR / "scaler.pkl"
MODEL_PATH = MODEL_DIR / "diabetes-prediction-rfc-model.pkl"

print("🔍 Test des modèles...")

try:
    # Charger avec joblib (plus robuste pour sklearn)
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    
    print(f"✅ Scaler: {type(scaler).__name__}")
    print(f"✅ Modèle: {type(model).__name__}")
    
    # Test de prédiction
    test_data = np.array([[1, 120, 70, 20, 80, 25.0, 0.5, 25]])
    test_scaled = scaler.transform(test_data)
    prediction = model.predict(test_scaled)[0]
    probability = model.predict_proba(test_scaled)[0][1]
    
    print(f"✅ Prédiction: {'Diabétique' if prediction == 1 else 'Non-Diabétique'}")
    print(f"✅ Probabilité: {probability:.2%}")
    
except Exception as e:
    print(f"❌ Erreur: {e}")
    import traceback
    traceback.print_exc()
# =============================================================================
# FONCTIONS DE TEST
# =============================================================================

def test_file_existence():
    """Vérifie que les fichiers existent"""
    print("=" * 60)
    print("📁 TEST 1: Existence des fichiers")
    print("=" * 60)
    
    files_to_check = [SCALER_PATH, MODEL_PATH]
    all_exist = True
    
    for file_path in files_to_check:
        if file_path.exists():
            print(f"✅ {file_path.name} trouvé ({file_path.stat().st_size} bytes)")
        else:
            print(f"❌ {file_path.name} NON TROUVÉ")
            all_exist = False
    
    return all_exist


def test_model_loading():
    """Teste le chargement des modèles"""
    print("\n" + "=" * 60)
    print("📦 TEST 2: Chargement des modèles")
    print("=" * 60)
    
    try:
        with open(SCALER_PATH, "rb") as file:
            scaler = pickle.load(file)
        print(f"✅ Scaler chargé: {type(scaler).__name__}")
        
        with open(MODEL_PATH, "rb") as file:
            model = pickle.load(file)
        print(f"✅ Modèle chargé: {type(model).__name__}")
        
        return scaler, model
    
    except FileNotFoundError as e:
        print(f"❌ Erreur: Fichier non trouvé - {e}")
        return None, None
    except pickle.UnpicklingError as e:
        print(f"❌ Erreur: Fichier corrompu - {e}")
        return None, None
    except Exception as e:
        print(f"❌ Erreur inattendue: {e}")
        return None, None


def test_scaler_transform(scaler):
    """Teste le fonctionnement du scaler"""
    print("\n" + "=" * 60)
    print("⚖️ TEST 3: Transformation du Scaler")
    print("=" * 60)
    
    if scaler is None:
        print("❌ Scaler non disponible")
        return False
    
    try:
        # Données de test (8 features pour Pima Indians)
        test_data = np.array([[
            1,      # Pregnancies
            120,    # Glucose
            70,     # BloodPressure
            20,     # SkinThickness
            80,     # Insulin
            25.0,   # BMI
            0.5,    # DiabetesPedigreeFunction
            25      # Age
        ]])
        
        print(f"📊 Shape des données test: {test_data.shape}")
        
        scaled_data = scaler.transform(test_data)
        print(f"✅ Transformation réussie: {scaled_data.shape}")
        print(f"📈 Données normalisées: {scaled_data[0][:3]}... (premières valeurs)")
        
        return True
    
    except Exception as e:
        print(f"❌ Erreur de transformation: {e}")
        return False


def test_model_prediction(model, scaler):
    """Teste la prédiction du modèle"""
    print("\n" + "=" * 60)
    print("🔮 TEST 4: Prédiction du Modèle")
    print("=" * 60)
    
    if model is None or scaler is None:
        print("❌ Modèle ou Scaler non disponible")
        return False
    
    try:
        # Données de test complètes (8 features)
        test_samples = np.array([
            [0, 80, 50, 10, 50, 18.0, 0.2, 20],   # Cas sain probable
            [5, 150, 90, 30, 150, 35.0, 0.8, 50], # Cas diabétique probable
        ])
        
        print(f"📊 Nombre d'échantillons test: {len(test_samples)}")
        
        # Scaling
        test_scaled = scaler.transform(test_samples)
        
        # Prédiction
        predictions = model.predict(test_scaled)
        probabilities = model.predict_proba(test_scaled)
        
        print(f"✅ Prédictions: {predictions}")
        print(f"✅ Probabilités: {probabilities[:, 1]}")
        
        # Affichage détaillé
        for i, (pred, prob) in enumerate(zip(predictions, probabilities[:, 1])):
            status = "🟢 NON-DIABÉTIQUE" if pred == 0 else "🔴 DIABÉTIQUE"
            print(f"   Échantillon {i+1}: {status} ({prob:.2%})")
        
        return True
    
    except Exception as e:
        print(f"❌ Erreur de prédiction: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_info(model):
    """Affiche les informations du modèle"""
    print("\n" + "=" * 60)
    print("📋 TEST 5: Informations du Modèle")
    print("=" * 60)
    
    if model is None:
        print("❌ Modèle non disponible")
        return False
    
    try:
        print(f"🏷️ Type: {type(model).__name__}")
        
        if hasattr(model, 'classes_'):
            print(f"📑 Classes: {model.classes_}")
        
        if hasattr(model, 'feature_importances_'):
            print(f"📊 Features: {len(model.feature_importances_)}")
            feature_names = [
                "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                "Insulin", "BMI", "DiabetesPedigree", "Age"
            ]
            
            print("\n📈 Importance des Features:")
            for name, importance in sorted(
                zip(feature_names, model.feature_importances_),
                key=lambda x: x[1],
                reverse=True
            )[:5]:
                print(f"   {name}: {importance:.4f}")
        
        if hasattr(model, 'get_params'):
            params = model.get_params()
            print(f"\n⚙️ Hyperparamètres clés:")
            print(f"   n_estimators: {params.get('n_estimators', 'N/A')}")
            print(f"   max_depth: {params.get('max_depth', 'N/A')}")
        
        return True
    
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


# =============================================================================
# EXÉCUTION PRINCIPALE
# =============================================================================

def main():
    """Exécute tous les tests"""
    print("\n" + "🚀" * 30)
    print(" " * 15 + "TEST DES MODÈLES DIABÈTE")
    print("🚀" * 30 + "\n")
    
    # Test 1: Existence des fichiers
    if not test_file_existence():
        print("\n❌ ARRÊT: Fichiers manquants!")
        return
    
    # Test 2: Chargement
    scaler, model = test_model_loading()
    if scaler is None or model is None:
        print("\n❌ ARRÊT: Échec du chargement!")
        return
    
    # Test 3: Scaler
    if not test_scaler_transform(scaler):
        print("\n❌ ATTENTION: Problème avec le scaler!")
    
    # Test 4: Prédiction
    if not test_model_prediction(model, scaler):
        print("\n❌ ARRÊT: Échec de la prédiction!")
        return
    
    # Test 5: Informations
    test_model_info(model)
    
    # Résumé
    print("\n" + "=" * 60)
    print("✅ TOUS LES TESTS ONT RÉUSSI!")
    print("=" * 60)
    print("\n🎉 Les modèles sont prêts pour la production!")
    print("📝 Lancez l'application avec: streamlit run app.py\n")


if __name__ == "__main__":
    main()