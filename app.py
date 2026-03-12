# app.py
import streamlit as st
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import joblib


# Configuration de la page
st.set_page_config(
    page_title="MediPredict - Diabète",
    page_icon="🩺",
    layout="wide"
)

# =============================================================================
# CHARGEMENT DES MODÈLES (Avec Cache pour Performance)
# =============================================================================
@st.cache_resource
def load_models():
    """Charge les modèles avec joblib (plus stable pour sklearn)"""
    try:
        scaler = joblib.load("model/scaler.pkl")
        model = joblib.load("model/diabetes-prediction-rfc-model.pkl")
        return scaler, model, None
    except Exception as e:
        return None, None, str(e)

@st.cache_resource
def load_models():
    """Charge le scaler et le modèle une seule fois"""
    try:
        with open("model/scaler.pkl", "rb") as file:
            scaler = pickle.load(file)
        with open("model/diabetes-prediction-rfc-model.pkl", "rb") as file:
            model = pickle.load(file)
        return scaler, model, None
    except Exception as e:
        return None, None, str(e)

scaler, model, error = load_models()

if error:
    st.error(f"🚫 Erreur de chargement des modèles: {error}")
    st.stop()
else:
    st.sidebar.success("✅ Modèles chargés avec succès!")

# =============================================================================
# INTERFACE UTILISATEUR
# =============================================================================
st.title("🩺 MediPredict - Détection du Diabète")
st.markdown("""
**Application de prédiction du risque de diabète** basée sur le dataset 
*Pima Indians Diabetes* (UCI Machine Learning Repository).
""")

# Sidebar avec les inputs
st.sidebar.header("📋 Paramètres Médicaux")

pregnancies = st.sidebar.number_input(
    "Grossesses", 
    min_value=0, 
    max_value=20, 
    step=1, 
    value=0
)

glucose = st.sidebar.number_input(
    "Taux de Glucose (mg/dL)", 
    min_value=0.0, 
    max_value=200.0, 
    step=0.1, 
    value=120.0
)

blood_pressure = st.sidebar.number_input(
    "Pression Artérielle (mmHg)", 
    min_value=0, 
    max_value=200, 
    step=1, 
    value=80
)

skin_thickness = st.sidebar.number_input(
    "Épaisseur de la Peau (mm)", 
    min_value=0.0, 
    max_value=100.0, 
    step=0.1, 
    value=20.0
)

insulin = st.sidebar.number_input(
    "Niveau d'Insuline (µU/mL)", 
    min_value=0.0, 
    max_value=900.0, 
    step=0.1, 
    value=100.0
)

bmi = st.sidebar.number_input(
    "BMI (Indice de Masse Corporelle)", 
    min_value=10.0, 
    max_value=70.0, 
    step=0.1, 
    value=25.0
)

diabetes_pedigree = st.sidebar.number_input(
    "Fonction de Pedigree Diabète", 
    min_value=0.0, 
    max_value=2.5, 
    step=0.01, 
    value=0.5
)

age = st.sidebar.slider(
    "Âge (années)", 
    min_value=18, 
    max_value=100, 
    value=25
)

# =============================================================================
# PRÉDICTION
# =============================================================================
if st.button("🔍 Analyser le Risque", type="primary"):
    # Préparation des features (ORDRE IMPORTANT - doit correspondre au training)
    features = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]])
    
    try:
        # Application du scaler
        features_scaled = scaler.transform(features)
        
        # Prédiction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        # Affichage des résultats
        st.divider()
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Résultat", 
                "🟢 Non-Diabétique" if prediction == 0 else "🔴 Diabétique",
                delta=None
            )
        
        with col2:
            st.metric(
                "Probabilité", 
                f"{probability:.2%}",
                delta=None
            )
        
        with col3:
            risk_level = "Faible" if probability < 0.3 else "Moyen" if probability < 0.6 else "Élevé"
            st.metric(
                "Niveau de Risque", 
                risk_level,
                delta=None
            )
        
        # Barre de progression visuelle
        st.subheader("📊 Niveau de Confiance")
        st.progress(probability)
        
        # Interprétation
        st.divider()
        st.subheader("💡 Interprétation")
        
        if probability < 0.3:
            st.info("✅ **Risque faible** - Les paramètres sont dans les normes recommandées.")
        elif probability < 0.6:
            st.warning("⚠️ **Risque modéré** - Une consultation médicale est recommandée.")
        else:
            st.error("🚨 **Risque élevé** - Consultez un professionnel de santé rapidement.")
        
        # Facteurs de risque
        st.divider()
        st.subheader("📈 Facteurs Influents")
        
        feature_names = [
            "Grossesses", "Glucose", "Pression", "Peau", 
            "Insuline", "BMI", "Pedigree", "Âge"
        ]
        
        # Importance des features (si disponible dans le modèle)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            df_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=True)
            
            st.bar_chart(
                df_importance.set_index('Feature'),
                horizontal=True
            )
        
    except Exception as e:
        st.error(f"🚫 Erreur lors de la prédiction: {str(e)}")
        st.code(f"Détails: {type(e).__name__}")

# =============================================================================
# FOOTER
# =============================================================================
st.divider()
st.markdown("""
<div style='text-align: center; color: gray;'>
    <small>
    ⚠️ Cette application est à titre informatif uniquement. 
    Consultez toujours un professionnel de santé pour un diagnostic médical.
    </small>
</div>
""", unsafe_allow_html=True)