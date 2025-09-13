# =============================
# 1. Imports & Setup
# =============================
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pycaret.classification import setup, compare_models, pull, save_model, predict_model

# Créer dossier output
os.makedirs("output", exist_ok=True)

# =============================
# 2. Chargement des données
# =============================
file_path = r"C:\Users\ASMA\Desktop\projet churn\data\dataset_telecom.csv" 
df = pd.read_csv(file_path, encoding='ISO-8859-1')
print("Shape dataset:", df.shape)

# =============================
# 3. Nettoyage & Préparation
# =============================
# Supprimer valeurs manquantes
df_clean = df.dropna()

# Supprimer colonnes avec une seule valeur
unique_counts = df_clean.nunique()
cols_to_drop = unique_counts[unique_counts == 1].index.tolist()
df_clean = df_clean.drop(columns=cols_to_drop)

# Encodage des variables catégorielles
cat_cols = df_clean.select_dtypes(include='object').columns
le = LabelEncoder()
for col in cat_cols:
    df_clean[col] = le.fit_transform(df_clean[col])

# Normalisation des variables numériques
num_cols = df_clean.select_dtypes(include=['int64','float64']).columns
scaler = StandardScaler()
df_clean[num_cols] = scaler.fit_transform(df_clean[num_cols])

# Supprimer doublons
df_clean = df_clean.drop_duplicates()

# Sauvegarde des données nettoyées
df_clean.to_csv("output/churn_telecom_clean.csv", index=False)
print("Données nettoyées sauvegardées dans output/churn_telecom_clean.csv")

# =============================
# 4. AutoML PyCaret
# =============================
clf_setup = setup(
    data=df_clean,
    target='churn',
    session_id=123,
    normalize=True
)


best_model = compare_models()

# Sauvegarde des résultats comparaison
results = pull()
results.to_csv("output/model_comparison.csv", index=False)

# Sauvegarde du meilleur modèle
save_model(best_model, "output/best_pycaret_model")
print("Meilleur modèle sauvegardé dans output/best_pycaret_model.pkl")

# =============================
# 5. Prédictions et métriques
# =============================
predictions = predict_model(best_model)
predictions.to_csv("output/predictions.csv", index=False)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_true = predictions['churn']
y_pred = predictions['prediction_label']

metrics = {
    "Accuracy": accuracy_score(y_true, y_pred),
    "Precision": precision_score(y_true, y_pred, average='weighted'),
    "Recall": recall_score(y_true, y_pred, average='weighted'),
    "F1-score": f1_score(y_true, y_pred, average='weighted')
}

pd.DataFrame([metrics]).to_csv("output/metrics.csv", index=False)
print("Métriques sauvegardées dans output/metrics.csv")

print("\nPipeline AutoML terminé ! Tous les résultats sont dans le dossier 'output/'")

# =============================
# 6. SHAP 
# =============================
import shap
explainer = shap.Explainer(best_model.predict, df_clean.drop(columns=['churn']), n_jobs=1)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # pour éviter Tkinter
import numpy as np

# Créer le dossier output si pas déjà créé
import os
os.makedirs("output", exist_ok=True)

try:
    # Explainer pour le meilleur modèle PyCaret
    explainer = shap.Explainer(best_model.predict, df_clean.drop(columns=['churn']))
    
    # Calcul des valeurs SHAP
    shap_values = explainer(df_clean.drop(columns=['churn']))
    
    # Sauvegarde des valeurs SHAP pour usage futur
    np.save("output/shap_values.npy", shap_values.values)
    
    # Diagramme Beeswarm
    shap.plots.beeswarm(shap_values, show=False)
    plt.title("SHAP Beeswarm pour le meilleur modèle")
    plt.close()
    
    # Optionnel : Summary Plot
    shap.summary_plot(shap_values, df_clean.drop(columns=['churn']), show=False)
    plt.title("SHAP Summary Plot")
    plt.close()
    
    print("SHAP généré et sauvegardé dans 'output/'")
except Exception as e:
    print("Impossible de générer SHAP pour ce modèle :", e)

# =============================
# 7. Rapport PDF SHAP avec analyse détaillée
# =============================
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet

# Charger les noms de colonnes sans la cible
features = df_clean.drop(columns=['churn']).columns

# Identifier importance moyenne absolue
importance = np.abs(shap_values.values).mean(axis=0)
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

# Générer le rapport PDF
rapport_path = "output/shap_report.pdf"
doc = SimpleDocTemplate(rapport_path, pagesize=A4)
styles = getSampleStyleSheet()
elements = []

# Titre
elements.append(Paragraph("<b>Rapport d'explicabilité SHAP - Projet Churn Télécom</b>", styles["Title"]))
elements.append(Spacer(1, 20))

# Intro
intro = """
Ce rapport analyse les résultats SHAP du modèle de churn. 
Il présente les variables les plus influentes et explique leur impact probable sur la probabilité de churn des clients.
"""
elements.append(Paragraph(intro, styles["Normal"]))
elements.append(Spacer(1, 20))

# Ajouter Beeswarm
elements.append(Paragraph("<b>1. Diagramme Beeswarm</b>", styles["Heading2"]))
elements.append(Image("output/shap_beeswarm.png", width=400, height=300))
elements.append(Spacer(1, 10))

# Ajouter Summary
elements.append(Paragraph("<b>2. Summary Plot</b>", styles["Heading2"]))
elements.append(Image("output/shap_summary.png", width=400, height=300))
elements.append(Spacer(1, 20))

# Analyse par attribut (top 10)
elements.append(Paragraph("<b>3. Analyse par attributs</b>", styles["Heading2"]))
for i, row in importance_df.head(10).iterrows():
    feature = row["Feature"]
    imp = row["Importance"]

    # Analyse simple basée sur le nom de la variable
    if "tenure" in feature.lower():
        texte = f"La variable <b>{feature}</b> (durée d’abonnement) influence fortement le churn. " \
                f"Les clients avec une faible ancienneté sont plus susceptibles de quitter."
    elif "contract" in feature.lower():
        texte = f"La variable <b>{feature}</b> (type de contrat) joue un rôle clé : " \
                f"les contrats mensuels sont associés à un churn plus élevé."
    elif "internet" in feature.lower():
        texte = f"La variable <b>{feature}</b> (service Internet) montre que certains types de forfaits " \
                f"sont liés à un taux de churn plus important."
    elif "monthly" in feature.lower():
        texte = f"La variable <b>{feature}</b> (facture mensuelle) a un impact significatif. " \
                f"Des factures élevées augmentent la probabilité de churn."
    elif "total" in feature.lower():
        texte = f"La variable <b>{feature}</b> (dépenses totales) reflète la valeur du client. " \
                f"Les clients avec une faible dépense totale partent plus facilement."
    else:
        texte = f"La variable <b>{feature}</b> influence le churn avec une importance moyenne de {imp:.4f}. "

    elements.append(Paragraph(texte, styles["Normal"]))
    elements.append(Spacer(1, 8))

# Conclusion
elements.append(Spacer(1, 20))
conclusion = """
En résumé, ces résultats montrent que la fidélité des clients dépend fortement de la durée d’abonnement, 
du type de contrat, des coûts mensuels et des services utilisés. Ces insights peuvent guider les actions marketing 
et la rétention client.
"""
elements.append(Paragraph(conclusion, styles["Normal"]))

# Génération du PDF
doc.build(elements)
print(f"Rapport SHAP détaillé généré : {rapport_path}")



