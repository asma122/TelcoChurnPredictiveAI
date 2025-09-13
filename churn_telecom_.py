# =============================
# Imports & Setup
# =============================
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Créer dossier output
os.makedirs("output", exist_ok=True)

# =============================
# 1. Chargement des données
# =============================
file_path = r"C:\Users\ASMA\Desktop\projet churn\data\dataset_telecom.csv"
df = pd.read_csv(file_path, encoding='ISO-8859-1')
print("Shape dataset:", df.shape)

# =============================
# 2. Nettoyage & Préparation
# =============================
# Supprimer valeurs manquantes
df_clean = df.dropna()

# Supprimer colonnes avec une seule valeur
unique_counts = df_clean.nunique()
cols_to_drop = unique_counts[unique_counts == 1].index.tolist()
df_clean = df_clean.drop(columns=cols_to_drop)

# Séparer variables catégorielles et numériques
cat_cols = df_clean.select_dtypes(include='object').columns
num_cols = df_clean.select_dtypes(include=['int64','float64']).columns

# Encodage LabelEncoder pour catégories
le = LabelEncoder()
for col in cat_cols:
    df_clean[col] = le.fit_transform(df_clean[col])

# Normalisation des variables numériques
scaler = StandardScaler()
df_clean[num_cols] = scaler.fit_transform(df_clean[num_cols])

# Supprimer doublons
df_clean = df_clean.drop_duplicates()

# Sauvegarde des données propres
df_clean.to_csv("output/churn_telecom_clean.csv", index=False)
print("Données nettoyées sauvegardées dans output/churn_telecom_clean.csv")

# =============================
# 3. Visualisations
# =============================

# 3.1 Répartition Churn
plt.figure(figsize=(6,4))
sns.countplot(data=df_clean, x='churn', hue='churn', palette='Set2', legend=False)
plt.title("Répartition des clients Churn & Non Churn")
plt.xticks([0, 1], labels=['Non Churn', 'Churn'])
plt.savefig("output/churn_distribution.png")
plt.show()

# 3.2 Heatmap corrélation
plt.figure(figsize=(12,10))
sns.heatmap(df_clean.corr(), annot=True, fmt=".2f", cmap='coolwarm', square=True)
plt.title("Corrélation entre variables numériques")
plt.savefig("output/correlation_matrix.png")
plt.show()

# 3.3 Boxplots pour colonnes "price"
price_cols = ['cout_appel_jour', 'cout_appel_soirée', 'cout_appel_nuit', 'cout_appel_inter']
for col in price_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(data=df_clean, x='churn', y=col, hue='churn', palette='Set3', legend=False)
    plt.title(f"{col} vs churn")
    plt.savefig(f"output/boxplot_{col}.png")
    plt.show()

# 3.4 Densité pour colonnes "durée"
duration_cols = [
    'durée_appel_jour(minutes)',
    'durée_appel_soirée(minutes)',
    'durée_appel_nuit(minutes)',
    'durée_appel_inter(minutes)'
]
for col in duration_cols:
    plt.figure(figsize=(6,4))
    sns.kdeplot(data=df_clean, x=col, hue='churn')
    plt.title(f"Distribution de {col} selon churn")
    plt.savefig(f"output/kde_{col}.png")
    plt.show()

print("Tous les graphiques ont été sauvegardés dans le dossier 'output/' et affichés.")
# =============================
# Générer PDF à partir des images
# =============================
from PIL import Image
import os

output_dir = "output"
pdf_path = os.path.join(output_dir, "rapport_churn.pdf")

# Lister toutes les images dans output
image_files = [f for f in os.listdir(output_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

# Trier par nom (optionnel)
image_files.sort()

# Ouvrir les images avec PIL
images = []
for file in image_files:
    img_path = os.path.join(output_dir, file)
    img = Image.open(img_path).convert('RGB')
    images.append(img)

# Sauvegarder toutes les images dans un seul PDF
if images:
    first_image = images[0]
    remaining_images = images[1:]
    first_image.save(pdf_path, save_all=True, append_images=remaining_images)
    print(f"PDF généré avec toutes les images : {pdf_path}")
else:
    print("Aucun fichier image trouvé dans le dossier output")

