import os
import pandas as pd
from pandasai import SmartDataframe
from pandasai.llm import OpenAI
import os

from dotenv import load_dotenv
import os
load_dotenv()  # Charge les variables depuis .env
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")


import os
# Remplace "nouvelle_cle" par la clé que tu viens de générer
os.environ["OPENAI_API_KEY"] = ""
# Vérification
print("Clé OpenAI détectée :", os.getenv("OPENAI_API_KEY"))


# ==========================
# 1. Charger le dataset CSV
# ==========================
csv_path = r"C:\Users\ASMA\Desktop\projet churn\data\dataset_telecom.csv"

# Essayer plusieurs encodages
for enc in ["utf-8", "latin1", "cp1252"]:
    try:
        df = pd.read_csv(csv_path, encoding=enc)
        print(f"Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes (encodage {enc})")
        break
    except UnicodeDecodeError:
        continue
else:
    print("Impossible de lire le CSV")
    exit()

# ==========================
# 2. Configurer l’API OpenAI
# ==========================
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("Clé API OpenAI non trouvée !")
    print("Dans PowerShell, tape : setx OPENAI_API_KEY \"ta_cle_api\"")
    exit()

llm = OpenAI(api_token=api_key)

# ==========================
# 3. Créer le SmartDataframe
# ==========================
sdf = SmartDataframe(df, config={"llm": llm})
print("\n Chatbot PandasAI prêt ! Tape 'Stop' pour sortir.\n")

# ==========================
# 4. Boucle interactive
# ==========================
while True:
    question = input(" Pose une question sur ton dataset : ")
    if question.lower() in ["stop"]:
        print("Au revoir !")
        break

    try:
        reponse = sdf.chat(question)
        print(" Réponse :", reponse, "\n")
    except Exception as e:
        print("Erreur :", e, "\n")