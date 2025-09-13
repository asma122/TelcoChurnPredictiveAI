import pandas as pd
from evidently.report import Report
from evidently.metrics import DataDriftTable
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
import os
import webbrowser
import joblib

# ========================
# 1. Définir chemins
# ========================
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

csv_file = os.path.join(output_dir, "churn_telecom_clean.csv")
model_file = os.path.join(output_dir, "best_pycaret_model.pkl") 
report_file = os.path.join(output_dir, "monitoring_report.html")

mlflow.set_experiment("Churn_Telecom_Monitoring")

# ========================
# 2. Charger les données
# ========================
df = pd.read_csv(csv_file)
X = df.drop(columns=["churn"])
y = df["churn"].apply(lambda x: 1 if x == "Oui" else 0)

# Pour Evidently : référence et "nouveau" dataset
df_ref = df.copy()  # référence
df_cur = df.copy()  # actuel (exemple, à remplacer par nouvelles données)

# ========================
# 3. Générer le rapport Evidently (Data Drift)
# ========================
report = Report(metrics=[DataDriftTable()])
report.run(reference_data=df_ref, current_data=df_cur)
report.save_html(report_file)
print(f"Rapport Evidently généré : {report_file}")

# ========================
# 4. Charger le modèle et calculer métriques classification
# ========================
model = joblib.load(model_file)
y_pred = model.predict(X)

accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, average="weighted")
recall = recall_score(y, y_pred, average="weighted")
f1 = f1_score(y, y_pred, average="weighted")

print("Metrics classification :")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# ========================
# 5. Enregistrer métriques et rapport dans MLflow
# ========================
with mlflow.start_run():
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    
    mlflow.log_artifact(report_file, artifact_path="evidently_report")
    mlflow.sklearn.log_model(model, "best_model")

print("Métriques et rapport enregistrés dans MLflow !")

# ========================
# 6. Ouvrir automatiquement le rapport
# ========================
webbrowser.open(f"file://{os.path.abspath(report_file)}")
