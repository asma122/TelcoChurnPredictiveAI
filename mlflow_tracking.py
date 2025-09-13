# mlflow_tracking.py
import mlflow
import mlflow.sklearn
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ========================
# 1. Charger données test
# ========================
df_test = pd.read_csv("output/churn_telecom_clean.csv")
X_test = df_test.drop(columns=["churn"])
y_test = df_test["churn"]

# ========================
# 2. Charger modèle
# ========================
model = joblib.load("output/best_pycaret_model.pkl")

# ========================
# 3. Prédictions
# ========================
y_pred = model.predict(X_test)

# ========================
# 4. Calcul des métriques
# ========================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# ========================
# 5. Tracking MLflow
# ========================
mlflow.set_experiment("Churn_Telecom_Experiment")

with mlflow.start_run():
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    # Sauvegarder modèle dans MLflow
    mlflow.sklearn.log_model(model, "best_model")

print("Métriques et modèle enregistrés dans MLflow !")
