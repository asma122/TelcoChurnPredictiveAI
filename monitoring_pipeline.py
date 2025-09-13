# monitoring_pipeline.py
import os

print("Lancement du pipeline MLOps Churn Telecom...")

# 1. MLflow Tracking
print("\n=== [1/2] Tracking avec MLflow ===")
os.system("python mlflow_tracking.py")

# 2. Evidently Monitoring
print("\n=== [2/2] Dashboard Evidently ===")
os.system("python monitoring_dashboard.py")

print("\nPipeline MLOps terminé. Vérifie :")
print("   - Métriques et modèle dans MLflow (http://127.0.0.1:5000/#/experiments)")
print("   - Rapport Evidently dans output/monitoring_report.html")
