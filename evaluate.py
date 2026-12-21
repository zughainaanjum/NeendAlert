import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from torch.utils.data import DataLoader

from train import EyeDataset

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("NeendAlert")
model = mlflow.pytorch.load_model(open("best_model.txt").read())
model.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for x, y in DataLoader(EyeDataset("test"), batch_size=64):
        y_true += y.tolist()
        y_pred += model(x).argmax(1).tolist()

names = ["closed", "open"]
print(classification_report(y_true, y_pred, target_names=names))
report = classification_report(y_true, y_pred, target_names=names, output_dict=True)

with mlflow.start_run(run_name="final_test"):
    mlflow.log_metrics({"test_accuracy": report["accuracy"],
                        "test_precision": report["macro avg"]["precision"],
                        "test_recall": report["macro avg"]["recall"],
                        "test_f1": report["macro avg"]["f1-score"]})
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=names)
    mlflow.log_figure(plt.gcf(), "confusion_matrix.png")

# export the same model for the web app
torch.onnx.export(model, torch.zeros(1, 1, 64, 64), "web/model.onnx",
                  input_names=["image"], output_names=["output"], dynamo=False)
