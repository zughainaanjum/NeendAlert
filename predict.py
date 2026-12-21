import sys

import mlflow
import torch
from PIL import Image

from torchvision import transforms as T

from train import basic

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pytorch.load_model(open("best_model.txt").read())
model.eval()

image = T.Compose(basic)(Image.open(sys.argv[1]).convert("L"))
with torch.no_grad():
    probs = model(image.unsqueeze(0)).softmax(1)[0]
label = probs.argmax().item()
print(["closed", "open"][label], f"{probs[label]:.2%}")
