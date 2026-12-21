# NeendAlert - Driver Sleep Detection

Dataset: https://www.kaggle.com/datasets/akashshingha850/mrl-eye-dataset

1. `pip install -r requirements.txt`
2. `python load.py` (downloads the dataset from Kaggle into the data folder with kagglehub)
3. `python prepare_data.py`
4. `python train.py`
5. `python evaluate.py` (test scores and web/model.onnx)
6. `python predict.py path/to/eye.png`
7. MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`
8. Web app: `python -m http.server 8000 -d web`, then open http://localhost:8000
9. Deploy: import the GitHub repo in Vercel and set Root Directory to `web`.
