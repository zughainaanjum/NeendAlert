import shutil

import kagglehub

path = kagglehub.dataset_download("akashshingha850/mrl-eye-dataset")
shutil.copytree(path, "data", dirs_exist_ok=True)
print("Dataset copied to the data folder")
