import csv
import random
from pathlib import Path

DATA_DIR = Path("data")
random.seed(42)

# file name example: s0001_00001_0_0_0_0_0_01.png
# first part is the person ID, fifth part is eye state (0 = closed, 1 = open)
images = []
for path in sorted(DATA_DIR.rglob("*.png")):
    parts = path.stem.split("_")
    images.append((str(path), parts[0], int(parts[4])))

# I split by person so the same person is not in two sets
people = sorted(set(person for _, person, _ in images))
random.shuffle(people)

train_end = int(len(people) * 0.70)
val_end = int(len(people) * 0.85)

splits = {
    "train": (people[:train_end], 3500),
    "val": (people[train_end:val_end], 750),
    "test": (people[val_end:], 750),
}

with open(DATA_DIR / "splits.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["path", "person", "label", "split"])

    for split, (split_people, limit) in splits.items():
        for label in [0, 1]:
            rows = [r for r in images if r[1] in split_people and r[2] == label]
            rows = random.sample(rows, min(limit, len(rows)))
            for path, person, _ in rows:
                writer.writerow([path, person, label, split])
            print(split, "closed" if label == 0 else "open", len(rows))

# EDA: image count per split and class, and a few sample images
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

df = pd.read_csv(DATA_DIR / "splits.csv")
df.groupby(["split", "label"]).size().unstack().plot.bar()
plt.tight_layout()
plt.savefig("class_counts.png")

samples = df.groupby("label").sample(4, random_state=42)
fig, axes = plt.subplots(2, 4)
for ax, row in zip(axes.flat, samples.itertuples()):
    ax.imshow(Image.open(row.path), cmap="gray")
    ax.set_title("open" if row.label else "closed")
    ax.axis("off")
plt.savefig("samples.png")
