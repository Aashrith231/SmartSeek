from sklearn.datasets import fetch_20newsgroups
import os

data = fetch_20newsgroups(subset='all')

os.makedirs("dataset", exist_ok=True)

for i, text in enumerate(data.data):
    with open(f"dataset/file_{i}.txt", "w", encoding="utf-8") as f:
        f.write(text)

print("Dataset ready")