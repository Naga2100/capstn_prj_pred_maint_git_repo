import pandas as pd
from sklearn.model_selection import train_test_split

# Read the dataset
df = pd.read_csv("pred_maint_prj/data/engine_data.csv")

X = df.drop(columns=["Engine Condition"])
y = df["Engine Condition"]

# stratify=y keeps the (imbalanced) prediction ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
