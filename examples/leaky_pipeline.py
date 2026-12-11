"""A deliberately leaky (but very typical) training script. Run `ml-skeptic examples/leaky_pipeline.py`.
Every mistake here appears regularly in tutorials, Kaggle notebooks and published papers."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TRACKING_API_KEY = "demo9FAKE2e17b8d4a60c5NOTREAL41f7a8e3"  # fake key, for the demo

df = pd.read_csv("sessions.csv")                 # one row per 3 s EEG window
X = df.drop(columns=["label", "subject"]).values
y = df["label"].values

X = StandardScaler().fit_transform(X)
X = SelectKBest(f_classif, k=50).fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

best_auc, best_model = 0.0, None
for depth in [3, 5, 8, 12, None]:
    model = RandomForestClassifier(max_depth=depth).fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    if auc > best_auc:
        best_auc, best_model = auc, model

final = RandomForestClassifier(max_depth=8).fit(X, y)
print("accuracy", accuracy_score(y, final.predict(X)))

baseline_accs = np.array([0.71, 0.74, 0.69, 0.73, 0.70])
