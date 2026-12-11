"""The same experiment done honestly. `ml-skeptic examples/fixed_pipeline.py` reports nothing."""
import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRACKING_API_KEY = os.environ.get("TRACKING_API_KEY")                # secrets come from the environment

df = pd.read_csv("sessions.csv")
X = df.drop(columns=["label", "subject"]).values
y = df["label"].values
groups = df["subject"].values

# Every data-dependent step lives inside the pipeline, so each CV fold refits it on its own training rows.
pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=50), RandomForestClassifier())

# Nested CV: the inner loop tunes depth on training subjects only, the outer loop holds out whole subjects.
inner = GridSearchCV(pipe, {"randomforestclassifier__max_depth": [3, 5, 8, 12, None]},
                     cv=GroupKFold(5), scoring="roc_auc")
scores = cross_val_score(inner, X, y, groups=groups, cv=LeaveOneGroupOut(), scoring="roc_auc",
                         params={"groups": groups})
print(f"leave-one-subject-out AUC: {scores.mean():.3f} +/- {scores.std():.3f}")
