"""How much does each classic evaluation mistake inflate accuracy?

Every dataset here is PURE NOISE: the labels carry no signal, so any honest
estimate must land near 50 %. Each experiment runs the same model twice,
once with a common mistake and once done correctly.

    python examples/noise_demo.py          # ~30 s on a laptop, needs scikit-learn
"""
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(0)
rows = []


def report(name, leaky, honest):
    rows.append((name, leaky, honest))
    print(f"{name:<46} leaky {leaky * 100:5.1f}%   honest {honest * 100:5.1f}%")


# 1. Feature selection before cross-validation (MS002) ---------------------------------
X = rng.normal(size=(100, 5000))
y = rng.integers(0, 2, 100)
X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)          # sees every label
leaky = cross_val_score(LogisticRegression(max_iter=2000), X_sel, y, cv=5).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=2000)),
                         X, y, cv=5).mean()
report("Select features, then cross-validate", leaky, honest)

# 2. Random split of grouped data (MS006) ------------------------------------------------
# 20 subjects x 50 windows; each subject has a fingerprint and ONE random label.
n_subj, per = 20, 50
subject = np.repeat(np.arange(n_subj), per)
finger = rng.normal(size=(n_subj, 30))
X = finger[subject] + 0.5 * rng.normal(size=(n_subj * per, 30))
y = rng.integers(0, 2, n_subj)[subject]
knn = KNeighborsClassifier(5)
leaky = cross_val_score(knn, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
honest = cross_val_score(knn, X, y, cv=GroupKFold(5), groups=subject).mean()
report("Random K-fold on per-subject data", leaky, honest)

# 3. Picking the best model on the test set (MS004) --------------------------------------
X = rng.normal(size=(300, 50))
y = rng.integers(0, 2, 300)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
X_fresh, y_fresh = rng.normal(size=(5000, 50)), rng.integers(0, 2, 5000)
best_acc, best_model = 0, None
for seed in range(50):                                   # "early stopping" / tuning on test
    m = RandomForestClassifier(n_estimators=20, max_depth=3, random_state=seed).fit(X_train, y_train)
    acc = m.score(X_test, y_test)
    if acc > best_acc:
        best_acc, best_model = acc, m
report("Choose best of 50 runs on the test set", best_acc, best_model.score(X_fresh, y_fresh))

# 4. Scoring on the training data (MS009) -------------------------------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=0).fit(X_train, y_train)
report("Evaluate on the training data", rf.score(X_train, y_train), rf.score(X_test, y_test))

print("\nAll four datasets are random noise. The honest column is what you should report.")
