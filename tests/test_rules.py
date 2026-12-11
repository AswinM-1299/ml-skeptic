import json
import textwrap
from pathlib import Path

import pytest

from ml_skeptic.scanner import main, scan_file

FAKE_TOKEN = "2abcFAKEtokenForTests" + "Q7xZ9kLmN3pR5sT8vW"  # not a real credential


def rules_for(tmp_path, code, name="snippet.py"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(code))
    findings, _ = scan_file(str(p))
    return sorted({f.rule for f in findings}), findings


def notebook(tmp_path, cells):
    nb = {"cells": [{"cell_type": "code", "source": textwrap.dedent(c), "metadata": {}, "outputs": []} for c in cells],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    p = tmp_path / "nb.ipynb"
    p.write_text(json.dumps(nb))
    return scan_file(str(p))


# ---------------------------------------------------------------- MS001 / MS002 / MS003 / MS011
def test_scaler_before_split(tmp_path):
    r, _ = rules_for(tmp_path, """
        X = StandardScaler().fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
    """)
    assert r == ["MS001"]


def test_scaler_after_split_is_clean(tmp_path):
    r, _ = rules_for(tmp_path, """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        sc = StandardScaler()
        X_train = sc.fit_transform(X_train)
        X_test = sc.transform(X_test)
    """)
    assert r == []


def test_feature_selection_before_cv(tmp_path):
    r, _ = rules_for(tmp_path, """
        sel = SelectKBest(f_classif, k=20)
        X_sel = sel.fit_transform(X, y)
        scores = cross_val_score(LogisticRegression(), X_sel, y, cv=5)
    """)
    assert r == ["MS002"]


def test_pipeline_inside_cv_is_clean(tmp_path):
    r, _ = rules_for(tmp_path, """
        pipe = make_pipeline(StandardScaler(), SelectKBest(k=20), LogisticRegression())
        scores = cross_val_score(pipe, X, y, cv=5)
    """)
    assert r == []


def test_smote_before_split(tmp_path):
    r, _ = rules_for(tmp_path, """
        X_res, y_res = SMOTE().fit_resample(X, y)
        X_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res, test_size=0.2)
    """)
    assert r == ["MS003"]


def test_concat_train_test_is_info(tmp_path):
    r, fs = rules_for(tmp_path, """
        full = pd.concat([train_df, test_df])
        enc = StandardScaler()
        enc.fit(full[cols])
        X_tr, X_va, y_tr, y_va = train_test_split(train_df, y)
    """)
    assert r == ["MS011"] and fs[0].severity == "info"


# ---------------------------------------------------------------- MS004
def test_early_stopping_on_test_eval_set(tmp_path):
    r, fs = rules_for(tmp_path, """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=[early_stopping(100)])
    """)
    assert r == ["MS004"] and fs[0].severity == "error"


def test_early_stopping_on_validation_is_clean(tmp_path):
    r, _ = rules_for(tmp_path, """
        X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[early_stopping(100)])
    """)
    assert r == []


def test_scheduler_driven_by_test_metric(tmp_path):
    # the pattern found in a real EEG leave-one-subject-out notebook
    r, fs = rules_for(tmp_path, """
        def train_model(model, train_loader, test_loader):
            for epoch in range(60):
                train_one_epoch(model, train_loader)
                val_metrics = evaluate_model(model, test_loader)
                val_loss = 1 - val_metrics['accuracy']
                scheduler.step(val_loss)
                if stopper.step(val_loss, model):
                    break
    """)
    assert r == ["MS004"] and len(fs) == 2


def test_best_checkpoint_on_test(tmp_path):
    r, _ = rules_for(tmp_path, """
        for epoch in range(10):
            acc = evaluate(model, test_loader)
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), "best.pt")
    """)
    assert r == ["MS004"]


def test_keras_validation_data_test(tmp_path):
    r, _ = rules_for(tmp_path, """
        es = EarlyStopping(patience=5)
        model.fit(X_train, y_train, validation_data=(X_test, y_test), callbacks=[es])
    """)
    assert r == ["MS004"]


# ---------------------------------------------------------------- MS005
def test_fit_on_test(tmp_path):
    r, _ = rules_for(tmp_path, "X_test = scaler.fit_transform(X_test)\n")
    assert r == ["MS005"]


def test_names_like_latest_are_not_test(tmp_path):
    r, _ = rules_for(tmp_path, """
        latest = load()
        contest_rows = load()
        scaler.fit(latest)
        model.fit(contest_rows, y)
    """)
    assert "MS005" not in r


# ---------------------------------------------------------------- MS006
def test_random_split_with_subject_column(tmp_path):
    r, _ = rules_for(tmp_path, """
        df = pd.read_csv("eeg.csv")
        X = df.drop(columns=["label", "subject"])
        X_tr, X_te, y_tr, y_te = train_test_split(X, df.label, stratify=df.label)
    """)
    assert r == ["MS006"]


def test_group_kfold_is_clean(tmp_path):
    r, _ = rules_for(tmp_path, """
        cv = GroupKFold(5)
        for tr, te in cv.split(X, y, groups=df["subject"]):
            pass
    """)
    assert r == []


# ---------------------------------------------------------------- MS007
def test_literal_tunnel_token(tmp_path):
    r, _ = rules_for(tmp_path, f"""
        from pyngrok import ngrok
        ngrok.set_auth_token("{FAKE_TOKEN}")
    """)
    assert r == ["MS007"]


def test_api_key_assignment(tmp_path):
    r, _ = rules_for(tmp_path, 'OPENAI_API_KEY = "sk-' + "x" * 8 + 'FAKEFAKEFAKEFAKE1234"\n')
    assert r == ["MS007"]


def test_env_lookup_is_clean(tmp_path):
    r, _ = rules_for(tmp_path, """
        token = os.environ["NGROK_AUTHTOKEN"]
        ngrok.set_auth_token(token)
        api_key = "<YOUR_API_KEY>"
    """)
    assert r == []


# ---------------------------------------------------------------- MS008
def test_hardcoded_accuracies(tmp_path):
    r, _ = rules_for(tmp_path, "hybrid_accs_demo = np.array([0.84, 0.79, 0.91, 0.76, 0.88, 0.82])\n")
    assert r == ["MS008"]


def test_threshold_lists_are_not_metrics(tmp_path):
    r, _ = rules_for(tmp_path, """
        thresholds = [0.1, 0.2, 0.3, 0.4]
        quantiles = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    """)
    assert r == []


# ---------------------------------------------------------------- MS009
def test_in_sample_eval(tmp_path):
    r, _ = rules_for(tmp_path, """
        final_model.fit(X, y)
        probs = final_model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, probs)
    """)
    assert r == ["MS009"]


def test_in_sample_inline_and_score(tmp_path):
    r, fs = rules_for(tmp_path, """
        clf.fit(X, y)
        print(accuracy_score(y, clf.predict(X)))
        print(clf.score(X, y))
    """)
    assert r == ["MS009"] and len(fs) == 2


def test_predict_in_other_method_is_clean(tmp_path):
    r, _ = rules_for(tmp_path, """
        class Wrapper:
            def fit(self, X, y):
                self.est.fit(X, y)
            def predict(self, X):
                est.fit(X, y)
                return est.predict(X)
    """)
    assert r == []


def test_holdout_eval_is_clean(tmp_path):
    r, _ = rules_for(tmp_path, """
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)
    """)
    assert r == []


# ---------------------------------------------------------------- MS010
def test_threshold_mismatch(tmp_path):
    r, fs = rules_for(tmp_path, """
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        THRESHOLD = 0.80
        proba = model.predict_proba(row)[0][1]
        state = 1 if proba >= THRESHOLD else 0
    """)
    assert r == ["MS010"] and fs[0].severity == "info"


# ---------------------------------------------------------------- notebooks & CLI
def test_notebook_cells_and_magics(tmp_path):
    fs, errs = notebook(tmp_path, [
        "!pip install lightgbm\n%matplotlib inline\nimport numpy as np",
        "X = StandardScaler().fit_transform(X)",
        "X_tr, X_te, y_tr, y_te = train_test_split(X, y)\nawait server.serve()",
        "this is not python (",
    ])
    assert [f.rule for f in fs] == ["MS001"]
    assert fs[0].cell == 1 and fs[0].line == 1
    assert len(errs) == 1


def test_cli_exit_codes_and_json(tmp_path, capsys):
    p = tmp_path / "a.py"
    p.write_text("X_test = sc.fit_transform(X_test)\n")
    assert main([str(p), "--no-color"]) == 1
    assert main([str(p), "--fail-on", "never"]) == 0
    capsys.readouterr()
    main([str(p), "--format", "json"])
    out = json.loads(capsys.readouterr().out)
    assert out["findings"][0]["rule"] == "MS005"


def test_github_format(tmp_path, capsys):
    p = tmp_path / "a.py"
    p.write_text("X_test = sc.fit_transform(X_test)\n")
    main([str(p), "--format", "github"])
    assert capsys.readouterr().out.startswith("::error file=")


def test_examples_bad_and_good():
    root = Path(__file__).resolve().parents[1] / "examples"
    if not (root / "leaky_pipeline.py").exists():
        pytest.skip("examples not present")
    bad, _ = scan_file(str(root / "leaky_pipeline.py"))
    good, _ = scan_file(str(root / "fixed_pipeline.py"))
    assert len({f.rule for f in bad}) >= 5
    assert [f for f in good if f.severity != "info"] == []


def test_secret_is_redacted_in_output(tmp_path, capsys):
    p = tmp_path / "a.py"
    p.write_text(f'ngrok.set_auth_token("{FAKE_TOKEN}")\n')
    main([str(p), "--no-color"])
    out = capsys.readouterr().out
    assert FAKE_TOKEN not in out and "redacted" in out
