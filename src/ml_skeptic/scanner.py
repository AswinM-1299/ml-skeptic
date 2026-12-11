"""ml-skeptic: a static analyzer for ML evaluation bugs (data leakage, test-set reuse,
in-sample metrics, fabricated results, hard-coded secrets).

Single file, standard library only, Python 3.10+. Works on .py files and Jupyter notebooks.

    python scanner.py path/to/notebook.ipynb src/ --format text|json|github

The rules are heuristics over the AST. They are tuned to have few false positives
on real-world notebooks, but they cannot prove a pipeline is leak-free; read the
hint attached to each finding.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

__version__ = "0.1.0"

# --------------------------------------------------------------------------------------
# Rule catalogue
# --------------------------------------------------------------------------------------

RULES: Dict[str, Dict[str, str]] = {
    "MS001": dict(
        severity="warning",
        title="Preprocessing fitted before the train/test split",
        hint="Fit scalers/imputers/PCA on the training fold only (put them in a sklearn Pipeline "
             "so cross-validation refits them per fold). Statistics of the test rows leak into training.",
    ),
    "MS002": dict(
        severity="error",
        title="Feature selection or target encoding fitted before the split",
        hint="Selecting features (or encoding with the target) on all rows uses the test labels. "
             "On pure-noise data this alone can push accuracy far above chance. Move it inside a Pipeline.",
    ),
    "MS003": dict(
        severity="error",
        title="Over/under-sampling applied before the split",
        hint="SMOTE/oversampling before splitting puts synthetic copies of test rows into training. "
             "Resample the training fold only (imblearn.pipeline.Pipeline does this inside CV).",
    ),
    "MS004": dict(
        severity="error",
        title="Test set used for model selection (early stopping / LR schedule / checkpointing)",
        hint="The test set may only be touched once, at the end. Hold out a separate validation split "
             "(or an inner CV fold / a held-out training subject) for early stopping and model selection.",
    ),
    "MS005": dict(
        severity="error",
        title="Fitting on test data",
        hint="Calling fit/fit_transform on the test set learns from it. Use .transform() with an object "
             "fitted on the training data.",
    ),
    "MS006": dict(
        severity="warning",
        title="Random split on grouped or time-ordered data",
        hint="Rows from the same subject/patient/session/well (or adjacent in time) are correlated. A random "
             "split puts near-duplicates on both sides and inflates scores. Use GroupKFold / LeaveOneGroupOut / "
             "StratifiedGroupKFold, or TimeSeriesSplit for temporal data.",
    ),
    "MS007": dict(
        severity="error",
        title="Hard-coded secret",
        hint="Move the value to an environment variable or secret manager, and revoke the exposed one: "
             "it is in your git history and in every copy of this notebook.",
    ),
    "MS008": dict(
        severity="warning",
        title="Hard-coded metric values",
        hint="Metric arrays typed in by hand (demo/placeholder results) are easy to mistake for real ones "
             "in figures and papers. Compute them from predictions, or label the figure as synthetic.",
    ),
    "MS009": dict(
        severity="warning",
        title="Model evaluated on its own training data",
        hint="Predictions on the rows the model was fitted on measure memorisation, not generalisation. "
             "Report held-out or cross-validated metrics (and don't title in-sample plots 'CV'/'LOSO').",
    ),
    "MS010": dict(
        severity="info",
        title="Decision threshold differs from the one behind the reported metrics",
        hint="Accuracy/F1 from .predict() use a 0.5 threshold. If deployment uses another cut-off, report "
             "sensitivity/specificity at that threshold, or tune it on validation data.",
    ),
    "MS011": dict(
        severity="info",
        title="Preprocessing fitted on train+test combined (transductive)",
        hint="Acceptable in competitions where the test features are given, but it will not be available "
             "in production and inflates offline estimates. Be explicit about it.",
    ),
}

SEVERITY_ORDER = {"info": 0, "warning": 1, "error": 2}

SCALERS = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "Normalizer", "QuantileTransformer",
    "PowerTransformer", "KBinsDiscretizer", "PCA", "TruncatedSVD", "KernelPCA", "FastICA", "NMF",
    "SimpleImputer", "KNNImputer", "IterativeImputer", "TfidfVectorizer", "CountVectorizer",
    "HashingVectorizer", "LinearDiscriminantAnalysis", "UMAP", "TSNE",
}
SELECTORS = {
    "SelectKBest", "SelectPercentile", "SelectFpr", "SelectFdr", "SelectFwe", "GenericUnivariateSelect",
    "RFE", "RFECV", "SelectFromModel", "SequentialFeatureSelector", "TargetEncoder", "MEstimateEncoder",
    "CatBoostEncoder", "LeaveOneOutEncoder", "JamesSteinEncoder", "WOEEncoder", "BorutaPy",
    "mutual_info_classif", "mutual_info_regression", "f_classif", "chi2",
}
SAMPLERS = {
    "SMOTE", "ADASYN", "BorderlineSMOTE", "SVMSMOTE", "KMeansSMOTE", "SMOTENC", "SMOTEN",
    "RandomOverSampler", "RandomUnderSampler", "SMOTETomek", "SMOTEENN", "NearMiss", "TomekLinks",
}
SPLIT_FUNCS = {"train_test_split"}
CV_FUNCS = {"cross_val_score", "cross_validate", "cross_val_predict", "learning_curve", "validation_curve",
            "permutation_test_score"}
CV_CLASSES = {"KFold", "StratifiedKFold", "RepeatedKFold", "RepeatedStratifiedKFold", "ShuffleSplit",
              "StratifiedShuffleSplit", "GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
              "HalvingRandomSearchCV"}
GROUP_AWARE = {"GroupKFold", "StratifiedGroupKFold", "LeaveOneGroupOut", "LeavePGroupsOut", "GroupShuffleSplit",
               "TimeSeriesSplit", "PredefinedSplit", "PurgedKFold", "CombinatorialPurgedCV", "BlockingTimeSeriesSplit"}

GROUP_RE = re.compile(r"\b(subject|subjects|subindex|patient|patients|participant|user_id|userid|session|"
                      r"customer|well_id|wellid|device_id|group_id|groups|person|speaker|animal|site_id)\b", re.I)
TIME_RE = re.compile(r"\b(date|datetime|timestamp|time_index|year_month|trade_date)\b", re.I)
METRIC_NAME_RE = re.compile(r"(acc|auc|f1|score|precision|recall|sensitivity|specificity|rmse|mae|r2)", re.I)
SECRET_NAME_RE = re.compile(r"(api_?key|token|secret|password|passwd|auth|credential|access_key)", re.I)
SECRET_VALUE_RE = re.compile(
    r"^(sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}|xox[abpr]-[A-Za-z0-9\-]{10,}|"
    r"AIza[0-9A-Za-z_\-]{30,}|glpat-[A-Za-z0-9_\-]{20})$")
SECRET_SINKS = {"set_auth_token", "login", "set_api_key", "authenticate", "configure"}


@dataclass
class Finding:
    rule: str
    severity: str
    title: str
    message: str
    hint: str
    path: str
    line: int
    cell: Optional[int] = None
    snippet: str = ""

    def location(self) -> str:
        if self.cell is not None:
            return f"{self.path} [cell {self.cell}] line {self.line}"
        return f"{self.path}:{self.line}"


# --------------------------------------------------------------------------------------
# Source loading
# --------------------------------------------------------------------------------------

@dataclass
class Source:
    path: str
    tree: ast.Module
    lines: List[str]
    cell_starts: List[Tuple[int, int]] = field(default_factory=list)  # (first global line, cell index)
    parse_errors: List[str] = field(default_factory=list)

    def cell_of(self, line: int) -> Tuple[Optional[int], int]:
        if not self.cell_starts:
            return None, line
        cell, start = None, 1
        for s, c in self.cell_starts:
            if s <= line:
                cell, start = c, s
        return cell, line - start + 1


_MAGIC = re.compile(r"^\s*[%!?]")
_FLAGS = getattr(ast, "PyCF_ALLOW_TOP_LEVEL_AWAIT", 0) | ast.PyCF_ONLY_AST


def _clean(code: str) -> str:
    if code.lstrip().startswith("%%"):
        return "\n" * code.count("\n")
    return "\n".join("" if _MAGIC.match(l) else l for l in code.split("\n"))


def _parse(code: str, path: str) -> ast.Module:
    return compile(code, path, "exec", flags=_FLAGS, dont_inherit=True)


def load_source(path: str) -> Source:
    if path.endswith(".ipynb"):
        with open(path, encoding="utf-8") as f:
            nb = json.load(f)
        body: List[ast.stmt] = []
        lines: List[str] = []
        starts: List[Tuple[int, int]] = []
        errors: List[str] = []
        code_idx = 0
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = cell.get("source", "")
            src = "".join(src) if isinstance(src, list) else src
            code = _clean(src)
            start = len(lines) + 1
            starts.append((start, idx))
            cl = code.split("\n")
            lines.extend(cl)
            try:
                mod = _parse(code, path)
                ast.increment_lineno(mod, start - 1)
                body.extend(mod.body)
            except SyntaxError as e:
                errors.append(f"cell {idx}: {e.msg} (line {e.lineno})")
            code_idx += 1
        return Source(path, ast.Module(body=body, type_ignores=[]), lines, starts, errors)
    with open(path, encoding="utf-8", errors="replace") as f:
        code = f.read()
    try:
        tree = _parse(_clean(code), path)
        errs: List[str] = []
    except SyntaxError as e:
        tree, errs = ast.Module(body=[], type_ignores=[]), [f"{e.msg} (line {e.lineno})"]
    return Source(path, tree, code.split("\n"), [], errs)


# --------------------------------------------------------------------------------------
# AST helpers
# --------------------------------------------------------------------------------------

def call_name(node: ast.AST) -> str:
    """Name of the called function: foo(), mod.foo(), obj.foo() -> 'foo'."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def receiver(node: ast.Call) -> Optional[ast.AST]:
    return node.func.value if isinstance(node.func, ast.Attribute) else None


def names_in(node: Optional[ast.AST]) -> Set[str]:
    out: Set[str] = set()
    if node is None:
        return out
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 40:
            out.add(n.value)
    return out


_SPLIT_TOKENS = re.compile(r"[_\d]+|(?<=[a-z])(?=[A-Z])")
_TEST_TOKENS = {"test", "tst", "holdout", "te", "unseen", "xtest", "ytest", "dftest", "xte", "yte"}
_TRAIN_TOKENS = {"train", "tr", "trn", "xtrain", "ytrain", "dftrain", "xtr", "ytr", "training"}


def _tokens(name: str) -> List[str]:
    return [t.lower() for t in _SPLIT_TOKENS.split(name) if t]


_VAL_TOKENS = {"val", "valid", "validation", "va", "dev", "xval", "yval", "xva", "yva", "eval", "oof"}


def is_val_name(name: str) -> bool:
    return any(t in _VAL_TOKENS or t.startswith("valid") for t in _tokens(name))


def is_train_name(name: str) -> bool:
    return any(t in _TRAIN_TOKENS or t.startswith("train") for t in _tokens(name))


def is_test_name(name: str) -> bool:
    toks = _tokens(name)
    return any(t in _TEST_TOKENS or t.startswith("test") for t in toks) and not is_train_name(name)


def any_test(names: Iterable[str]) -> bool:
    return any(is_test_name(n) for n in names)


def target_names(t: ast.AST) -> List[str]:
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, (ast.Tuple, ast.List)):
        out: List[str] = []
        for e in t.elts:
            out.extend(target_names(e))
        return out
    if isinstance(t, ast.Starred):
        return target_names(t.value)
    return []


def first_arg(call: ast.Call) -> Optional[ast.AST]:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg in ("X", "x", "raw_documents", "data"):
            return kw.value
    return None


def const_float(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = const_float(node.operand)
        return -v if v is not None else None
    return None


def entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {c: s.count(c) / len(s) for c in set(s)}
    return -sum(p * math.log2(p) for p in freq.values())


def stmt_order(tree: ast.AST) -> List[ast.AST]:
    nodes = [n for n in ast.walk(tree) if hasattr(n, "lineno")]
    nodes.sort(key=lambda n: (n.lineno, getattr(n, "col_offset", 0)))
    return nodes


# --------------------------------------------------------------------------------------
# Analyzer
# --------------------------------------------------------------------------------------

class Analyzer:
    def __init__(self, src: Source):
        self.src = src
        self.findings: List[Finding] = []
        self.nodes = stmt_order(src.tree)
        self.calls = [n for n in self.nodes if isinstance(n, ast.Call)]
        self.var_class: Dict[str, str] = {}     # var -> constructor name
        self.test_vars: Set[str] = set()        # outputs of train_test_split in test position
        self.concat_with_test: Set[str] = set()
        self.text = "\n".join(src.lines)
        self._seen: Set[Tuple[str, int]] = set()

    # ---- reporting
    def add(self, rule: str, node: ast.AST, message: str, severity: Optional[str] = None):
        line = getattr(node, "lineno", 1)
        if (rule, line) in self._seen:
            return
        self._seen.add((rule, line))
        meta = RULES[rule]
        cell, local = self.src.cell_of(line)
        snippet = self.src.lines[line - 1].strip() if 0 < line <= len(self.src.lines) else ""
        if rule == "MS007":  # never echo the secret itself
            snippet = re.sub(r"(['\"])([^'\"]{4})[^'\"]{4,}\1", r"\1\2…redacted\1", snippet)
        self.findings.append(Finding(rule, severity or meta["severity"], meta["title"], message, meta["hint"],
                                     self.src.path, local, cell, snippet[:160]))

    # ---- passes
    def run(self) -> List[Finding]:
        self.collect_assignments()
        self.check_fit_before_split()
        self.check_fit_on_test()
        self.check_test_model_selection()
        self.check_grouped_random_split()
        self.check_secrets()
        self.check_hardcoded_metrics()
        self.check_in_sample_eval()
        self.check_threshold()
        self.findings.sort(key=lambda f: (f.cell if f.cell is not None else -1, f.line))
        return self.findings

    def collect_assignments(self):
        for n in self.nodes:
            if not isinstance(n, ast.Assign):
                continue
            tnames = [x for t in n.targets for x in target_names(t)]
            v = n.value
            if isinstance(v, ast.Call):
                cname = call_name(v)
                # x = StandardScaler(...)  /  x = make_pipeline(...) is fine (handled by CV)
                if cname in SCALERS | SELECTORS | SAMPLERS | CV_CLASSES | GROUP_AWARE:
                    for t in tnames:
                        self.var_class[t] = cname
                if cname in SPLIT_FUNCS and len(tnames) >= 2:
                    # X_tr, X_te, y_tr, y_te = train_test_split(X, y)  -> odd positions are test
                    for i, t in enumerate(tnames):
                        if i % 2 == 1 and not is_val_name(t):
                            self.test_vars.add(t)
                if cname == "concat" and any_test(names_in(v)):
                    self.concat_with_test.update(tnames)
                if cname in ("append", "vstack", "concatenate", "hstack") and any_test(names_in(v)):
                    self.concat_with_test.update(tnames)

    def is_testish(self, node: Optional[ast.AST]) -> bool:
        ns = names_in(node)
        return bool(ns & self.test_vars) or any_test(n for n in ns if n.isidentifier())

    def first_split_line(self) -> Optional[int]:
        lines = []
        for c in self.calls:
            cn = call_name(c)
            if cn in SPLIT_FUNCS or cn in CV_FUNCS or cn in CV_CLASSES or cn in GROUP_AWARE:
                lines.append(c.lineno)
            if cn == "split" and isinstance(receiver(c), (ast.Name, ast.Call)):
                lines.append(c.lineno)
        return min(lines) if lines else None

    def _estimator_class(self, call: ast.Call) -> str:
        """Class behind obj.fit(...) / Class().fit(...) / Class(...).fit_resample(...)."""
        r = receiver(call)
        if isinstance(r, ast.Call):
            return call_name(r)
        if isinstance(r, ast.Name):
            return self.var_class.get(r.id, "")
        return ""

    # MS001 / MS002 / MS003 / MS011
    def check_fit_before_split(self):
        split_line = self.first_split_line()
        for c in self.calls:
            cn = call_name(c)
            if cn not in ("fit", "fit_transform", "fit_resample", "fit_sample"):
                # bare function selectors: SelectKBest is a class, but mutual_info_classif(X, y) is a function
                continue
            cls = self._estimator_class(c)
            if not cls:
                continue
            arg = first_arg(c)
            argnames = names_in(arg)
            if any(is_train_name(n) for n in argnames if n.isidentifier()) or self.is_testish(arg):
                continue  # fitted on train (fine) or on test (MS005 handles it)
            if argnames & self.concat_with_test:
                self.add("MS011", c, f"{cls}.{cn}() is fitted on a frame that concatenates train and test.")
                continue
            if split_line is None or c.lineno >= split_line:
                continue
            if cls in SAMPLERS:
                self.add("MS003", c, f"{cls}.{cn}() runs on the full dataset before it is split "
                                     f"(split/CV first appears on line {self.src.cell_of(split_line)[1]}).")
            elif cls in SELECTORS:
                self.add("MS002", c, f"{cls}.{cn}() sees all rows (including future test rows) before the split.")
            elif cls in SCALERS:
                self.add("MS001", c, f"{cls}.{cn}() is fitted on all rows before the split.")

    def _owners(self) -> Dict[int, ast.AST]:
        """Map node id -> innermost enclosing function (None for module level)."""
        owner: Dict[int, ast.AST] = {}

        def visit(node: ast.AST, fn):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    owner[id(child)] = fn
                    visit(child, child)
                else:
                    owner[id(child)] = fn
                    visit(child, fn)
        visit(self.src.tree, None)
        return owner

    # MS005
    def check_fit_on_test(self):
        for c in self.calls:
            cn = call_name(c)
            if cn not in ("fit", "fit_transform", "fit_resample", "partial_fit"):
                continue
            arg = first_arg(c)
            if arg is None or not self.is_testish(arg):
                continue
            if any(is_train_name(n) for n in names_in(arg) if n.isidentifier()):
                continue
            if isinstance(arg, ast.Name) and arg.id in self.concat_with_test:
                continue
            self.add("MS005", c, f".{cn}() is called on '{ast.unparse(arg) if hasattr(ast, 'unparse') else 'test data'}'.")

    # MS004
    def check_test_model_selection(self):
        # (a) eval_set / validation_data containing test data
        for c in self.calls:
            for kw in c.keywords:
                if kw.arg in ("eval_set", "validation_data", "valid_sets", "evals", "eval_dataset") and self.is_testish(kw.value):
                    es = any(k.arg in ("early_stopping_rounds", "callbacks", "early_stopping") for k in c.keywords) or \
                         "early_stopping" in self.text or "EarlyStopping" in self.text
                    self.add("MS004", c, f"'{kw.arg}' points at test data"
                             + (" and early stopping is enabled: the stopping round is chosen on the test set."
                                if es else "."), severity=None if es else "warning")
        # (b) taint: values derived from test data driving scheduler/early-stopping/best-checkpoint logic
        scopes: List[ast.AST] = [n for n in ast.walk(self.src.tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        scopes.append(self.src.tree)
        owner = self._owners()
        for scope in scopes:
            tainted: Set[str] = set()
            body_nodes = [n for n in stmt_order(scope) if owner.get(id(n)) is scope or
                          (scope is self.src.tree and owner.get(id(n)) is None)]
            for n in body_nodes:
                if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    value = n.value
                    if value is None:
                        continue
                    rhs = names_in(value)
                    is_eval = isinstance(value, ast.Call) and re.search(r"(eval|score|predict|valid|test|loss|metric|accuracy)",
                                                                         call_name(value), re.I)
                    if (rhs & tainted) or (is_eval and (any_test(x for x in rhs if x.isidentifier()) or rhs & self.test_vars)):
                        targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                        for t in targets:
                            tainted.update(target_names(t))
                elif isinstance(n, ast.Call) and tainted:
                    cn = call_name(n)
                    argn = set()
                    for a in list(n.args) + [k.value for k in n.keywords]:
                        argn |= names_in(a)
                    if cn == "step" and argn & tainted:
                        self.add("MS004", n, f"'{ast.unparse(n.func) if hasattr(ast, 'unparse') else cn}()' is driven by a "
                                             f"metric computed on test data.")
                    if re.search(r"early_?stop", cn, re.I) and argn & tainted:
                        self.add("MS004", n, "Early stopping is driven by a metric computed on test data.")
                elif isinstance(n, ast.Compare) and tainted:
                    ns = names_in(n)
                    if ns & tainted and any(re.search(r"best", x, re.I) for x in ns if x.isidentifier()):
                        self.add("MS004", n, "The 'best' model/checkpoint is chosen with a metric computed on test data.")

    # MS006
    def check_grouped_random_split(self):
        uses_group_aware = any(call_name(c) in GROUP_AWARE for c in self.calls) or \
            any(k.arg == "groups" for c in self.calls for k in c.keywords)
        if uses_group_aware:
            return
        code_wo_comments = "\n".join(l.split("#")[0] for l in self.src.lines)
        group_hit = GROUP_RE.search(code_wo_comments)
        time_hit = TIME_RE.search(code_wo_comments)
        if not (group_hit or time_hit):
            return
        for c in self.calls:
            cn = call_name(c)
            if cn in SPLIT_FUNCS:
                if any(k.arg == "shuffle" and isinstance(k.value, ast.Constant) and k.value.value is False for k in c.keywords):
                    continue
            elif cn in CV_FUNCS or cn in ("KFold", "StratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit",
                                          "RepeatedKFold", "RepeatedStratifiedKFold"):
                pass
            else:
                continue
            what = f"'{group_hit.group(1)}'" if group_hit else f"time column '{time_hit.group(1)}'"
            self.add("MS006", c, f"{cn}() splits rows at random, but the code references {what}: "
                                 "correlated rows can land on both sides of the split.")

    # MS007
    def check_secrets(self):
        for c in self.calls:
            if call_name(c) in SECRET_SINKS:
                for a in list(c.args) + [k.value for k in c.keywords]:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and len(a.value) >= 16 and " " not in a.value:
                        self.add("MS007", a, f"A literal credential is passed to {call_name(c)}().")
            for k in c.keywords:
                if k.arg and SECRET_NAME_RE.search(k.arg) and self._looks_secret(k.value):
                    self.add("MS007", k.value, f"A literal credential is passed as '{k.arg}='.")
        for n in self.nodes:
            if isinstance(n, ast.Assign):
                names = [x for t in n.targets for x in target_names(t)]
                if any(SECRET_NAME_RE.search(x) for x in names) and self._looks_secret(n.value):
                    self.add("MS007", n, f"'{names[0]}' is assigned a literal credential.")
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and SECRET_VALUE_RE.match(n.value.strip()) \
                    and any(ch.isdigit() for ch in n.value) and entropy(n.value.strip()) >= 3.0:
                self.add("MS007", n, "String literal matches a known API-key format.")
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store):
                pass
        # os.environ["X_TOKEN"] = "literal"
        for n in self.nodes:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) and SECRET_NAME_RE.search(" ".join(
                    x for x in names_in(t) if isinstance(x, str))) for t in n.targets) and self._looks_secret(n.value):
                self.add("MS007", n, "A literal credential is written into the environment.")

    @staticmethod
    def _looks_secret(v: ast.AST) -> bool:
        if not (isinstance(v, ast.Constant) and isinstance(v.value, str)):
            return False
        s = v.value.strip()
        if SECRET_VALUE_RE.match(s) and any(ch.isdigit() for ch in s) and entropy(s) >= 3.0:
            return True
        return len(s) >= 20 and " " not in s and "/" not in s[:8] and entropy(s) >= 3.5 and not s.startswith("<") \
            and not s.upper() == s.replace("_", "").upper() == s and "YOUR" not in s.upper()

    # MS008
    def check_hardcoded_metrics(self):
        for n in self.nodes:
            if not isinstance(n, ast.Assign):
                continue
            names = [x for t in n.targets for x in target_names(t)]
            if not any(METRIC_NAME_RE.search(x) for x in names):
                continue
            seq = n.value
            if isinstance(seq, ast.Call) and seq.args and call_name(seq) in ("array", "asarray", "tensor", "Series"):
                seq = seq.args[0]
            if isinstance(seq, (ast.List, ast.Tuple)) and len(seq.elts) >= 4:
                vals = [const_float(e) for e in seq.elts]
                if all(v is not None for v in vals) and all(0.0 <= v <= 1.0 for v in vals) and len(set(vals)) > 1:
                    self.add("MS008", n, f"'{names[0]}' is a hand-typed list of {len(vals)} metric values.")

    # MS009
    METRICS = {"accuracy_score", "roc_auc_score", "f1_score", "precision_score", "recall_score", "roc_curve",
               "confusion_matrix", "classification_report", "mean_squared_error", "mean_absolute_error", "r2_score",
               "log_loss", "balanced_accuracy_score", "average_precision_score", "precision_recall_curve",
               "matthews_corrcoef", "cohen_kappa_score", "root_mean_squared_error", "auc", "ConfusionMatrixDisplay",
               "RocCurveDisplay"}

    def check_in_sample_eval(self):
        owner = self._owners()
        fitted: Dict[Tuple[int, str], str] = {}      # (scope id, model var) -> data var
        preds: Dict[Tuple[int, str], ast.Call] = {}  # (scope id, prediction var) -> predict call
        for n in self.nodes:
            scope = id(owner.get(id(n)))
            self._register_fit(n, scope, fitted)
            if isinstance(n, ast.Call):
                cn, r, arg = call_name(n), receiver(n), first_arg(n)
                if isinstance(r, ast.Name) and isinstance(arg, ast.Name):
                    if cn == "score" and fitted.get((scope, r.id)) == arg.id and not self.is_testish(arg):
                        self.add("MS009", n, f"'{r.id}' is scored on '{arg.id}', the data it was fitted on.")
                if cn in self.METRICS:
                    used = set()
                    for a in list(n.args) + [k.value for k in n.keywords]:
                        used |= names_in(a)
                        for sub in ast.walk(a):
                            if isinstance(sub, ast.Call) and id(sub) in self._inline_preds:
                                self._report_in_sample(self._inline_preds[id(sub)])
                    for (sc, var), pc in preds.items():
                        if sc == scope and var in used:
                            self._report_in_sample(pc)
            if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Call, ast.Subscript)):
                pc = n.value.value if isinstance(n.value, ast.Subscript) else n.value
                while isinstance(pc, ast.Subscript):
                    pc = pc.value
                if isinstance(pc, ast.Call) and self._is_in_sample_predict(pc, scope, fitted):
                    for t in n.targets:
                        for v in target_names(t):
                            preds[(scope, v)] = pc
        return None

    @property
    def _inline_preds(self) -> Dict[int, ast.Call]:
        if not hasattr(self, "_ip"):
            owner = self._owners()
            fitted: Dict[Tuple[int, str], str] = {}
            self._ip: Dict[int, ast.Call] = {}
            for n in self.nodes:
                scope = id(owner.get(id(n)))
                self._register_fit(n, scope, fitted)
                if isinstance(n, ast.Call) and self._is_in_sample_predict(n, scope, fitted):
                    self._ip[id(n)] = n
        return self._ip

    def _register_fit(self, n: ast.AST, scope: int, fitted) -> None:
        """Record model->data for `m.fit(X, y)` and `m = Est(...).fit(X, y)`."""
        if isinstance(n, ast.Call) and call_name(n) == "fit":
            r, arg = receiver(n), first_arg(n)
            if isinstance(r, ast.Name) and isinstance(arg, ast.Name) and \
                    self.var_class.get(r.id, "") not in SCALERS | SELECTORS | SAMPLERS:
                fitted[(scope, r.id)] = arg.id
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and call_name(n.value) == "fit":
            r, arg = receiver(n.value), first_arg(n.value)
            if isinstance(r, ast.Call) and isinstance(arg, ast.Name) and \
                    call_name(r) not in SCALERS | SELECTORS | SAMPLERS:
                for t in n.targets:
                    for v in target_names(t):
                        fitted[(scope, v)] = arg.id

    def _is_in_sample_predict(self, c: ast.Call, scope: int, fitted) -> bool:
        r, arg = receiver(c), first_arg(c)
        return (call_name(c) in ("predict", "predict_proba", "decision_function") and isinstance(r, ast.Name)
                and isinstance(arg, ast.Name) and fitted.get((scope, r.id)) == arg.id and not self.is_testish(arg))

    def _report_in_sample(self, pc: ast.Call):
        r, arg = receiver(pc), first_arg(pc)
        self.add("MS009", pc, f"'{r.id}' is evaluated on '{arg.id}', the same data it was fitted on, "
                              "and the result feeds a metric.")

    # MS010
    def check_threshold(self):
        uses_predict = any(call_name(c) == "predict" for c in self.calls)
        if not uses_predict:
            return
        for n in self.nodes:
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
                left_names = {x for x in names_in(n.left) if isinstance(x, str) and x.isidentifier()}
                if not any(re.search(r"prob|proba|confidence|score", x, re.I) for x in left_names):
                    continue
                v = const_float(n.comparators[0])
                if v is None:
                    rn = names_in(n.comparators[0])
                    consts = [self._const_of(x) for x in rn]
                    v = next((x for x in consts if x is not None), None)
                if v is not None and 0 < v < 1 and abs(v - 0.5) > 1e-9:
                    self.add("MS010", n, f"Predictions are thresholded at {v:g}, while the reported metrics come from "
                                         ".predict() (threshold 0.5).")

    def _const_of(self, name: str) -> Optional[float]:
        for n in self.nodes:
            if isinstance(n, ast.Assign) and any(name in target_names(t) for t in n.targets):
                return const_float(n.value)
        return None


# --------------------------------------------------------------------------------------
# Driver / output
# --------------------------------------------------------------------------------------

def scan_file(path: str) -> Tuple[List[Finding], List[str]]:
    src = load_source(path)
    return Analyzer(src).run(), src.parse_errors


def iter_files(paths: Sequence[str]) -> Iterable[str]:
    skip = {".git", "node_modules", ".venv", "venv", "__pycache__", ".ipynb_checkpoints", "site-packages", "build", "dist"}
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in dirs if d not in skip]
                for f in sorted(files):
                    if f.endswith((".py", ".ipynb")):
                        yield os.path.join(root, f)
        elif os.path.exists(p):
            yield p


COLORS = {"error": "\033[31m", "warning": "\033[33m", "info": "\033[36m"}
BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"


def render_text(findings: List[Finding], n_files: int, color: bool) -> str:
    def c(s, code):
        return f"{code}{s}{RESET}" if color else s
    out = []
    for f in findings:
        out.append(f"{c(f.location(), BOLD)}  {c(f.severity.upper(), COLORS[f.severity])} {f.rule} {f.title}")
        out.append(f"    {f.message}")
        if f.snippet:
            out.append(c(f"    > {f.snippet}", DIM))
        out.append(f"    fix: {f.hint}")
        out.append("")
    counts = {s: sum(1 for f in findings if f.severity == s) for s in ("error", "warning", "info")}
    summary = (f"{n_files} file(s) scanned: {counts['error']} error(s), {counts['warning']} warning(s), "
               f"{counts['info']} info")
    out.append(c(summary, BOLD) if findings else c("No evaluation red flags found in " + f"{n_files} file(s). "
               "(Static checks can't prove a pipeline is leak-free.)", BOLD))
    return "\n".join(out)


def _gh_data(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _gh_prop(s: str) -> str:
    return _gh_data(s).replace(":", "%3A").replace(",", "%2C")


def render_github(findings: List[Finding]) -> str:
    level = {"error": "error", "warning": "warning", "info": "notice"}
    lines = []
    for f in findings:
        msg = _gh_data(f"{f.message} Fix: {f.hint}")
        loc = f"file={_gh_prop(f.path)}" + (f",line={f.line}" if f.cell is None else "")
        title = f"{f.rule} {f.title}" + (f" (cell {f.cell} line {f.line})" if f.cell is not None else "")
        lines.append(f"::{level[f.severity]} {loc},title={_gh_prop(title)}::{msg}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="ml-skeptic", description="Find data leakage and inflated metrics in ML code.")
    ap.add_argument("paths", nargs="*", default=["."], help=".py / .ipynb files or directories")
    ap.add_argument("--format", choices=["text", "json", "github"], default="text")
    ap.add_argument("--fail-on", choices=["error", "warning", "info", "never"], default="error",
                    help="exit with code 1 if a finding at or above this severity is found")
    ap.add_argument("--select", help="comma-separated rule ids to run (default: all)")
    ap.add_argument("--ignore", help="comma-separated rule ids to skip")
    ap.add_argument("--explain", metavar="RULE", help="print the explanation of a rule and exit")
    ap.add_argument("--list-rules", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--version", action="version", version=f"ml-skeptic {__version__}")
    a = ap.parse_args(argv)

    if a.list_rules or a.explain:
        for rid, r in RULES.items():
            if a.explain and rid != a.explain.upper():
                continue
            print(f"{rid}  [{r['severity']}]  {r['title']}\n       {r['hint']}\n")
        return 0

    files = list(iter_files(a.paths))
    sel = {x.strip().upper() for x in a.select.split(",")} if a.select else None
    ign = {x.strip().upper() for x in a.ignore.split(",")} if a.ignore else set()
    findings: List[Finding] = []
    errors: List[str] = []
    for p in files:
        try:
            fs, perr = scan_file(p)
        except Exception as e:  # never crash a CI run on one odd file
            errors.append(f"{p}: could not analyse ({e.__class__.__name__}: {e})")
            continue
        errors.extend(f"{p}: skipped unparsable code - {m}" for m in perr)
        findings.extend(f for f in fs if (sel is None or f.rule in sel) and f.rule not in ign)

    if a.format == "json":
        print(json.dumps({"version": __version__, "files": len(files), "findings": [asdict(f) for f in findings],
                          "notes": errors}, indent=2))
    elif a.format == "github":
        out = render_github(findings)
        if out:
            print(out)
        print(render_text(findings, len(files), color=False))
    else:
        color = sys.stdout.isatty() and not a.no_color and not os.environ.get("NO_COLOR")
        for e in errors:
            print(f"note: {e}", file=sys.stderr)
        print(render_text(findings, len(files), color))

    if a.fail_on == "never":
        return 0
    thr = SEVERITY_ORDER[a.fail_on]
    return 1 if any(SEVERITY_ORDER[f.severity] >= thr for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
