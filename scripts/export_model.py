"""Export a fitted scikit-learn text classifier for litscan-2's relevance filter.

The pipeline must be

    Pipeline([("tfidf", TfidfVectorizer(...)),
              ("clf", CalibratedClassifierCV(<binary linear model>, method="sigmoid"))])

with word unigrams, raw term counts and L2 norm, which is all the Rust side
implements. The production model is LinearSVC; any binary estimator with a
single-row `coef_` (LogisticRegression, SGDClassifier, ...) exports the same way.
The second entry of `classes_` is the "relevant" class.

Run from the repo, so `litscan_2` is importable for the check:

    uv run --with scikit-learn==<training version> --with safetensors \
        python scripts/export_model.py model.pkl out/ --check abstracts.txt

`--check` takes one text per line and fails if litscan-2 and scikit-learn
disagree by more than 1e-9 on any of them.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from safetensors.numpy import save_file
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

SKLEARN_DEFAULT_PATTERN = r"(?u)\b\w\w+\b"

# TfidfVectorizer settings the Rust code can reproduce: name -> allowed value.
REQUIRED = {
    "analyzer": "word",
    "ngram_range": (1, 1),
    "sublinear_tf": False,
    "norm": "l2",
    "strip_accents": None,
    "preprocessor": None,
    "tokenizer": None,
    "binary": False,
    "use_idf": True,
}


def check_pipeline(p):
    """Return (tfidf, calibrated) or exit with every reason the model can't be exported."""
    problems = []
    if not (isinstance(p, Pipeline) and len(p.steps) == 2):
        sys.exit(f"expected a 2-step Pipeline(TfidfVectorizer, CalibratedClassifierCV), got {p!r}")
    tfidf, cal = p.steps[0][1], p.steps[1][1]
    if not isinstance(tfidf, TfidfVectorizer):
        problems.append(f"step 1 is {type(tfidf).__name__}, not TfidfVectorizer")
    else:
        for name, want in REQUIRED.items():
            got = getattr(tfidf, name)
            if (tuple(got) if name == "ngram_range" else got) != want:
                problems.append(f"TfidfVectorizer {name}={got!r}, must be {want!r}")
        if tfidf.token_pattern != SKLEARN_DEFAULT_PATTERN:
            print(f"warning: token_pattern {tfidf.token_pattern!r} is passed to Rust's regex "
                  "crate as written; check the output with --check", file=sys.stderr)
    if not isinstance(cal, CalibratedClassifierCV):
        problems.append(f"step 2 is {type(cal).__name__}, not CalibratedClassifierCV")
    else:
        if cal.method != "sigmoid":
            problems.append(f"calibration method={cal.method!r}, must be 'sigmoid'")
        if len(cal.classes_) != 2:
            problems.append(f"{len(cal.classes_)} classes, must be 2")
        est = cal.calibrated_classifiers_[0].estimator
        if getattr(est, "coef_", None) is None or est.coef_.shape[0] != 1:
            problems.append(f"{type(est).__name__} is not a binary linear model with coef_")
    if problems:
        sys.exit("cannot export:\n  " + "\n  ".join(problems))
    return tfidf, cal


def export(p, out: Path):
    tfidf, cal = check_pipeline(p)
    folds = cal.calibrated_classifiers_
    n_features = len(tfidf.vocabulary_)
    coef = np.vstack([f.estimator.coef_.ravel() for f in folds]).astype(np.float64)
    tensors = {
        "coef": coef,
        "idf": tfidf.idf_.astype(np.float64),
        "intercept": np.array([f.estimator.intercept_[0] for f in folds], dtype=np.float64),
        "sigmoid_a": np.array([f.calibrators[0].a_ for f in folds], dtype=np.float64),
        "sigmoid_b": np.array([f.calibrators[0].b_ for f in folds], dtype=np.float64),
    }
    assert coef.shape == (len(folds), n_features), coef.shape
    meta = {
        "sklearn_version": sklearn.__version__,
        "n_folds": len(folds),
        "n_features": n_features,
        "classes": [c.item() if hasattr(c, "item") else c for c in cal.classes_],
        "vocabulary": {k: int(v) for k, v in tfidf.vocabulary_.items()},
        "tfidf_config": {
            "lowercase": tfidf.lowercase,
            "strip_accents": tfidf.strip_accents,
            "token_pattern": tfidf.token_pattern,
            "ngram_range": list(tfidf.ngram_range),
            "analyzer": tfidf.analyzer,
            "stop_words": tfidf.stop_words if tfidf.stop_words is None or isinstance(tfidf.stop_words, str)
            else sorted(tfidf.stop_words),
            "sublinear_tf": tfidf.sublinear_tf,
            "norm": tfidf.norm,
            "smooth_idf": tfidf.smooth_idf,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"))
    (out / "model_metadata.json").write_text(json.dumps(meta))
    print(f"wrote {out}/model.safetensors and model_metadata.json "
          f"({len(folds)} folds, {n_features} features, classes {meta['classes']})")


def check(p, out: Path, texts_path: Path):
    import litscan_2

    texts = [t for t in texts_path.read_text().splitlines() if t.strip()]
    model = litscan_2.get_filter_model(str(out / "model.safetensors"), str(out / "model_metadata.json"))
    want = p.predict_proba(texts)[:, 1]
    got = np.array([model.py_classify(t).proba[1] for t in texts])
    worst = float(np.abs(want - got).max())
    print(f"checked {len(texts)} texts, max |sklearn - litscan-2| = {worst:.2e}")
    if worst > 1e-9:
        sys.exit("litscan-2 does not reproduce this model")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="fitted Pipeline saved with joblib.dump or pickle")
    ap.add_argument("out", type=Path, help="directory for model.safetensors and model_metadata.json")
    ap.add_argument("--check", type=Path, metavar="TEXTS", help="file of texts, one per line")
    args = ap.parse_args()
    p = joblib.load(args.model)  # joblib.load also reads plain pickles
    export(p, args.out)
    if args.check:
        check(p, args.out, args.check)


if __name__ == "__main__":
    main()
