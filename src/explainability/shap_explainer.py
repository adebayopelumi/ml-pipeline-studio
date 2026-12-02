import numpy as np
import shap

# No shap.initjs(): it's only for notebook plots, and newer shap versions refuse
# to run it without IPython installed (as on Streamlit Cloud).

_TREE_MODELS = {
    "XGBClassifier", "XGBRegressor",
    "LGBMClassifier", "LGBMRegressor",
    "RandomForestClassifier", "RandomForestRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
}
_LINEAR_MODELS = {
    "LogisticRegression", "Ridge", "Lasso", "LinearRegression",
}


def _get_explainer(model, X_background):
    name = type(model).__name__
    if name in _TREE_MODELS:
        return shap.TreeExplainer(model)
    if name in _LINEAR_MODELS:
        return shap.LinearExplainer(model, X_background)
    # Fallback: KernelExplainer with k-means background (slow — capped at 50 samples)
    bg = shap.kmeans(X_background, min(10, X_background.shape[0]))
    fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
    return shap.KernelExplainer(fn, bg)


def _clean_names(preprocessor):
    try:
        return [
            n.replace("num__", "").replace("cat__", "")
            for n in preprocessor.get_feature_names_out()
        ]
    except Exception:
        return None


def _to_2d(raw, n_samples=None, class_index=None):
    """
    Collapse any SHAP output into a 2-D (samples × features) array.

    Per-class output is reduced to one class: `class_index` if given, otherwise
    the positive class for binary models and the mean absolute value across
    classes for multiclass models.
    """
    if hasattr(raw, "values"):          # shap.Explanation object
        raw = raw.values
    if isinstance(raw, list):           # older shap: one (samples × features) array per class
        raw = np.stack(raw, axis=-1)
    raw = np.asarray(raw)
    if raw.ndim != 3:
        return raw
    # shap >= 0.45 returns (samples, features, classes). Accept the older
    # (classes, samples, features) layout too.
    if n_samples is not None and raw.shape[0] != n_samples and raw.shape[1] == n_samples:
        raw = np.moveaxis(raw, 0, -1)
    if class_index is not None:
        return raw[:, :, class_index]
    if raw.shape[2] == 2:
        return raw[:, :, 1]
    return np.mean(np.abs(raw), axis=2)


def _expected_value(ev, class_index=None) -> float:
    """Baseline for the same class `_to_2d` picked."""
    ev = np.array(ev, dtype=float).ravel()
    if ev.size == 1:
        return float(ev[0])
    if class_index is None:
        class_index = 1 if ev.size == 2 else 0
    return float(ev[class_index])


def compute_shap_summary(model, X_test, preprocessor, max_samples: int = 200):
    """
    Compute SHAP values on a random sample of the test set.

    Returns
    -------
    shap_values : ndarray (n_samples, n_features)
    feature_names : list[str]
    X_sample : ndarray  — the rows used (needed for beeswarm colouring)
    """
    rng = np.random.default_rng(42)
    n = min(max_samples, X_test.shape[0])
    idx = rng.choice(X_test.shape[0], n, replace=False)
    X_sample = X_test[idx]

    # Densify — sparse matrices come from OneHotEncoder and break arithmetic later
    if hasattr(X_sample, "toarray"):
        X_sample = X_sample.toarray()

    explainer = _get_explainer(model, X_sample)

    # KernelExplainer is very slow — limit further
    if type(explainer).__name__ == "KernelExplainer":
        X_sample = X_sample[:50]

    raw = explainer.shap_values(X_sample)
    shap_vals = _to_2d(raw, n_samples=X_sample.shape[0])

    feature_names = _clean_names(preprocessor) or [f"f{i}" for i in range(shap_vals.shape[1])]
    return shap_vals, feature_names, X_sample


def compute_shap_single(model, X_single, preprocessor, class_index=None):
    """
    Compute SHAP values for one row (used by the Predict page waterfall chart).

    `class_index` picks which class to explain for classifiers; by default the
    positive class for binary models.

    Returns
    -------
    shap_vals : ndarray (n_features,)
    feature_names : list[str]
    expected_value : float
    """
    if hasattr(X_single, "toarray"):
        X_single = X_single.toarray()
    explainer = _get_explainer(model, X_single)
    raw = explainer.shap_values(X_single)
    shap_2d = _to_2d(raw, n_samples=X_single.shape[0], class_index=class_index)
    shap_vals = shap_2d[0]  # first (only) row

    expected_value = _expected_value(explainer.expected_value, class_index)

    feature_names = _clean_names(preprocessor) or [f"f{i}" for i in range(len(shap_vals))]
    return shap_vals, feature_names, expected_value
