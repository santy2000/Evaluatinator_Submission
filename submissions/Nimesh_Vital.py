"""
Author Names:
    - Nimesh Bhavsar
    - Vishal Yadav

Course: Introduction to Deep Learning
"""


import numpy as np
import pandas as pd


def _pick_target_and_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    target_col = "z" if "z" in train_df.columns else train_df.columns[-1]

    # If test_df accidentally contains the target, drop it safely.
    test_cols = [c for c in test_df.columns if c != target_col]

    feature_cols = [c for c in train_df.columns if c != target_col and c in test_cols]
    if not feature_cols:
        raise ValueError("No matching feature columns between train_df and test_df.")
    return target_col, feature_cols


def _looks_like_classification(y: pd.Series) -> bool:
    """
    Heuristic:
    - Non-numeric target -> classification
    - Numeric + integer-like + small #unique -> classification
    Otherwise -> regression
    """
    if not np.issubdtype(y.dtype, np.number):
        return True

    vals = y.dropna().to_numpy()
    if vals.size == 0:
        return False

    integer_like = np.all(np.isclose(vals, np.round(vals)))
    unique = np.unique(np.round(vals)).size
    return bool(integer_like and unique <= 20)


def predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    target_col, feature_cols = _pick_target_and_features(train_df, test_df)

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    y = train_df[target_col]

    # Imports inside predict() for evaluator compatibility
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
    from sklearn.kernel_approximation import RBFSampler
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.metrics import mean_squared_error, accuracy_score
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

    # Split feature columns by type (numeric + categorical)
    num_cols = [c for c in feature_cols if np.issubdtype(X_train[c].dtype, np.number)]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    # Decide task type
    is_clf = _looks_like_classification(y)

    # -------------------- Classification --------------------
    if is_clf:
        # Convert labels to numeric if possible, else factorize
        y_num = pd.to_numeric(y, errors="coerce")
        if y_num.isna().any():
            y_arr, _ = pd.factorize(y)
        else:
            y_arr = y_num.to_numpy()

        y_arr = np.asarray(y_arr).ravel()

        # FIX: removed n_jobs to avoid sklearn FutureWarning
        candidates = [
            ("logreg", Pipeline([
                ("prep", preprocessor),
                ("clf", LogisticRegression(
                    max_iter=5000,
                    solver="saga",
                    random_state=42
                ))
            ])),
            ("hgb_clf", Pipeline([
                ("prep", preprocessor),
                ("clf", HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=6,
                    max_iter=600,
                    min_samples_leaf=20,
                    l2_regularization=1e-3,
                    random_state=42
                ))
            ])),
        ]

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        best_model = None
        best_acc = -1.0
        for _, model in candidates:
            accs = []
            for tr, va in skf.split(X_train, y_arr):
                model.fit(X_train.iloc[tr], y_arr[tr])
                pred = model.predict(X_train.iloc[va])
                accs.append(accuracy_score(y_arr[va], pred))
            acc = float(np.mean(accs))
            if acc > best_acc:
                best_acc = acc
                best_model = model

        best_model.fit(X_train, y_arr)
        return np.asarray(best_model.predict(X_test)).ravel()

    # -------------------- Regression --------------------
    y_arr = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float).ravel()

    candidates = [
        ("rbf_ridge", Pipeline([
            ("prep", preprocessor),
            ("rbf", RBFSampler(gamma=1.0, n_components=1500, random_state=42)),
            ("ridge", Ridge(alpha=1e-4)),
        ])),
        ("poly_ridge", Pipeline([
            ("prep", preprocessor),
            ("poly", PolynomialFeatures(degree=6, include_bias=False)),
            ("ridge", Ridge(alpha=1e-4)),
        ])),
        ("hgb_reg", Pipeline([
            ("prep", preprocessor),
            ("hgb", HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=6,
                max_iter=700,
                min_samples_leaf=20,
                l2_regularization=1e-3,
                random_state=42
            ))
        ])),
    ]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    best_model = None
    best_mse = float("inf")
    for _, model in candidates:
        mses = []
        for tr, va in kf.split(X_train):
            model.fit(X_train.iloc[tr], y_arr[tr])
            pred = model.predict(X_train.iloc[va])
            mses.append(mean_squared_error(y_arr[va], pred))
        mse = float(np.mean(mses))
        if mse < best_mse:
            best_mse = mse
            best_model = model

    best_model.fit(X_train, y_arr)
    return np.asarray(best_model.predict(X_test), dtype=float).ravel()


