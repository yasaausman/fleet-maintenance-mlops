"""The one pipeline object used for training AND serving: preprocessing + classifier.
It is fitted on training rows only; the API loads the same fitted object from MLflow."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fleet.features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


def make_pipeline(kind: str) -> Pipeline:
    pre = ColumnTransformer([
        # add_indicator keeps "this reading was missing" as information
        # (e.g. no earlier unplanned repair -> days_since_unplanned is missing).
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
    ], sparse_threshold=0)
    if kind == "logreg":
        clf = LogisticRegression(max_iter=2000, C=0.5)
    elif kind == "hgb":
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                             min_samples_leaf=80, l2_regularization=1.0,
                                             random_state=0)
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    return Pipeline([("pre", pre), ("clf", clf)])


def fit(kind: str, train_df):
    pipe = make_pipeline(kind)
    pipe.fit(train_df[FEATURES], train_df["label"])
    return pipe


def predict_proba(pipe, df):
    return pipe.predict_proba(df[FEATURES])[:, 1]
