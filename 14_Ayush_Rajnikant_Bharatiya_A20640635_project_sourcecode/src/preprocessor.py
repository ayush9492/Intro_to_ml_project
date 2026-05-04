import numpy  as np
import pandas as pd
from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.utils            import shuffle


BENIGN_LABEL = "BENIGN"
TEST_SIZE    = 0.20
RANDOM_STATE = 42


def preprocess(df: pd.DataFrame):
    df = _clean(df)

    X = df.drop(columns=["Label"])
    y_raw = df["Label"].values

    y_bin = (y_raw != BENIGN_LABEL).astype(int)

    le = LabelEncoder()
    y_multi = le.fit_transform(y_raw)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    return X_scaled, y_bin, X_scaled.copy(), y_multi, le


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df[num_cols + ["Label"]].copy()

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    after = len(df)
    print(f"      Removed {before - after:,} rows (inf/nan/duplicates)")

    feature_cols = [c for c in df.columns if c != "Label"]
    zero_var = [c for c in feature_cols if df[c].std() == 0]
    if zero_var:
        df.drop(columns=zero_var, inplace=True)
        print(f"      Dropped {len(zero_var)} zero-variance features")

    return df.reset_index(drop=True)


def split(X, y, test_size=TEST_SIZE, seed=RANDOM_STATE):
    return train_test_split(X, y, test_size=test_size,
                            random_state=seed, stratify=y)

