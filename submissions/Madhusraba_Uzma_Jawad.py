# Authors - Uzma Shehzadi, Jawad Ali, Madhusraba Sinha

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor


def predict(train_df: pd.DataFrame, test_df: pd.DataFrame):
    # Target column
    target = 'z'
    y_train = train_df[target]
    X_train = train_df.drop(columns=[target], errors='ignore')
    X_test = test_df.drop(columns=[target], errors='ignore')

    # Classification or Regression
    unique_values = np.unique(y_train)
    is_classification = (
        len(unique_values) <= 20 and
        np.all(unique_values == unique_values.astype(int))
    )

    if is_classification:
        model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    else:
        model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42)

    # Train model
    pipeline = Pipeline([('scaler', StandardScaler()), ('model', model)])
    pipeline.fit(X_train, y_train) 
    predictions = pipeline.predict(X_test)

    return np.asarray(predictions).flatten()
