from xgboost import XGBRegressor

def treinar_modelo_xgboost(X_train, y_train):
    modelo = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    modelo.fit(X_train, y_train)
    return modelo
