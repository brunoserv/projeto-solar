from sklearn.ensemble import RandomForestRegressor

def treinar_modelo_random_forest(X_train, y_train):
    modelo = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    modelo.fit(X_train, y_train)
    return modelo
