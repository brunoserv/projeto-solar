from catboost import CatBoostRegressor

def treinar_modelo_catboost(X_train, y_train):
    modelo = CatBoostRegressor(
        iterations=100,
        learning_rate=0.1,
        depth=6,
        loss_function='RMSE',
        verbose=0,
        random_state=42
    )
    modelo.fit(X_train, y_train)
    return modelo
