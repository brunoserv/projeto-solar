from sklearn.linear_model import SGDRegressor

def treinar_modelo_sgd(X_train, y_train):
    modelo = SGDRegressor(max_iter=1000, tol=1e-3, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo
