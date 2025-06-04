from sklearn.linear_model import Lasso

def treinar_modelo_lasso(X_train, y_train):
    modelo = Lasso(alpha=1.0, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo
