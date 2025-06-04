from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor

def treinar_modelo_bagging(X_train, y_train):
    modelo = BaggingRegressor(
        estimator=DecisionTreeRegressor(),
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    modelo.fit(X_train, y_train)
    return modelo
