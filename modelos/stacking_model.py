# stacking_model.py
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor


def treinar_modelo_stacking(X_train, y_train):
    base_models = [
        ("ridge", Ridge(alpha=1.0)),
        ("tree", DecisionTreeRegressor(max_depth=5)),
        ("knn", KNeighborsRegressor(n_neighbors=5)),
    ]

    modelo = StackingRegressor(
        estimators=base_models,
        final_estimator=GradientBoostingRegressor(n_estimators=100, learning_rate=0.1),
        passthrough=True,
        n_jobs=-1
    )

    modelo.fit(X_train, y_train)
    return modelo
