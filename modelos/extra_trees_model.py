# extra_trees_model.py

from sklearn.ensemble import ExtraTreesRegressor

def treinar_modelo_extra_trees(X_train, y_train):
    modelo = ExtraTreesRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',  # ✅ Correção aqui
        bootstrap=False,
        random_state=42,
        n_jobs=-1
    )
    modelo.fit(X_train, y_train)
    return modelo
