from sklearn.tree import DecisionTreeRegressor

def treinar_modelo_decision_tree(X_train, y_train):
    modelo = DecisionTreeRegressor(
        criterion='squared_error',
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    modelo.fit(X_train, y_train)
    return modelo
