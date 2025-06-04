from sklearn.linear_model import Ridge

def treinar_modelo_ridge(X_train, y_train):
    modelo = Ridge(
        alpha=1.0,         # Regularização L2 padrão
        solver='auto',     # Escolhe automaticamente o melhor solver
        random_state=42
    )
    modelo.fit(X_train, y_train)
    return modelo
