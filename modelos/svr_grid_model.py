from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV

def treinar_modelo_svr_grid(X_train, y_train):
    parametros = {
        'C': [1, 10, 100],
        'epsilon': [0.1, 0.2, 0.5],
        'gamma': ['scale', 'auto'],
        'kernel': ['rbf']
    }

    grid_search = GridSearchCV(
        estimator=SVR(),
        param_grid=parametros,
        scoring='neg_mean_squared_error',
        cv=5,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)
    print("Melhores parâmetros encontrados:", grid_search.best_params_)

    return grid_search.best_estimator_
