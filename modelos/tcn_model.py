from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer
from tensorflow.keras.layers import Conv1D, Dropout, Flatten
from tensorflow.keras.optimizers import Adam

def reshape_para_tcn(X):
    return X.reshape((X.shape[0], X.shape[1], 1))  # (amostras, passos, canais)

def treinar_modelo_tcn(X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
    X_train_tcn = reshape_para_tcn(X_train)
    X_val_tcn = reshape_para_tcn(X_val)

    model = Sequential([
        InputLayer(input_shape=(X_train_tcn.shape[1], 1)),
        Conv1D(64, kernel_size=3, activation='relu', padding='causal'),
        Dropout(0.2),
        Conv1D(64, kernel_size=3, activation='relu', padding='causal'),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(1)
    ])

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    model.fit(X_train_tcn, y_train, validation_data=(X_val_tcn, y_val), epochs=epochs,
              batch_size=batch_size, verbose=1)

    return model
