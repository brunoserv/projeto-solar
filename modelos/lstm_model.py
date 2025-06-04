from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.callbacks import EarlyStopping
import numpy as np

def reshape_para_lstm(X):
    return np.reshape(X, (X.shape[0], 1, X.shape[1]))

def treinar_modelo_lstm(X_train, y_train, X_val, y_val):
    X_train_lstm = reshape_para_lstm(X_train)
    X_val_lstm = reshape_para_lstm(X_val)

    model = Sequential()
    model.add(LSTM(64, activation='tanh', input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model.fit(X_train_lstm, y_train, validation_data=(X_val_lstm, y_val), epochs=100, batch_size=32, verbose=0, callbacks=[early_stop])

    return model
