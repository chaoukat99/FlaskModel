from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dropout, Dense
import os

app = Flask(__name__)

TRAIN_PATH = "../dataset/train_dataset.csv"
TEST_PATH = "../dataset/test_dataset.csv"
MODEL_PATH = "../tata_model.keras"

# -----------------------------
# Utility: Prepare Data
# -----------------------------
def prepare_training_data():
    dataset_train = pd.read_csv(TRAIN_PATH)
    training_set = dataset_train.iloc[:, 1:2].values

    sc = MinMaxScaler(feature_range=(0, 1))
    training_set_scaled = sc.fit_transform(training_set)

    X_train, y_train = [], []
    for i in range(60, len(training_set_scaled)):
        X_train.append(training_set_scaled[i-60:i, 0])
        y_train.append(training_set_scaled[i, 0])

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

    return X_train, y_train, sc


# -----------------------------
# Route: Home
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    message = None
    plot_url = None
    table = None

    if request.method == "POST":

        epochs = int(request.form["epochs"])
        batch_size = int(request.form["batch_size"])

        X_train, y_train, sc = prepare_training_data()

        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50))
        model.add(Dropout(0.2))
        model.add(Dense(units=1))

        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size)

        os.makedirs("model", exist_ok=True)
        model.save(MODEL_PATH)
        message = "✅ Model trained and saved"

        # -------- Prediction --------
        dataset_train = pd.read_csv(TRAIN_PATH)
        dataset_test = pd.read_csv(TEST_PATH)

        real_stock_price = dataset_test.iloc[:, 1:2].values
        dataset_total = pd.concat((dataset_train['Open'], dataset_test['Open']), axis=0)

        inputs = dataset_total[len(dataset_total)-len(dataset_test)-60:].values
        inputs = inputs.reshape(-1, 1)
        inputs = sc.transform(inputs)

        X_test = []
        for i in range(60, 60 + len(dataset_test)):
            X_test.append(inputs[i-60:i, 0])

        X_test = np.array(X_test)
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

        predicted_price = model.predict(X_test)
        predicted_price = sc.inverse_transform(predicted_price)

        # -------- Plot --------
        plt.figure(figsize=(10,5))
        plt.plot(real_stock_price, color="black", label="Real Price")
        plt.plot(predicted_price, color="green", label="Predicted Price")
        plt.legend()
        plt.title("Stock Price Prediction")
        plt.savefig("./static/plot.png")
        plt.close()

        plot_url = "plot.png"

        table = pd.DataFrame({
            "Real Price": real_stock_price.flatten(),
            "Predicted Price": predicted_price.flatten()
        }).to_html(classes="table table-striped", index=False)

    return render_template("index.html",
                           message=message,
                           plot_url=plot_url,
                           table=table)


if __name__ == "__main__":
    app.run(debug=True)
