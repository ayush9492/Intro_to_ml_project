import os, time
import numpy      as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import LabelEncoder
from src.preprocessor import split

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


EPOCHS     = 10
BATCH_SIZE = 512
LR         = 1e-3


def train_deep_models(X_bin, y_bin, X_multi, y_multi, seed=42) -> dict:
    tf.random.set_seed(seed)
    results = {}

    model_builders = {
        "1D-CNN": _build_cnn,
        "LSTM":   _build_lstm,
    }

    n_multi_classes = len(np.unique(y_multi))

    for name, builder in model_builders.items():
        print(f"\n    ▸ {name}")

        Xtr_b, Xte_b, ytr_b, yte_b = split(X_bin, y_bin, seed=seed)
        n_features = Xtr_b.shape[1]

        Xtr_b_r = Xtr_b.values.reshape(-1, n_features, 1)
        Xte_b_r = Xte_b.values.reshape(-1, n_features, 1)

        model_b = builder(n_features, n_classes=1, task="binary")
        cb_list = _callbacks(name, task="binary")

        t0 = time.time()
        model_b.fit(Xtr_b_r, ytr_b,
                    validation_split=0.1,
                    epochs=EPOCHS, batch_size=BATCH_SIZE,
                    callbacks=cb_list, verbose=0)
        train_time_b = time.time() - t0

        y_prob_b = model_b.predict(Xte_b_r, verbose=0).ravel()
        y_pred_b = (y_prob_b >= 0.5).astype(int)
        model_b.save(f"results/models/{name.lower().replace('-','')}_binary.keras")

        Xtr_m, Xte_m, ytr_m, yte_m = split(X_multi, y_multi, seed=seed)
        Xtr_m_r = Xtr_m.values.reshape(-1, n_features, 1)
        Xte_m_r = Xte_m.values.reshape(-1, n_features, 1)

        model_m = builder(n_features, n_classes=n_multi_classes, task="multi")
        cb_list_m = _callbacks(name, task="multi")

        t0 = time.time()
        model_m.fit(Xtr_m_r, ytr_m,
                    validation_split=0.1,
                    epochs=EPOCHS, batch_size=BATCH_SIZE,
                    callbacks=cb_list_m, verbose=0)
        train_time_m = time.time() - t0

        y_prob_m = model_m.predict(Xte_m_r, verbose=0)
        y_pred_m = np.argmax(y_prob_m, axis=1)
        model_m.save(f"results/models/{name.lower().replace('-','')}_multi.keras")

        results[name] = {
            "binary":  dict(y_true=yte_b, y_pred=y_pred_b, y_prob=y_prob_b,
                            train_time=train_time_b),
            "multi":   dict(y_true=yte_m, y_pred=y_pred_m,
                            train_time=train_time_m),
        }
        print(f"      Binary  train time: {train_time_b:.1f}s")
        print(f"      Multi   train time: {train_time_m:.1f}s")

    return results

def _build_cnn(n_features: int, n_classes: int, task: str) -> tf.keras.Model:
    inp = layers.Input(shape=(n_features, 1))
    x = layers.Conv1D(64, kernel_size=3, activation="relu", padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, padding="same")(x)
    x = layers.Conv1D(128, kernel_size=3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out, loss, act = _output_head(n_classes, task)
    output = layers.Dense(*out, activation=act)(x)
    model = models.Model(inp, output)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss=loss, metrics=["accuracy"])
    return model


def _build_lstm(n_features: int, n_classes: int, task: str) -> tf.keras.Model:
    inp = layers.Input(shape=(n_features, 1))
    x = layers.LSTM(128, return_sequences=True)(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    out, loss, act = _output_head(n_classes, task)
    output = layers.Dense(*out, activation=act)(x)
    model = models.Model(inp, output)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss=loss, metrics=["accuracy"])
    return model


def _output_head(n_classes, task):
    if task == "binary":
        return (1,), "binary_crossentropy", "sigmoid"
    else:
        return (n_classes,), "sparse_categorical_crossentropy", "softmax"


def _callbacks(name, task):
    monitor = "val_loss"
    cb = [
        callbacks.EarlyStopping(monitor=monitor, patience=5,
                                restore_best_weights=True, verbose=0),
        callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5,
                                    patience=3, verbose=0),
    ]
    return cb
