"""Реєстр архітектур турніру (~39 моделей, за статтею).

Єдиний інтерфейс: build(model_name, input_dim, n_classes) -> keras.Model
(для GMDH — окремий клас GMDHClassifier у train.py).

Родини: Dense (різні глибини/активації), Residual/BatchNorm, CNN_1D,
рекурентні (LSTM/GRU/Bi*), Attention, автокодувальник, TFHub-ембединги
(як у наявному застосунку — локальні Dense-обгортки, якщо hub недоступний),
МГУА (GMDH) Івахненка.

TensorFlow імпортується ліниво, щоб модулі даних/ознак працювали без TF.
"""
from __future__ import annotations

GMDH_NAME = "GMDH (МГУА)"

ALL_MODELS = [
    GMDH_NAME,
    # Dense / MLP
    "TF_Dense_Shallow", "TF_Dense_Standard", "TF_Dense_Deep", "TF_Dense_Ultra",
    "TF_Dense_Bottleneck", "TF_Dense_Pyramid", "TF_Dense_InvPyramid",
    "TF_Dense_BatchNorm", "TF_Dense_Dropout_Heavy", "TF_Dense_L2Reg",
    # Активації
    "TF_Dense_LeakyReLU", "TF_Dense_ELU", "TF_Dense_SELU", "TF_Dense_Tanh",
    "TF_Dense_PReLU", "TF_Dense_Swish", "TF_Dense_GELU",
    # Residual / Skip
    "TF_Deep_NeuralNetwork", "TF_Deep_Residual", "TF_Deep_BatchNorm",
    "TF_Wide_And_Deep", "TF_Wide_Linear",
    # CNN 1D
    "TF_CNN_1D_Small", "TF_CNN_1D_FeatureExtractor", "TF_CNN_1D_Deep",
    "TF_CNN_1D_MultiScale",
    # RNN
    "TF_RNN_LSTM_Sequential", "TF_RNN_GRU", "TF_RNN_BiLSTM", "TF_RNN_BiGRU",
    "TF_RNN_StackedLSTM", "TF_RNN_LSTM_Attention",
    # Attention / Special
    "TF_Attention_Simple", "TF_Attention_MultiHead", "TF_Autoencoder_Clf",
    "TF_Twin_Path",
    # TFHub-ембединги
    "TFHub_NNLM_En_Dim50", "TFHub_USE", "TFHub_Expert_BERT",
]


def resolve_models(requested: list) -> list:
    """Порожній список → повний реєстр; інакше — валідні імена у заданому порядку."""
    if not requested:
        return list(ALL_MODELS)
    known = set(ALL_MODELS)
    return [m for m in requested if m in known]


def build(model_name: str, input_dim: int, n_classes: int):
    """Створює скомпільовану Keras-модель. Для GMDH — див. train.py."""
    import tensorflow as tf  # lazy

    binary = n_classes <= 2
    out_units = 1 if binary else n_classes
    out_act = "sigmoid" if binary else "softmax"
    loss = "binary_crossentropy" if binary else "sparse_categorical_crossentropy"

    inp = tf.keras.layers.Input(shape=(input_dim,))
    x = _body(model_name, inp, input_dim, tf)
    out = tf.keras.layers.Dense(out_units, activation=out_act)(x)
    model = tf.keras.Model(inputs=inp, outputs=out)
    model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
    return model


def _body(n: str, inp, feature_count: int, tf):
    L = tf.keras.layers

    # ── Dense / MLP ──────────────────────────────────────────────────────
    if n == "TF_Dense_Shallow":
        x = L.Dense(32, activation="relu")(inp)
        return L.Dropout(0.2)(x)
    if n in ("TF_Dense_Standard", "TFHub_NNLM_En_Dim50", "TFHub_USE", "TFHub_Expert_BERT"):
        # TFHub-моделі — локальні Dense-обгортки (як у наявному застосунку):
        # табличні МВД-ознаки не є текстом для ембединг-енкодерів.
        x = L.Dense(64, activation="relu")(inp)
        x = L.Dense(32, activation="relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_Deep":
        x = inp
        for u in (128, 64, 32, 16):
            x = L.Dense(u, activation="relu")(x)
        return L.Dropout(0.3)(x)
    if n == "TF_Dense_Ultra":
        x = inp
        for u in (256, 128, 64, 32, 16, 8):
            x = L.Dense(u, activation="relu")(x)
        return L.Dropout(0.3)(x)
    if n == "TF_Dense_Bottleneck":
        x = L.Dense(128, activation="relu")(inp)
        x = L.Dense(16, activation="relu")(x)
        x = L.Dense(64, activation="relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_Pyramid":
        x = inp
        for u in (256, 128, 64, 32):
            x = L.Dense(u, activation="relu")(x)
        return L.Dropout(0.25)(x)
    if n == "TF_Dense_InvPyramid":
        x = inp
        for u in (32, 64, 128, 256):
            x = L.Dense(u, activation="relu")(x)
        return L.Dropout(0.25)(x)
    if n == "TF_Dense_BatchNorm":
        x = inp
        for u in (128, 64):
            x = L.Dense(u)(x)
            x = L.BatchNormalization()(x)
            x = L.Activation("relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_Dropout_Heavy":
        x = L.Dense(128, activation="relu")(inp)
        x = L.Dropout(0.5)(x)
        x = L.Dense(64, activation="relu")(x)
        return L.Dropout(0.5)(x)
    if n == "TF_Dense_L2Reg":
        reg = tf.keras.regularizers.l2(0.001)
        x = L.Dense(128, activation="relu", kernel_regularizer=reg)(inp)
        x = L.Dense(64, activation="relu", kernel_regularizer=reg)(x)
        return L.Dropout(0.2)(x)

    # ── Активаційні функції ──────────────────────────────────────────────
    if n == "TF_Dense_LeakyReLU":
        x = L.Dense(128)(inp)
        x = L.LeakyReLU(alpha=0.1)(x)
        x = L.Dense(64)(x)
        x = L.LeakyReLU(alpha=0.1)(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_ELU":
        x = L.Dense(128, activation="elu")(inp)
        x = L.Dense(64, activation="elu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_SELU":
        x = L.Dense(128, activation="selu", kernel_initializer="lecun_normal")(inp)
        x = L.Dense(64, activation="selu", kernel_initializer="lecun_normal")(x)
        return L.AlphaDropout(0.2)(x)
    if n == "TF_Dense_Tanh":
        x = L.Dense(128, activation="tanh")(inp)
        x = L.Dense(64, activation="tanh")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_PReLU":
        x = L.Dense(128)(inp)
        x = L.PReLU()(x)
        x = L.Dense(64)(x)
        x = L.PReLU()(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_Swish":
        x = L.Dense(128, activation="swish")(inp)
        x = L.Dense(64, activation="swish")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Dense_GELU":
        x = L.Dense(128, activation="gelu")(inp)
        x = L.Dense(64, activation="gelu")(x)
        return L.Dropout(0.2)(x)

    # ── Residual / Skip ──────────────────────────────────────────────────
    if n == "TF_Deep_NeuralNetwork":
        x = inp
        for u in (128, 64, 32):
            x = L.Dense(u, activation="relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Deep_Residual":
        x = L.Dense(64, activation="relu")(inp)
        for _ in range(2):
            res = x
            x = L.Dense(64, activation="relu")(x)
            x = L.Add()([x, res])
        return L.Dropout(0.2)(x)
    if n == "TF_Deep_BatchNorm":
        x = inp
        for u in (128, 64, 32):
            x = L.Dense(u)(x)
            x = L.BatchNormalization()(x)
            x = L.Activation("relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Wide_And_Deep":
        wide = L.Dense(32, activation="relu")(inp)
        deep = L.Dense(64, activation="relu")(inp)
        deep = L.Dense(32, activation="relu")(deep)
        x = L.Concatenate()([wide, deep])
        return L.Dropout(0.2)(x)
    if n == "TF_Wide_Linear":
        x = L.Dense(64, activation="relu")(inp)
        return L.Dropout(0.15)(x)

    # ── CNN 1D ───────────────────────────────────────────────────────────
    if n in ("TF_CNN_1D_Small", "TF_CNN_1D_FeatureExtractor",
             "TF_CNN_1D_Deep", "TF_CNN_1D_MultiScale"):
        r = L.Reshape((feature_count, 1))(inp)
        if n == "TF_CNN_1D_Small":
            x = L.Conv1D(16, 3, activation="relu", padding="same")(r)
            return L.GlobalMaxPooling1D()(x)
        if n == "TF_CNN_1D_FeatureExtractor":
            x = L.Conv1D(32, 3, activation="relu", padding="same")(r)
            x = L.GlobalMaxPooling1D()(x)
            return L.Dense(32, activation="relu")(x)
        if n == "TF_CNN_1D_Deep":
            x = L.Conv1D(32, 3, activation="relu", padding="same")(r)
            x = L.Conv1D(64, 3, activation="relu", padding="same")(x)
            x = L.Conv1D(32, 3, activation="relu", padding="same")(x)
            x = L.GlobalMaxPooling1D()(x)
            return L.Dropout(0.2)(x)
        # MultiScale
        a = L.Conv1D(32, 3, activation="relu", padding="same")(r)
        b = L.Conv1D(32, 5, activation="relu", padding="same")(r)
        c = L.Conv1D(32, 7, activation="relu", padding="same")(r)
        x = L.Add()([a, b, c])
        x = L.GlobalMaxPooling1D()(x)
        return L.Dropout(0.2)(x)

    # ── RNN / LSTM / GRU ─────────────────────────────────────────────────
    if n in ("TF_RNN_LSTM_Sequential", "TF_RNN_GRU", "TF_RNN_BiLSTM",
             "TF_RNN_BiGRU", "TF_RNN_StackedLSTM", "TF_RNN_LSTM_Attention"):
        # Проєкція на фіксовану форму 32×8, щоб Reshape не залежав
        # від розміру словника (фікс із наявного train.py)
        steps, feat = 32, 8
        proj = L.Dense(steps * feat, activation="relu")(inp)
        r = L.Reshape((steps, feat))(proj)
        if n == "TF_RNN_LSTM_Sequential":
            x = L.LSTM(32)(r)
        elif n == "TF_RNN_GRU":
            x = L.GRU(32)(r)
        elif n == "TF_RNN_BiLSTM":
            x = L.Bidirectional(L.LSTM(32))(r)
        elif n == "TF_RNN_BiGRU":
            x = L.Bidirectional(L.GRU(32))(r)
        elif n == "TF_RNN_StackedLSTM":
            x = L.LSTM(32, return_sequences=True)(r)
            x = L.LSTM(16)(x)
        else:  # LSTM + Attention
            seq = L.LSTM(32, return_sequences=True)(r)
            attn = L.Dense(1, activation="tanh")(seq)
            attn = L.Softmax(axis=1)(attn)
            x = L.Multiply()([seq, attn])
            x = L.GlobalAveragePooling1D()(x)
        x = L.Dense(16, activation="relu")(x)
        return L.Dropout(0.2)(x)

    # ── Attention / Special ──────────────────────────────────────────────
    if n == "TF_Attention_Simple":
        x = L.Dense(64, activation="relu")(inp)
        attn = L.Dense(64, activation="softmax")(x)
        x = L.Multiply()([x, attn])
        x = L.Dense(32, activation="relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Attention_MultiHead":
        steps, feat = 16, 8
        proj = L.Dense(steps * feat, activation="relu")(inp)
        r = L.Reshape((steps, feat))(proj)
        x = L.MultiHeadAttention(num_heads=4, key_dim=8)(r, r)
        x = L.GlobalAveragePooling1D()(x)
        x = L.Dense(32, activation="relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Autoencoder_Clf":
        x = L.Dense(64, activation="relu")(inp)
        x = L.Dense(16, activation="relu")(x)   # latent
        _dec = L.Dense(64, activation="relu")(x)
        _dec = L.Dense(feature_count, activation="linear")(_dec)
        x = L.Dense(32, activation="relu")(x)
        return L.Dropout(0.2)(x)
    if n == "TF_Twin_Path":
        p1 = L.Dense(64, activation="relu")(inp)
        p2 = L.Dense(64, activation="tanh")(inp)
        x = L.Concatenate()([p1, p2])
        x = L.Dense(32, activation="relu")(x)
        return L.Dropout(0.2)(x)

    # Fallback — стандартна мережа
    x = L.Dense(64, activation="relu")(inp)
    x = L.Dense(32, activation="relu")(x)
    return L.Dropout(0.2)(x)
