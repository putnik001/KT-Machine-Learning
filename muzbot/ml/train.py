"""Этапы 3-5. Обучение нейросети, сохранение структуры (json) и весов (h5).

Обучение «контрастное»: берём батч из B пар (запрос, правильный текст сущности). Для каждого запроса
правильный текст — «свой», остальные B-1 текстов батча — чужие. Сеть учится так, чтобы запрос был
ближе к своему тексту, чем к чужим (InfoNCE-потеря). Так получаем пространство, в котором работает поиск.

Запуск: python -m ml.train --catalog artifacts/tracks.csv --out artifacts --epochs 20
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from core.text import ALPHABET, MAX_LEN
from ml.dataset import Dataset, build_dataset, describe
from ml.metrics import recall_at_k, suggest_min_score
from ml.model import build_encoder

STRUCTURE_FILE = "model_structure.json"      # этап 4: структура модели
WEIGHTS_FILE = "model_weights.weights.h5"    # этап 5: веса модели


def embed(encoder, x):
    return encoder.predict(x, batch_size=1024, verbose=0)


def contrastive_loss(q_emb, d_emb, ids, temperature):
    logits = tf.matmul(q_emb, d_emb, transpose_b=True) / temperature
    # если в батч попали два запроса к одной сущности — это не «чужие», их из потери исключаем
    same = tf.cast(tf.equal(ids[:, None], ids[None, :]), tf.float32) - tf.eye(tf.shape(ids)[0])
    logits = logits - 1e9 * same
    labels = tf.range(tf.shape(ids)[0])
    loss_q = keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
    loss_d = keras.losses.sparse_categorical_crossentropy(labels, tf.transpose(logits), from_logits=True)
    return tf.reduce_mean(loss_q + loss_d) / 2.0


def fit(ds: Dataset, epochs=20, batch_size=256, lr=2e-3, temperature=0.05, patience=3, verbose=True):
    encoder = build_encoder()
    docs_tf = tf.constant(ds.docs_x)
    opt = keras.optimizers.Adam(lr)
    opt.build(encoder.trainable_variables)

    @tf.function
    def train_step(q, ids):
        d = tf.gather(docs_tf, ids)
        with tf.GradientTape() as tape:
            loss = contrastive_loss(encoder(q, training=True), encoder(d, training=True), ids, temperature)
        grads = tape.gradient(loss, encoder.trainable_variables)
        opt.apply_gradients(zip(grads, encoder.trainable_variables))
        return loss

    history = {"loss": [], "val_R@1": [], "val_R@5": []}
    best, best_weights, wait = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        batches = (
            tf.data.Dataset.from_tensor_slices((ds.xTrain, ds.yTrain))
            .shuffle(len(ds.xTrain), seed=epoch)
            .batch(batch_size, drop_remainder=True)
            .prefetch(tf.data.AUTOTUNE)
        )
        losses = [float(train_step(q, ids)) for q, ids in batches]
        d_emb = embed(encoder, ds.docs_x)
        val = recall_at_k(embed(encoder, ds.xVal), d_emb, ds.yVal)
        history["loss"].append(float(np.mean(losses)))
        history["val_R@1"].append(val["R@1"])
        history["val_R@5"].append(val["R@5"])
        if verbose:
            print(f"epoch {epoch:2d}  loss {history['loss'][-1]:.4f}  val R@1 {val['R@1']:.3f}  R@5 {val['R@5']:.3f}")
        if val["R@1"] > best:
            best, best_weights, wait = val["R@1"], encoder.get_weights(), 0
        else:
            wait += 1
            if wait >= patience:
                print("ранняя остановка: val R@1 не растёт")
                break
    encoder.set_weights(best_weights)  # возвращаем лучшие веса, а не последние
    return encoder, history


def evaluate(encoder, ds: Dataset):
    d_emb = embed(encoder, ds.docs_x)
    q_val = embed(encoder, ds.xVal)
    return {
        "val": recall_at_k(q_val, d_emb, ds.yVal),
        "test": recall_at_k(embed(encoder, ds.xTest), d_emb, ds.yTest),
        "min_score": suggest_min_score(q_val, d_emb, ds.yVal),
    }


def save_artifacts(encoder, out_dir, metrics=None, history=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / STRUCTURE_FILE).write_text(encoder.to_json(), encoding="utf-8")   # этап 4
    encoder.save_weights(out / WEIGHTS_FILE)                                  # этап 5
    config = {"max_len": MAX_LEN, "alphabet": ALPHABET, "out_dim": int(encoder.output_shape[-1])}
    if metrics:
        config["min_score"] = metrics["min_score"]
        (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if history:
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="artifacts/tracks.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    ds = build_dataset(args.catalog)
    print(describe(ds))
    encoder, history = fit(ds, epochs=args.epochs, batch_size=args.batch)
    metrics = evaluate(encoder, ds)
    print("метрики:", json.dumps(metrics, ensure_ascii=False))
    print("сохранено в", save_artifacts(encoder, args.out, metrics, history))


if __name__ == "__main__":
    main()
