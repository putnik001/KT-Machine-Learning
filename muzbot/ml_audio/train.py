"""Этапы 3-5 (аудио). Обучение нейросети, сохранение структуры (json) и весов (h5).

Контрастное обучение (NT-Xent): батч из B пар (a_i, b_i) — две испорченные версии одного места трека i.
Для каждого a_i «своя» пара b_i должна быть ближе, чем b_j других треков (и наоборот).
Размеченных данных не нужно: «учитель» — сам трек.

  python -m ml_audio.train --mels artifacts/mels --out artifacts --epochs 30
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from backend.audio_encoders import AUDIO_CONFIG_FILE, AUDIO_STRUCTURE_FILE, AUDIO_WEIGHTS_FILE, file_fingerprint
from core.audio import SEG_FRAMES
from ml_audio.dataset import PairSampler, Prefetcher, load_mels, split_ids
from ml_audio.evaluate import evaluate_encoder
from ml_audio.model import build_audio_encoder


def nt_xent(za, zb, temperature):
    logits = tf.matmul(za, zb, transpose_b=True) / temperature
    labels = tf.range(tf.shape(za)[0])
    l1 = keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
    l2 = keras.losses.sparse_categorical_crossentropy(labels, tf.transpose(logits), from_logits=True)
    return tf.reduce_mean(l1 + l2) / 2.0


def embed_fn(model):
    return lambda segs: model.predict(np.asarray(segs, np.float32)[..., None], batch_size=256, verbose=0)


def fit(mels, train_ids, val_ids, test_ids, epochs=30, steps=150, batch=128, lr=1e-3, temperature=0.1, verbose=True):
    model = build_audio_encoder()
    sampler = PairSampler(mels, train_ids, batch)
    feed = Prefetcher(sampler)
    sched = keras.optimizers.schedules.CosineDecay(lr, epochs * steps, alpha=0.05)
    opt = keras.optimizers.Adam(sched)

    @tf.function
    def train_step(a, b):
        with tf.GradientTape() as tape:
            z = model(tf.concat([a, b], axis=0), training=True)   # BatchNorm видит оба «вида» сразу
            loss = nt_xent(z[:tf.shape(a)[0]], z[tf.shape(a)[0]:], temperature)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    history = {"loss": [], "val_top1": [], "val_TAR": [], "val_FAR": []}
    best, best_w = -1.0, None
    for epoch in range(1, epochs + 1):
        losses = [float(train_step(*feed.next())) for _ in range(steps)]
        res = evaluate_encoder(embed_fn(model), mels, val_ids, val_ids, seed=0)["val"]  # один и тот же набор каждую эпоху
        history["loss"].append(float(np.mean(losses)))
        history["val_top1"].append(res["top1_no_threshold"])
        history["val_TAR"].append(res["TAR"])
        history["val_FAR"].append(res["FAR"])
        if verbose:
            print(f"epoch {epoch:2d}  loss {history['loss'][-1]:.4f}  val top1 {res['top1_no_threshold']:.3f}  "
                  f"TAR {res['TAR']:.3f}  FAR {res['FAR']:.3f}")
        score = res["top1_no_threshold"]  # критерий выбора лучших весов: top1 на val
        if score > best:
            best, best_w = score, model.get_weights()
    model.set_weights(best_w)  # лучшие веса, а не последние
    return model, history


def save_audio_artifacts(model, out_dir, metrics=None, history=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / AUDIO_STRUCTURE_FILE).write_text(model.to_json(), encoding="utf-8")   # этап 4
    model.save_weights(out / AUDIO_WEIGHTS_FILE)                                  # этап 5
    cfg = {"encoder": f"keras-audio:{file_fingerprint(out / AUDIO_WEIGHTS_FILE)}", "seg_frames": SEG_FRAMES}
    if metrics:
        cfg.update(metrics["thresholds"])
        cfg["metrics"] = {"val": metrics["val"], "test": metrics["test"]}
    (out / AUDIO_CONFIG_FILE).write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if history:
        (out / "audio_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mels", default="artifacts/mels")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    mels = load_mels(args.mels)
    train, val, test = split_ids(mels.keys())
    print(f"треков: train {len(train)}, val {len(val)}, test {len(test)}")
    model, history = fit(mels, train, val, test, args.epochs, args.steps, args.batch)
    metrics = evaluate_encoder(embed_fn(model), mels, val, test)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("сохранено в", save_audio_artifacts(model, args.out, metrics, history))


if __name__ == "__main__":
    main()
