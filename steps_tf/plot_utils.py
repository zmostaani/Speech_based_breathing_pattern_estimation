#!/usr/bin/env python
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import json


def find_criteria_pearson(predictions, thr=0.2, thr_range=0.01, criteria="lower"):
    if criteria == "lower":
        desired_pearson = predictions[predictions["pearson"] < thr]
    # if criteria == "higher":
    #     desired_pearson = predictions[predictions["pearson"] > thr]
    if criteria == "equal":
        desired_pearson = predictions[np.abs(predictions["pearson"] - thr) <= thr_range]
    if criteria == "max":
        desired_pearson = predictions[
            predictions["pearson"] == np.max(predictions["pearson"])
        ]
    if criteria == "min":
        desired_pearson = predictions[
            predictions["pearson"] == np.min(predictions["pearson"])
        ]
    return desired_pearson


def return_data_for_plot(prediction_data, pearson, shift=0.01):
    ind = prediction_data[prediction_data["pearson"] == pearson].index[0]
    filename = prediction_data["filename"][ind]
    label = prediction_data["label"][ind]
    prediction = prediction_data["prediction"][ind]

    raw = tf.io.read_file(filename)
    audio, sample_rate = tf.audio.decode_wav(
        raw, desired_channels=1,
    )
    # shift = 0.01
    frame_step = int(shift * float(sample_rate))
    audio = tf.reshape(audio, (audio.shape[0],))
    audio_frames = tf.signal.frame(
        audio, frame_length=frame_step, frame_step=frame_step
    )

    return filename, label, prediction, audio_frames


def plot_breathing(
    prediction,
    label,
    start,
    stop,
    shift,
    filename,
    pearson,
    out_dir,
    criteria,
    scaling,
    figsize,
    th=None,

):

    fig, ax = plt.subplots(1, constrained_layout=True, figsize=figsize)
    line1 = ax.plot(prediction[start:stop], "r", alpha=0.4, label="prediction")
    line2 = ax.plot(label[start:stop], alpha=1, label="ground truth", linewidth=2.0)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]

    plt.legend(lines, labels, numpoints=1, loc=1)

    time_start = start * shift
    time_stop = stop * shift
    num = 6
    labels = np.linspace(time_start, time_stop, num=num)
    labels = [f"{l:.1f}" for l in labels]
    locs = np.linspace(0, len(label[start:stop]), num=num)
    plt.xticks(locs, labels)
    plt.title("breathing signal")
    # plt.title(
    #     f"breathing for {filename} from {time_start}s to {time_stop}s. Pearson: {pearson:.4f}"
    # )
    plt.savefig(
        f"{out_dir}/breathing_{filename}_{scaling}_{criteria}_{th}.png",
        bbox_inches="tight",
    )
    plt.close()


def plot_speech(
    audio_frames,
    label,
    start,
    stop,
    shift,
    filename,
    pearson,
    out_dir,
    criteria,
    scaling,
    figsize,
    th=None,
):
    audio_cut = audio_frames[start:stop, :]
    audio_cut = tf.reshape(audio_cut, [-1])

    time_start = start * shift
    time_stop = stop * shift
    num = 6
    labels = np.linspace(time_start, time_stop, num=num)
    labels = [f"{l:.1f}" for l in labels]

    fig, (ax1, ax2) = plt.subplots(2, constrained_layout=True, figsize=figsize)
    plt.sca(ax1)
    ax1.plot(audio_cut, alpha=0.7, label="speech waveform")
    ax1.set_title("speech waveform")
    locs = np.linspace(0, len(audio_cut), num=num)
    plt.xticks(locs, labels)

    plt.sca(ax2)
    ax2.plot(label[start:stop], "r", label="breathing signal")
    ax2.set_title("breathing signal")
    locs = np.linspace(0, len(label[start:stop]), num=num)
    plt.xticks(locs, labels)

    # plt.suptitle(
    #     f"speech and breathing signal for {filename} from {time_start}s to {time_stop}s. Pearson: {pearson:.4f}",
    #     ha="center",
    #     va="bottom",
    # )
    plt.savefig(
        f"{out_dir}/speech_{filename}_{scaling}_{criteria}_{th}.png", bbox_inches="tight"
    )
    plt.close()


def plot_histogram(
    prediction,
    label,
    filename,
    pearson,
    out_dir,
    criteria,
    scaling,
    figsize,
    th=None,
):
    #     import matplotlib.pyplot as plt

    bins = np.linspace(-1, 1, 20)
    fig, ax = plt.subplots(1, constrained_layout=False, figsize=figsize)
    mean_pred = np.mean(prediction)
    mean_lab = np.mean(label)

    prediction_mean = prediction - mean_pred
    label_mean = label - mean_lab

    ax.hist([prediction_mean, label_mean], bins, label=["prediction", "ground truth"])
    plt.legend(loc="upper left")
    # plt.title(
    #     f"histogram for prediction and labels for breathing for {filename}. Pearson: {pearson:.4f}"
    # )
    plt.savefig(
        f"{out_dir}/histogram_{filename}_{scaling}_{criteria}_{th}.png",
        bbox_inches="tight",
    )
    plt.close()


def return_metrics_from_json(metrics_json_file):

    with open(metrics_json_file, "r") as f:
        metrics = json.load(f)

    mse_on_all = metrics["mse"]["on_all"]
    pearson_average = metrics["pearson"]["average"]
    pearson_on_all = metrics["pearson"]["on_all"]

    mse_shifted_on_all = metrics["mse_shifted"]["on_all"]
    pearson_shifted_average = metrics["pearson_shifted"]["average"]
    pearson_shifted_on_all = metrics["pearson_shifted"]["on_all"]

    return (
        mse_on_all,
        pearson_average,
        pearson_on_all,
        mse_shifted_on_all,
        pearson_shifted_average,
        pearson_shifted_on_all,
    )
