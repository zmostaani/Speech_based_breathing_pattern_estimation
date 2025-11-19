#!/usr/bin/env python
# debug me with
# python -m IPython --pdb -- train.py -vvv generated/config_model_13.py --debug
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from functools import partial
from bob.extension import rc
import json
from collections import defaultdict

from sklearn.metrics import mean_squared_error
import os
import errno

import itertools
import pickle

from glob import glob

from global_config import *
import utils



class NumpyArrayEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NumpyArrayEncoder, self).default(obj)

def prepare_out_formatted_csv(original_df, filename, predictions):
    filenames = original_df["filename"][
        original_df["filename"].str.match(filename)
    ].values
    if len(filenames) > len(predictions.flatten()):
        filenames = filenames[: len(predictions)]
    timeFrames = original_df["timeFrame"][
        original_df["filename"].str.match(filename)
    ].values
    if len(timeFrames) > len(predictions.flatten()):
        timeFrames = timeFrames[: len(predictions)]

    df_out = pd.DataFrame(
        data={
            "filename": filenames,
            "timeFrame": timeFrames,
            "prediction": predictions,
        },
        columns=["filename", "timeFrame", "prediction"],
    )
    df_out["prediction"] = df_out["prediction"].round(5)
    return df_out


def find_ind_shift(label, prediction, original_df, filename):
    num_samples = len(label)
    # time_frame = np.array(original_df["timeFrame"])
    # separate the part of original_df belonging to this file only
    time_frame = np.array(
        original_df["timeFrame"][
            original_df["filename"].str.match(filename.split("/")[-1])
        ].values
    )[: len(label)]
    corr_time_frame = np.linspace(
        -time_frame[-1], time_frame[-1], (2 * num_samples) - 1
    )
    np_corr = np.correlate(label, prediction, "full")
    t_shift = corr_time_frame[np_corr.argmax()]
    t_range = time_frame[1] - time_frame[0]
    ind_shift = int(t_shift / t_range)
    if np.abs(ind_shift) > 1500:
        ind_shift = 0
    return ind_shift

def mean_subtract_scale(x, drange=[-1, 1]):
    min_r = drange[0]
    max_r = drange[1]
    x = x - np.mean(x)
    scaled_x = ((max_r - min_r) * (x - np.min(x)) / (np.max(x) - np.min(x))) + min_r
    return scaled_x

def save_pickled_predictions(data, file_name, group):
    with open(file_name, "wb") as f:
        pickle.dump(data, f)
    print(f"predictions and metrics for group {group} is saved in {file_name}")
    return


def save_original_predictions(
    ds, group, model, evaluate_dir, batch_size, verbose, gradient=None, loo=None,
):
    all_labels = []
    all_filenames = []

    all_predictions = []
    all_pearson = []
    all_mse = []
    # all_loss = []
    df_out_csv = pd.DataFrame()

    for data in ds:
        filename = data["audio_name"].numpy().decode()
        all_filenames.append(filename)

        if gradient:
            labels = data["label"][:, 0]
        else:
            labels = data["label"]
        all_labels.append(labels)

        predictions = model.predict(
            data["audio"], batch_size=batch_size, verbose=verbose
        )[:, 0]

        all_predictions.append(predictions)
        pearson = np.corrcoef(labels, predictions)[0, 1]
        all_pearson.append(pearson)

        mse = mean_squared_error(labels, predictions)
        all_mse.append(mse)

        # loss = model.loss_functions[0](labels, predictions).numpy()
        # all_loss.append(loss)

    # save predictions, labels, pearson, and loss to csv file.
    df_out_csv["filename"] = all_filenames
    df_out_csv["label"] = all_labels
    df_out_csv["prediction"] = all_predictions
    df_out_csv["pearson"] = all_pearson
    df_out_csv["mse"] = all_mse
    # df_out_csv["loss"] = all_loss
    try:
        os.makedirs(evaluate_dir)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise
    predictions_file_name = f"{evaluate_dir}/predictions_{group}_original.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name


def save_original_predictions_on_all(
    ds, group, model, evaluate_dir, batch_size, verbose, loo=None
):
    all_filenames = []
    all_predictions = []
    df_out_csv = pd.DataFrame()

    for data in ds:
        filename = data["audio_name"].numpy().decode()
        all_filenames.append(filename)

        predictions = model.predict(
            data["audio"], batch_size=batch_size, verbose=verbose
        )[:, 0]

        all_predictions.append(predictions)

    # save predictions, labels, pearson, and loss to csv file.
    df_out_csv["filename"] = all_filenames
    df_out_csv["prediction"] = all_predictions
    predictions_file_name = f"{evaluate_dir}/predictions_{group}_original.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name


def save_fused_predictions(
    all_filenames, all_labels, all_predictions, save_dir, group, setup
):
    all_pearson = []
    all_mse = []
    all_loss = []
    df_out_csv = pd.DataFrame()

    for i in range(len(all_filenames)):
        labels = all_labels[i]
        predictions = all_predictions[i]
        pearson = np.corrcoef(labels, predictions)[0, 1]
        all_pearson.append(pearson)

        mse = mean_squared_error(labels, predictions)
        all_mse.append(mse)

    df_out_csv["filename"] = all_filenames
    df_out_csv["label"] = all_labels
    df_out_csv["prediction"] = all_predictions
    df_out_csv["pearson"] = all_pearson
    df_out_csv["mse"] = all_mse
    predictions_file_name = f"{save_dir}/predictions_{group}_{setup}.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name


def save_fused_predictions_on_all(
    all_filenames, all_predictions, save_dir, group, setup
):
    df_out_csv = pd.DataFrame()

    df_out_csv["filename"] = all_filenames
    df_out_csv["prediction"] = all_predictions

    predictions_file_name = f"{save_dir}/predictions_{group}_{setup}.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name


def save_shifted_predictions_metrics(prediction_file, original_df):

    with open(prediction_file, "rb") as f:
        predictions_file = pickle.load(f)

    evaluate_dir = os.path.dirname(prediction_file)
    original_file_name = os.path.basename(prediction_file).split(".")[0]
    group = original_file_name.split("_")[1]
    setup = original_file_name.split("_")[-1]

    metrics = defaultdict(dict)
    all_labels = []
    all_filenames = []

    all_predictions_original = []
    all_predictions_shifted = []

    all_pearson_original = []
    all_pearson_shifted = []

    all_mse_original = []
    all_mse_shifted = []

    # all_loss_original = []
    # all_loss_shifted = []

    df_out_csv = pd.DataFrame()

    for i in range(len(predictions_file["filename"])):

        # retrieve original information
        filename = predictions_file.loc[i]["filename"]
        all_filenames.append(filename)

        labels = predictions_file.loc[i]["label"]
        all_labels.append(labels)

        predictions = predictions_file.loc[i]["prediction"]
        all_predictions_original.append(predictions)

        pearson = predictions_file.loc[i]["pearson"]
        all_pearson_original.append(pearson)

        mse = predictions_file.loc[i]["mse"]
        all_mse_original.append(mse)

        # loss = predictions_file.loc[i]["loss"]
        # all_loss_original.append(loss)

        metrics["pearson"][filename] = pearson
        metrics["mse"][filename] = mse
        # metrics["loss"][filename] = loss

        ind_shift = find_ind_shift(labels, predictions, original_df, filename)

        predictions_shifted = np.roll(predictions, ind_shift)
        all_predictions_shifted.append(predictions_shifted)

        pearson_shifted = np.corrcoef(labels, predictions_shifted)[0, 1]
        all_pearson_shifted.append(pearson_shifted)

        mse_shifted = mean_squared_error(labels, predictions_shifted)
        all_mse_shifted.append(mse_shifted)

        # loss_shifted = model.loss_functions[0](labels, predictions_shifted).numpy()
        # all_loss_shifted.append(loss_shifted)

        metrics["ind_shift"][filename] = ind_shift
        metrics["pearson_shifted"][filename] = pearson_shifted
        metrics["mse_shifted"][filename] = mse_shifted
        # metrics["loss_shifted"][filename] = loss_shifted

    for name, metric_dict in metrics.items():
        metrics[name]["average"] = np.mean(list(metric_dict.values()))

    df_out_csv["filename"] = all_filenames
    df_out_csv["label"] = all_labels
    df_out_csv["prediction"] = all_predictions_shifted
    df_out_csv["pearson"] = all_pearson_shifted
    df_out_csv["mse"] = all_mse_shifted
    # df_out_csv["loss"] = all_loss_shifted

    predictions_file_name = f"{evaluate_dir}/{original_file_name}_shifted.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    # Finding one pearson coeficient by concatanating all labels and predictions
    all_labels = list(itertools.chain.from_iterable(all_labels))

    all_predictions_original = list(
        itertools.chain.from_iterable(all_predictions_original)
    )
    pearson_on_all_original = np.corrcoef(all_labels, all_predictions_original)[0, 1]
    mse_on_all_original = mean_squared_error(all_labels, all_predictions_original)
    metrics["pearson"]["on_all"] = pearson_on_all_original
    metrics["mse"]["on_all"] = mse_on_all_original

    all_predictions_shifted = list(
        itertools.chain.from_iterable(all_predictions_shifted)
    )
    pearson_on_all_shifted = np.corrcoef(all_labels, all_predictions_shifted)[0, 1]
    mse_on_all_shifted = mean_squared_error(all_labels, all_predictions_shifted)

    metrics["pearson_shifted"]["on_all"] = pearson_on_all_shifted
    metrics["mse_shifted"]["on_all"] = mse_on_all_shifted

    # save metrics for all groups
    metrics_json_file = f"{evaluate_dir}/metrics_{group}_{setup}.json"
    with open(metrics_json_file, "w") as f:
        json.dump(metrics, f, indent=4, cls=NumpyArrayEncoder)
    print(f"metrics for group {group} are saved in {metrics_json_file}.")

    return metrics


def save_scaled_predictions(prediction_file, original_df, scale_mode="one"):

    with open(prediction_file, "rb") as f:
        predictions_file = pickle.load(f)

    evaluate_dir = os.path.dirname(prediction_file)
    original_file_name = os.path.basename(prediction_file).split(".")[0]
    group = original_file_name.split("_")[1]

    all_labels = []
    all_filenames = []

    all_predictions = []
    all_pearson = []
    all_mse = []
    # all_loss = []
    df_out_csv = pd.DataFrame()

    for i in range(len(predictions_file["filename"])):

        # retrieve original information
        filename = predictions_file.loc[i]["filename"]
        all_filenames.append(filename)

        labels = predictions_file.loc[i]["label"]
        all_labels.append(labels)

        if scale_mode == "one":
            drange = [-1, 1]
        elif scale_mode == "label":
            drange = [min(labels), max(labels)]
        else:
            print(f"ERROR: scale mode {scale_mode} is not defined.")

        predictions = predictions_file.loc[i]["prediction"]
        predictions = mean_subtract_scale(predictions, drange)
        all_predictions.append(predictions)

        pearson = np.corrcoef(labels, predictions)[0, 1]
        all_pearson.append(pearson)

        mse = mean_squared_error(labels, predictions)
        all_mse.append(mse)

        # loss = model.loss_functions[0](labels, predictions).numpy()
        # all_loss.append(loss)

    df_out_csv["filename"] = all_filenames
    df_out_csv["label"] = all_labels
    df_out_csv["prediction"] = all_predictions
    df_out_csv["pearson"] = all_pearson
    df_out_csv["mse"] = all_mse
    # df_out_csv["loss"] = all_loss

    predictions_file_name = f"{evaluate_dir}/predictions_{group}_scaled-{scale_mode}.pkl"
    save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name


def save_required_format(prediction_file, original_df):

    with open(prediction_file, "rb") as f:
        predictions_file = pickle.load(f)

    df_out_formatted_csv = pd.DataFrame()
    evaluate_dir = os.path.dirname(prediction_file)
    original_file_name = os.path.basename(prediction_file).split(".")[0]
    group = original_file_name.split("_")[1]
    setup = original_file_name.split("_")[2:]
    if len(setup) > 1:
        new = ""
        for item in list("_".join(setup)):
            new += item
        setup = new
    else:
        setup = setup[0]

    for i in range(len(predictions_file["filename"])):

        # retrieve original information
        filename = predictions_file.loc[i]["filename"]

        predictions = predictions_file.loc[i]["prediction"]

        df_out_utterance = prepare_out_formatted_csv(
            original_df, filename=filename.split("/")[-1], predictions=predictions
        )
        df_out_formatted_csv = df_out_formatted_csv.append(
            df_out_utterance, ignore_index=True
        )

    pred_file_name = f"{evaluate_dir}/{task_name}_{feature_set}.test.{team_name}_{str(submission_index)}_{group}_{setup}.csv"
    df_out_formatted_csv.to_csv(pred_file_name, index=False)
    print(
        f"predictions in requested format for group {group} are saved in {pred_file_name}."
    )
    return


def evaluate_method(
    df,
    original_df,
    win,
    gradient,
    group,
    filelist,
    model,
    evaluate_dir,
    database_name,
    train_mode,
    verbose,
    batch_size,
    debug,
):

    if len(database_name) == 2:
        dss = []
        for i, database in enumerate(database_name):
            ds = utils.get_predict_dataset(df[i], win=win, group=group, filelist=filelist[i], database_name=database, gradient=gradient,).prefetch(
                tf.data.experimental.AUTOTUNE
            )
            dss.append(ds)
        ds = dss[0].concatenate(dss[1])
    else:
        ds = utils.get_predict_dataset(df, win=win, group=group, filelist=filelist, database_name=database_name, gradient=gradient,).prefetch(
            tf.data.experimental.AUTOTUNE
        )
    if debug:
        ds = ds.take(1)

    metrics_original = defaultdict(dict)
    if group != "test":
        predictions_original = save_original_predictions(
            ds=ds,
            group=group,
            model=model,
            evaluate_dir=evaluate_dir,
            batch_size=batch_size,
            verbose=verbose,
            gradient=gradient,
        )
        metrics_original = save_shifted_predictions_metrics(
            predictions_original, original_df
        )

        predictions_file_name = save_scaled_predictions(
            predictions_original, original_df, scale_mode="one"
        )
        _ = save_shifted_predictions_metrics(predictions_file_name, original_df)

        predictions_file_name = save_scaled_predictions(
            predictions_original, original_df, scale_mode="label"
        )
        _ = save_shifted_predictions_metrics(predictions_file_name, original_df)

    elif not train_mode:
        predictions_original = save_original_predictions(
            ds, group, model, evaluate_dir, batch_size, verbose, gradient
        )
        metrics_original = save_shifted_predictions_metrics(
            predictions_original, original_df
        )
        save_required_format(predictions_original, original_df)

        predictions_file_name = save_scaled_predictions(
            predictions_original, original_df, scale_mode="one"
        )
        _ = save_shifted_predictions_metrics(predictions_file_name, original_df)

        predictions_file_name = save_scaled_predictions(
            predictions_original, original_df, scale_mode="label"
        )
        _ = save_shifted_predictions_metrics(predictions_file_name, original_df)
    elif train_mode == "on_all":
        predictions_original = save_original_predictions_on_all(
            ds, group, model, evaluate_dir, batch_size, verbose
        )
        save_required_format(predictions_original, original_df)

    return metrics_original


