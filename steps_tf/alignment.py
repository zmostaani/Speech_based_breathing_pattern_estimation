import pandas as pd
import numpy as np
import pickle
import itertools
from collections import defaultdict
import json
import os

import utils
import utils_evaluation


def align_mean(all_filenames, predictions_1, predictions_2, original_df):

    mean_aligned_prediction_all = []
    df_out_formatted_csv = pd.DataFrame()

    for i, (prediction_1, prediction_2) in enumerate(zip(predictions_1, predictions_2)):
        filename = all_filenames[i]
        ind_shift = utils_evaluation.find_ind_shift(prediction_1, prediction_2, original_df)
        prediction_2_shifted = np.roll(prediction_2, ind_shift)

        mean_aligned_prediction = (
            np.array(prediction_2_shifted) + np.array(prediction_1)
        ) / 2
        mean_aligned_prediction_all.append(mean_aligned_prediction)

    return mean_aligned_prediction_all

def fusion(models_dir, models, database, setup='original', train_mode=None):
    root_dir = utils.load_root_dir(database)
    df, original_df = utils.csv_to_df(root_dir=root_dir, database_name=database)

    model_dir_1 = models_dir + models[0]
    model_dir_2 = models_dir + models[1]
    model_dir_fuse = models_dir + f"fuse_{models[0]}_{models[1]}"

    if not os.path.isdir(model_dir_fuse):
        os.makedirs(model_dir_fuse)
        print("created folder: ", model_dir_fuse)
    else:
        print("folder already exists: ", model_dir_fuse)


    for group in ("train", "devel", "test"):

        metrics = defaultdict(dict)
        df_out_csv = pd.DataFrame()

        predictions_file_name = f"{model_dir_1}/predictions_{group}_{setup}.pkl"
        with open(predictions_file_name, "rb") as f:
            predictions_file_1 = pickle.load(f)

        predictions_file_name = f"{model_dir_2}/predictions_{group}_{setup}.pkl"
        with open(predictions_file_name, "rb") as f:
            predictions_file_2 = pickle.load(f)

        all_filenames = []
        for filename in predictions_file_1["filename"]:
            all_filenames.append(filename)

        predictions_1 = predictions_file_1["prediction"]
        predictions_1_flat = list(itertools.chain.from_iterable(predictions_1))
        predictions_2 = predictions_file_2["prediction"]
        predictions_2_flat = list(itertools.chain.from_iterable(predictions_2))

        all_predictions = align_mean(
            all_filenames, predictions_1, predictions_2, original_df
        )

        # save the aligned version in new directory
        if group != "test":
            all_labels = []
            for labels in predictions_file_1["label"]:
                all_labels.append(labels)

            predictions_fused = utils_evaluation.save_fused_predictions(all_filenames, all_labels, all_predictions, model_dir_fuse, group, setup)
            metrics_fused = utils_evaluation.save_shifted_predictions_metrics(predictions_fused, original_df)

        elif not train_mode:
            all_labels = []
            for labels in predictions_file_1["label"]:
                all_labels.append(labels)

            predictions_fused = utils_evaluation.save_fused_predictions(all_filenames, all_labels, all_predictions, model_dir_fuse, group, setup)
            metrics_fused = utils_evaluation.save_shifted_predictions_metrics(predictions_fused, original_df)
            utils_evaluation.save_required_format(predictions_fused, original_df)

        elif train_mode == "on_all":
            predictions_fused = utils_evaluation.save_fused_predictions_on_all(all_filenames, all_predictions, model_dir_fuse, group, setup)
            utils_evaluation.save_required_format(predictions_fused, original_df)

if __name__ == "__main__":
    models_dir = "/path_to_models/"
    models = ["model_37_corr2_mse", "model_33_corr2_mse"]
    database = 'philips_ds'
    setup = "original"
    train_mode = None

    fusion(models_dir=models_dir, models=models, database=database, setup=setup, train_mode=train_mode)
