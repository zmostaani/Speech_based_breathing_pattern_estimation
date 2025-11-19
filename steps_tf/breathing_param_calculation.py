#!/usr/bin/env python

import breathing_param_utils
import os
import pickle
import numpy as np
import itertools
import json
from collections import defaultdict
from utils_evaluation import NumpyArrayEncoder


def prepare_breathing_parameters(model_dir, group, setup, lookahead=50, sample_rate=25):
#     database = 'ucl'
#     predictions_original = f"{model_dir}/separate_test/{database}/predictions_{group}_{setup}.pkl" # this line has been added when I wanted to check the breathing parameters for ucl and philips separately in the mix models.
    predictions_original = f"{model_dir}/predictions_{group}_{setup}.pkl"
    with open(predictions_original, "rb") as f:
        predictions_file = pickle.load(f)

#     predictions_shifted = f"{model_dir}/separate_test/{database}/predictions_{group}_{setup}_shifted.pkl"
    predictions_shifted = f"{model_dir}/predictions_{group}_{setup}_shifted.pkl"
    with open(predictions_shifted, "rb") as f:
        predictions_file_shifted = pickle.load(f)
    metrics = defaultdict(dict)
    all_labels = []
    all_filenames = []

    all_predictions = []
    all_predictions_shifted = []

    for i in range(len(predictions_file["filename"])):
        filename = predictions_file.loc[i]["filename"]
        all_filenames.append(filename)

        prediction = np.asarray(predictions_file.loc[i]["prediction"])
        all_predictions.append(prediction)
        _, _, _, breath_events_pos_prediction, _, breath_events_prediction, breathing_rate_prediction, tidal_volume_prediction = breathing_param_utils.breathing_rate_calculation(wav1=prediction, lookahead=lookahead, sample_rate=sample_rate)

        prediction_shifted = np.asarray(predictions_file_shifted.loc[i]["prediction"])
        all_predictions_shifted.append(prediction_shifted)
        _, _, _, breath_events_pos_prediction_shifted, _, breath_events_prediction_shifted, breathing_rate_prediction_shifted, tidal_volume_prediction_shifted = breathing_param_utils.breathing_rate_calculation(wav1=prediction_shifted, lookahead=lookahead, sample_rate=sample_rate)

        label = np.asarray(predictions_file.loc[i]["label"])
        all_labels.append(label)
        _, _, _, breath_events_pos_label, _, breath_events_label, breathing_rate_label, tidal_volume_label = breathing_param_utils.breathing_rate_calculation(wav1=label, lookahead=lookahead, sample_rate=sample_rate)

        sensitivity, precision, f1_score = breathing_param_utils.breathing_sensitivity_calculation(breath_events_pos_prediction, breath_events_pos_label, lookahead)
        sensitivity_shifted, precision_shifted, f1_score_shifted = breathing_param_utils.breathing_sensitivity_calculation(breath_events_pos_prediction_shifted, breath_events_pos_label, lookahead)

        metrics["events_label"][filename] = breath_events_label
        metrics["rate_label"][filename] = breathing_rate_label
        metrics["tidal_label"][filename] = tidal_volume_label

        metrics["events_prediction"][filename] = breath_events_prediction
        metrics["rate_prediction"][filename] = breathing_rate_prediction
        metrics["tidal_prediction"][filename] = tidal_volume_prediction

        metrics["events_prediction_shifted"][filename] = breath_events_prediction_shifted
        metrics["rate_prediction_shifted"][filename] = breathing_rate_prediction_shifted
        metrics["tidal_prediction_shifted"][filename] = tidal_volume_prediction_shifted

        metrics["events_error"][filename] = (np.abs(breath_events_prediction - breath_events_label) / breath_events_label) * 100
        metrics["rate_error"][filename] = (np.abs(breathing_rate_prediction - breathing_rate_label) / breathing_rate_label) * 100
        metrics["tidal_error"][filename] = (np.abs(tidal_volume_prediction - tidal_volume_label) / tidal_volume_label) * 100

        metrics["events_sensitivity"][filename] = sensitivity
        metrics["events_precision"][filename] = precision
        metrics["events_f1"][filename] = f1_score

        metrics["events_error_shifted"][filename] = (np.abs(breath_events_prediction_shifted - breath_events_label) / breath_events_label) * 100
        metrics["rate_error_shifted"][filename] = (np.abs(breathing_rate_prediction_shifted - breathing_rate_label) / breathing_rate_label) * 100
        metrics["tidal_error_shifted"][filename] = (np.abs(tidal_volume_prediction_shifted - tidal_volume_label) / tidal_volume_label) * 100

        metrics["events_sensitivity_shifted"][filename] = sensitivity_shifted
        metrics["events_precision_shifted"][filename] = precision_shifted
        metrics["events_f1_shifted"][filename] = f1_score_shifted

    for name, metric_dict in metrics.items():
        metrics[name]["average"] = np.mean(list(metric_dict.values()))

    all_labels = list(itertools.chain.from_iterable(all_labels))
    _, _, _, breath_events_pos_label, _, breath_events_label, breathing_rate_label, tidal_volume_label = breathing_param_utils.breathing_rate_calculation(wav1=np.asarray(all_labels), lookahead=lookahead, sample_rate=sample_rate)

    all_predictions = list(
        itertools.chain.from_iterable(all_predictions)
    )
    _, _, _, breath_events_pos_prediction, _, breath_events_prediction, breathing_rate_prediction, tidal_volume_prediction = breathing_param_utils.breathing_rate_calculation(wav1=np.asarray(all_predictions), lookahead=lookahead, sample_rate=sample_rate)

    all_predictions_shifted = list(
        itertools.chain.from_iterable(all_predictions_shifted)
    )

    _, _, _, breath_events_pos_prediction_shifted, _, breath_events_prediction_shifted, breathing_rate_prediction_shifted, tidal_volume_prediction_shifted = breathing_param_utils.breathing_rate_calculation(wav1=np.asarray(all_predictions_shifted), lookahead=lookahead, sample_rate=sample_rate)

    sensitivity, precision, f1_score = breathing_param_utils.breathing_sensitivity_calculation(breath_events_pos_prediction, breath_events_pos_label, lookahead)
    sensitivity_shifted, precision_shifted, f1_score_shifted = breathing_param_utils.breathing_sensitivity_calculation(breath_events_pos_prediction_shifted, breath_events_pos_label, lookahead)

    metrics["events_label"]["on_all"] = breath_events_label
    metrics["rate_label"]["on_all"] = breathing_rate_label
    metrics["tidal_label"]["on_all"] = tidal_volume_label

    metrics["events_prediction"]["on_all"] = breath_events_prediction
    metrics["rate_prediction"]["on_all"] = breathing_rate_prediction
    metrics["tidal_prediction"]["on_all"] = tidal_volume_prediction

    metrics["events_prediction_shifted"]["on_all"] = breath_events_prediction_shifted
    metrics["rate_prediction_shifted"]["on_all"] = breathing_rate_prediction_shifted
    metrics["tidal_prediction_shifted"]["on_all"] = tidal_volume_prediction_shifted

    metrics["events_error"]["on_all"] = (np.abs(breath_events_prediction - breath_events_label) / breath_events_label) * 100
    metrics["rate_error"]["on_all"] = (np.abs(breathing_rate_prediction - breathing_rate_label) / breathing_rate_label) * 100
    metrics["tidal_error"]["on_all"] = (np.abs(tidal_volume_prediction - tidal_volume_label) / tidal_volume_label) * 100

    metrics["events_sensitivity"]["on_all"] = sensitivity
    metrics["events_precision"]["on_all"] = precision
    metrics["events_f1"]["on_all"] = f1_score

    metrics["events_error_shifted"]["on_all"] = (np.abs(breath_events_prediction_shifted - breath_events_label) / breath_events_label) * 100
    metrics["rate_error_shifted"]["on_all"] = (np.abs(breathing_rate_prediction_shifted - breathing_rate_label) / breathing_rate_label) * 100
    metrics["tidal_error_shifted"]["on_all"] = (np.abs(tidal_volume_prediction_shifted - tidal_volume_label) / tidal_volume_label) * 100

    metrics["events_sensitivity_shifted"]["on_all"] = sensitivity_shifted
    metrics["events_precision_shifted"]["on_all"] = precision_shifted
    metrics["events_f1_shifted"]["on_all"] = f1_score_shifted


#     out_dir = f"{model_dir}/breathing_parameters/separate_test/{database}"
    # out_dir = "breathing_parameters"
#     out_dir = f"{model_dir}/breathing_parameters"
    out_dir = f"{model_dir}/breathing_parameters_control/breathing_parameters_srikanth"
    file_dir = f"{out_dir}/parameters_{group}_{setup}_{lookahead}.json"
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    with open(file_dir, "w") as f:
        json.dump(metrics, f, indent=4, cls=NumpyArrayEncoder)
        print(f"The file is saved in {file_dir}")


if __name__ == '__main__':
    group = "test"
    lookahead = 50
    sample_rate = 25

    models_dir = "/path_to_models/"
    models = {
        "model_13_mae_philips_ds_gradient": "win:2, loss: mae, batch: 32, gradient: T",
        "model_14_mae_philips_ds_gradient": "win:3, loss: mae, batch: 32, gradient: T",
        "model_15_mae_philips_ds_gradient": "win:4, loss: mae, batch: 32, gradient: T",
    }

    for model_name in models.keys():
        model_dir = models_dir + model_name
        for setup in ['original', 'scaled-one', 'scaled-label']:
            prepare_breathing_parameters(model_dir=model_dir, group=group, setup=setup, lookahead=lookahead, sample_rate=sample_rate)
