#!/usr/bin/env python
import pandas as pd
from collections import defaultdict
from datetime import datetime
import breathing_param_utils
import os


def save_report_breathing_parameters(models_dir, models, output_dir, output_name, group, setups, lookahead):

    metrics = defaultdict(dict)
    dfs = []

    metrics = defaultdict(lambda: defaultdict(dict))
    # for group in ["all"]:
    for setup in ("original", "scaled-one", "scaled-label"):
        metrics[group][setup]["rate_label"] = []
        metrics[group][setup]["rate_prediction"] = []
        metrics[group][setup]["rate_error"] = []
        metrics[group][setup]["tidal_error"] = []
        metrics[group][setup]["events_sensitivity"] = []
        metrics[group][setup]["events_precision"] = []
        metrics[group][setup]["events_f1"] = []

        metrics[group][setup]["rate_label_shifted"] = []
        metrics[group][setup]["rate_prediction_shifted"] = []
        metrics[group][setup]["rate_error_shifted"] = []
        metrics[group][setup]["tidal_error_shifted"] = []
        metrics[group][setup]["events_sensitivity_shifted"] = []
        metrics[group][setup]["events_precision_shifted"] = []
        metrics[group][setup]["events_f1_shifted"] = []

    for ind, setup in enumerate(setups):
        dfs.append(f"df_{setup}")
        print(setup)
        for model in models.keys():
            # print(model)
            model_dir = models_dir + model
            # for group in ["all"]:
            #     if group != "test" or not train_mode:

                    # metrics_json_file = f"{model_dir}/breathing_parameters/parameters_{group}_{setup}_{lookahead}.json"
            metrics_json_file = f"{model_dir}/breathing_parameters_control/breathing_parameters_srikanth/parameters_{group}_{setup}_{lookahead}.json"
            (rate_label, rate_prediction, rate_error, tidal_error, events_sensitivity, events_precision, events_f1, rate_prediction_shifted, rate_error_shifted, tidal_error_shifted, events_sensitivity_shifted, events_precision_shifted, events_f1_shifted) = breathing_param_utils.return_params_from_json(metrics_json_file)

            metrics[group][setup]["rate_label"].append(round(rate_label, 2))
            metrics[group][setup]["rate_prediction"].append(round(rate_prediction, 2))
            metrics[group][setup]["rate_error"].append(round(rate_error, 2))
            metrics[group][setup]["tidal_error"].append(round(tidal_error, 2))
            metrics[group][setup]["events_sensitivity"].append(
                round(events_sensitivity, 3)
            )
            metrics[group][setup]["events_precision"].append(
                round(events_precision, 3)
            )
            metrics[group][setup]["events_f1"].append(
                round(events_f1, 3)
            )

            metrics[group][setup]["rate_prediction_shifted"].append(round(rate_prediction_shifted, 2))
            metrics[group][setup]["rate_error_shifted"].append(round(rate_error_shifted, 2))
            metrics[group][setup]["tidal_error_shifted"].append(round(tidal_error_shifted, 2))
            metrics[group][setup]["events_sensitivity_shifted"].append(
                round(events_sensitivity_shifted, 3)
            )
            metrics[group][setup]["events_precision_shifted"].append(
                round(events_precision_shifted, 3)
            )
            metrics[group][setup]["events_f1_shifted"].append(
                round(events_f1_shifted, 3)
            )


        keys = ["models_configuration", "models_name"]
        values = [list(models.values()), list(models.keys())]

        # for group in ["all"]:
        keys.append(f"rate_label_{group}_{setup}")
        keys.append(f"rate_prediction_{group}_{setup}")
        keys.append(f"rate_error_{group}_{setup}")
        keys.append(f"events_sensitivity_{group}_{setup}")
        keys.append(f"tidal_error_{group}_{setup}")
        keys.append(f"events_precision_{group}_{setup}")
        keys.append(f"events_f1_{group}_{setup}")

        keys.append(f"rate_prediction_shifted_{group}_{setup}")
        keys.append(f"rate_error_shifted_{group}_{setup}")
        keys.append(f"events_sensitivity_shifted_{group}_{setup}")
        keys.append(f"tidal_error_shifted_{group}_{setup}")
        keys.append(f"events_precision_shifted_{group}_{setup}")
        keys.append(f"events_f1_shifted_{group}_{setup}")

        values.append(metrics[group][setup]["rate_label"])
        values.append(metrics[group][setup]["rate_prediction"])
        values.append(metrics[group][setup]["rate_error"])
        values.append(metrics[group][setup]["events_sensitivity"])
        values.append(metrics[group][setup]["tidal_error"])
        values.append(metrics[group][setup]["events_precision"])
        values.append(metrics[group][setup]["events_f1"])

        values.append(metrics[group][setup]["rate_prediction_shifted"])
        values.append(metrics[group][setup]["rate_error_shifted"])
        values.append(metrics[group][setup]["events_sensitivity_shifted"])
        values.append(metrics[group][setup]["tidal_error_shifted"])
        values.append(metrics[group][setup]["events_precision_shifted"])
        values.append(metrics[group][setup]["events_f1_shifted"])

        dfs[ind] = pd.DataFrame(dict(zip(keys, values)))
        # print(dfs)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filename = output_dir + output_name + ".xls"
    with pd.ExcelWriter(filename) as writer:
        for n, df in enumerate(dfs):
            df.to_excel(writer, setups[n], index=False)
        writer.save()


if __name__ == "__main__":

    # get the date for the report:
    day = datetime.today().strftime("%d-%m-%Y")
    lookahead = 50
    group = "test"
    # train_mode = None


    models_dir = "/path_to_models/"

    models = {
        "model_13_mae_philips_ds_gradient": "win:2, loss: mae, batch: 32, gradient: T",
        "model_14_mae_philips_ds_gradient": "win:3, loss: mae, batch: 32, gradient: T",
        "model_15_mae_philips_ds_gradient": "win:4, loss: mae, batch: 32, gradient: T",
    }

    output_dir = "/path_to_reports/"
    setups = ["original", "scaled-one", "scaled-label"]
    output_name = f"breathing_params_philips_ds_gradient_test_srikanth_{lookahead}_{day}"
    save_report_breathing_parameters(models_dir, models, output_dir, output_name, group, setups, lookahead)

        # "model_01_corr_mse_ucl": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_02_corr_mse_ucl": "win:2, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_03_corr_mse_ucl": "win:2, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_04_corr_mse_ucl": "win:3, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_05_corr_mse_ucl": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_06_corr_mse_ucl": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_07_corr_mse_ucl": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_08_corr_mse_ucl": "win:4, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_09_corr_mse_ucl": "win:4, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_10_mse_ucl": "win:2, loss: mse, batch: 32, gradient: F",
        # "model_11_mse_ucl": "win:3, loss: mse, batch: 32, gradient: F",
        # "model_12_mse_ucl": "win:4, loss: mse, batch: 32, gradient: F",
        # "model_01_corr_ucl": "win:2, , corr_win: 400, loss: corr, gradient: F",
        # "model_02_corr_ucl": "win:2, , corr_win: 512, loss: corr, gradient: F",
        # "model_03_corr_ucl": "win:2, , corr_win: 1024, loss: corr, gradient: F",
        # "model_04_corr_ucl": "win:3, , corr_win: 400, loss: corr, gradient: F",
        # "model_05_corr_ucl": "win:3, , corr_win: 512, loss: corr, gradient: F",
        # "model_06_corr_ucl": "win:3, , corr_win: 1024, loss: corr, gradient: F",
        # "model_07_corr_ucl": "win:4, , corr_win: 400, loss: corr, gradient: F",
        # "model_08_corr_ucl": "win:4, , corr_win: 512, loss: corr, gradient: F",
        # "model_09_corr_ucl": "win:4, , corr_win: 1024, loss: corr, gradient: F",

        # "model_01_corr_mse_ucl_gradient": "win:2, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_02_corr_mse_ucl_gradient": "win:2, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_03_corr_mse_ucl_gradient": "win:2, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_04_corr_mse_ucl_gradient": "win:3, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_05_corr_mse_ucl_gradient": "win:3, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_06_corr_mse_ucl_gradient": "win:3, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_07_corr_mse_ucl_gradient": "win:4, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_08_corr_mse_ucl_gradient": "win:4, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_09_corr_mse_ucl_gradient": "win:4, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_10_mse_ucl_gradient": "win:2, loss: mse, batch: 32, gradient: T",
        # "model_11_mse_ucl_gradient": "win:3, loss: mse, batch: 32, gradient: T",
        # "model_12_mse_ucl_gradient": "win:4, loss: mse, batch: 32, gradient: T",
        # "model_01_corr_ucl_gradient": "win:2, , corr_win: 400, loss: corr, gradient: T",
        # "model_02_corr_ucl_gradient": "win:2, , corr_win: 512, loss: corr, gradient: T",
        # "model_03_corr_ucl_gradient": "win:2, , corr_win: 1024, loss: corr, gradient: T",
        # "model_04_corr_ucl_gradient": "win:3, , corr_win: 400, loss: corr, gradient: T",
        # "model_05_corr_ucl_gradient": "win:3, , corr_win: 512, loss: corr, gradient: T",
        # "model_06_corr_ucl_gradient": "win:3, , corr_win: 1024, loss: corr, gradient: T",
        # "model_07_corr_ucl_gradient": "win:4, , corr_win: 400, loss: corr, gradient: T",
        # "model_08_corr_ucl_gradient": "win:4, , corr_win: 512, loss: corr, gradient: T",
        # "model_09_corr_ucl_gradient": "win:4, , corr_win: 1024, loss: corr, gradient: T",

        # "model_01_corr_mse_mix": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_02_corr_mse_mix": "win:2, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_03_corr_mse_mix": "win:2, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_04_corr_mse_mix": "win:3, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_05_corr_mse_mix": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_06_corr_mse_mix": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_07_corr_mse_mix": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_08_corr_mse_mix": "win:4, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_09_corr_mse_mix": "win:4, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_10_mse_mix": "win:2, loss: mse, batch: 32, gradient: F",
        # "model_11_mse_mix": "win:3, loss: mse, batch: 32, gradient: F",
        # "model_12_mse_mix": "win:4, loss: mse, batch: 32, gradient: F",
        # "model_01_corr_mix": "win:2, , corr_win: 400, loss: corr, gradient: F",
        # "model_02_corr_mix": "win:2, , corr_win: 512, loss: corr, gradient: F",
        # "model_03_corr_mix": "win:2, , corr_win: 1024, loss: corr, gradient: F",
        # "model_04_corr_mix": "win:3, , corr_win: 400, loss: corr, gradient: F",
        # "model_05_corr_mix": "win:3, , corr_win: 512, loss: corr, gradient: F",
        # "model_06_corr_mix": "win:3, , corr_win: 1024, loss: corr, gradient: F",
        # "model_07_corr_mix": "win:4, , corr_win: 400, loss: corr, gradient: F",
        # "model_08_corr_mix": "win:4, , corr_win: 512, loss: corr, gradient: F",
        # "model_09_corr_mix": "win:4, , corr_win: 1024, loss: corr, gradient: F",

        # "model_01_corr_mse_mix_gradient": "win:2, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_02_corr_mse_mix_gradient": "win:2, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_03_corr_mse_mix_gradient": "win:2, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_04_corr_mse_mix_gradient": "win:3, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_05_corr_mse_mix_gradient": "win:3, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_06_corr_mse_mix_gradient": "win:3, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_07_corr_mse_mix_gradient": "win:4, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_08_corr_mse_mix_gradient": "win:4, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_09_corr_mse_mix_gradient": "win:4, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_10_mse_mix_gradient": "win:2, loss: mse, batch: 32, gradient: T",
        # "model_11_mse_mix_gradient": "win:3, loss: mse, batch: 32, gradient: T",
        # "model_12_mse_mix_gradient": "win:4, loss: mse, batch: 32, gradient: T",
        # "model_01_corr_mix_gradient": "win:2, , corr_win: 400, loss: corr, gradient: T",
        # "model_02_corr_mix_gradient": "win:2, , corr_win: 512, loss: corr, gradient: T",
        # "model_03_corr_mix_gradient": "win:2, , corr_win: 1024, loss: corr, gradient: T",
        # "model_04_corr_mix_gradient": "win:3, , corr_win: 400, loss: corr, gradient: T",
        # "model_05_corr_mix_gradient": "win:3, , corr_win: 512, loss: corr, gradient: T",
        # "model_06_corr_mix_gradient": "win:3, , corr_win: 1024, loss: corr, gradient: T",
        # "model_07_corr_mix_gradient": "win:4, , corr_win: 400, loss: corr, gradient: T",
        # "model_08_corr_mix_gradient": "win:4, , corr_win: 512, loss: corr, gradient: T",
        # "model_09_corr_mix_gradient": "win:4, , corr_win: 1024, loss: corr, gradient: T",

        # "model_01_corr_mse_philips_ds": "win:2, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_02_corr_mse_philips_ds": "win:2, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_03_corr_mse_philips_ds": "win:2, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_04_corr_mse_philips_ds": "win:3, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_05_corr_mse_philips_ds": "win:3, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_06_corr_mse_philips_ds": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_07_corr_mse_philips_ds": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_08_corr_mse_philips_ds": "win:4, , corr_win: 512, loss: corr_mse, gradient: F",
        # "model_09_corr_mse_philips_ds": "win:4, , corr_win: 1024, loss: corr_mse, gradient: F",
        # "model_10_mse_philips_ds": "win:2, loss: mse, batch: 32, gradient: F",
        # "model_11_mse_philips_ds": "win:3, loss: mse, batch: 32, gradient: F",
        # "model_12_mse_philips_ds": "win:4, loss: mse, batch: 32, gradient: F",
        # "model_01_corr_philips_ds": "win:2, , corr_win: 400, loss: corr, gradient: F",
        # "model_02_corr_philips_ds": "win:2, , corr_win: 512, loss: corr, gradient: F",
        # "model_03_corr_philips_ds": "win:2, , corr_win: 1024, loss: corr, gradient: F",
        # "model_04_corr_philips_ds": "win:3, , corr_win: 400, loss: corr, gradient: F",
        # "model_05_corr_philips_ds": "win:3, , corr_win: 512, loss: corr, gradient: F",
        # "model_06_corr_philips_ds": "win:3, , corr_win: 1024, loss: corr, gradient: F",
        # "model_07_corr_philips_ds": "win:4, , corr_win: 400, loss: corr, gradient: F",
        # "model_08_corr_philips_ds": "win:4, , corr_win: 512, loss: corr, gradient: F",
        # "model_09_corr_philips_ds": "win:4, , corr_win: 1024, loss: corr, gradient: F",

        # "model_01_corr_mse_philips_ds_gradient": "win:2, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_02_corr_mse_philips_ds_gradient": "win:2, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_03_corr_mse_philips_ds_gradient": "win:2, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_04_corr_mse_philips_ds_gradient": "win:3, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_05_corr_mse_philips_ds_gradient": "win:3, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_06_corr_mse_philips_ds_gradient": "win:3, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_07_corr_mse_philips_ds_gradient": "win:4, , corr_win: 400, loss: corr_mse, gradient: T",
        # "model_08_corr_mse_philips_ds_gradient": "win:4, , corr_win: 512, loss: corr_mse, gradient: T",
        # "model_09_corr_mse_philips_ds_gradient": "win:4, , corr_win: 1024, loss: corr_mse, gradient: T",
        # "model_10_mse_philips_ds_gradient": "win:2, loss: mse, batch: 32, gradient: T",
        # "model_11_mse_philips_ds_gradient": "win:3, loss: mse, batch: 32, gradient: T",
        # "model_12_mse_philips_ds_gradient": "win:4, loss: mse, batch: 32, gradient: T",
        # "model_01_corr_philips_ds_gradient": "win:2, , corr_win: 400, loss: corr, gradient: T",
        # "model_02_corr_philips_ds_gradient": "win:2, , corr_win: 512, loss: corr, gradient: T",
        # "model_03_corr_philips_ds_gradient": "win:2, , corr_win: 1024, loss: corr, gradient: T",
        # "model_04_corr_philips_ds_gradient": "win:3, , corr_win: 400, loss: corr, gradient: T",
        # "model_05_corr_philips_ds_gradient": "win:3, , corr_win: 512, loss: corr, gradient: T",
        # "model_06_corr_philips_ds_gradient": "win:3, , corr_win: 1024, loss: corr, gradient: T",
        # "model_07_corr_philips_ds_gradient": "win:4, , corr_win: 400, loss: corr, gradient: T",
        # "model_08_corr_philips_ds_gradient": "win:4, , corr_win: 512, loss: corr, gradient: T",
        # "model_09_corr_philips_ds_gradient": "win:4, , corr_win: 1024, loss: corr, gradient: T",
