#!/usr/bin/env python

import pandas as pd
from collections import defaultdict
from datetime import datetime

import plot_utils


def save_report(models_dir, models, output_dir, output_name, setups, train_mode):
    '''
    preparing report for cdb analysis and on mixed database analysis. This one besides train, devel, and test, has all as well,
    which gives the performance of the system trained on one database on all the test set from other database.
    '''
    metrics = defaultdict(dict)
    dfs = []

    metrics = defaultdict(lambda: defaultdict(dict))
    for group in ("train", "devel", "test", "all"):
        for setup in ("original", "scaled-one", "scaled-label"):
            metrics[group][setup]["mse_on_all"] = []
            metrics[group][setup]["pearson_average"] = []
            metrics[group][setup]["pearson_on_all"] = []

            metrics[group][setup]["mse_shifted_on_all"] = []
            metrics[group][setup]["pearson_shifted_average"] = []
            metrics[group][setup]["pearson_shifted_on_all"] = []

    for ind, setup in enumerate(setups):
        dfs.append(f"df_{setup}")
        print(setup)
        for model in models.keys():
            # print(model)
            model_dir = models_dir + model
            for group in ("train", "devel", "test", "all"):
                if group != "test" or not train_mode:
                    metrics_json_file = f"{model_dir}/metrics_{group}_{setup}.json"
                    (
                        mse_on_all,
                        pearson_average,
                        pearson_on_all,
                        mse_shifted_on_all,
                        pearson_shifted_average,
                        pearson_shifted_on_all,
                    ) = plot_utils.return_metrics_from_json(metrics_json_file)

                    metrics[group][setup]["mse_on_all"].append(round(mse_on_all, 4))
                    metrics[group][setup]["pearson_average"].append(
                        round(pearson_average, 3)
                    )
                    metrics[group][setup]["pearson_on_all"].append(
                        round(pearson_on_all, 3)
                    )
                    metrics[group][setup]["mse_shifted_on_all"].append(
                        round(mse_shifted_on_all, 4)
                    )
                    metrics[group][setup]["pearson_shifted_average"].append(
                        round(pearson_shifted_average, 3)
                    )
                    metrics[group][setup]["pearson_shifted_on_all"].append(
                        round(pearson_shifted_on_all, 3)
                    )

                elif train_mode == "on_all":
                    print("There is no label for group test when in train_mode on all")
                    metrics[group][setup]["mse_on_all"].append("Not available")
                    metrics[group][setup]["pearson_average"].append("Not available")
                    metrics[group][setup]["pearson_on_all"].append("Not available")
                    metrics[group][setup]["mse_shifted_on_all"].append("Not available")
                    metrics[group][setup]["pearson_shifted_average"].append(
                        "Not available"
                    )
                    metrics[group][setup]["pearson_shifted_on_all"].append(
                        "Not available"
                    )

        keys = ["models_configuration", "models_name"]
        values = [list(models.values()), list(models.keys())]

        for group in ("train", "devel", "test", "all"):
            keys.append(f"mse_on_all_{group}_{setup}")
            keys.append(f"pearson_average_{group}_{setup}")
            keys.append(f"pearson_on_all_{group}_{setup}")
            keys.append(f"mse_shifted_on_all_{group}_{setup}")
            keys.append(f"pearson_shifted_average_{group}_{setup}")
            keys.append(f"pearson_shifted_on_all_{group}_{setup}")

            values.append(metrics[group][setup]["mse_on_all"])
            values.append(metrics[group][setup]["pearson_average"])
            values.append(metrics[group][setup]["pearson_on_all"])
            values.append(metrics[group][setup]["mse_shifted_on_all"])
            values.append(metrics[group][setup]["pearson_shifted_average"])
            values.append(metrics[group][setup]["pearson_shifted_on_all"])

        dfs[ind] = pd.DataFrame(dict(zip(keys, values)))
        # print(dfs)

    filename = output_dir + output_name + ".xls"
    with pd.ExcelWriter(filename) as writer:
        for n, df in enumerate(dfs):
            df.to_excel(writer, setups[n], index=False)
        writer.save()


if __name__ == "__main__":

    # get the date for the report:
    day = datetime.today().strftime("%d-%m-%Y")
    models = {
        "model_01_corr_mse_philips_ds_gradient": "win:2, , corr_win: 400, loss: corr_mse, gradient: T",
        "model_02_corr_mse_philips_ds_gradient": "win:2, , corr_win: 512, loss: corr_mse, gradient: T",
        "model_03_corr_mse_philips_ds_gradient": "win:2, , corr_win: 1024, loss: corr_mse, gradient: T",
        "model_04_corr_mse_philips_ds_gradient": "win:3, , corr_win: 400, loss: corr_mse, gradient: T",
        "model_05_corr_mse_philips_ds_gradient": "win:3, , corr_win: 512, loss: corr_mse, gradient: T",
        "model_06_corr_mse_philips_ds_gradient": "win:3, , corr_win: 1024, loss: corr_mse, gradient: T",
        "model_07_corr_mse_philips_ds_gradient": "win:4, , corr_win: 400, loss: corr_mse, gradient: T",
        "model_08_corr_mse_philips_ds_gradient": "win:4, , corr_win: 512, loss: corr_mse, gradient: T",
        "model_09_corr_mse_philips_ds_gradient": "win:4, , corr_win: 1024, loss: corr_mse, gradient: T",
        "model_10_mse_philips_ds_gradient": "win:2, loss: mse, batch: 32, gradient: T",
        "model_11_mse_philips_ds_gradient": "win:3, loss: mse, batch: 32, gradient: T",
        "model_12_mse_philips_ds_gradient": "win:4, loss: mse, batch: 32, gradient: T",
        "model_01_corr_philips_ds_gradient": "win:2, , corr_win: 400, loss: corr, gradient: T",
        "model_02_corr_philips_ds_gradient": "win:2, , corr_win: 512, loss: corr, gradient: T",
        "model_03_corr_philips_ds_gradient": "win:2, , corr_win: 1024, loss: corr, gradient: T",
        "model_04_corr_philips_ds_gradient": "win:3, , corr_win: 400, loss: corr, gradient: T",
        "model_05_corr_philips_ds_gradient": "win:3, , corr_win: 512, loss: corr, gradient: T",
        "model_06_corr_philips_ds_gradient": "win:3, , corr_win: 1024, loss: corr, gradient: T",
        "model_07_corr_philips_ds_gradient": "win:4, , corr_win: 400, loss: corr, gradient: T",
        "model_08_corr_philips_ds_gradient": "win:4, , corr_win: 512, loss: corr, gradient: T",
        "model_09_corr_philips_ds_gradient": "win:4, , corr_win: 1024, loss: corr, gradient: T",
    }
    train_mode = None

    models_dir = "/path_to_models/"
    output_dir = "/path_to_reports/"
    setups = ["original", "scaled-one", "scaled-label"]
    output_name = f"report_cdb_trained_on_philips_ds_gradient_{day}"
    save_report(models_dir, models, output_dir, output_name, setups, train_mode)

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
