#!/usr/bin/env python
import numpy as np
import pickle
import matplotlib.pyplot as plt
import breathing_param_utils

# import plot_utils


def plot_breathing_prameters(
    label,
    prediction,
    filename,
    out_dir,
    setup="original",
    lookahead=50,
    sample_rate=25,
    figsize=(7, 5),
):
    (
        baseline_values_l,
        xn_l,
        yn_l,
        xm_l,
        ym_l,
        _,
        _,
        _,
    ) = breathing_param_utils.breathing_rate_calculation(
        wav1=label, lookahead=lookahead, sample_rate=sample_rate
    )
    (
        baseline_values_p,
        xn_p,
        yn_p,
        xm_p,
        ym_p,
        _,
        _,
        _,
    ) = breathing_param_utils.breathing_rate_calculation(
        wav1=prediction, lookahead=lookahead, sample_rate=sample_rate
    )
    i = np.size(label)
    x = np.linspace(0, i, i)

    fig, (ax1, ax2) = plt.subplots(2, constrained_layout=True, figsize=figsize)
    ax1.plot(x, label, "b")
    ax1.plot(xm_l, ym_l, "r+")
    ax1.plot(xn_l, yn_l, "g+")
    ax1.plot(x, baseline_values_l, "r")
    ax1.set_title("ground_truth")

    ax2.plot(x, prediction, "b")
    ax2.plot(xm_p, ym_p, "r+")
    ax2.plot(xn_p, yn_p, "g+")
    ax2.plot(x, baseline_values_p, "r")
    ax2.set_title("prediction")
    # plt.title(
    #     f"peak detection for {filename} from {time_start}s to {time_stop}s. Pearson: {pearson:.4f}"
    # )
    plt.savefig(
        f"{out_dir}/peakdetection_{filename}_{setup}.png",
        bbox_inches="tight",
    )
    plt.close()


if __name__ == "__main__":
    group = "test"
    lookahead = 50
    sample_rate = 25
    default_ind = 1
    criteria = "max"
    figsize = (10, 5)

    models_dir = "/path_to_models/"

    # models = {
    #     "model_06_corr_mse_ucl": "win:3, , corr_win: 1024, loss: corr_mse, gradient: F",
    # }
    models = {
        "model_07_corr_philips_ds": "win:4, , corr_win: 400, loss: corr, gradient: F",
    }

    for model_name in models.keys():
        model_dir = models_dir + model_name
        for setup in ["original", "scaled-one", "scaled-label"]:
            prediction_test = f"{model_dir}/predictions_{group}_{setup}.pkl"
            with open(prediction_test, "rb") as f:
                predictions_test = pickle.load(f)

            if criteria == "max":
                ind = np.argmax(predictions_test["pearson"])
            elif criteria == "min":
                ind = np.argmin(predictions_test["pearson"])
            else:
                ind = default_ind
            filename = predictions_test.loc[ind]["filename"]
            label = np.asarray(predictions_test.loc[ind]["label"])
            prediction = np.asarray(predictions_test.loc[ind]["prediction"])
            out_dir = f"{model_dir}/breathing_parameters"
            filename_no_ext = filename.split("/")[-1]
            plot_filename = f"{filename_no_ext}_{criteria}"

            plot_breathing_prameters(
                label=label,
                prediction=prediction,
                filename=plot_filename,
                out_dir=out_dir,
                setup=setup,
                lookahead=lookahead,
                sample_rate=sample_rate,
                figsize=figsize,
            )
