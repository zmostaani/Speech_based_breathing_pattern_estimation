#!/usr/bin/env python

import numpy as np
import pickle
import plot_utils



def plot_figures(models_dir, models, group, pearson_thr, criteria, scaling, start, stop, shift, breathing, histogram, speech):
    """
    This function plots
    ground truth vs predicted breathing signal if breathing==True.
    ground truth and speech signal if speech==True.
    histogram of ground truth and predicted values for breathing signal if histogram==True.
    """
    for item in models.keys():
        print(item)
        model_dir = models_dir + item

        prediction_test = f"{model_dir}/predictions_{group}_{scaling}.pkl"
        with open(prediction_test, "rb") as f:
            predictions_test = pickle.load(f)

        desired_pearson = plot_utils.find_criteria_pearson(
            predictions_test, thr=pearson_thr, criteria=criteria
        )
        pearson_wanted = np.sort(desired_pearson["pearson"].values)[-1]
        filename, label, prediction, audio_frames = plot_utils.return_data_for_plot(
            predictions_test, pearson_wanted
        )

        plot_filename = filename.split("/")[-1]
        figsize = (7, 5)

        if criteria == "lower":
            thr = pearson_thr
        else:
            thr = "None"

        if breathing:
            plot_utils.plot_breathing(
                prediction,
                label,
                start,
                stop,
                shift,
                plot_filename,
                pearson_wanted,
                model_dir,
                criteria,
                scaling,
                figsize,
                thr,
            )
            print(
                f"breathing signal figure for model {item} and criteria {criteria} is saved"
            )

        if histogram:
            plot_utils.plot_histogram(
                prediction,
                label,
                plot_filename,
                pearson_wanted,
                model_dir,
                criteria,
                scaling,
                figsize,
                thr,
            )
            print(
                f"histogram for breathing signal figure model {item} and criteria {criteria} is saved"
            )

        if speech:
            plot_utils.plot_speech(
                audio_frames,
                label,
                start,
                stop,
                shift,
                plot_filename,
                pearson_wanted,
                model_dir,
                criteria,
                scaling,
                figsize,
                thr,
            )
            print(f"speech signal model {item} and criteria {criteria} is saved")

    return

if __name__ == '__main__':


    models_dir = '/path_to_models/'
    models = {
        "model_45_corr2": "win:3, , corr_win: 512, loss: corr2, gradient: F",
    }

    pearson_thr = 0.3
    group = "test"
    criterias = ["min", "max", "lower"]
    scaling = ["original", "scaled-one", "scaled-label", "original_shifted", "scaled-one_shifted", "scaled-label_shifted"]
    start = 100
    stop = 800
    shift = 0.04

    plot_figures(models_dir=models_dir, models=models, group=group, pearson_thr=pearson_thr, criteria=criterias[0], scaling=scaling[0], start=start, stop=stop, shift=shift, breathing=True, histogram=False, speech=True)
    print(f"plots for criteria {criterias[0]} and scaling {scaling[0]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[0], scaling[1], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[0]} and scaling {scaling[1]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[0], scaling[2], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[0]} and scaling {scaling[2]}")

    plot_figures(models_dir=models_dir, models=models, group=group, pearson_thr=pearson_thr, criteria=criterias[1], scaling=scaling[0], start=start, stop=stop, shift=shift, breathing=True, histogram=False, speech=True)
    print(f"plots for criteria {criterias[1]} and scaling {scaling[0]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[1], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[1]} and scaling {scaling[1]}")

    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[2], start, stop, shift, breathing=True, histogram=False, speech=False)
    # print(f"plots for criteria {criterias[1]} and scaling {scaling[2]}")
    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[2], start, stop, breathing=True, histogram=False, speech=True)
    # plot_figures(models_dir, models, pearson_thr, criterias[1], scaling[3], start, stop, breathing=True, histogram=False, speech=True)
