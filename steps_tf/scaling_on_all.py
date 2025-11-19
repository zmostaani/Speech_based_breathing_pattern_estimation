import os
import pickle
import pandas as pd

import utils
import utils_evaluation

def save_scaled_predictions_on_all(prediction_file, scale_mode):

    with open(prediction_file, "rb") as f:
        predictions_file = pickle.load(f)

    model_dir = os.path.dirname(prediction_file)
    original_file_name = os.path.basename(prediction_file).split(".")[0]
    group = original_file_name.split("_")[1]

    all_filenames = []
    all_predictions = []

    df_out_csv = pd.DataFrame()

    for i in range(len(predictions_file["filename"])):

        # retrieve original information
        filename = predictions_file.loc[i]["filename"]
        all_filenames.append(filename)

        if scale_mode == "one":
            drange = [-1, 1]
        else:
            print(f"ERROR: scale mode {scale_mode} is not defined.")

        predictions = predictions_file.loc[i]["prediction"]
        predictions = utils_evaluation.mean_subtract_scale(predictions, drange)
        all_predictions.append(predictions)

    df_out_csv["filename"] = all_filenames
    df_out_csv["prediction"] = all_predictions

    predictions_file_name = f"{model_dir}/predictions_{group}_scaled-{scale_mode}.pkl"
    utils_evaluation.save_pickled_predictions(df_out_csv, predictions_file_name, group)

    return predictions_file_name


if __name__ == "__main__":

    models_dir = "/path_to_models/"
    model = "model_45_corr_mse_on_all"
    prediction_file = models_dir + model + "/predictions_test_original.pkl"
    df, original_df = utils.csv_to_df()
    predictions_scaled = save_scaled_predictions_on_all(prediction_file, scale_mode="one")
    utils_evaluation.save_required_format(predictions_scaled, original_df)
