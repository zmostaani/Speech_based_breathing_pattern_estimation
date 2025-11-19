#!/usr/bin/env python
# debug me with
# python -m IPython --pdb -- test.py -vvv generated/config_model_test.py --debug
import tensorflow as tf
import pandas as pd
from bob.extension.scripts.click_helper import (
    ConfigCommand,
    ResourceOption,
    verbosity_option,
    log_parameters,
)
import click
# from pprint import pprint
# import os
import logging

from bob.extension import rc

import utils
import utils_evaluation

logger = logging.getLogger("bob")


@click.command(cls=ConfigCommand)
@click.option("--train-mode", required=False, cls=ResourceOption)
@click.option("--database-name", required=True, cls=ResourceOption)
@click.option("--model-dir", required=True, cls=ResourceOption)
@click.option("--evaluate-dir", required=False, cls=ResourceOption)
@click.option("--loss", default="mse", cls=ResourceOption)
@click.option("--win", required=True, type=click.FLOAT, cls=ResourceOption)
@click.option("--gradient", default=False, is_flag=True, cls=ResourceOption)
@click.option("--batch-size", default=32, type=click.INT, cls=ResourceOption)
@click.option("--debug", default=False, is_flag=True, cls=ResourceOption)
@verbosity_option(cls=ResourceOption)
def test(
    train_mode,
    database_name,
    model_dir,
    evaluate_dir,
    loss,
    win,
    gradient,
    batch_size,
    debug,
    verbose,
    config=None,
    dump_config=None,
):

    # import ipdb; ipdb.set_trace()
    log_parameters(logger)
    if gradient:
        loss = f"{loss}_gradient"
    checkpoint = f"{model_dir}/best"

    model_loss = {
        "correlation": utils.correlation,
        "correlation_squared": utils.correlation_squared,
        "correlation_mse": utils.correlation_mse,
        "correlation_squared_mse": utils.correlation_squared_mse,
        "correlation_squared_mse_v2": utils.correlation_squared_mse_v2,
        "berhu": utils.berhu_wrapper(threshold=0.2),
        "correlation_v2": utils.correlation_v2,
        "correlation_v2_mse": utils.correlation_v2_mse,
        "correlation_gradient": utils.correlation_gradient,
        "correlation_mse_gradient": utils.correlation_mse_gradient,
        "mse_gradient": utils.mse_gradient,
        "mae": "mae",
        "mae_gradient": utils.mae_gradient,
        "correlation_mae": utils.correlation_mae,
        "correlation_mae_gradient": utils.correlation_mae_gradient,
    }.get(loss, "mse")

    model_metrics = ["mse", model_loss, utils.pearson_coefficient]

    if database_name in ["philips", "philips_small"]:
        root_dir = rc["BREATHING_PHILIPS"]
    elif database_name == "philips_ds":
        root_dir = rc["BREATHING_PHILIPS_DOWNSAMPLED"]
    else:
        root_dir = rc["ComParE2020_UCL-SBM"]

    if type(database_name) == list:
        print("database_name is a list")
        if len(database_name) == 2:
                dfs = []
                original_dfs = []
                filelists = []
                ds_trains = []
                ds_devels = []
                for database in database_name:
                    df, original_df = utils.csv_to_df(root_dir=root_dir, database_name=database)
                    filelist = utils.return_file_list(train_mode, database)
                    dfs.append(df)
                    original_dfs.append(original_df)
                    filelists.append(filelist)
                original_df = pd.concat(original_dfs, sort=False)

    else:
        dfs, original_df = utils.csv_to_df(root_dir, database_name)
        filelists = utils.return_file_list(train_mode, database_name)

    # import ipdb; ipdb.set_trace()
    # load best model
    model = tf.keras.models.load_model(checkpoint, compile=False)
    model.compile(optimizer="adam", loss=model_loss, metrics=model_metrics)

    if not evaluate_dir:
        evaluate_dir = model_dir
    # compute Pearson coefficient and loss for best model
    for group in ["train", "devel", "test", "all"]:
    # for group in ["all"]:
        _ = utils_evaluation.evaluate_method(
            df=dfs,
            original_df=original_df,
            win=win,
            gradient=gradient,
            group=group,
            filelist=filelists,
            model=model,
            evaluate_dir=evaluate_dir,
            database_name=database_name,
            train_mode=train_mode,
            verbose=verbose,
            batch_size=batch_size,
            debug=debug,
            )


if __name__ == "__main__":
    test()
