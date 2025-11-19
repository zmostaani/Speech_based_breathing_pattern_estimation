#!/usr/bin/env python
# debug me with
# python -m IPython --pdb -- train.py -vvv generated/config_model_test.py --debug
import tensorflow as tf
import pandas as pd
from bob.extension.scripts.click_helper import (
    ConfigCommand,
    ResourceOption,
    verbosity_option,
    log_parameters,
)
import click
from pprint import pprint
import os
import logging

import utils
import utils_evaluation

logger = logging.getLogger("bob")


@click.command(cls=ConfigCommand)
@click.option("--train-mode", required=False, cls=ResourceOption)
@click.option("--model-dir", required=True, cls=ResourceOption)
@click.option("--pretrained-dir", required=False, cls=ResourceOption)
@click.option("--loss", default="mse", cls=ResourceOption)
@click.option("--win", required=True, type=click.FLOAT, cls=ResourceOption)
@click.option(
    "--augment-shift", default=[0], type=click.FLOAT, multiple=True, cls=ResourceOption
)
@click.option("--dropout", default=False, is_flag=True, cls=ResourceOption)
@click.option("--batch-norm", default=False, is_flag=True, cls=ResourceOption)
@click.option("--first-hidden", default=True, is_flag=True, cls=ResourceOption)
@click.option("--weight-decay", type=click.FLOAT, cls=ResourceOption)
@click.option("--batch-size", default=32, type=click.INT, cls=ResourceOption)
@click.option("--first-kernel", default=30, type=click.INT, cls=ResourceOption)
@click.option("--debug", default=False, is_flag=True, cls=ResourceOption)
@verbosity_option(cls=ResourceOption)
def test_middle(
    train_mode,
    model_dir,
    pretrained_dir,
    loss,
    win,
    augment_shift,
    dropout,
    batch_norm,
    first_hidden,
    weight_decay,
    batch_size,
    first_kernel,
    debug,
    verbose,
    config=None,
    dump_config=None,
):

    '''
    This function calculates the output performance of the models saved in frequent epoches which are not necessarialy the best model.
    model_num is the epoch number.
    '''

    filelist = utils.return_file_list(train_mode)
    log_parameters(logger)
    model_dir_old = model_dir

    # 20,40,60,80,100,120,140,160,180,
    for model_num in [200,220,240,260,280,300]:
        model_dir = f"{model_dir_old}/saved_models/model_{model_num}"
        checkpoint = f"{model_dir}/"
        # import ipdb; ipdb.set_trace()
        if loss == "correlation":
            model_loss = utils.correlation

        elif loss == "correlation_squared":
            model_loss = utils.correlation_squared

        elif loss == "correlation_mse":
            model_loss = utils.correlation_mse

        elif loss == "correlation_squared_mse":
            model_loss = utils.correlation_squared_mse

        elif loss == "berhu":
            model_loss = utils.berhu_wrapper(threshold=0.2)

        else:
            model_loss = "mse"

        model_metrics = ["mse", model_loss]

        # import ipdb; ipdb.set_trace()
        df, original_df = utils.csv_to_df()

        # load best model
        model = tf.keras.models.load_model(checkpoint, compile=False)
        model.compile(optimizer="adam", loss=model_loss, metrics=model_metrics)

        # compute Pearson coefficient and loss for best model
        for group in ["test"]:

            metrics_original = utils_evaluation.evaluate_method(
                df,
                original_df,
                win,
                group,
                filelist,
                model,
                model_dir,
                train_mode,
                verbose,
                batch_size,
                debug,
            )


if __name__ == "__main__":
    test_middle()
