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
import logging
from bob.extension import rc

import utils
import utils_evaluation

logger = logging.getLogger("bob")


def init_or_load_model(
    pretrained_dir,
    loss,
    win,
    dropout,
    first_kernel,
    batch_norm,
    weight_decay,
    first_hidden,
    gradient,
):

    """ Prepares a model for training by either initializing a new model or load a model from a folder
    Parameters
    ----------
    - pretrained_dir: str or None
        To load a pretrained model instead of making a new model object
    - loss: str
        The loss needed for training
    - win: float
        The input window size to the network in seconds.
    - dropout: bool
        If True, dropout will be applied to the model
    - first_kernel: int
        The number of kernels in the first convolution layer.
    - batch_norm: bool
        If True, batch normalization is applied to the layers
    - weight_decay: float or None
        If true l2 regularizer is applied with the given weight decay
    - first_hidden: bool
        If True, a hidden layer will be used after the convolution layers
    - gradient: bool
        Determines if we are using the gradient of the sensor value as well as the sensor value for training or not.


    Returns
    -------
    - model: obj
        The generated or loaded model
    - model_metrics: list
        The model metrics used for training
    - model_loss: str or function
        The loss used during training.
    """
    model_loss = {
        "correlation": utils.correlation,
        "correlation_squared": utils.correlation_squared,
        "correlation_mse": utils.correlation_mse,
        "correlation_squared_mse": utils.correlation_squared_mse,
        "correlation_squared_mse_v2": utils.correlation_squared_mse_v2,
        "correlation_squared_v2": utils.correlation_squared_v2,
        "correlation_v2": utils.correlation_v2,
        "correlation_v2_mse": utils.correlation_v2_mse,
        "berhu": utils.berhu_wrapper(threshold=0.2),
        "correlation_gradient": utils.correlation_gradient,
        "correlation_mse_gradient": utils.correlation_mse_gradient,
        "mse_gradient": utils.mse_gradient,
        "mae": "mae",
        "mae_gradient": utils.mae_gradient,
        "correlation_mae": utils.correlation_mae,
        "correlation_mae_gradient": utils.correlation_mae_gradient,
    }.get(loss, "mse")

    model_metrics = ["mse", model_loss, utils.pearson_coefficient]

    if pretrained_dir:
        logger.info(f"loading a pretrained model from {pretrained_dir}")
        model = tf.keras.models.load_model(pretrained_dir, compile=False)
        model.compile(optimizer="adam", loss=model_loss, metrics=model_metrics)

    else:
        logger.info("initializing a model")
        model = utils.CNN(
            win,
            dropout=dropout,
            first_kernel=first_kernel,
            batch_norm=batch_norm,
            weight_decay=weight_decay,
            first_hidden=first_hidden,
            gradient=gradient,
        )
        model.compile(optimizer="adam", loss=model_loss, metrics=model_metrics)

    return model, model_metrics, model_loss


def load_train_devel_datasets(
    tf_records_dir,
    win,
    augment_shift,
    train_mode,
    database_name,
    batch_size,
    loss,
    debug,
    buffer_size,
    gradient,
):

    """ prepare train and validation data for training.

    Parameters:
    -----------
    - tf_records_dir: str or None
        It is only used when using tf_records instead of normal tf datasets
    - win: float
        The input window size to the network in seconds.
    - augment_shift: tuple
        The amount of shift in the starting points of audio for framing in seconds. The default value is zero and zero is always there. If there is another value, the framing of the audio starts from that point onward and the resulting frames are concatenated with the original one. It can be looked at as a kind of data augmentation.
    - train_mode: str or None
        It can be None, or "on_all". The default value is None, for which there is train, devel, and test set. The "on_all" is only used for the experiments for ComParE challenge where the "train+dev" is used during training and blind "test" set is used for testing.
    - database_name: str
        The database name to get the data from.
    - batch_size: int
        Batch_size used during trainig.
    - loss: str or obj
        The loss function used during training
    - debug: bool
        Determining if running in debug mode or not.
    - buffer_size: int
        The buffer size to prefetch the data on the memory.
    - gradient: bool
        Determines if we are using the gradient of the sensor value as well as the sensor value for training or not.


    Returns
    -------
    - df: Pandas dataframe
    - original_df: Pandas dataframe
    - filelist: dict
    - ds_train: tensorflow dataset
    - ds_devel: tensorflow dataset
    - epochs: int
        The number of epochs to train
    """
    # The filelist used for train, devel, and test
    filelist = utils.return_file_list(train_mode, database_name)

    # find the root directory to where the data is saved
    if database_name in ["philips", "philips_small"]:
        root_dir = rc["BREATHING_PHILIPS"]
    elif database_name == "philips_ds":
        root_dir = rc["BREATHING_PHILIPS_DOWNSAMPLED"]
    else:
        root_dir = rc["ComParE2020_UCL-SBM"]

    # to put the data in dataframe format, original_df returns the same data in specific format (for each breathing point in separate line) which is mainly used for challenge data and to find the phase difference.
    df, original_df = utils.csv_to_df(root_dir=root_dir, database_name=database_name)

    # preparing data for train and validation:

    # correlation_win is used when using correlation based loss. Since we need the correlated datapoints to be consecutive it is as if we manually batch a number of samples without shuffling them. in that sense, when using correlation losses the correlation_win is the same as batch_size. The given batch_size to the file should be the same as required correlation window.
    correlation_win = batch_size if "correlation" in loss else None

    # If using tf.records instead of tf.dataset
    if tf_records_dir:
        print(f"loading a dataset for training from {tf_records_dir}")
        ds_train = utils.dataset_from_tfrecord(f"{tf_records_dir}/train")
        ds_devel = utils.dataset_from_tfrecord(f"{tf_records_dir}/devel")

    else:
        print("preparing dataset for training")
        ds_train = utils.get_train_dataset(
            df,
            win=win,
            augment_shift=augment_shift[0],
            group="train",
            filelist=filelist,
            correlation_win=correlation_win,
            database_name=database_name,
            gradient=gradient,
        )
        ds_devel = utils.get_train_dataset(
            df,
            win=win,
            augment_shift=augment_shift[0],
            group="devel",
            filelist=filelist,
            correlation_win=correlation_win,
            database_name=database_name,
            gradient=gradient,
        )

        # To generate another set of samples for training with a shift at the starting point for framing and concatenating with the original created dataset.
        if len(augment_shift) > 1:
            for aug in augment_shift[1:]:
                ds_train_shifted = utils.get_train_dataset(
                    df,
                    win=win,
                    augment_shift=aug,
                    group="train",
                    filelist=filelist,
                    correlation_win=correlation_win,
                    database_name=database_name,
                    gradient=gradient,
                )
                ds_train = ds_train.concatenate(ds_train_shifted)
                ds_devel_shifted = utils.get_train_dataset(
                    df,
                    win=win,
                    augment_shift=aug,
                    group="devel",
                    filelist=filelist,
                    correlation_win=correlation_win,
                    database_name=database_name,
                    gradient=gradient,
                )
                ds_devel = ds_devel.concatenate(ds_devel_shifted)

    if debug:
        ds_train = ds_train.take(1 if "correlation" in loss else 100)
        ds_devel = ds_devel.take(1 if "correlation" in loss else 100)

    # load number of buffer_size data into memory
    if buffer_size is None:
        if win == 3:
            buffer_size = 20000 // batch_size
        elif win == 4:
            buffer_size = 10000 // batch_size
        else:
            buffer_size = 40000 // batch_size

    if "correlation" in loss:
        # Since when using correlation based losses we are manually batching the data we don't need to use ds.batch(batch_size) anymore
        ds_train = ds_train.shuffle(buffer_size=buffer_size).prefetch(
            tf.data.experimental.AUTOTUNE
        )
        ds_devel = ds_devel.prefetch(tf.data.experimental.AUTOTUNE)
        epochs = 5 if debug else 300
    else:
        ds_train = (
            ds_train.shuffle(buffer_size=buffer_size)
            .batch(batch_size)
            .prefetch(tf.data.experimental.AUTOTUNE)
        )
        ds_devel = ds_devel.batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
        epochs = 1 if debug else 200

    return df, original_df, filelist, ds_train, ds_devel, epochs


def setup_writers_and_callbacks(model_dir, model, loss, verbose):
    """ setup writers for tensorboard, defines checkpoints and the callbacks for training.
    - This function setup separate callbacks for train, devel, and test set for using with tensorboard.
    - This function denines the checkpoints to save the model trained in the last epoch.
    - This function prepares the list of callbacks which are used by model.fit command during training.
    Two important callabck are `callback_model_checkpoint` which saves the best model based on the minimum validation loss, and `utils.TrainCheckcpoint` which loads the latest checkpoint if available and continues the training from that point onward.

    parameters
    ----------
    - model_dir: str
        The path to the folder where the model parameters are going to be saved.
    - model: obj
        The defined architecture.
    - loss: str or function
        The loss used for training the model.
    - verbose: int
        The verbosity of the output error.

    Returns
    -------
    - all_writers: dict
        A dictionary of writers for train, devel, and test.
    - callbacks: list
        List of callbacks to be used during training.
    - epoch: tf Variable
        The last epoch when training has finished. Always start with zero and can be updatad by the checkpoint manager
    - initial_epoch: int
        The initial epoch to continue training from. It is one number more than the epoch.
    - checkpoint: str
        Path to the folder where the best model is saved

    """
    checkpoint = f"{model_dir}/best"

    train_writer = tf.summary.create_file_writer(f"{model_dir}/train")
    validation_writer = tf.summary.create_file_writer(f"{model_dir}/validation")
    test_writer = tf.summary.create_file_writer(f"{model_dir}/test")
    all_writers = {
        "train": train_writer,
        "devel": validation_writer,
        "test": test_writer,
    }

    # define checkpoins to be able to save that last model as well as the best model.
    epoch = tf.Variable(0)
    ckpt = tf.train.Checkpoint(epoch=epoch, model=model)
    manager = tf.train.CheckpointManager(ckpt, f"{model_dir}/tf_ckpts", max_to_keep=1)

    # load epoch number
    ckpt.restore(manager.latest_checkpoint)
    initial_epoch = int(epoch) + 1

    def custom_log_on_epoch_end(epoch, logs):
        # This function logs the summary at the end of each epoch and using it as callback
        # With later versions of tensorflow such as 2.5 this is not needed.
        for name, value in logs.items():
            writer = train_writer
            if "val_" in name:
                name = name[4:]
                writer = validation_writer
            with writer.as_default():
                tf.summary.scalar(name, data=value, step=epoch + 1)

    # defining callbacks
    monitor = f"val_{loss}"
    # This callback saves the best model based on minimum val_loss
    callback_model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint,
        save_best_only=True,
        monitor=monitor,
        mode="min",
        verbose=verbose,
    )

    # The list of callbacks used during training
    # utils.CustomSaver saves the trained models every few epochs as well.
    callbacks = [
        callback_model_checkpoint,
        tf.keras.callbacks.LambdaCallback(on_epoch_end=custom_log_on_epoch_end),
        utils.TrainCheckpoint(ckpt, manager, epoch),
        utils.CustomSaver(save_path=f"{model_dir}/saved_models"),
    ]

    return all_writers, callbacks, epoch, initial_epoch, checkpoint


def save_train_history(history, model_dir, initial_epoch, epoch):
    hist_df = pd.DataFrame(history.history)
    hist_csv_file = f"{model_dir}/training_history_{initial_epoch}_{int(epoch)}.csv"
    hist_df.to_csv(hist_csv_file, index=False)
    logger.info(f"training_history is saved in {hist_csv_file}.")


@click.command(cls=ConfigCommand)
@click.option("--train-mode", required=False, cls=ResourceOption)
@click.option("--database-name", required=True, cls=ResourceOption)
@click.option("--model-dir", required=True, cls=ResourceOption)
@click.option("--pretrained-dir", required=False, cls=ResourceOption)
@click.option("--tf-records-dir", required=False, cls=ResourceOption)
@click.option("--evaluate-dir", required=False, cls=ResourceOption)
@click.option("--loss", default="mse", cls=ResourceOption)
@click.option("--win", required=True, type=click.FLOAT, cls=ResourceOption)
@click.option(
    "--augment-shift", default=[0], type=click.FLOAT, multiple=True, cls=ResourceOption
)
@click.option("--gradient", default=False, is_flag=True, cls=ResourceOption)
@click.option("--dropout", default=False, is_flag=True, cls=ResourceOption)
@click.option("--batch-norm", default=False, is_flag=True, cls=ResourceOption)
@click.option("--first-hidden", default=True, is_flag=True, cls=ResourceOption)
@click.option("--weight-decay", type=click.FLOAT, cls=ResourceOption)
@click.option("--batch-size", default=32, type=click.INT, cls=ResourceOption)
@click.option("--buffer-size", type=click.INT, cls=ResourceOption)
@click.option("--first-kernel", default=30, type=click.INT, cls=ResourceOption)
@click.option("--seed", default=0, type=click.INT, cls=ResourceOption)
@click.option("--debug", default=False, is_flag=True, cls=ResourceOption)
@verbosity_option(cls=ResourceOption)
def train(
    train_mode,
    database_name,
    model_dir,
    pretrained_dir,
    tf_records_dir,
    evaluate_dir,
    loss,
    win,
    augment_shift,
    gradient,
    dropout,
    batch_norm,
    first_hidden,
    weight_decay,
    batch_size,
    buffer_size,
    first_kernel,
    seed,
    debug,
    verbose,
    config=None,
    dump_config=None,
):

    log_parameters(logger)
    tf.random.set_seed(seed)

    if gradient:
        loss = f"{loss}_gradient"
    model, model_metrics, model_loss = init_or_load_model(
        pretrained_dir=pretrained_dir,
        loss=loss,
        win=win,
        dropout=dropout,
        first_kernel=first_kernel,
        batch_norm=batch_norm,
        weight_decay=weight_decay,
        first_hidden=first_hidden,
        gradient=gradient,
    )

    (
        all_writers,
        callbacks,
        epoch,
        initial_epoch,
        checkpoint,
    ) = setup_writers_and_callbacks(
        model_dir=model_dir, model=model, loss=loss, verbose=verbose
    )

    # At some point this spcript is used to train on mix of two databases. In that case the database_name is a list
    if type(database_name) == list:
        print("database_name is a list")
        if len(database_name) == 2:
            dfs = []
            original_dfs = []
            filelists = []
            ds_trains = []
            ds_devels = []
            for database in database_name:
                (
                    df,
                    original_df,
                    filelist,
                    ds_train,
                    ds_devel,
                    epochs,
                ) = load_train_devel_datasets(
                    tf_records_dir=tf_records_dir,
                    win=win,
                    augment_shift=augment_shift,
                    train_mode=train_mode,
                    database_name=database,
                    batch_size=batch_size,
                    loss=loss,
                    debug=debug,
                    buffer_size=buffer_size,
                    gradient=gradient,
                )
                dfs.append(df)
                original_dfs.append(original_df)
                filelists.append(filelist)
                ds_trains.append(ds_train)
                ds_devels.append(ds_devel)
            ds_train = ds_trains[0].concatenate(ds_trains[1])
            ds_devel = ds_devels[0].concatenate(ds_devels[1])
            original_df = pd.concat(original_dfs, sort=False)

            # for key in filelists[0].keys():
            #     if key in filelists[1].keys():
            #         filelist[key] = filelists[0][key] + filelists[1][key]
            filelist = filelists
    else:
        (
            dfs,
            original_df,
            filelists,
            ds_train,
            ds_devel,
            epochs,
        ) = load_train_devel_datasets(
            tf_records_dir=tf_records_dir,
            win=win,
            augment_shift=augment_shift,
            train_mode=train_mode,
            database_name=database_name,
            batch_size=batch_size,
            loss=loss,
            debug=debug,
            buffer_size=buffer_size,
            gradient=gradient,
        )

    history = model.fit(
        ds_train,
        epochs=epochs,
        validation_data=ds_devel,
        verbose=verbose,
        callbacks=callbacks,
        initial_epoch=int(epoch),
    )

    pprint(history.history)

    # save the training history
    save_train_history(
        history=history, model_dir=model_dir, initial_epoch=initial_epoch, epoch=epoch
    )

    # load best model
    model = tf.keras.models.load_model(checkpoint, compile=False)
    model.compile(optimizer="adam", loss=model_loss, metrics=model_metrics)

    if not evaluate_dir:
        evaluate_dir = model_dir
    # compute Pearson coefficient and loss for best model
    for group in ("train", "devel", "test"):

        metrics_original = utils_evaluation.evaluate_method(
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
        # writing only pearson and loss for all on tensorboard
        for name, metric_dict in metrics_original.items():
            if name not in ["pearson", "mse"]:
                continue
            for name2, value in metric_dict.items():
                if name2 not in ["average", "on_all"]:
                    continue
                summary_name = f"{name}_{name2}"
                with all_writers[group].as_default():
                    tf.summary.scalar(summary_name, data=value, step=epochs)


if __name__ == "__main__":
    train()
