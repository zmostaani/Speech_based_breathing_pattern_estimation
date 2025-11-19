#!/usr/bin/env python
# debug me with
# python -m IPython --pdb -- train.py -vvv generated/config_model_13.py --debug
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from functools import partial
from bob.extension import rc
import json
from collections import defaultdict

from sklearn.metrics import mean_squared_error
import os
import errno

import itertools
import pickle

from glob import glob

from global_config import *


def return_file_list(train_mode, database_name=None):
    if not train_mode:
        if database_name in ["philips", "philips_ds"]:
            return FILELIST_PHILIPS
        elif database_name == "philips_small":
            return FILELIST_PHILIPS_SMALL
        elif database_name == "ucl":
            return FILELIST_UCL
    if train_mode == "on_all":
        return FILELIST_ALL_UCL


def load_root_dir(database_name):
    if database_name in ["philips", "philips_small"]:
        root_dir = rc["BREATHING_PHILIPS"]
    elif database_name == "philips_ds":
        root_dir = rc["BREATHING_PHILIPS_DOWNSAMPLED"]
    else:
        root_dir = rc["ComParE2020_UCL-SBM"]
    return root_dir


class TrainCheckpoint(tf.keras.callbacks.Callback):
    """ Relaod the previous checkpoint and save the last checkpoint at the end of an epoch
    """

    def __init__(self, ckpt, manager, epoch):
        self.ckpt = ckpt
        self.manager = manager
        self.epoch = epoch

    def on_train_begin(self, logs=None):
        self.ckpt.restore(self.manager.latest_checkpoint)
        if self.manager.latest_checkpoint:
            print(f"Restored from {self.manager.latest_checkpoint}")
        else:
            print("Initializing from scratch.")

    def on_epoch_end(self, epoch, logs=None):
        self.epoch.assign(epoch + 1)
        ckpt, manager = self.ckpt, self.manager
        save_path = manager.save()
        print(f"\nSaved checkpoint for epoch {int(ckpt.epoch)}: {save_path}")


class CustomSaver(tf.keras.callbacks.Callback):
    """ Save the model after every 20 epochs
    """

    def __init__(self, save_path):
        self.save_path = save_path

    def on_epoch_end(self, epoch, logs=None):
        if not (epoch + 1) % 20:  # or save after some epoch, each k-th epoch etc.
            self.model.save(f"{self.save_path}/model_{epoch+1}")
            print(
                f"\nSaved model for epoch {epoch + 1}: {self.save_path}/model_{epoch+1}"
            )


def csv_to_df(root_dir=rc["BREATHING_PHILIPS_DOWNSAMPLED"], database_name="philips_ds"):
    """ Load the list of audio files and labels to data frames

    Parameters
    ----------
    - root_dir: str The root directory to the databse
    - database_name: str The name of the database

    Returns
    -------
    - df: pandas dataframe The dataframe including the path to audio and the
        path to the labels for philips database or the actual labels for ucl
        database.
    - original_df: pandas dataframe The dataframe including the path to audio,
        the timeframe for which the value of the label is given. It has as many
        rows of data as the sum of timeframes over all the database.

    """

    def to_float(x):
        try:
            return float(x)
        except ValueError:
            return float("nan")

    # when training with philips database, the labels are saved in separate wav
    # files similar to audio files, therefore the output dataframe includes only
    # the path to audio files and labels.
    if database_name in ["philips", "philips_ds", "philips_small"]:
        lab_dir = root_dir + "/lab/"
        lab_list = sorted(list(glob(os.path.join(lab_dir, "*.csv"))))

        original_df = pd.DataFrame()

        for file in lab_list:

            temp_df = pd.read_csv(
                file, dtype={"filename": str}, converters={"timeFrame": to_float},
            )

            original_df = original_df.append(temp_df)

        audio = sorted(glob(f"{root_dir}/audio/*.wav"))
        df = pd.DataFrame({"audio_name": audio})
        df["label_name"] = df["audio_name"].apply(
            lambda x: x.replace(f"{root_dir}/audio", f"{root_dir}/resp").replace(
                "_Audio", "_Resp"
            )
        )
    # The labels in ucl dataset are given in one big csv files, so the output
    # dataframe includes the path to audio files and the actual values of the
    # labels.
    elif database_name == "ucl":
        original_df = pd.read_csv(
            f"{root_dir}/lab/labels.csv",
            dtype={"filename": str},
            converters={"upper_belt": to_float},
        )
        df = original_df.drop(["timeFrame"], axis=1)
        df = df.groupby("filename")["upper_belt"].apply(list).reset_index(name="label")
        df["audio_name"] = df["filename"].apply(lambda x: f"{root_dir}/wav/" + x)
        df = df.drop(["filename"], axis=1)
    return df, original_df


def filter_df(df, group, filelist):
    """ outputs a dataframe that includes the files in a given group

    Parameters
    ----------
    - df: dataframe
        Given dataframe including the path to all audio files
    - group: str
        The group for which the data is required.
    - filelist: dict
        A dictionary containing the file audio name of the files in a database

    Returns
    -------
    - df: pandas dataframe
        A dataframe including the path to the audio and to the labels or the
        actual labels for only the files in a given group.

    """
    if group not in ("train", "devel", "test", "all"):
        raise ValueError(str(group))

    filelist_group = filelist[group]
    # filter the data frame
    df = df[df["audio_name"].apply(lambda x: any(name in x for name in filelist_group))]
    return df


def read_frame_normalize_audio(
    filename, labelname, win, augment_shift=0, database_name="philips_ds", gradient=None
):
    """ Read each audio file, frame it, normalize the data. It also loads the
label data in case of philips database.

    Parameters
    ----------
    - filename: str
        The path to audio file
    - labelname: str or array
        The path to audio file in case of philips database or the actual labels for ucl database.
    - win: float
                The input window size to the network in seconds.
    - augment_shift: float
        The amount of shift in the starting points of audio for framing in seconds.
    - database_name: str
        The name of the database
    - gradient: bool
        Determines if we are using the gradient of the sensor value as well as the sensor value for training or not.

    Returns
    -------
    - audio: tensor
        An array tensor with all the frames from one utterance
    - label: tensor
        An array tensor with all the labels from one utterance
    """
    # shift cannot be changed because labels have this shift
    if database_name in ["ucl", "philips_ds"]:
        shift = 0.04
    else:
        shift = 0.01
    sample_rate = 16000
    raw = tf.io.read_file(filename)
    audio, _ = tf.audio.decode_wav(raw, desired_channels=1)
    audio = tf.reshape(audio, (-1,))

    # This section of the code is to find how much padding is required to make sure we used all the labels
    # For each frame with length of frame_length we will have one sample for label which is associated
    # with the last 0.04 second of the recording (640 samples)
    # frame_step is equal to the number of audio samples for which we have one lable sample (640)
    # frame_augmet is used when we want to have augmentation in the data by shifting the start of framing
    # by a number between 0 and 640
    # extra_samples is the number of samples which will remain if we use all the frames of the data (a number less than 640)
    frame_length = int(win * float(sample_rate))
    frame_step = int(shift * float(sample_rate))
    frame_augment = int(augment_shift * float(sample_rate))
    extra_samples = int(tf.shape(audio)[0] % frame_step)
    # The number of required paddings
    pad = frame_length - frame_step - frame_augment - extra_samples
    # In case the frame_length is same as frame_step this can become negative and hence the max function
    # pad = tf.math.maximum(pad, 0)
    # pad with zeros from the beginning because we want
    # label to correspond to the last segment in a frame
    audio = tf.pad(audio, [[pad, frame_augment]])
    audio = tf.signal.frame(audio, frame_length=frame_length, frame_step=frame_step)

    # reading respiratory signal and make sure the number of samples are correct for audio frames and labels
    if database_name in ["philips", "philips_ds", "philips_small"]:
        raw = tf.io.read_file(labelname)
        resp, _ = tf.audio.decode_wav(raw, desired_channels=1)
    else:
        resp = labelname

    # because the frame rate for audio and label differs in some marginal cases
    # the number of audio samples are not compatible with the number of
    # available repiratory signal. Here we make sure that the numbers are compatible.
    if tf.shape(resp)[0] >= tf.shape(audio)[0]:
        resp = resp[: tf.shape(audio)[0]]
    else:
        audio = audio[: tf.shape(resp)[0]]
    resp = tf.reshape(resp, (-1,))

    # mean std normalize audio
    std_floor = 1e-3
    mean, var = tf.nn.moments(audio, axes=-1, keepdims=True)
    std = tf.math.sqrt(var)
    std = tf.where(std < std_floor, std_floor, std)
    audio = (audio - mean) / std
    audio = tf.expand_dims(audio, 2)

    # If we want to train with the sensor gradient as well we need to calculate
    # the sensor gradient. We need to pad the respiratory signal to be able to
    # account for the first gradient sample. At the end we want to have the same
    # number of samples for respiratory signal as well as the gradient.
    if gradient:
        resp_frame_sample = int(win / shift) - 1
        resp_pad = tf.pad(resp, [[resp_frame_sample, 0]])
        resp_gradient = resp_pad[resp_frame_sample:] - resp_pad[:-resp_frame_sample]
        label = tf.stack([resp, resp_gradient], axis=1)
    else:
        label = resp
    return audio, label


def flat_map_batch(
    data, batch_size, win, augment_shift=0, database_name="philips_ds", gradient=None
):
    fs = tf.random.uniform((1,), 0, batch_size, dtype=tf.int32, seed=1234)[0]
    if database_name in ["philips", "philips_ds", "philips_small"]:
        labelname = data["label_name"]
    else:
        labelname = data["label"]
    filename = data["audio_name"]

    audio, label = read_frame_normalize_audio(
        filename,
        labelname,
        win,
        augment_shift=augment_shift,
        database_name=database_name,
        gradient=gradient,
    )
    # label = read_resp(labelname)
    remain = (tf.shape(audio)[0] - fs) % batch_size
    end = tf.shape(audio)[0] - remain
    audio = audio[fs:end]
    label = label[fs:end]
    audio = tf.reshape(audio, [-1, batch_size, audio.shape[1], audio.shape[2]])
    if gradient:
        label = tf.reshape(label, (-1, batch_size, label.shape[1]))
    else:
        label = tf.reshape(label, (-1, batch_size))
    return tf.data.Dataset.from_tensor_slices((audio, label))


def dataset_flat_map(
    data, win, augment_shift=0, database_name="philips_ds", gradient=None,
):
    if database_name in ["philips", "philips_ds", "philips_small"]:
        labelname = data["label_name"]
    else:
        labelname = data["label"]
    filename = data["audio_name"]
    audio, label = read_frame_normalize_audio(
        filename,
        labelname,
        win,
        augment_shift=augment_shift,
        database_name=database_name,
        gradient=gradient,
    )
    # label = read_resp(labelname)
    return tf.data.Dataset.from_tensor_slices((audio, label))


def get_train_dataset(
    df,
    win,
    augment_shift=0,
    group="train",
    filelist=FILELIST_PHILIPS,
    correlation_win=None,
    database_name="philips_ds",
    gradient=None,
):
    df = filter_df(df, group, filelist)
    dataset = tf.data.Dataset.from_tensor_slices(dict(df)).shuffle(len(df))
    if correlation_win is None:
        dataset = dataset.interleave(
            partial(
                dataset_flat_map,
                win=win,
                augment_shift=augment_shift,
                database_name=database_name,
                gradient=gradient,
            ),
            # num_parallel_calls=tf.data.experimental.AUTOTUNE,
        )
    else:
        dataset = dataset.interleave(
            partial(
                flat_map_batch,
                batch_size=correlation_win,
                win=win,
                database_name=database_name,
                gradient=gradient,
            ),
            # num_parallel_calls=tf.data.experimental.AUTOTUNE,
        )
    return dataset


def dataset_map(
    data, win, database_name="philips_ds", gradient=None,
):

    filename = data["audio_name"]
    if database_name in ["philips", "philips_ds", "philips_small"]:
        labelname = data["label_name"]
    else:
        labelname = data["label"]
    audio, label = read_frame_normalize_audio(
        filename=filename,
        labelname=labelname,
        win=win,
        database_name=database_name,
        gradient=gradient,
    )
    if database_name in ["philips", "philips_ds", "philips_small"]:
        del data["label_name"]
    data["audio"] = audio
    data["label"] = label
    return data


def get_predict_dataset(
    df,
    win,
    group="test",
    filelist=FILELIST_PHILIPS,
    database_name="philips_ds",
    gradient=None,
):
    df = filter_df(df, group, filelist)
    dataset = tf.data.Dataset.from_tensor_slices(dict(df)).map(
        partial(dataset_map, win=win, database_name=database_name, gradient=gradient,),
        # num_parallel_calls=tf.data.experimental.AUTOTUNE,
    )
    return dataset


def CNN(
    win,
    dropout=False,
    first_kernel=30,
    dropout_rate=0.6,
    batch_norm=False,
    weight_decay=None,
    first_hidden=True,
    gradient=None,
    **kwargs,
):
    if weight_decay is not None:
        kernel_regularizer = tf.keras.regularizers.l2(weight_decay)
    else:
        kernel_regularizer = None
    lyrs = [
        layers.Conv1D(
            filters=128,
            kernel_size=first_kernel,
            strides=10,
            use_bias=not batch_norm,
            input_shape=(int(win * 16000), 1),
            kernel_regularizer=kernel_regularizer,
        ),
        layers.Activation("relu"),
        layers.MaxPool1D(pool_size=2, strides=2),
        layers.Conv1D(
            filters=256,
            kernel_size=10,
            strides=5,
            use_bias=not batch_norm,
            kernel_regularizer=kernel_regularizer,
        ),
        layers.Activation("relu"),
        layers.MaxPool1D(pool_size=3, strides=3),
        layers.Conv1D(
            filters=512,
            kernel_size=4,
            strides=2,
            use_bias=not batch_norm,
            kernel_regularizer=kernel_regularizer,
        ),
        layers.Activation("relu"),
        layers.MaxPool1D(pool_size=1, strides=1),
        layers.Conv1D(
            filters=512,
            kernel_size=3,
            strides=1,
            use_bias=not batch_norm,
            kernel_regularizer=kernel_regularizer,
        ),
        layers.Activation("relu"),
        layers.MaxPool1D(pool_size=1, strides=1),
        layers.Flatten(),
    ]

    if dropout:
        lyrs += [layers.Dropout(rate=dropout_rate)]

    if first_hidden:
        lyrs += [
            layers.Dense(
                units=10, use_bias=not batch_norm, kernel_regularizer=kernel_regularizer
            ),
            layers.Activation("tanh"),
        ]

    if gradient:
        lyrs += [
            layers.Dense(units=2, kernel_regularizer=kernel_regularizer),
        ]
    else:
        lyrs += [
            layers.Dense(units=1, kernel_regularizer=kernel_regularizer),
        ]

    if batch_norm:
        offset = 1
        for i in range(4):
            lyrs.insert(i * 3 + offset, layers.BatchNormalization(scale=False))
            offset += 1
        if first_hidden:
            lyrs.insert(-2, layers.BatchNormalization(scale=False))

    model = tf.keras.Sequential(lyrs, **kwargs)
    model.summary()
    return model


def pearson_coefficient(y_true, y_pred):
    return tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)


def correlation(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    return 1 / (1 + corr) - 0.5


def correlation_mse(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    mse = tf.keras.losses.MSE(y_true, y_pred)
    loss = (1 / (1 + corr)) + mse - 0.5
    return loss


def correlation_gradient(y_true, y_pred):
    loss = correlation(y_true=y_true[..., 0], y_pred=y_pred[..., 0])
    loss += correlation(y_true=y_true[..., 1], y_pred=y_pred[..., 1])
    return loss / 2


def correlation_mse_gradient(y_true, y_pred):
    loss = correlation_mse(y_true=y_true[..., 0], y_pred=y_pred[..., 0])
    loss += correlation_mse(y_true=y_true[..., 1], y_pred=y_pred[..., 1])
    return loss / 2


def mse_gradient(y_true, y_pred):
    loss = tf.keras.losses.MSE(y_true=y_true[..., 0], y_pred=y_pred[..., 0])
    loss += tf.keras.losses.MSE(y_true=y_true[..., 1], y_pred=y_pred[..., 1])
    return loss / 2


def correlation_squared(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    return (1 - corr) ** 2


def correlation_squared_mse(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    mse = tf.keras.losses.MSE(y_true, y_pred)
    loss = (1 - corr) ** 2 + mse
    return loss


def correlation_squared_mse_v2(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    mse = tf.keras.losses.MSE(y_true, y_pred)
    loss = 1 - corr ** 2 + mse
    return loss


def correlation_squared_v2(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    mse = tf.keras.losses.MSE(y_true, y_pred)
    loss = 1 - corr ** 2
    return loss


def correlation_v2(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    return 1 - corr


def correlation_v2_mse(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    mse = tf.keras.losses.MSE(y_true, y_pred)
    loss = 1 - corr + mse
    return loss


#############################
def correlation_mae(y_true, y_pred):
    corr = tfp.stats.correlation(y_true, y_pred, sample_axis=0, event_axis=None)
    mae = tf.keras.losses.MAE(y_true, y_pred)
    loss = (1 / (1 + corr)) + mae - 0.5
    return loss


def correlation_mae_gradient(y_true, y_pred):
    loss = correlation_mae(y_true=y_true[..., 0], y_pred=y_pred[..., 0])
    loss += correlation_mae(y_true=y_true[..., 1], y_pred=y_pred[..., 1])
    return loss / 2


def mae_gradient(y_true, y_pred):
    loss = tf.keras.losses.MAE(y_true=y_true[..., 0], y_pred=y_pred[..., 0])
    loss += tf.keras.losses.MAE(y_true=y_true[..., 1], y_pred=y_pred[..., 1])
    return loss / 2


####################################


def berhu_wrapper(threshold=0.2):
    def berhu(y_true, y_pred):
        diff = tf.math.abs(y_true - y_pred)
        delta = threshold * tf.math.reduce_max(diff)
        loss = tf.where(diff <= delta, diff, tf.divide(tf.square(diff), (2 * delta)))
        return tf.reduce_sum(loss)

    return berhu


# to save dataset as tfrecords and load from them. Code from bob.learn.tensorflow


def tfrecord_name_and_json_name(output):
    output = normalize_tfrecords_path(output)
    json_output = output[: -len(TFRECORDS_EXT)] + ".json"
    return output, json_output


def normalize_tfrecords_path(output):
    if not output.endswith(TFRECORDS_EXT):
        output += TFRECORDS_EXT
    return output


def bytes_feature(value):
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()  # BytesList won't unpack a string from an EagerTensor.
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def dataset_to_tfrecord(dataset, output):
    """Writes a tf.data.Dataset into a TFRecord file.

    Parameters
    ----------
    dataset : ``tf.data.Dataset``
        The tf.data.Dataset that you want to write into a TFRecord file.
    output : str
        Path to the TFRecord file. Besides this file, a .json file is also created.
        This json file is needed when you want to convert the TFRecord file back into
        a dataset.

    Returns
    -------
    ``tf.Operation``
        A tf.Operation that, when run, writes contents of dataset to a file. When
        running in eager mode, calling this function will write the file. Otherwise, you
        have to call session.run() on the returned operation.
    """
    output, json_output = tfrecord_name_and_json_name(output)
    # dump the structure so that we can read it back
    meta = {
        # "output_types": repr(dataset.output_types),
        # "output_shapes": repr(dataset.output_shapes),
        "output_types": repr(tf.compat.v1.data.get_output_types(dataset)),
        "output_shapes": repr(tf.compat.v1.data.get_output_shapes(dataset)),
    }
    with open(json_output, "w") as f:
        json.dump(meta, f)

    # create a custom map function that serializes the dataset
    def serialize_example_pyfunction(*args):
        feature = {}
        for i, f in enumerate(args):
            key = f"feature{i}"
            feature[key] = bytes_feature(f)
        example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
        return example_proto.SerializeToString()

    def tf_serialize_example(*args):
        args = tf.nest.flatten(args)
        args = [tf.io.serialize_tensor(f) for f in args]
        tf_string = tf.py_function(serialize_example_pyfunction, args, tf.string)
        return tf.reshape(tf_string, ())  # The result is a scalar

    dataset = dataset.map(tf_serialize_example)
    writer = tf.data.experimental.TFRecordWriter(output)
    return writer.write(dataset)


def dataset_from_tfrecord(tfrecord, num_parallel_reads=None):
    """Reads TFRecords and returns a dataset.
    The TFRecord file must have been created using the :any:`dataset_to_tfrecord`
    function.

    Parameters
    ----------
    tfrecord : str or list
        Path to the TFRecord file. Pass a list if you are sure several tfrecords need
        the same map function.
    num_parallel_reads: int
        A `tf.int64` scalar representing the number of files to read in parallel.
        Defaults to reading files sequentially.

    Returns
    -------
    ``tf.data.Dataset``
        A dataset that contains the data from the TFRecord file.
    """
    # these imports are needed so that eval can work
    from tensorflow import TensorShape

    # from tensorflow.compat.v1 import Dimension

    if isinstance(tfrecord, str):
        tfrecord = [tfrecord]
    tfrecord = [tfrecord_name_and_json_name(path) for path in tfrecord]
    json_output = tfrecord[0][1]
    tfrecord = [path[0] for path in tfrecord]
    raw_dataset = tf.data.TFRecordDataset(
        tfrecord, num_parallel_reads=num_parallel_reads
    )

    with open(json_output) as f:
        meta = json.load(f)
    for k, v in meta.items():
        meta[k] = eval(v)
    output_types = tf.nest.flatten(meta["output_types"])
    output_shapes = tf.nest.flatten(meta["output_shapes"])
    feature_description = {}
    for i in range(len(output_types)):
        key = f"feature{i}"
        feature_description[key] = tf.io.FixedLenFeature([], tf.string)

    def _parse_function(example_proto):
        # Parse the input tf.Example proto using the dictionary above.
        args = tf.io.parse_single_example(example_proto, feature_description)
        args = tf.nest.flatten(args)
        args = [tf.io.parse_tensor(v, t) for v, t in zip(args, output_types)]
        args = [tf.reshape(v, s) for v, s in zip(args, output_shapes)]
        return tf.nest.pack_sequence_as(meta["output_types"], args)

    return raw_dataset.map(_parse_function)
