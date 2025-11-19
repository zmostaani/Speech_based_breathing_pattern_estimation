#!/usr/bin/python3

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

os.system("export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH")



def load_save_weights(model_dir):

    model_name = model_dir.split('/')[-1]
    out_dir = f"{model_dir}/frequency_response"
    file_dir = f"{out_dir}/conv_1_ws_{model_name}.txt"

    if not os.path.exists(file_dir):
        os.makedirs(out_dir)
        model = tf.keras.models.load_model(f"{model_dir}/best", compile=False)
        conv1_wts = np.squeeze(model.layers[0].get_weights()[0], axis=1)
        with open(file_dir, 'w') as f:
            np.savetxt(f, conv1_wts)

        print(f"weights for model {item} has been saved in {file_dir}.")
    else:
        conv1_wts = np.loadtxt(file_dir)

    conv1_wts_t = conv1_wts.transpose()

    return conv1_wts_t


def plot_frequency_response(weights, model_dir, n_dft_points=4092, figsize=(7,5), ):
    model_name = model_dir.split('/')[-1]
    # out_dir = f"{model_dir}/frequency_response"
    out_dir = "frequency_response"

    filters = 0;
    freq=np.arange(0,n_dft_points/2-1)*(16000/n_dft_points)
    n_filters=np.shape(weights)[0]
    for i in range(n_filters):
        f = np.abs(np.fft.fft(weights[i,:],n_dft_points))
        f=f[1:int(n_dft_points/2)]
        filters = filters + f

    filters_kw16_lp=filters/n_filters
    fig, ax = plt.subplots(1, constrained_layout=True, figsize=figsize)
    ax.plot(freq, filters_kw16_lp/max(filters_kw16_lp), label="accumulative frequency response")
    ax.grid(True, lw=0.5)
    ax.yaxis.set_ticks(np.arange(0.1, 1.1, 0.1))
    # ax.set_title(f"Acumulative Frequency Response for model {model_name}")
    ax.set_title("Acumulative Frequency Response", fontsize='x-large')
    plt.ylabel(r'$|X(\omega)|$',  fontsize='x-large')
    plt.xlabel("Frequency (Hz)",  fontsize='x-large')

    plt.savefig(
        f"{out_dir}/frequency_response_{model_name}.png",
        bbox_inches="tight",
    )
    plt.close()



if __name__ == "__main__":

    models_dir = "/path_to_models/"

    models = {
        # "model_07_corr_mse_philips_ds": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        "model_11_mse_philips_ds": "win:4, , corr_win: 400, loss: corr_mse, gradient: F",
        # "model_06_corr_mse_ucl" : "win: 3, corr_win: 1024, loss: corr_mse, gradient: F",
    }

    for item in models.keys():
        model_dir = models_dir + item
        conv1_wts = load_save_weights(model_dir)

        plot_frequency_response(conv1_wts, model_dir, n_dft_points=4092, figsize=(8,6), )
        print(
                f"frequency response for model {item} is saved"
            )
