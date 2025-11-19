#!/usr/bin/env python
# # This script was originaly created by Srikanth Nathanhagnli and later eddited by zohreh mostaani

import numpy as np
from math import pi
import peakutils
from bisect import bisect_left, bisect_right
from itertools import repeat
from scipy import stats
import json


def _datacheck_peakdetect(x_axis, y_axis):
    if x_axis is None:
        x_axis = range(len(y_axis))

    if len(y_axis) != len(x_axis):
        raise (ValueError, "Input vectors y_axis and x_axis must have same length")

    # needs to be a numpy array
    y_axis = np.array(y_axis)
    x_axis = np.array(x_axis)
    return x_axis, y_axis


def peakdetect(y_axis, x_axis=None, lookahead=300, delta=0):
    """
    Converted from/based on a MATLAB script at:
    http://billauer.co.il/peakdet.html

    function for detecting local maximas and minmias in a signal.
    Discovers peaks by searching for values which are surrounded by lower
    or larger values for maximas and minimas respectively

    keyword arguments:
    y_axis -- A list containg the signal over which to find peaks
    x_axis -- (optional) A x-axis whose values correspond to the y_axis list
        and is used in the return to specify the postion of the peaks. If
        omitted an index of the y_axis is used. (default: None)
    lookahead -- (optional) distance to look ahead from a peak candidate to
        determine if it is the actual peak (default: 200)
        '(sample / period) / f' where '4 >= f >= 1.25' might be a good value
    delta -- (optional) this specifies a minimum difference between a peak and
        the following points, before a peak may be considered a peak. Useful
        to hinder the function from picking up false peaks towards to end of
        the signal. To work well delta should be set to delta >= RMSnoise * 5.
        (default: 0)
            delta function causes a 20% decrease in speed, when omitted
            Correctly used it can double the speed of the function

    return -- two lists [max_peaks, min_peaks] containing the positive and
        negative peaks respectively. Each cell of the lists contains a tupple
        of: (position, peak_value)
        to get the average peak value do: np.mean(max_peaks, 0)[1] on the
        results to unpack one of the lists into x, y coordinates do:
        x, y = zip(*tab)
    """
    max_peaks = []
    min_peaks = []
    dump = []  # Used to pop the first hit which almost always is false

    # check input data
    x_axis, y_axis = _datacheck_peakdetect(x_axis, y_axis)
    # store data length for later use
    length = len(y_axis)

    # perform some checks
    if lookahead < 1:
        raise ValueError("Lookahead must be '1' or above in value")
    if not (np.isscalar(delta) and delta >= 0):
        raise ValueError("delta must be a positive number")

    # maxima and minima candidates are temporarily stored in
    # mx and mn respectively
    mn, mx = np.Inf, -np.Inf

    # Only detect peak if there is 'lookahead' amount of points after it
    for index, (x, y) in enumerate(zip(x_axis[:-lookahead], y_axis[:-lookahead])):
        if y > mx:
            mx = y
            mxpos = x
        if y < mn:
            mn = y
            mnpos = x

        # look for max####
        if y < mx - delta and mx != np.Inf:
            # Maxima peak candidate found
            # look ahead in signal to ensure that this is a peak and not jitter
            if y_axis[index : index + lookahead].max() < mx:
                max_peaks.append([mxpos, mx])
                dump.append(True)
                # set algorithm to only find minima now
                mx = np.Inf
                mn = np.Inf
                if index + lookahead >= length:
                    # end is within lookahead no more peaks can be found
                    break
                continue
            # else:  #slows shit down this does
            #    mx = ahead
            #    mxpos = x_axis[np.where(y_axis[index:index+lookahead]==mx)]

        # ###look for min####
        if y > mn + delta and mn != -np.Inf:
            # Minima peak candidate found
            # look ahead in signal to ensure that this is a peak and not jitter
            if y_axis[index : index + lookahead].min() > mn:
                min_peaks.append([mnpos, mn])
                dump.append(False)
                # set algorithm to only find maxima now
                mn = -np.Inf
                mx = -np.Inf
                if index + lookahead >= length:
                    # end is within lookahead no more peaks can be found
                    break
            # else:  #slows shit down this does
            #    mn = ahead
            #    mnpos = x_axis[np.where(y_axis[index:index+lookahead]==mn)]

    # Remove the false hit on the first value of the y_axis
    try:
        if dump[0]:
            max_peaks.pop(0)
        else:
            min_peaks.pop(0)
        del dump
    except IndexError:
        # no peaks were found, should the function return empty lists?
        pass

    return [max_peaks, min_peaks]


def _test():
    i = 10000
    x = np.linspace(0, 3.5 * pi, i)
    y = (
        0.3 * np.sin(x)
        + np.sin(1.3 * x)
        + 0.9 * np.sin(4.2 * x)
        + 0.06 * np.random.randn(i)
    )
    _max, _min = peakdetect(y, x, delta=0.30)


def breathing_rate_calculation(wav1, lookahead=50, sample_rate=25):
    time_minutes = np.size(wav1) / (60 * sample_rate)
    i = np.size(wav1)
    x = np.linspace(0, i, i)
    _max, _min = peakdetect(
        wav1, x, lookahead, 0.1
    )  # main peak detection algorithm. 50 is no of datapoints(1.5s) to look ahead from a peak point. chose 50 after repeated experimentation but u can change it too.
    baseline_values = peakutils.baseline(
        wav1
    )  # baseline is found as reference to calculate area under the curve which is  speechtidalvolume value

    xm = [p[0] for p in _max]
    ym = [p[1] for p in _max]
    xn = [p[0] for p in _min]
    yn = [p[1] for p in _min]
    # number of xm or ym  gives number of peakpoints which is number of breathing points
    area = []
    abb = np.empty(len(wav1))
    y = []
    for i in range(0, len(xn) - 1):
        are = np.trapz(wav1[int(xn[i]) : int(xn[i + 1])]) - np.trapz(
            baseline_values[int(xn[i]) : int(xn[i + 1])]
        )
        ab = abb[int(xn[i]) : int(xn[i + 1])]
        ab.fill(are)
        area = np.append(area, are)
        y = np.append(y, ab.tolist())
    # area_under_first_peak = np.trapz(wav1[int(xn[0]) : int(xn[1])]) - np.trapz(baseline_values[int(xn[0]) : int(xn[1])])
    area_norm = (area - min(area)) / (max(area) - min(area))
    # y_norm = (y - min(y)) / (max(y) - min(y))

    breathing_rate = np.size(xm) / time_minutes
    tidal_volume = np.mean(area_norm)
    breath_events = np.size(xm)
    breath_events_pos = xm

    return (
        baseline_values,
        xn,
        yn,
        breath_events_pos,
        ym,
        breath_events,
        breathing_rate,
        tidal_volume,
    )


def breathing_sensitivity_calculation(
    breath_events_pos_prediction, breath_events_pos_label, lookahead
):
    result = []
    for item in breath_events_pos_label:
        left, right = (
            bisect_left(breath_events_pos_prediction, item - lookahead),
            bisect_right(breath_events_pos_prediction, item + lookahead),
        )
        result += zip(repeat(item), breath_events_pos_prediction[left:right])
    sensitivity = np.size(result) / (2 * np.size(breath_events_pos_label))
    precision = np.size(result) / (2 * np.size(breath_events_pos_prediction))
    f1_score = stats.hmean([sensitivity, precision])
    return sensitivity, precision, f1_score


def return_params_from_json(params_json_file):

    with open(params_json_file, "r") as f:
        metrics = json.load(f)

    rate_label = metrics["rate_label"]["on_all"]
    rate_prediction = metrics["rate_prediction"]["on_all"]
    rate_error = metrics["rate_error"]["on_all"]
    tidal_error = metrics["tidal_error"]["on_all"]
    events_sensitivity = metrics["events_sensitivity"]["on_all"]
    events_precision = metrics["events_precision"]["on_all"]
    events_f1 = metrics["events_f1"]["on_all"]

    rate_prediction_shifted = metrics["rate_prediction_shifted"]["on_all"]
    rate_error_shifted = metrics["rate_error_shifted"]["on_all"]
    tidal_error_shifted = metrics["tidal_error_shifted"]["on_all"]
    events_sensitivity_shifted = metrics["events_sensitivity_shifted"]["on_all"]
    events_precision_shifted = metrics["events_precision_shifted"]["on_all"]
    events_f1_shifted = metrics["events_f1_shifted"]["on_all"]

    return (
        rate_label,
        rate_prediction,
        rate_error,
        tidal_error,
        events_sensitivity,
        events_precision,
        events_f1,
        rate_prediction_shifted,
        rate_error_shifted,
        tidal_error_shifted,
        events_sensitivity_shifted,
        events_precision_shifted,
        events_f1_shifted,
    )
