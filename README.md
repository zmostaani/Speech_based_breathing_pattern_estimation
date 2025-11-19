## Breathing Signal Estimation

This repository contains the code for estimating breathing patterns and
parameters from speech signals using raw waveform input. The implementation has
been used to produce the results for the raw waveform based method presented in the following paper:


V. S. Nallanthighal, Z. Mostaani, A. H¨arm¨a, H. Strik, and M. Magimai-Doss,
“Deep learning architectures for estimating breathing signal and respiratory
parameters from speech recordings,” Neural Networks, vol. 141, pp. 211–224,
2021.



### Usage
The code is implemented using TensorFlow 2.0.

The main files to look at are in the steps_tf folder. The training and
evaluation is done using the train.py and test.py files respectively. The
required functions are in utils.py and utils_evaluation.py files.

The files breathing_param_calculation.py and breathing_param_utils.py are used
for calculation of breathing parameters from the estimated breathing signal.

All the files started with plot_ are used to generate various plots during the
training and evaluation process.

All the files started with prepare_report_ are used to aggregate the performance
of various models and generate the report tables.

Using grid_search.yaml file and config_template files, it is possible to
generate bash files that submit the scripts to SGE cluster for training and
evaluation. All the files required for this are in the sge_scripts folder.

Other files are used during analysis of the models.






