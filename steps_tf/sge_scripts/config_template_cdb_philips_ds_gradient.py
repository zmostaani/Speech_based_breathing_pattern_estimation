model_dir = '{{ rc.temp }}/experiments/speech/breathing_philips/downsampled/gradient/tf_models/{{crossdb.model}}_{{ crossdb.trained_database }}_gradient'
evaluate_dir = '{{ rc.temp }}/experiments/speech/cross_database_ucl_philips/evaluations/{{ crossdb.database_name }}/{{crossdb.model}}_{{ crossdb.trained_database }}_gradient'
# {% if  train.tf_records is defined %}
# tf_records_dir = '{{ rc.temp }}/experiments/speech/breathing_philips/tf_records/{{ train.tf_records }}'
# {% endif %}
globals().update({{ crossdb }})
