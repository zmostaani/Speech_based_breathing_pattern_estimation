model_dir = '{{ rc.temp }}/experiments/speech/cross_database_ucl_philips/tf_models/mix/{{ train.model }}_{{ train.run_name }}_gradient'
{% if  train.pretrained is defined %}
pretrained_dir = '{{ rc.temp }}/experiments/speech/cross_database_ucl_philips/tf_models/mix/{{ train.pretrained }}_{{ train.run_name }}_gradient'
{% endif %}
{% if  train.tf_records is defined %}
tf_records_dir = '{{ rc.temp }}/experiments/speech/cross_database_ucl_philips/tf_records/mix/{{ train.tf_records }}_{{ train.run_name }}_gradient'
{% endif %}
globals().update({{ train }})
