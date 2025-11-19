model_dir = '{{ rc.temp }}/experiments/speech/breathing_philips/downsampled/gradient/tf_models/{{ train.model }}_{{ train.database_name }}_gradient'
{% if  train.pretrained is defined %}
pretrained_dir = '{{ rc.temp }}/experiments/speech/breathing_philips/downsampled/gradient/tf_models/{{ train.pretrained }}_{{ train.database_name }}_gradient'
{% endif %}
{% if  train.tf_records is defined %}
tf_records_dir = '{{ rc.temp }}/experiments/speech/breathing_philips/downsampled/tf_records/{{ train.tf_records }}_{{ train.database_name }}_gradient'
{% endif %}
globals().update({{ train }})
