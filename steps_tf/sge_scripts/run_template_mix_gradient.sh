#/bin/bash
set -ex
export PYTHONUNBUFFERED=1
export BOBRC=${BOBRC:-~/.bobrc}

{% for k in cfgset %}
# train {{ k.train.model }}
jman submit -q gpu {% if "job_memory" in k.train %}-m {{ k.train.job_memory }} {% endif -%} --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name {{ k.train.model }}_{{ k.train.run_name }}_gradient -- `which python` train_gradient_mix.py -vvv generated/config_{{ k.train.model }}_{{ k.train.run_name }}_gradient.py
{% endfor %}
