#/bin/bash
set -ex
export PYTHONUNBUFFERED=1
export BOBRC=${BOBRC:-~/.bobrc}

{% for k in cfgset %}
# crossdb {{ k.crossdb.model }}
jman submit -q sgpu {% if "job_memory" in k.crossdb %}-m {{ k.crossdb.job_memory }} {% endif -%} --environment="BOBRC=${BOBRC}","PYTHONUNBUFFERED=${PYTHONUNBUFFERED}" --name {{ k.crossdb.model }}_gradient_test_on_{{ k.crossdb.database_name }} -- `which python` test.py -vvv generated_cdb/config_{{ k.crossdb.model }}_{{ k.crossdb.trained_database }}_gradient.py
{% endfor %}
