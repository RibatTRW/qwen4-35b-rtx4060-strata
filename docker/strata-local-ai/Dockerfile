FROM local/strata-q4-lite:0.1.81

COPY strata-vision /opt/strata/engine/strata-vision
RUN chmod +x /opt/strata/engine/strata-vision

COPY patch_strata.py /tmp/patch_strata.py
RUN /opt/strata/control/python/bin/python3 /tmp/patch_strata.py && rm -f /tmp/patch_strata.py

ENV STRATA_METRICS_FORMAT=prometheus
