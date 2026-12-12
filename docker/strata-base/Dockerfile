FROM node:26-trixie-slim

WORKDIR /opt/strata/control

COPY control /opt/strata/control
COPY engine /opt/strata/engine
COPY entrypoint.sh /opt/strata/entrypoint.sh

RUN chmod +x /opt/strata/entrypoint.sh /opt/strata/control/bin/strata /opt/strata/engine/strata

ENV LD_LIBRARY_PATH=/opt/strata/engine \
    HOME=/tmp \
    XDG_CONFIG_HOME=/tmp/strata-config \
    XDG_DATA_HOME=/tmp/strata-data \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["/opt/strata/entrypoint.sh"]
