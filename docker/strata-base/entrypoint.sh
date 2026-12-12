#!/bin/sh
set -eu
mkdir -p "${XDG_CONFIG_HOME:-/tmp/strata-config}/strata" "${XDG_DATA_HOME:-/tmp/strata-data}"
exec /opt/strata/control/bin/strata serve "$@"
