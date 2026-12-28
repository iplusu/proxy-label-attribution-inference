#!/bin/bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV /home/ubuntu/.hermes/shared/bot_debates/future-core-bhati-topic-20261209/e6_v3/pilot/.venv/bin/python -B "$@"
