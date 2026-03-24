#!/bin/bash

HOST="localhost"
PORT=8014
TASK="Pick the bottle and turn right and pour into cup."

cd "$(dirname "$0")/.."

python deploy/client_AR.py \
    --host "$HOST"
    --port "$PORT" \
    --task "$TASK"