#!/bin/bash

HOST="localhost"
PROMPT=8014
TASK="Pick the bottle and turn right and pour into cup."


python client_AR.py \
    --host "$HOST" \
    --port "$PORT" \
    --prompt "$PROMPT"