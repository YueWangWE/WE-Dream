# LAM core

This is the inherited DreamDojo latent-action model implementation. The release example uses `lam.modules.LatentActionModel` directly with the official checkpoint, preserving its encoder and preprocessing semantics. The optional `lam/model.py` Lightning wrapper is retained as upstream reference.

See [the pair extraction example](../../examples/extract_latent_pair.py) and [latent-action guide](../../docs/LATENT_ACTION.md). Original cluster launchers and dataset processing jobs are not required by the example.
