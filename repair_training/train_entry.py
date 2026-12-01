"""Training entry point: registers the ``repair`` environment, then runs Halo's stock environmental-GRPO main.

Launched under torchrun inside the Halo image (the wrapper pattern in Halo's custom.md):
    torchrun --nproc_per_node=N -m repair_training.train_entry <config.yaml>
"""

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

from repair_training.halo_env import register

register()  # the factory lives in repair_training.halo_env so Ray actors can import it

if __name__ == "__main__":
    with_distributed_teardown(main)()
