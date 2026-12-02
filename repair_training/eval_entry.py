"""Halo's generic environment eval with our environments registered (Halo's wrapper pattern for the eval scripts:
they resolve --env_type through the registry of their own process, so importing and registering first is enough).

Runs inside a Halo trainer image, with /workspace (Halo's checkout, for `scripts.`) on PYTHONPATH:
    python -m repair_training.eval_entry --training_config <config.yaml> --dataset <rows.jsonl> ... (eval_env flags)
"""

from scripts.environments.inference.eval_env import main

from repair_training.halo_env import register

register()

if __name__ == "__main__":
    main()
