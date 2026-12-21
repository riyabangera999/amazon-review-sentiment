from pathlib import Path

import numpy as np
import yaml


def load_config(path="configs/config.yaml"):
    """Load the version-controlled experiment settings from the repository."""
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def tfidf_options(config):
    options = dict(config["tfidf"])
    options["ngram_range"] = tuple(options["ngram_range"])
    options["dtype"] = np.dtype(options["dtype"]).type
    return options
