"""Input data and result files shared by the scripts of the paper.

The two measured flow curves are third-party data and are not part of this
repository (see data/README.md): the blood data are downloaded by
scripts/get_data.py, the polystyrene data must be obtained from their source.
The archived results in results/ therefore hold no measured values; scripts
that plot or tabulate the data read them from data/.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
RES = os.path.join(HERE, '..', 'results')
FILES = {'ps285k': 'ps285k.txt', 'skalak': 'skalak1981_blood.txt'}
HOW = {'ps285k': 'see data/README.md for the source of the polystyrene data',
       'skalak': 'run scripts/get_data.py to download the blood data'}


def load_data(tag):
    """Shear rates and viscosities of data set `tag` ('ps285k' or 'skalak'), sorted by shear rate."""
    path = os.path.join(DATA, FILES[tag])
    if not os.path.exists(path):
        raise SystemExit(f"data/{FILES[tag]} is missing: {HOW[tag]}. "
                         "The measured data are not redistributed in this repository.")
    d = np.loadtxt(path)
    d = d[np.argsort(d[:, 0])]
    return d[:, 0], d[:, 1]


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
