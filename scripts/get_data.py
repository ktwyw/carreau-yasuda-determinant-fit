"""Download the blood data of Gallagher et al. (2019) and write data/skalak1981_blood.txt."""
import io, os, urllib.request
import numpy as np
from scipy.io import loadmat

URL = ("https://gitlab.com/api/v4/projects/8702043/repository/files/Salak1981.mat/raw?ref=master")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'data', 'skalak1981_blood.txt')

if __name__ == '__main__':
    raw = urllib.request.urlopen(URL, timeout=60).read()
    d = 10.0 ** loadmat(io.BytesIO(raw))['Skalak1981']
    d = d[np.argsort(d[:, 0])]
    np.savetxt(OUT, d, fmt='%.9g',
               header='shear rate (1/s)  viscosity (mPa s); Skalak et al. (1981) blood data as digitised by '
                      'Gallagher et al. (2019), file Salak1981.mat (stored as log10), '
                      'gitlab.com/meuriggallagher/nonnewtonianparamident')
    print('wrote', OUT, d.shape)
