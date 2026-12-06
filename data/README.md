# Input data

Both data sets are third-party data and are not redistributed: neither file is part of the repository, and the archived results in `results/` hold no measured values. Scripts that plot or tabulate the measured values (`make_figures.py` for the figures that show data, `graphical_abstract.py`, `make_numbers.py`) read them from this folder.

## `ps285k.txt` – polystyrene melt (not redistributed here)

Viscosity master curve of a linear polystyrene of molar mass 285 kg/mol, from small-amplitude oscillatory shear converted with the Cox–Merz rule. Source: Q. Huang et al., Macromolecules 46 (2013) 5026–5035, https://doi.org/10.1021/ma4008434, as used in M. Amangeldi et al., Polymers 13 (2021) 4185, https://doi.org/10.3390/polym13234185. Format: two columns, shear rate (1/s) and viscosity (Pa·s), 59 rows. Place the file here to rerun `scripts/real_data.py`.

## `skalak1981_blood.txt` – human blood (downloaded by `scripts/get_data.py`)

Data of R. Skalak, S. R. Keller, T. W. Secomb, J. Biomech. Eng. 103 (1981) 102–115, as digitized from P. D. Ballyk et al., Biorheology 31 (1994) 565–586, by M. T. Gallagher et al., J. Biomech. 85 (2019) 230–238, and published at https://gitlab.com/meuriggallagher/nonnewtonianparamident (file `Salak1981.mat`, log10 values). Format: shear rate (1/s) and viscosity (mPa·s), 12 rows.
