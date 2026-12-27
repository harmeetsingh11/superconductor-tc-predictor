# Data

## Source

| | |
|---|---|
| Dataset | Superconductivity Data (UCI Machine Learning Repository, id 464) |
| Page | https://archive.ics.uci.edu/dataset/464/superconductivty+data |
| DOI | [10.24432/C53P47](https://doi.org/10.24432/C53P47) |
| Creator | Kam Hamidieh |
| Original records | SuperCon database, National Institute for Materials Science (NIMS), Japan |
| License | [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |

Cite the dataset as UCI requests:

> Hamidieh, K. (2018). Superconductivty Data [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C53P47

and the paper that introduced it:

> Hamidieh, K. (2018). A data-driven statistical model for predicting the critical
> temperature of a superconductor. *Computational Materials Science*, 154, 346–354.
> https://doi.org/10.1016/j.commatsci.2018.07.052

## Files (`data/raw/`)

| File | Rows | Contents |
|---|---|---|
| `unique_m.csv` | 21,263 | One column per chemical element (how many atoms of it each material contains), the critical temperature `critical_temp` in kelvin, and the formula string `material`. **This is the file the model is trained on**, because the API receives a chemical formula. |
| `train.csv` | 21,263 | 81 features engineered by the dataset author from element properties (atomic mass, radius, valence, ...) plus `critical_temp`. Used in the notebook only, as a comparison point. |

## Why the data is committed

The files are small (about 27 MB) and the license allows redistribution with
attribution. Committing them means the notebook and `train.py` work even if the UCI
website is unavailable, which keeps the project fully reproducible.
`data/checksums.sha256` records the expected SHA-256 hash of each file.

## Re-downloading

```bash
uv run python -m superconductor_tc.data --force
```

The script downloads the official zip from UCI, extracts only the two expected files,
and checks their row counts and checksums.
