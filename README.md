# Flow-Aware Ellipsoidal Filtration — Thesis Experiments

Replication code for the experiments in my PhD thesis. Each experiment corresponds to a section in Chapter 5, except Experiment 5 which provides the method figures used in Chapter 4.

If you use this code, please cite the associated paper (see [CITATION.cff](CITATION.cff)):

> Eryilmaz, O. B., Katar, C., and Little, M. A. (2026). Flow-aware ellipsoidal filtration for persistent homology of recurrent signals. *Chaos*, 36(3), 033140. https://doi.org/10.1063/5.0317749

---

## Experiments

| # | Experiment | Thesis section | Produces |
|---|---|---|---|
| 1 | [Filtration Comparison](experiments/01_filtration_comparison/) | §5.1 | Filtration grids: Fermat, Vietoris–Rips, Ellipsoidal |
| 2 | [Chirp Signal Denoising](experiments/02_chirp_denoising/) | §5.2.1 | RMSE vs SNR, ablation study, filtered signals, persistence diagrams |
| 2† | [EWT Comparison](experiments/02_chirp_denoising/ewt_comparison.py) | §5.2.2 | EWT vs ellipsoidal filter RMSE comparison |
| 3 | [Accelerometer Denoising](experiments/03_accelerometer_denoising/) | §5.2.3 | Denoising grids, persistence diagrams, time series |
| 4 | [Recurrence Time Estimation](experiments/04_recurrence_time_estimation/) | §5.3 | MAE comparison across SNR levels and scales |
| 5 | [Method Visualizations](experiments/05_visualizations/) | Ch. 4 | Ellipsoid intersection figures |
| 6 | [Sampling Density](experiments/06_sampling_density/) | §5.2.1 | RMSE vs SNR for n = 250, 500, 750 samples |

† Requires `ewtpy`: `pip install ewtpy`

---

## Setup

```bash
git clone https://github.com/omerberyilmaz/flow-aware-ellipsoidal-filtration.git
cd flow-aware-ellipsoidal-filtration
pip install -r requirements.txt
```

Run an experiment:

```bash
jupyter notebook experiments/01_filtration_comparison/experiment.ipynb
```

---

## Repository structure

```
├── experiments/
│   ├── 01_filtration_comparison/   — §5.1
│   ├── 02_chirp_denoising/         — §5.2.1–5.2.2
│   ├── 03_accelerometer_denoising/ — §5.2.3
│   ├── 04_recurrence_time_estimation/ — §5.3
│   └── 05_visualizations/          — Chapter 4 figures
│   └── 06_sampling_density/        — §5.2.1 (sampling density)
├── shared/
│   ├── filtrations/    — ellipsoidal, Vietoris–Rips, persistence
│   ├── filters/        — topological and classical filters
│   └── utils/          — data generation, plotting, geometry helpers
├── data/
│   └── raw/            — accelerometer data (Zenodo: 3518415, see Exp 3 README)
├── requirements.txt
└── CITATION.cff
```

---

## Dependencies

- [Gudhi](https://gudhi.inria.fr/) — persistent homology
- [Ripser](https://github.com/scikit-tda/ripser.py) — Vietoris–Rips computation
- NumPy, SciPy, Matplotlib
- ewtpy — only for `ewt_comparison.py` in Experiment 2
