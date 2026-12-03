# Swara Finder

Tonic-relative swara identification for Carnatic music using YIN and a learned tonic ranker.
Code, application and screenshots for the paper

> *Swara Finder: Tonic-Relative Swara Identification for Carnatic Music Using YIN and a Learned Tonic Ranker*
> Sujayeendra Rao, Dr. Sanjay Kumar C. K., Dr. Ananth G. S. — Department of MCA, The National Institute of Engineering, Mysuru.

## Try the application

Open `docs/index.html` in Chrome or Edge (a single file, no server, nothing is uploaded: audio stays in your browser).
If GitHub Pages is enabled for this repository, the app is served at `https://<your-user>.github.io/<repo-name>/`.

* Upload an audio file, record from the microphone, or press *Demo scale (synthetic)*.
* The tonic can be chosen automatically (learned ranker), by the lowest-20% heuristic, or manually.
* An example recording made by the authors is in `examples/hamsadhwani_home_recording.mp3` (Hamsadhwani, tonic F♯).

Screenshots are in `docs/screenshots/`. Note: on the synthetic demo scale the automatic tonic is wrong (111 Hz instead of 146.8 Hz) because the ranker was trained on concert recordings; use the manual tonic there. This is reported in the paper.

## Code (`code/`)

| File | What it does |
|---|---|
| `tonic_experiment.py` | Learned tonic ranker and the fifth-support rule on the CompMusic recordings (raga-grouped 5-fold CV) |
| `viterbi_decoder.py` | Viterbi swara decoder (Section III-K of the paper) |
| `run_rule.py`, `run_rule_lrn.py` | Rule-based swara decoder on Saraga phrases (annotated, heuristic and learned tonic) |
| `train_ctc.py`, `train_ctc2.py` | BiGRU-CTC phrase decoder (`train_ctc2.py` adds time-stretch and tonic-jitter augmentation; its results are not in the paper) |
| `common.py` | Loads the Saraga phrases and metadata |
| `tonic_model.json` | The 121 coefficients of the learned tonic ranker (also embedded in the app) |
| `data_prep/` | Scripts that download the Saraga pitch and annotation files and pack the phrases |

Requirements: Python 3.10+, `numpy scipy scikit-learn` (and `torch` for the CTC decoder). See `requirements.txt`.

## Data (not included)

The datasets are public and are not redistributed here; follow their licences.

* **Saraga Carnatic v1.5**: https://zenodo.org/records/4301737 (annotations on GitHub: https://github.com/MTG/saraga)
* **CompMusic Carnatic Music Dataset** (pitch tracks and tonics): https://zenodo.org/records/7278506

Set `CMD_DIR` to the folder holding `manifest.csv` and `pitch/` for `tonic_experiment.py`; for the Saraga experiments run the scripts in `code/data_prep/` first (see their headers).

## Results reported in the paper

Tonic (Sa within 50 cents): heuristic 27.1% / 17.3%, fifth-support rule 76.3% / 55.1%, learned ranker 76.0% / 62.2% (480 CompMusic recordings / 98 Saraga recordings). Swara error rate on Saraga phrases is in `code/results_rule*.json`.
Limitations are stated in the paper; in particular phrase-level decoding is weak (50–66% swara error).

## Licence

MIT (see `LICENSE`); change it if your institution requires another.
