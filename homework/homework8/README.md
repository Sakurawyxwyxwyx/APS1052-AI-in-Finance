# Homework 8 — wavelet random forest and model comparison

Authoritative source: `work/Homework8/HW8_submission.zip`.

## Contents

The ZIP was extracted with the top-level `HW8_submission/` folder stripped:

- `RFC_optim_wavelet_target_encoder.py`
- `RFC_optim_wavelet_target_encoder_TE.py`
- `model_comparison.py`
- `fAux.py`, `detrendPrice.py`, `WhiteRealityCheckFor1.py`
- `USDCAD_H3_200001030000_202107201800.csv`
- `requirements.txt`
- `Results_rfc/`, `Results_rfc_target_encoded/`, `Results_model_comparison/`

The submitted scripts already use relative result directories. Working-directory
copies that still contain absolute `/data/yingxuan/...` result paths were not
used.

The original ZIP is stored under `original_submissions/HW8_submission.zip`.

## Environment

Use `aps1052_hw8` (Python 3.11). See `requirements.txt` and
`environments/aps1052_hw8/`.

## Run

```bash
cd homework/homework8
python RFC_optim_wavelet_target_encoder.py
python RFC_optim_wavelet_target_encoder_TE.py
python model_comparison.py
```

Saved figures, metrics, and `Results_rfc/Answer.txt` are included. This archive
does not rerun the searches.
