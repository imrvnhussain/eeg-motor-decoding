# Decoding hand movement intent from EEG

A self-directed project that takes public scalp EEG from raw signal to a decoder, and asks
how well the textbook motor signal, and decoders built on it, hold up across people.
Every accuracy comes from trials the model never trained on, and every "above chance"
claim is tested against shuffled labels.

**Question:** can scalp EEG tell whether someone is moving, or imagining moving, their left
or right hand, and how much does that vary between people?

**Short answer:** for a few people, yes, reliably. For most, not with these methods. The
difference between people is the largest effect in every analysis.

## Data

[PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
(EEGMMIDB), subjects 1–10. 64 channels, 160 Hz. MNE downloads the files on first run.

| Condition | Runs | Trials per subject |
| --- | --- | --- |
| Real left/right fist | 3, 7, 11 | ~45 |
| Imagined left/right fist | 4, 8, 12 | ~45 |

Cue codes: T0 = rest, T1 = left fist, T2 = right fist. Each cue lasts about 4.1 s.

## Science

At rest, the sensorimotor cortex shows mu (8–12 Hz) and beta (13–30 Hz) rhythms. Moving or
imagining moving a hand desynchronizes them: many neurons stop firing in step, their signals
stop adding up, and power drops. Motor pathways cross, so the drop should be larger over the 
opposite hemisphere: C3 (left cortex) for the right hand, C4 (right cortex) for the left hand.

## Pipeline (`utils.py`)

One fixed pipeline, chosen on Subject 1 and then applied unchanged to everyone:

1. 60 Hz notch (US mains), 1–40 Hz band-pass.
2. Bad channels: robust z-score of channel variability > 3, then interpolated from neighbours.
3. Bad trials: any channel swinging more than 3× its own median peak-to-peak.
4. Surface Laplacian re-referencing for the C3/C4 analyses.

Exclusion rule, set before running all subjects: more than 16 interpolated channels or fewer
than 30 of 45 trials kept. No subject was excluded.

## Notebooks

| Notebook | What it does |
| --- | --- |
| `1_look_at_data` | Events, cue timing, channel layout, power spectrum |
| `2_finding_mu` | Time-frequency maps and ERD curves at C3/C4 for Subject 1 |
| `3_finding_mu_rhythm_real_trials` | The same mu analysis on all three real-movement runs (3, 7, 11); comparison of references |
| `4_across_subjects` | C3/C4 mu lateralization in 10 subjects, real vs imagined, group statistics |
| `5_decoder` | Band-power decoder (C3/C4, mu + beta, logistic regression), cross-validation, permutation tests |
| `6_csp` | CSP on all 64 vs 21 motor channels; label-leakage demonstration; reproducibility check |
| `07_newperson` | Leave-one-subject-out transfer and a calibration curve |
| `utils.py` | Shared loading, cleaning, ERD and feature functions used by every notebook |

`lab_notes.md` is my running log: what I expected, what I saw, and how I reasoned about it.

## Results

Chance is 0.50 balanced accuracy. "Above chance" means p < 0.05 (permutation test within a
subject; binomial test for new-person decoding).

| Analysis | Real movement | Imagined movement |
| --- | --- | --- |
| Subjects whose C3/C4 lateralization matches theory | 4/10 (group p = 0.67) | 8/10 (group p = 0.018) |
| Band-power decoder, C3/C4 | 0.59, 2/10 above chance | 0.59, 3/10 |
| CSP, 21 motor channels | 0.63, 4/10 | 0.63, 4/10 |
| CSP, all 64 channels | 0.66, 4/10 | 0.60, 2/10 |
| CSP trained on 9 others, tested on a new person | 0.65, 4/10 | 0.56, 3/10 |

What the results show:

- **People differ more than methods do.** The best subject decodes at 0.96–0.98; several stay
  near chance with every decoder.
- **Imagined movement lateralizes more consistently, but doesn't decode better.** The direction
  is consistent across people; the effect is small.
- **Decoding tracks signal strength.** Larger |lateralization| goes with higher accuracy
  (Spearman r = 0.52, p = 0.018). The decoder uses the same C3/C4 power, so this shows the two
  analyses agree rather than confirming each other independently.
- **For real movement, there is information beyond C3/C4.** All-channel CSP beat the C3/C4
  decoder (0.66 vs 0.59, paired Wilcoxon p = 0.049).
- **Other people's data can stand in for calibration.** For real movement, a CSP decoder trained
  on 9 others matched one trained on about 10 of the new person's own trials per hand. The C3/C4
  decoder did not transfer: Subject 10 dropped from 0.84 (own data) to 0.46, because it
  lateralizes the textbook way and most others don't.

Figures (`figures/`):

- `lateralization_across_subjects.png`: each subject's real and imagined gap
- `csp_patterns_s001_real.png`: where CSP's learned components sit on the scalp
- `calibration_curve.png`: accuracy vs number of calibration trials from a new person

## Lessons from building it

- **Threshold should be relative.** A fixed 150 µV trial limit rejected every trial, because
  this data's typical swing is about 250 µV.
- **Reference choice can hide an effect.** Subject 1's real-movement lateralization appeared only
  after Laplacian re-referencing.
- **One subject innaccuracy.** Subject 1, used to build the pipeline, was atypical for real movement.
- **Supervised preprocessing leaks.** Fitting CSP on all trials before cross-validation inflated
  Subject 1 from 0.59 to 0.93. CSP is fit inside each fold.
- **Reproducibility.** CSP results changed with the CPU thread count
  (Subject 1: 0.59 vs 0.64), because interpolated channels make the covariance nearly
  degenerate. All CSP numbers use one thread.
- 

## Limitations

- 10 subjects, about 45 trials each: only large differences are detectable, and "not
  significant" means "not detected here".
- Many tests were run; at p < 0.05, a few per-subject hits are expected by chance.
- Why real movement doesn't lateralize at C3/C4 is untested. Candidates: bilateral motor
  activation, muscle artifact, or the effect sitting in beta rather than mu.
- All analyses are offline and cued.

## Next steps

- Give a new user's calibration trials more weight when pooling with other people's data.
- Simulate live use: causal filters, a sliding decision window, and training on earlier runs only.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order. For identical CSP numbers, set these before importing numpy
(the first cell of `6_csp` and `07_newperson` does this):

```python
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[v] = "1"
```
