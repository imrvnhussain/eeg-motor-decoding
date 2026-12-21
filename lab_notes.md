# Lab notes

A running log of what I expected, what I saw and how I reasoned about it. Earlier entries
are kept even where later work changed the conclusion

## 1. Looking at the data (S001R04.edf)

- Duration 2:05, 160 Hz, 20,000 time points, 64 EEG channels. Stored filters: highpass
  0 Hz, lowpass 80 Hz.
- Cues in this run: T0 = rest (15), T1 = left fist (7), T2 = right fist (8), so 30 cues.
- Each cue lasts about 4 s: rest about 4.1 s, cue about 4.2 s. At 160 Hz that is about 650
  samples per cue.
- The highest frequency the recording can contain is half the sampling rate (80 Hz), because
  you need at least two measurements per cycle. This is the Nyquist frequency.
- The spike at 60 Hz in the power spectrum is power-line interference.
- Movement is controlled by the opposite side of the brain, because motor pathways (the
  corticospinal tract) cross over in the medulla.

## 2 + 3. The mu rhythm and ERD

- When the left fist is imagined, mu (8–12 Hz) and beta (13–30 Hz) power should drop over the
  right hemisphere. This is event-related desynchronization: more independent activity, so
  the neurons' signals no longer add up in phase, so power in those bands drops.
- MNE's default filter is zero-phase: it runs forward, which pushes peaks later, then runs the
  same filter backward on the flipped data, which pushes them back. Timing is preserved, but
  every output sample depends on later samples too. It is non-causal and couldn't run in real
  time.
- Neural oscillations look like sine waves, and a Morlet wavelet is a sine wave inside a
  Gaussian bell curve. Convolving wavelets with the EEG tracks which frequency is present
  and when.
- Analogy for the time-frequency trade-off: to name a musical note, a split-second click
  isn't enough, but half a second is. The longer you listen, the more precisely you know the
  pitch, and the less precisely you know when it started. `n_cycles` sets how long the
  wavelet listens: longer gives sharper frequency and blurrier timing, shorter the reverse.
- My first ERD curves were jagged. I had computed percent change for each trial and then
  averaged the percentages, so a trial with an unusually small baseline produced a huge
  percentage. Single-trial EEG power fluctuates wildly with background activity. Averaging
  power across trials first, then dividing by one stable baseline, made the curves smooth.
- The curves show a drop of about 35–40% after the cue at both C3 and C4, for both hands.
  C3 (left motor cortex) should respond more to the right hand, and C4 to the left; I kept the
  opposite-hand curves as a control, knowing both hemispheres respond to some degree.

## 4. Quantifying lateralization (Subject 1)

- For each trial: log(power after the cue / power before it), at C3 and at C4, then C3 − C4.
  If the theory holds, right-hand trials should be negative (C3 drops more) and left-hand
  trials positive (C4 drops more).
- Imagined runs, original reference: mu right −0.10, left +0.01, p = 0.45; beta right −0.05,
  left −0.07, p = 0.85. A log value of −0.10 means C3 dropped about 10% more than C4. A p of
  0.45 means a gap this size would turn up by chance about 45% of the time if there were no
  real difference. No evidence of lateralization, with about 22 trials per hand.
- Real runs, original reference: mu right +0.11, left +0.07, p = 0.80. Both hands showed C4
  dropping slightly more than C3, the opposite of the prediction for the right hand.
- Possible reasons: a single electrode is crude, and one person's C3 may not sit over their
  hand area. And there was no re-referencing.
- Analogy: measuring two mountains (C3 and C4) needs a sea level. If the reference is noisy or
  active, both channels carry the same large shared signal, and a subtle left/right
  difference gets buried under it.
- The surface Laplacian subtracts the average of each electrode's neighbours, removing shared
  activity and sharpening local signals.
- Imagined, after re-referencing: C3 dropped more than C4 whichever hand was imagined, a
  general left-hemisphere effect, not a hand-specific one. One hypothesis is that in
  right-handed people the left hemisphere plans movement for both hands; one subject can't
  establish that.
- Real, after re-referencing: the signs flipped into the predicted pattern, and the gap grew
  as spatial filtering got sharper (original → average → Laplacian). The original reference
  had been hiding the effect.

## 4. Cleaning

- Interpolating a channel rebuilds it from its healthy neighbours, a mathematical guess at what
  it should have recorded.
- Subject 1 after cleaning: real movement lateralized only after the Laplacian (gap −0.40 log
  units, p = 0.14, 45 trials). Imagined showed a bilateral, left-dominant drop without reliable
  lateralization (p = 0.47). Results held up to interpolation and trial rejection.
  *(An earlier pre-cleaning run gave right −0.12, left +0.24, p = 0.19.)*
- Flagged channels were mostly frontal (eye movements) plus a right-temporal cluster (FT8,
  T8/T10, TP8). In the imagined session that cluster included C6, a neighbour of C4, which
  weakens C4's Laplacian.

## 4. Ten subjects

- I put the pipeline into `utils.py` and fixed an exclusion rule before running everyone: more
  than 16 of 64 channels (25%) interpolated, or fewer than 30 of 45 trials surviving. Data
  that noisy can't represent the person's brain activity - nobody was excluded.

| Subject | Real | Imagined |
| --- | --- | --- |
| 1 | −0.40 | −0.18 |
| 2 | +0.07 | −0.62 |
| 3 | +0.32 | +0.25 |
| 4 | +0.28 | −0.39 |
| 5 | −0.03 | +0.09 |
| 6 | +0.22 | −0.58 |
| 7 | −0.75 | −1.05 |
| 8 | +0.48 | −0.43 |
| 9 | +0.31 | −0.16 |
| 10 | −1.34 | −0.33 |

- Imagined: mean −0.34, 8/10 negative, p = 0.018. The predicted pattern, consistent across
  people.
- Real: mean −0.08, 4/10 negative, p = 0.67. No consistent pattern; the mean is pulled down by
  S7 and S10.
- A person's real and imagined effects are largely unrelated (S2, S4, S6, S8 and S9 are
  positive for real, negative for imagined).
- Subject 1, whom I built the pipeline on, was atypical for real movement.

## 5. The first decoder

- Logistic regression turns each trial's features into a probability of "right". Cross-
  validation splits the 45 trials into 5 folds of 9, trains on 4 and tests on the 5th, and
  rotates until every fold has been tested once:

```
Round 1:  TEST  train train train train
Round 2:  train TEST  train train train
Round 3:  train train TEST  train train
Round 4:  train train train TEST  train
Round 5:  train train train train TEST
```

- Why: tested on its own training trials, a model can memorize them and look better than it
  is. Here every trial is predicted by a model that never saw it, and with only 45 trials every
  trial still gets used for both training and testing.
- Subject 1, real: folds [0.78 0.48 0.70 0.55 0.45], balanced accuracy 0.59 ± 0.13. Numerically
  above chance but not significant. Repeating the 5-fold split 10 times gave 0.56.
- Permutation test: shuffle the labels so any link between brain data and label is destroyed,
  rerun the whole cross-validation, and repeat 500 times. The fraction of shuffled runs that
  scored at least as high as the real 0.59 is p. Result: p = 0.17, not distinguishable from
  luck.
- Where the lateralization effect is strong, the decoder does well. That makes sense: the
  decoder uses the same C3/C4 mu power, so a large gap gives it features that separate the two
  hands. It means the two analyses agree, not that one independently confirms the other.

## 6. CSP
- CSP -> replaces C3 & C4 with a learning of the best mix of electrodes, answers whether left/right
  info exists outside C3/C4
- Idea is that the spatial filter is 64 weights, where we multiply each channel by its weight and
  add them up to get one big virtual channel
- After 8-30hz band pass, a signal's variance is its power = zero mean wave squared gives us power.
- What it is doing: CSP looks at data and finds a set of weights where whenever you do class A
  (left hand imagery), the virtual channel swings wildly (high variance/high power). And when you
  do class B (right hand imagery) the virtual channel goes completely flat
  How: Two 64x64 covariance matrices, one for class A and class B. There are cheat sheets to see
  which one is best for class A & class B respectively. Each virtual channel gets a score, 0 to 1