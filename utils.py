"""
Shared pipeline for the EEG motor decoding project (PhysioNet EEGMMIDB).

Every notebook imports from here, so all analyses use exactly the same steps:

    load  ->  notch 60 Hz + band-pass 1-40 Hz
          ->  bad channels (robust z-score > 3, interpolated)
          ->  bad trials (any channel swinging > 3x its usual amount)
          ->  surface Laplacian (the fixed reference for all analyses)

Usage in a notebook:
    from utils import preprocess, lateralization, erd_curve
    d = preprocess(subject=1, kind="real")
    print(d["report"])
"""

import collections

import mne
import numpy as np
from mne.datasets import eegbci
from scipy import stats

mne.set_log_level("WARNING")


#Settings (decided on Subject 1; fixed for every other subject)

RUNS = {"real": [3, 7, 11], "imagined": [4, 8, 12]}   #left/right fist runs
EVENT_ID = dict(left=2, right=3) # T1 = left, T2 = right
TMIN, TMAX = -1.0, 4.0    #epoch: 1s before to 4s after the cue
L_FREQ, H_FREQ = 1.0, 40.0 #band-pass to remove slow drift below 1hz and the muscle/etc other noise above 40hz, whilst keeping mu and beta
BAD_CHANNEL_Z = 3.0  #robust z-score limit for channels
BAD_TRIAL_RATIO = 3.0  #swing > 3x a channel's median is equivalent to a bad trial
MU, BETA = (8, 12), (13, 30)
WINDOW = (0.5, 3.5) #seconds after the cue used for statistics


#Loading and filtering

def load_raw(subject, runs):
    #This method will load a run for one subject, fix unconvential channel naming, add positions, and filter
    #Returns our raw events
    
    paths = eegbci.load_data(subject=subject, runs=runs)
    raw = mne.concatenate_raws([mne.io.read_raw_edf(p, preload=True) for p in paths])
    eegbci.standardize(raw) #fixing channel names
    raw.set_montage("standard_1005") #Giving position on head
    raw.notch_filter(60) #Power line interference
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ)
    events, _ = mne.events_from_annotations(raw, event_id=dict(T0=1, T1=2, T2=3)) 
    #turns t1,t2,t3 labels into events array, one row per cue, with columns sample number, unused, code.
    return raw, events


#Cleaning

def find_bad_channels(raw, z_limit=BAD_CHANNEL_Z):
    #For channels whose variability is unusually high or low compared with the typical channel
    """Channels whose variability is unusually high or low compared with the
    typical channel (median-based z-score, so bad channels can't skew it)."""
    sd = raw.get_data().std(axis=1) #one std per channel
    mad = 1.4826 * np.median(np.abs(sd - np.median(sd))) #
    z = (sd - np.median(sd)) / mad
    return [ch for ch, zi in zip(raw.ch_names, z) if abs(zi) > z_limit]


def find_bad_trials(raw, events, ratio_limit=BAD_TRIAL_RATIO):
    #this method is for flagging any channel that swings more than its ratio limit times its usual peak to peak amplitude"
    #Counts which channels 
    """A trial is bad if any channel swings more than ratio_limit times its
    usual (median) peak-to-peak amplitude. Returns (events_clean, info)."""
    ep = mne.Epochs(raw, events, event_id=EVENT_ID, tmin=TMIN, tmax=TMAX,
                    baseline=None, preload=True)
    ptp = np.ptp(ep.get_data(), axis=2)                 # trials x channels
    typical = np.median(ptp, axis=0)
    ratio = ptp / typical
    bad = (ratio > ratio_limit).any(axis=1)
    culprits = collections.Counter(ep.ch_names[j] for i in np.where(bad)[0]
                                   for j in np.where(ratio[i] > ratio_limit)[0])
    info = dict(n_total=len(bad), n_kept=int((~bad).sum()),
                typical_uv=float(np.median(typical) * 1e6),
                culprits=culprits.most_common(5))
    return ep.events[~bad], info


#Full pipeline that returns a dictionary with relevant information
def preprocess(subject, kind="real"):
    """Run the whole pipeline for one subject.
    kind: 'real' or 'imagined'. Returns a dict with:
        raw           filtered, bad channels interpolated (original reference)
        raw_lap       the same, surface-Laplacian re-referenced
        events        all cues
        events_clean  left/right cues that passed trial rejection
        bads          interpolated channels
    """
    raw, events = load_raw(subject, RUNS[kind])
    bads = find_bad_channels(raw)
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads()
    # trial rejection must happen before the Laplacian (its units are not µV)
    events_clean, tinfo = find_bad_trials(raw, events)
    raw_lap = mne.preprocessing.compute_current_source_density(raw) #applying surface laplacian here 
    report = (f"S{subject:03d} {kind}: {len(bads)} channels interpolated "#for my own notes
              f"({', '.join(bads) if bads else 'none'}); "
              f"{tinfo['n_kept']}/{tinfo['n_total']} trials kept; "
              f"typical swing {tinfo['typical_uv']:.0f} µV")
    return dict(raw=raw, raw_lap=raw_lap, events=events, events_clean=events_clean,
                bads=bads, trials=tinfo, report=report, subject=subject, kind=kind)


#This helper function gives us the power over time for one channel and one class 
def _band_power(raw, events, lo, hi, channel, cls):
    r = raw.copy().pick([channel]).filter(lo, hi)
    ep = mne.Epochs(r, events, event_id=EVENT_ID, tmin=TMIN, tmax=TMAX, 
                    baseline=None, preload=True)[cls]
    ep.apply_hilbert(envelope=True) #This removes negative frequencies and makes it easy to calculate a signal's instantaneous amplitude or envelope
    return ep.times, ep.get_data()[:, 0, :] ** 2 #squaring here gives us instantaneous power of signal


def trial_power(raw, events, lo, hi, channel, cls, win=WINDOW):
    #One number per trial: log(power in the window / power before the cue)
    #0 = no change, negative = power dropped
    times, p = _band_power(raw, events, lo, hi, channel, cls)
    base = p[:, times < 0].mean(axis=1)
    task = p[:, (times >= win[0]) & (times <= win[1])].mean(axis=1)
    return np.log(task / base)


def erd_curve(raw, events, lo, hi, channel, cls, smooth_s=0.5):
    #This gives us the average percentage change from baseline over time
    times, p = _band_power(raw, events, lo, hi, channel, cls)
    mean_power = p.mean(axis=0)
    erd = 100 * (mean_power / mean_power[times < 0].mean() - 1)
    k = max(1, int(smooth_s * raw.info["sfreq"]))
    return times, np.convolve(erd, np.ones(k) / k, mode="same") 


def lateralization(raw, events, lo=MU[0], hi=MU[1]):
    #Trying to measure the phenomenon of laterization
    #For each trial check C3 - C4 power
    #Gap will be mean of power change on right hand trials minus mean on left hand trials
    #Theory would be that the right will be more negative than left (gap < 0)
    d = {cls: trial_power(raw, events, lo, hi, "C3", cls) - trial_power(raw, events, lo, hi, "C4", cls)
         for cls in ["left", "right"]}
    t, p = stats.ttest_ind(d["right"], d["left"])
    return dict(right=float(d["right"].mean()), left=float(d["left"].mean()),
                gap=float(d["right"].mean() - d["left"].mean()), p=float(p),
                per_trial=d)


#This is for the decoder, for each band it filters the chosen channels, epochs, takes the power, and computes the log(task/baseline) value for every trial and channel at once
def band_power_features(raw, events, bands, channels, win=WINDOW):
    #One row per trial: log(task/baseline) power for every band x channel
    columns = []
    for lo, hi in bands:
        r = raw.copy().pick(channels).filter(lo, hi)
        ep = mne.Epochs(r, events, event_id=EVENT_ID, tmin=TMIN, tmax=TMAX,
                        baseline=None, preload=True)
        ep.apply_hilbert(envelope=True)
        power = ep.get_data() ** 2
        t = ep.times
        base = power[:, :, t < 0].mean(axis=2)
        task = power[:, :, (t >= win[0]) & (t <= win[1])].mean(axis=2)
        columns.append(np.log(task / base))
    return np.concatenate(columns, axis=1), ep.events[:, 2]

#for our csp runs
def csp_epochs(raw, events, lo=8.0, hi=30.0, tmin=0.5, tmax=3.5):
    #Band-pass the recording, then cut the task window: X (trials x channels x time), y, epochs.
    r = raw.copy().filter(lo, hi)
    ep = mne.Epochs(r, events, event_id=EVENT_ID, tmin=tmin, tmax=tmax,
                    baseline=None, picks="eeg", preload=True)
    return ep.get_data(), ep.events[:, 2], ep


MOTOR = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
         "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
         "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]
