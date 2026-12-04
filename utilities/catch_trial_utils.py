"""Catch-trial analysis: the data layer and every computation the two catch-trial notebooks plot.

    notebooks/catch_trials_1_what_they_are.ipynb   what the rig does on each trial type
    notebooks/catch_trials_2_questions.ipynb       the questions asked of the catch trials

The notebooks only select, plot and annotate; everything that turns the packets into numbers
lives here, so a number in a figure can be traced to one function.

What the rig does, measured on the packets (notebook 1 re-measures each point, so a change in
the data shows up as a FAIL rather than as a silently wrong figure):

* Three trial types, from the bits ``(trialType_cursorOn, trialType_feedbackLinked,
  trialType_rewardOn)``: ``(1,1,1)`` normal, ``(1,0,1)`` fake, ``(0,1,0)`` silent.
* On a **fake** trial ``fakeFeedback_inUse`` is 1 and ``cursor_output`` -- and with it
  ``freqToOutput``, the speaker and the WaveSurfer ``cursor`` readback -- carries a trace from a
  fixed library. ``cursor_brain`` (= ``cursor_brain_raw``) keeps reporting the animal's decoder.
* **Reward rule: 3 consecutive frames with ``cursor_output >= theta``**; the reward epoch starts
  on the 3rd frame. On a fake trial the rule therefore runs on the library trace.
* On a **silent** trial ``soundVolume`` is 0 for the trial and its reward epoch, and that epoch
  delivers no water.
* The speaker is off in every inter-trial epoch (ITI, timeout, waitForBaseline).
* Every trial starts after ``CS_quiescence`` has held >= 3 frames, with the brain cursor <= 0.
* A ``baseline``-mode session (day 0) runs no decoder: ``cursor_brain`` is all NaN.
* Trials are cut from the **trials table**, never from ``CE_trial`` runs: the logger sometimes
  drops a whole row, which splits a ``CE_trial`` run in two.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

# ------------------------------------------------------------------ the rig's constants
TYPES = {(1, 1, 1): "normal", (1, 0, 1): "fake", (0, 1, 0): "silent"}
TYPE_ORDER = ["normal", "fake", "silent"]
HOLD = 3                  # consecutive frames >= theta that start the reward epoch
GATE = 3                  # quiescent frames that precede every trial onset
WATER_THR = 5000.0        # data_ws "rewards": ~14,700 when the valve opens, ~20 otherwise
LICK_THR = 8000.0         # data_ws "lickometer": ~12,200 at rest, ~3,000 on tongue contact
TONE_F0, TONE_SLOPE = 2962.635, 1.5669        # log2 f = log2 F0 + SLOPE * D/theta
HZ_REWARD, HZ_FLOOR, HZ_CEIL = 8777.2, 1000.0, 15107.6
BITS = ["trialType_cursorOn", "trialType_feedbackLinked", "trialType_rewardOn"]

# one epoch code per frame; the first matching flag wins, in this order
EPOCHS = {0: "off", 1: "ITI", 2: "waitForBaseline", 3: "timeout", 4: "reward", 5: "trial",
          6: "buildingUpStats"}
_EPOCH_FLAGS = [(6, "CE_buildingUpStats"), (1, "CE_ITI_withZ"), (2, "CE_waitForBaseline"),
                (3, "CE_timeout"), (4, "CE_rewardDelivery"), (5, "CE_trial")]
BETWEEN = (1, 2, 3)       # the speaker-off, between-trial epochs
TIMED = (1, 3)            # the between-trial epochs a TIMER ends (ITI ~3 s, timeout ~4 s);
                          # waitForBaseline ends when the live cursor is quiescent, so a window
                          # required to stay in it selects for a high live cursor

_S = SimpleNamespace(na=None, ca=None, rfs=None, R={}, DAYS={}, SESS={}, repo=None,
                     data_root=None, cache=None, sr=30.0, bin=5, pre=90, post=720, evp=90,
                     evq=120, day0={}, first_bmi={}, recompute=False)


def init(repo_root, data_root, mice, *, day0, first_bmi, cache_dir, sr=30.0, bin=5,
         pre_s=3.0, post_s=24.0, ev_pre_s=3.0, ev_post_s=4.0, recompute=False):
    """Open the packets and fix the conventions every function below uses.

    ``day0`` / ``first_bmi`` map a mouse to a date: the session counted as day 0, and the first
    session analysed (0322R's first decoder is not described by the packet). Trial windows run
    ``pre_s`` before onset to ``post_s`` after it; event windows ``ev_pre_s`` / ``ev_post_s``."""
    repo_root, data_root = Path(repo_root), Path(data_root)
    sys.path.insert(0, str(repo_root / "utilities"))
    import neural_analysis_utils as na
    import cursor_analysis_utils as ca
    import richfile as rfs
    na.register_richfile_types(rfs)
    _S.na, _S.ca, _S.rfs = na, ca, rfs
    _S.repo, _S.data_root = repo_root, data_root
    _S.sr, _S.bin = float(sr), int(bin)
    _S.pre, _S.post = int(round(pre_s * sr)), int(round(post_s * sr))
    _S.evp, _S.evq = int(round(ev_pre_s * sr)), int(round(ev_post_s * sr))
    _S.day0, _S.first_bmi = dict(day0), dict(first_bmi)
    _S.cache = Path(cache_dir)
    _S.cache.mkdir(parents=True, exist_ok=True)
    _S.recompute = bool(recompute)
    _S.R = {m: na.open_mouse(rfs, data_root, m) for m in mice}
    _S.DAYS = {m: na.get_day_list(_S.R[m]) for m in mice}
    _S.SESS = {m: session_table(m) for m in mice}
    return _S


def state():
    return _S


def axes_s():
    """Time axes in seconds: trial windows (30 Hz) and event windows (30 Hz)."""
    tax = (np.arange(_S.pre + _S.post) - _S.pre) / _S.sr
    eax = (np.arange(_S.evp + _S.evq) - _S.evp) / _S.sr
    return tax, eax


# ------------------------------------------------------------------ small primitives
def runs(mask):
    """``(starts, stops)`` of the True runs of a boolean array, stop-exclusive."""
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def run_end_mask(above, n):
    """True at frame t when ``above[t-n+1 .. t]`` are all True (t is the n-th frame of a run)."""
    a = np.asarray(above, bool)
    out = a.copy()
    for k in range(1, n):
        sh = np.zeros_like(a)
        sh[k:] = a[:-k]
        out &= sh
    return out


def first_true(mask, lo, hi):
    """First index in ``[lo, hi]`` (inclusive) where ``mask`` is True, else -1."""
    lo, hi = max(int(lo), 0), min(int(hi), len(mask) - 1)
    if hi < lo:
        return -1
    w = np.flatnonzero(mask[lo:hi + 1])
    return int(lo + w[0]) if w.size else -1


def theta_to_hz(x):
    """A cursor in units of theta as the tone the rig commands, in Hz (saturation included)."""
    return np.clip(TONE_F0 * 2.0 ** (TONE_SLOPE * np.asarray(x, float)), HZ_FLOOR, HZ_CEIL)


def hz_to_theta(f):
    """A tone in Hz as the cursor value (units of theta) that commands it -- so a tone can be
    drawn on the same axis as the cursor. The reward clamp (8777 Hz) lands on 1.0, the floor
    (1000 Hz) on -1.0 and the ceiling (15108 Hz) on +1.5."""
    return np.log2(np.asarray(f, float) / TONE_F0) / TONE_SLOPE


def heard_tone(f_hz, vol):
    """The tone the animal hears, in units of theta: the commanded tone where the speaker was
    on, NaN where it was off (silence). Works on any shape; ``vol`` is the speaker flag."""
    f = np.asarray(f_hz, float)
    on = np.nan_to_num(np.asarray(vol, float)) > 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(on & (f > 0), hz_to_theta(np.where(f > 0, f, 1.0)), np.nan)


def aligned(x, frames, pre, post):
    """Rows of ``x`` around each frame: shape ``(len(frames), pre + post)``, NaN off the ends.
    Column ``pre`` is the frame itself."""
    x = np.asarray(x)
    frames = np.asarray(frames, float)
    T = x.shape[0]
    n = pre + post
    out = np.full((len(frames), n) + x.shape[1:], np.nan, dtype=np.float32)
    for i, f in enumerate(frames):
        if not np.isfinite(f):
            continue
        a = int(f) - pre
        lo, hi = max(a, 0), min(a + n, T)
        if hi > lo:
            out[i, lo - a:hi - a] = x[lo:hi]
    return out


def recut(Wm, rows, offs):
    """Re-cut onset-aligned trial windows around an event ``offs`` frames after each onset.
    Returns ``(len(rows), evp + evq)``; column ``evp`` is the event frame."""
    out = np.full((len(rows), _S.evp + _S.evq), np.nan, np.float32)
    for k, (r_, o) in enumerate(zip(rows, offs)):
        if not np.isfinite(o):
            continue
        a = _S.pre + int(o) - _S.evp
        lo, hi = max(a, 0), min(a + _S.evp + _S.evq, Wm.shape[1])
        if hi > lo:
            out[k, lo - a:hi - a] = Wm[r_, lo:hi]
    return out


def smooth_nan(x, sigma, axis=-1):
    """Gaussian smooth that neither spreads a NaN nor fills one (normalised convolution)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if sigma <= 0:
        return np.where(ok, x, np.nan)
    num = gaussian_filter1d(np.where(ok, x, 0.0), sigma, axis=axis, mode="nearest")
    den = gaussian_filter1d(ok.astype(float), sigma, axis=axis, mode="nearest")
    out = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1e-6)
    out[~ok] = np.nan
    return out


def onsets(binary_rows):
    """(n, T) 0/1 rows -> (n, T) True on the first frame of each run (a lick onset)."""
    b = np.nan_to_num(np.asarray(binary_rows, float)) > 0.5
    return b & ~np.c_[np.zeros((b.shape[0], 1), bool), b[:, :-1]]


def pack(df):
    return {c: df[c].to_numpy() for c in df.columns}


def unpack(obj):
    d = obj.item() if hasattr(obj, "item") and getattr(obj, "shape", None) == () else obj
    return pd.DataFrame(d)


# ------------------------------------------------------------------ survival tools
def km(dur, event, grid):
    """Kaplan-Meier estimate of P(event by t) on ``grid`` (s), and the number still at risk.

    ``dur`` is the time to the event or to censoring; ``event`` is 1 for an event, 0 for a
    censored observation. At a tied time the at-risk set includes everything censored at that
    time (the standard convention)."""
    dur = np.asarray(dur, float)
    event = np.asarray(event, float)
    ok = np.isfinite(dur)
    dur, event = dur[ok], event[ok]
    grid = np.asarray(grid, float)
    n = len(dur)
    if n == 0:
        return np.full(len(grid), np.nan), np.zeros(len(grid), int)
    ut, inv = np.unique(dur, return_inverse=True)
    d = np.bincount(inv, weights=event)
    c = np.bincount(inv)
    at_risk = n - np.r_[0, np.cumsum(c)[:-1]]
    S = np.cumprod(1.0 - d / at_risk)
    idx = np.searchsorted(ut, grid, side="right") - 1
    F = np.where(idx >= 0, 1.0 - S[np.clip(idx, 0, None)], 0.0)
    nrisk = n - np.searchsorted(np.sort(dur), grid, side="left")
    return F, nrisk


def hazard(dur, event, horizon):
    """Events per second at risk, counting only time in ``[0, horizon]``."""
    dur = np.asarray(dur, float)
    event = np.asarray(event, int)
    ok = np.isfinite(dur)
    dur, event = dur[ok], event[ok]
    expo = np.minimum(dur, horizon).sum()
    ev = ((event == 1) & (dur <= horizon)).sum()
    return (ev / expo if expo > 0 else np.nan), int(ev), float(expo)


def boot_curve(M, groups, n_boot=1000, seed=0, ci=95):
    """Column-wise pooled mean of trial rows (NaN-aware) with a CI from resampling the GROUPS
    (sessions) with replacement. Returns ``mean, lo, hi, n`` per column."""
    rng = np.random.default_rng(seed)
    M = np.asarray(M, float)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    S = np.stack([np.nansum(M[groups == g], 0) for g in ug])
    C = np.stack([np.sum(np.isfinite(M[groups == g]), 0) for g in ug])
    b = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = S[b].sum(1) / C[b].sum(1)
        lo, hi = np.nanpercentile(bm, [(100 - ci) / 2, 100 - (100 - ci) / 2], axis=0)
        n = C.sum(0)
        mu = S.sum(0) / np.where(n > 0, n, np.nan)
    return mu, lo, hi, n


def boot_mean(vals, groups, n_boot=1000, seed=0, ci=95):
    """Pooled mean of values with a CI from resampling groups (sessions)."""
    v = np.asarray(vals, float)[:, None]
    mu, lo, hi, n = boot_curve(v, groups, n_boot, seed, ci)
    return float(mu[0]), float(lo[0]), float(hi[0])


def auc(a, b):
    """P(a > b) + 0.5 P(a == b): the area under the ROC curve, from the rank sum."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    r = pd.Series(np.r_[a, b]).rank().to_numpy()
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


# ------------------------------------------------------------------ sessions
def session_table(mouse):
    """One row per session: mode, counts by trial type, day number, whether it is analysed,
    and a stage label (thirds of the stable sessions: early / middle / late; "remap" for the
    rotation sessions)."""
    r, days = _S.R[mouse], _S.DAYS[mouse]
    z = days.index(_S.day0[mouse])
    rows = []
    for i, d in enumerate(days):
        tt = _S.na.get_trials_df(r, d)
        tt = tt[tt[BITS].notna().all(axis=1)]
        key = [TYPES.get(tuple(int(v) for v in row), "other") for row in tt[BITS].to_numpy()]
        cnt = pd.Series(key, dtype=object).value_counts()
        fac = tt["factor_to_use"].dropna().unique()
        rows.append(dict(i=i, day=d, rel=i - z,
                         mode=str(r["extras"]["expParams"][d]["params"]["mode"].load()),
                         n=len(tt), n_normal=int(cnt.get("normal", 0)),
                         n_fake=int(cnt.get("fake", 0)), n_silent=int(cnt.get("silent", 0)),
                         n_other=int(cnt.get("other", 0)),
                         factors=",".join(f"{v:g}" for v in sorted(fac)),
                         is_remap=len(fac) > 1))
    s = pd.DataFrame(rows)
    first = int(s.loc[s.day == _S.first_bmi[mouse], "i"].iloc[0])
    s["use"] = (s["mode"] == "BMI") & (s["i"] >= first) & (s["n_normal"] > 0)
    s["baseline"] = s["mode"] == "baseline"
    s["is_day0"] = s["day"] == _S.day0[mouse]
    s["stage"] = ""
    st_ = s[s.use & ~s.is_remap].sort_values("i")
    if len(st_):
        q = np.array_split(st_.index.to_numpy(), 3)
        for lab, ix in zip(["early", "middle", "late"], q):
            s.loc[ix, "stage"] = lab
    s.loc[s.use & s.is_remap, "stage"] = "remap"
    return s


def frames(mouse, i):
    """Every per-frame signal one session needs, on the imaging frame index."""
    na, ca = _S.na, _S.ca
    r, d = _S.R[mouse], _S.DAYS[mouse][int(i)]
    ts, dec = ca.get_timeseries_df(r, d), ca.get_decoder_df(r, d)
    nf = min(len(ts), len(dec))

    def g(df, c):
        return np.asarray(pd.to_numeric(df[c], errors="coerce"), float)[:nf]

    ws = r["data_ws"][d].load()
    # A dropped logger row has every column NaN, frameNum included. Task FLAGS are carried
    # across an interior dropout from the frame before (a 1-frame dropout would otherwise cut a
    # trial in two); cursor VALUES stay NaN; nothing is carried past the last logged row.
    dropped = ~np.isfinite(g(ts, "frameNum"))
    keep = np.where(~dropped, np.arange(nf), 0)
    np.maximum.accumulate(keep, out=keep)
    valid = np.flatnonzero(~dropped)
    outside = np.ones(nf, bool)
    if valid.size:
        outside[valid[0]:valid[-1] + 1] = False

    def gf(df, c):
        x = g(df, c)[keep]
        x[outside] = np.nan
        return x

    epoch = np.zeros(nf, np.int8)
    for code, col in _EPOCH_FLAGS:
        epoch[(gf(ts, col) > 0.5) & (epoch == 0)] = code
    in_exp = gf(ts, "CE_experimentRunning") > 0.5
    epoch[~in_exp & (epoch != 6)] = 0
    f = g(dec, "freqToOutput")
    lick_raw = np.asarray(ws["lickometer"], float)[:nf]
    tread = np.asarray(ws["treadmill"], float)[:nf]
    # running: |encoder voltage - its resting value|, normalised by its 90th percentile
    rest = np.nanmedian(tread[in_exp]) if in_exp.any() else np.nanmedian(tread)
    sp = np.abs(tread - rest)
    p90 = np.nanpercentile(sp[in_exp], 90) if in_exp.any() else np.nanpercentile(sp, 90)
    F = SimpleNamespace(
        mouse=mouse, i=int(i), day=d, nf=nf, sr=_S.sr, dropped=dropped,
        mode=str(r["extras"]["expParams"][d]["params"]["mode"].load()),
        B=g(dec, "cursor_brain"), Braw=g(dec, "cursor_brain_raw"), Bo=g(dec, "cursor_output"),
        CS=g(dec, "decoder_angles"),
        f=np.where(in_exp & (f > 0), f, np.nan),
        vol=gf(ts, "soundVolume"), fake=gf(ts, "fakeFeedback_inUse") > 0.5,
        bits=np.c_[gf(ts, BITS[0]), gf(ts, BITS[1]), gf(ts, BITS[2])],
        thr=gf(ts, "cursor_threshold_reward"), fac=gf(ts, "cursor_factor_to_use"),
        cst=g(ts, "CS_threshold") > 0.5, csq=gf(ts, "CS_quiescence") > 0.5,
        ovr=gf(ts, "frequencyOverride") > 0.5,
        epoch=epoch, in_exp=in_exp,
        water_raw=np.asarray(ws["rewards"], float)[:nf],
        lick_raw=lick_raw, lick=lick_raw < LICK_THR,
        ws_cursor=np.asarray(ws["cursor"], float)[:nf],
        run=(sp / p90 if p90 > 0 else sp).astype(np.float32))
    F.water = F.water_raw > WATER_THR
    F.lick_on = np.flatnonzero(np.diff(np.r_[False, F.lick].astype(np.int8)) == 1)
    F.ce = F.epoch == 5
    F.rd = F.epoch == 4
    F.trials_table = na.get_trials_df(r, d)
    return F


def _quiet_run_before(csq, s):
    n, j = 0, s - 1
    while j >= 0 and csq[j]:
        n += 1
        j -= 1
    return n


def trials(F):
    """One row per trial, with the rig's outcome and the brain re-scored with the rig's rule.

    The trials table defines a trial: first frame ``s = frameNum_trialStart - 1``, exclusive
    end ``e = frameNum_trialEnd - 1``. Rows with no end (the session stopped mid-trial) are
    dropped.

    ``rig_fire``    first frame of the reward epoch that ends the trial (NaN if it timed out)
    ``out_fire``    first frame t in ``[s+HOLD-1, e]`` with ``cursor_output >= theta`` on
                    t-2..t -- what the rig scored; equals ``rig_fire`` on every rewarded trial
    ``brain_fire``  the same on ``cursor_brain``: where the reward epoch would have started had
                    the brain been driving the speaker. Frame ``e`` is allowed because the rig's
                    own 3rd frame is the first frame after the trial.
    ``run_at_reward``  length of the ``cursor_output >= theta`` run that ends on ``rig_fire``.
    Durations are measured from ``s`` in seconds; ``brain_dur`` is censored at the trial end."""
    sr = F.sr
    tt = F.trials_table
    tt = tt[tt[BITS].notna().all(axis=1)].reset_index(drop=True)
    n_unfinished = int(tt["frameNum_trialEnd"].isna().sum())
    tt = tt[tt["frameNum_trialEnd"].notna()].reset_index(drop=True)
    over_b = np.nan_to_num(F.B, nan=-np.inf) >= F.thr
    over_o = np.nan_to_num(F.Bo, nan=-np.inf) >= F.thr
    above_b = run_end_mask(over_b, HOLD)
    above_o = run_end_mask(over_o, HOLD)
    rs, re_ = runs(F.rd)
    covered = np.zeros(F.nf, bool)
    rows = []
    for k, row in enumerate(tt.itertuples()):
        s = int(row.frameNum_trialStart) - 1
        e = int(row.frameNum_trialEnd) - 1
        if s < 0 or e > F.nf or e <= s:
            continue
        covered[s:e] = True
        key = tuple(int(getattr(row, c)) for c in BITS)
        typ = TYPES.get(key, "other")
        bfr = np.nanmedian(F.bits[s:e], axis=0)
        typ_f = (TYPES.get(tuple(int(round(v)) for v in bfr), "other")
                 if np.all(np.isfinite(bfr)) else "other")
        j = np.flatnonzero((rs >= e - 1) & (rs <= e + 1))
        rig = int(rs[j[0]]) if j.size else -1
        rend = int(re_[j[0]]) if j.size else -1
        water = bool(F.water[max(rig - 5, 0):rend + 5].any()) if rig >= 0 else False
        bf = first_true(above_b, s + HOLD - 1, e)
        of = first_true(above_o, s + HOLD - 1, e)
        run_rew = 0
        if rig >= 0:
            q = rig
            while q >= 0 and over_o[q]:
                run_rew += 1
                q -= 1
        th = float(np.nanmedian(F.thr[s:e]))
        seg = slice(s, e)
        ok = np.isfinite(F.B[seg]) & np.isfinite(F.Bo[seg])
        r_ob = (float(np.corrcoef(F.Bo[seg][ok], F.B[seg][ok])[0, 1])
                if ok.sum() > 5 and np.std(F.B[seg][ok]) > 0 and np.std(F.Bo[seg][ok]) > 0
                else np.nan)
        fs = F.f[seg]
        okf = np.isfinite(fs) & (fs > HZ_FLOOR + 1) & (fs < HZ_CEIL - 1) & np.isfinite(F.thr[seg])

        def _law(x):
            gg = okf & np.isfinite(x[seg])
            if gg.sum() < 5:
                return np.nan
            pred = theta_to_hz(x[seg][gg] / F.thr[seg][gg])
            return float(np.mean(np.abs(np.log2(pred) - np.log2(fs[gg])) < 1e-3))
        wa, wb = F.ws_cursor[s + 1:e + 1], fs[:max(0, min(e + 1, F.nf) - (s + 1))]
        n_ = min(len(wa), len(wb))
        gw = np.isfinite(wa[:n_]) & np.isfinite(wb[:n_])
        ws_r = (float(np.corrcoef(wa[:n_][gw], wb[:n_][gw])[0, 1])
                if gw.sum() > 5 and np.std(wb[:n_][gw]) > 0 else np.nan)
        fac_t = float(row.factor_to_use)
        rows.append(dict(
            k=k, s=s, e=e, type=typ, type_frames=typ_f, dur=(e - s) / sr, thr=th,
            factor=fac_t if np.isfinite(fac_t) else float(np.nanmedian(F.fac[seg])),
            rig_fire=rig if rig >= 0 else np.nan, rig_end=rend if rend >= 0 else np.nan,
            success=rig >= 0, table_success=bool(row.success_outcome == 1), water=water,
            ce_frac=float(np.mean(F.epoch[seg] == 5)),
            brain_fire=bf if bf >= 0 else np.nan, out_fire=of if of >= 0 else np.nan,
            run_at_reward=run_rew if rig >= 0 else np.nan,
            vol=float(np.nanmean(F.vol[seg])), fake_flag=float(np.mean(F.fake[seg])),
            vol_reward=(float(np.nanmean(F.vol[rig:rend])) if rig >= 0 and rend > rig
                        else np.nan),
            r_out_brain=r_ob, law_out=_law(F.Bo), law_brain=_law(F.B), ws_r=ws_r,
            max_out_brain=(float(np.nanmax(np.abs(F.Bo[seg] - F.B[seg]))) if ok.any()
                           else np.nan),
            gate_len=int(_quiet_run_before(F.csq, s)),
            b_at_onset=float(F.B[s] / F.thr[s]) if np.isfinite(F.B[s]) else np.nan))
    T = pd.DataFrame(rows)
    T.attrs["n_unfinished"] = n_unfinished
    T.attrs["ce_outside_trials"] = int((F.ce & ~covered).sum())
    if not len(T):
        return T
    T["brain_dur"] = np.where(np.isfinite(T.brain_fire), (T.brain_fire - T.s) / sr,
                              (T.e - T.s) / sr)
    T["brain_event"] = np.isfinite(T.brain_fire).astype(int)
    T["rig_dur"] = np.where(T.success, (T.rig_fire - T.s) / sr, (T.e - T.s) / sr)
    T["prev_type"] = T["type"].shift(1)
    T["prev_success"] = T["success"].shift(1)
    T["prev_water"] = T["water"].shift(1)
    T["prev_brain_event"] = T["brain_event"].shift(1)
    T["gap_prev"] = (T.s - T.e.shift(1)) / sr
    T["next_gap"] = T.s.shift(-1) - T.s                       # frames to the next onset
    return T


def library_key(Bo, s, n=12, skip=5):
    """A fingerprint of a fake trial's played trace: its first ``n`` values after ``skip``."""
    seg = np.asarray(Bo[s + skip:s + skip + n], float)
    if seg.size < n or not np.all(np.isfinite(seg)):
        return None
    return tuple(np.round(seg, 9))


# ------------------------------------------------------------------ the chance baseline
def virtual_trials(F, T=None, *, gate=GATE, hold=HOLD, water_gap_s=0.0):
    """Virtual trials for the chance baseline, started and scored exactly like real trials.

    Eligible frames: the speaker-off, between-trial epochs (ITI, timeout, waitForBaseline),
    experiment running, brain cursor finite. A virtual trial starts on frame ``v`` when frames
    ``v-gate .. v-1`` were quiescent (``CS_quiescence``) and eligible and the brain cursor at
    ``v`` is <= 0 -- the state every real trial starts from. From ``v`` the brain cursor is
    scored with the rig's rule (``hold`` consecutive frames >= theta, all at or after ``v``).
    It is **censored** the moment a frame stops being eligible (a real trial starts, a reward
    epoch begins, the session ends). The next one may only start after it: no overlap.

    ``water_gap_s`` > 0 also refuses starts within that long after water. With the session's
    trials ``T``, ``since_trial`` is the time since the last real trial ended."""
    sr = F.sr
    elig = (np.isin(F.epoch, BETWEEN) & F.in_exp & np.isfinite(F.B)
            & (np.nan_to_num(F.vol) < 0.5))
    gate_prev = np.zeros(F.nf, bool)
    gate_prev[1:] = run_end_mask(F.csq & elig, gate)[:-1]
    gate_ok = gate_prev & elig & (np.nan_to_num(F.B, nan=np.inf) <= 0)
    if water_gap_s > 0:
        last_w = np.full(F.nf, -10 ** 9)
        wi = np.flatnonzero(F.water)
        if wi.size:
            idx = np.searchsorted(wi, np.arange(F.nf), side="right") - 1
            ok = idx >= 0
            last_w[ok] = wi[idx[ok]]
        gate_ok &= (np.arange(F.nf) - last_w) > water_gap_s * sr
    fire = run_end_mask(np.nan_to_num(F.B, nan=-np.inf) >= F.thr, hold)
    rows = []
    t = 0
    for v in np.flatnonzero(gate_ok):
        v = int(v)
        if v < t:
            continue
        u = v
        ev = 0
        while u < F.nf and elig[u]:
            if fire[u] and u - (hold - 1) >= v:
                ev = 1
                break
            u += 1
        rows.append(dict(onset=v, event=ev, dur=(u - v) / sr, end=u,
                         epoch=EPOCHS[int(F.epoch[v])], d0=float(F.B[v] / F.thr[v])))
        t = u + 1
    V = pd.DataFrame(rows, columns=["onset", "event", "dur", "end", "epoch", "d0"])
    if T is not None and len(V) and len(T):
        ends = np.sort(T.e.to_numpy())
        k = np.searchsorted(ends, V.onset.to_numpy(), side="right") - 1
        V["since_trial"] = np.where(k >= 0, (V.onset.to_numpy() - ends[np.clip(k, 0, None)]) / sr,
                                    np.nan)
    return V


def between_trial_crossings(F, T):
    """Every completion of the reward rule by the brain cursor while no trial runs.

    A crossing is the 3rd frame of a run of ``cursor_brain >= theta`` whose 3 frames all sit in
    the speaker-off, between-trial epochs. These are the uncued, unrewarded crossings: nothing
    tells the animal a trial is on. Returns frame, time since the last water and since the last
    trial ended, and time to the next trial onset (s)."""
    sr = F.sr
    elig = (np.isin(F.epoch, BETWEEN) & F.in_exp & np.isfinite(F.B)
            & (np.nan_to_num(F.vol) < 0.5))
    over = (np.nan_to_num(F.B, nan=-np.inf) >= F.thr) & elig
    third = run_end_mask(over, HOLD)
    first3 = third & ~np.r_[False, third[:-1]]
    fr = np.flatnonzero(first3)
    wi = np.flatnonzero(F.water)
    ends = np.sort(T.e.to_numpy()) if len(T) else np.array([], float)
    starts = np.sort(T.s.to_numpy()) if len(T) else np.array([], float)

    def since(ev, x):
        if not len(ev):
            return np.full(len(x), np.inf)
        k = np.searchsorted(ev, x, side="right") - 1
        return np.where(k >= 0, (x - ev[np.clip(k, 0, None)]) / sr, np.inf)

    def until(ev, x):
        if not len(ev):
            return np.full(len(x), np.inf)
        k = np.searchsorted(ev, x, side="left")
        return np.where(k < len(ev), (ev[np.clip(k, 0, len(ev) - 1)] - x) / sr, np.inf)
    return pd.DataFrame(dict(frame=fr, since_water=since(wi, fr), since_trial=since(ends, fr),
                             to_onset=until(starts, fr),
                             epoch=[EPOCHS[int(F.epoch[f])] for f in fr]))


# ------------------------------------------------------------------ the per-mouse dataset
WKEYS = {"B": np.float32, "O": np.float32, "F": np.float32, "V": np.int8, "L": np.int8,
         "WAT": np.int8, "E": np.int8, "RUN": np.float32}
XKEYS = ["B", "F", "V", "L", "WAT", "E", "RUN"]
VKEYS = ["B", "E"]
VPRE, VPOST = 30, 300      # virtual-trial windows: 1 s before the virtual onset to 10 s after


def _epoch_rates(F, T):
    """Rule completions per second of finite-brain time and the share of frames >= theta, in
    every task epoch (a trial's frames are labelled with its type). Each qualifying run is
    credited to the frame it started on."""
    names = np.array([EPOCHS[k] for k in sorted(EPOCHS)], object)
    lab = names[F.epoch.astype(int)].copy()
    for t in T.itertuples():
        lab[t.s:t.e] = "trial: " + t.type
    over = np.nan_to_num(F.B, nan=-np.inf) >= F.thr
    fire = run_end_mask(over, HOLD)
    third = fire & ~np.r_[False, fire[:-1]]
    start = np.zeros_like(third)
    start[:-(HOLD - 1)] = third[HOLD - 1:]
    fin = np.isfinite(F.B) & F.in_exp
    out = []
    for nm in np.unique(lab[fin]):
        k = (lab == nm) & fin
        out.append(dict(epoch=nm, sec=k.sum() / F.sr, fires=int(start[k].sum()),
                        over=float(over[k].mean())))
    return pd.DataFrame(out)


def _audit(F, T):
    """How much of each per-frame signal comes from catch trials, in one session."""
    tf = np.full(F.nf, "", object)
    for t in T.itertuples():
        tf[t.s:t.e] = t.type
    aud = (np.nan_to_num(F.vol) > 0.5) & F.in_exp
    between = np.isin(F.epoch, BETWEEN) & F.in_exp
    oo = np.nan_to_num(F.Bo, nan=-np.inf) >= F.thr
    bb = np.nan_to_num(F.B, nan=-np.inf) >= F.thr
    nrm = F.ce & (tf == "normal")
    return dict(
        frac_trial_fake=float(np.mean(tf[F.ce] == "fake")),
        frac_trial_silent=float(np.mean(tf[F.ce] == "silent")),
        frac_trials_fake=float(np.mean(T.type == "fake")),
        frac_trials_silent=float(np.mean(T.type == "silent")),
        n_rew=int(T.success.sum()), n_rew_fake=int(T[T.type == "fake"].success.sum()),
        n_water=int(T.water.sum()), n_water_fake=int(T[T.type == "fake"].water.sum()),
        frac_audible_library=float(np.mean(F.fake[aud])) if aud.any() else np.nan,
        sound_between=float(np.nanmean(np.nan_to_num(F.vol[between]))),
        sound_trial={ty: float(np.nanmean(np.nan_to_num(F.vol[F.ce & (tf == ty)])))
                     for ty in TYPE_ORDER},
        out_over_trial_all=float(oo[F.ce].mean()), out_over_trial_normal=float(oo[nrm].mean()),
        brain_over_trial_all=float(bb[F.ce].mean()),
        brain_over_trial_normal=float(bb[nrm].mean()),
        hit_normal=float(T[T.type == "normal"].success.mean()),
        hit_all_types=float(T.success.mean()))


def load_mouse(mouse, tag="v3"):
    """Every analysed session of one animal, cut into trials, cached.

    Returns a namespace:

    ``T``    one row per trial (analysed BMI sessions and ``baseline``-mode sessions)
    ``W``    trial windows, row-aligned with ``T``, ``pre`` frames before onset to ``post``
             after, 30 Hz: brain cursor ``B`` and played cursor ``O`` (units of theta), the
             commanded tone ``F`` (Hz, reward clamp included), speaker on/off ``V``, tongue
             contact ``L``, water valve ``WAT``, task epoch ``E``, running speed ``RUN``
    ``V``    the chance baseline's virtual trials (``kind`` "all" and "gap"), and ``VW``, the
             brain cursor and epoch around every "all" virtual trial (1 s before to 10 s after
             its onset; row-aligned with ``V[V.kind == "all"]``)
    ``X``    between-trial crossings (uncued rule completions) and ``XW``, their event windows
    ``EPR``  rule completions per task epoch; ``AUD`` per-session exposure; ``QC`` logger QC;
             ``LIB`` the fake-trace library; ``SESS`` the session table."""
    sr = _S.sr
    fp = _S.cache / (f"beh_{mouse}_{tag}_pre{_S.pre}_post{_S.post}_ev{_S.evp}-{_S.evq}"
                     f"_hold{HOLD}_gate{GATE}.npz")
    sess = _S.SESS[mouse]
    if fp.exists() and not _S.recompute:
        z = np.load(fp, allow_pickle=True)
        D = SimpleNamespace(
            mouse=mouse, T=unpack(z["T"]), V=unpack(z["V"]), X=unpack(z["X"]),
            EPR=unpack(z["EPR"]), AUD=unpack(z["AUD"]), QC=unpack(z["QC"]),
            LIB=z["LIB"].item(), W={k: z["W_" + k] for k in WKEYS},
            XW={k: z["XW_" + k] for k in XKEYS}, VW={k: z["VW_" + k] for k in VKEYS}, SESS=sess)
        return D
    t0 = time.time()
    trs, vts, xs, eps, auds, qcs = [], [], [], [], [], []
    wins = {k: [] for k in WKEYS}
    xws = {k: [] for k in XKEYS}
    vws = {k: [] for k in VKEYS}
    lib_ids, brain_raw = {}, {}
    for srow in sess[sess.use | sess.baseline].itertuples():
        F = frames(mouse, srow.i)
        T = trials(F)
        v_ = np.flatnonzero(~F.dropped)
        qcs.append(dict(i=srow.i, day=srow.day, n=len(T), unfinished=T.attrs.get("n_unfinished", 0),
                        ce_outside=T.attrs.get("ce_outside_trials", 0),
                        dropouts=int(F.dropped[v_[0]:v_[-1] + 1].sum()) if v_.size else 0))
        if not len(T):
            continue
        for c in ["rel", "day", "use", "baseline", "is_day0", "is_remap", "stage"]:
            T[c] = getattr(srow, c)
        T["mouse"], T["i"] = mouse, srow.i
        T["block"] = (T.factor != T.factor.shift()).cumsum() - 1
        keys = [library_key(F.Bo, s) if ty == "fake" else None for s, ty in zip(T.s, T.type)]
        T["lib"] = [lib_ids.setdefault(k, len(lib_ids)) if k is not None else -1 for k in keys]
        sig = {"B": F.B / F.thr, "O": F.Bo / F.thr, "F": F.f, "V": np.nan_to_num(F.vol),
               "L": F.lick, "WAT": F.water, "E": F.epoch, "RUN": F.run}
        for k, dt in WKEYS.items():
            wv = aligned(sig[k], T.s.to_numpy(), _S.pre, _S.post)
            wins[k].append(np.nan_to_num(wv, nan=0).astype(dt) if dt == np.int8 else wv)
        if srow.use:
            for wg, kind in [(0.0, "all"), (3.0, "gap")]:
                V = virtual_trials(F, T, water_gap_s=wg)
                V["kind"], V["i"], V["rel"] = kind, srow.i, srow.rel
                V["hits_trial"] = [bool(F.ce[o:e].any()) for o, e in zip(V.onset, V.end)]
                vts.append(V)
                if kind == "all":                 # windows for drawing virtual trials
                    for k in VKEYS:
                        vws[k].append(aligned(sig[k], V.onset.to_numpy(), VPRE, VPOST)
                                      if len(V) else np.zeros((0, VPRE + VPOST), np.float32))
            X = between_trial_crossings(F, T)
            X["i"], X["rel"], X["stage"] = srow.i, srow.rel, srow.stage
            for k in XKEYS:
                xws[k].append(aligned(sig[k], X.frame.to_numpy(), _S.evp, _S.evq)
                              if len(X) else np.zeros((0, _S.evp + _S.evq), np.float32))
            xs.append(X)
            E = _epoch_rates(F, T)
            E["i"], E["rel"] = srow.i, srow.rel
            eps.append(E)
            A = _audit(F, T)
            A.update(i=srow.i, rel=srow.rel, day=srow.day)
            st_ = A.pop("sound_trial")
            A.update({f"sound_trial_{k}": v for k, v in st_.items()})
            auds.append(A)
            brain_raw[srow.i] = F.B[np.isfinite(F.B)]
        trs.append(T)
    TT = pd.concat(trs, ignore_index=True)
    W = {k: np.concatenate(v, axis=0) for k, v in wins.items()}
    XW = {k: np.concatenate(v, axis=0) for k, v in xws.items()}
    VW = {k: np.concatenate(v, axis=0) for k, v in vws.items()}
    # is any library trace a copy of a live brain cursor? exact match of the fingerprint
    allb = np.unique(np.round(np.concatenate(list(brain_raw.values())), 9))
    inv = {v: k for k, v in lib_ids.items()}
    n_match = 0
    for lid, key in inv.items():
        if not np.isin(key[0], allb):
            continue
        for b in brain_raw.values():
            bb = np.round(b, 9)
            hit = False
            for p in np.flatnonzero(bb == key[0]):
                if p + len(key) <= len(bb) and np.array_equal(bb[p:p + len(key)], key):
                    hit = True
                    break
            if hit:
                n_match += 1
                break
    fk = TT[(TT.type == "fake") & (TT.lib >= 0) & TT.use]
    per = fk.groupby("lib").agg(n=("lib", "size"), days=("day", "nunique"))
    LIB = dict(n_fake=int(((TT.type == "fake") & TT.use).sum()), n_keyed=len(fk),
               n_traces=len(per), frac_recur=float(fk.lib.map(per.n).gt(1).mean()),
               frac_multiday=float(fk.lib.map(per.days).gt(1).mean()),
               n_traces_matching_brain=int(n_match))
    D = SimpleNamespace(mouse=mouse, T=TT, V=pd.concat(vts, ignore_index=True),
                        X=pd.concat(xs, ignore_index=True), EPR=pd.concat(eps, ignore_index=True),
                        AUD=pd.DataFrame(auds), QC=pd.DataFrame(qcs), LIB=LIB, W=W, XW=XW,
                        VW=VW, SESS=sess)
    np.savez(fp, T=np.array(pack(D.T), dtype=object), V=np.array(pack(D.V), dtype=object),
             X=np.array(pack(D.X), dtype=object), EPR=np.array(pack(D.EPR), dtype=object),
             AUD=np.array(pack(D.AUD), dtype=object), QC=np.array(pack(D.QC), dtype=object),
             LIB=np.array(LIB, dtype=object), **{"W_" + k: v for k, v in W.items()},
             **{"XW_" + k: v for k, v in XW.items()}, **{"VW_" + k: v for k, v in VW.items()})
    print(f"   {mouse}: behaviour built in {time.time() - t0:.0f} s")
    return D


# ------------------------------------------------------------------ what the rig does
def speaker_by_epoch(D):
    """Share of frames with the speaker on, by trial type and task epoch, over each trial's
    window up to the next trial's onset (the trial itself, its reward epoch, and the
    inter-trial epochs that follow it)."""
    T, W, pre = D.T[D.T.use], D.W, _S.pre
    lag = np.arange(W["E"].shape[1]) - pre
    out = []
    for ty in TYPE_ORDER:
        g = T[T.type == ty]
        rows = g.index.to_numpy()
        ng = g.next_gap.fillna(W["E"].shape[1]).to_numpy()
        before_next = (lag[None, :] >= 0) & (lag[None, :] < ng[:, None])
        E, V = W["E"][rows], W["V"][rows]
        for code in (5, 4, 1, 3, 2):
            k = before_next & (E == code)
            out.append(dict(type=ty, epoch=EPOCHS[code], frames=int(k.sum()),
                            on=float(V[k].mean()) if k.any() else np.nan))
    return pd.DataFrame(out)


def block_counts(D, size=20):
    """Catch trials per consecutive block of ``size`` trials, every analysed session (only
    complete blocks)."""
    out = []
    for i, g in D.T[D.T.use].groupby("i"):
        ty = g.sort_values("k").type.to_numpy()
        for b in range(len(ty) // size):
            seg = ty[b * size:(b + 1) * size]
            out.append(dict(i=i, block=b, n_fake=int((seg == "fake").sum()),
                            n_silent=int((seg == "silent").sum())))
    return pd.DataFrame(out)


def catch_gaps(D, ty):
    """Trials from one catch trial of type ``ty`` to the next, within each analysed session."""
    gaps = []
    for _, g in D.T[D.T.use].groupby("i"):
        k = np.flatnonzero(g.sort_values("k").type.to_numpy() == ty)
        gaps.extend(np.diff(k).tolist())
    return np.array(gaps, int)


def schedule_sequences(D, n_prefix=100):
    """Which pre-generated trial-type sequence each analysed session ran: sessions whose
    first ``n_prefix`` trial types are identical share a sequence id (0, 1, ... in order of
    first use)."""
    ids, out = {}, []
    for i, g in D.T[D.T.use].groupby("i"):
        key = "".join(g.sort_values("k").type.str[0].to_numpy()[:n_prefix])
        out.append(dict(i=i, rel=int(g.rel.iloc[0]), seq=ids.setdefault(key, len(ids)),
                        n=len(g)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ the other-axis simulation
def attach_other_axis(D, sim_cache, wrapup_dir=None):
    """Cut notebook 02's other-axis simulation into the trial windows of a remapping animal.

    On a remapping session both decoder axes exist; ``_bmi.simulate_other_axis`` fits a
    readout of the axis that is NOT live (held-out r(M) 0.92-0.96). This adds ``W["SIM"]`` --
    the inactive axis, in units of ITS OWN theta -- and ``T["sim_factor"]``. NaN everywhere a
    second axis never existed. Read it for where it sits, never for how often it would have
    crossed: the cubic gate inflates its crossing rate (notebook 02)."""
    T = D.T
    D.W["SIM"] = np.full_like(D.W["B"], np.nan)
    T["sim_factor"] = np.nan
    rm = sorted(T[T.use & T.is_remap].i.unique())
    if not rm:
        D.F_INT = D.F_NEW = None
        return D
    sys.path.insert(0, str(Path(wrapup_dir) if wrapup_dir else _S.repo / "wrapup_notebooks"))
    import _bmi
    _bmi.init(_S.repo, _S.data_root, [D.mouse], rep="theta", sim_cache=sim_cache,
              day0_override={D.mouse: _S.day0[D.mouse]})
    val = []
    for i in rm:
        sim = _bmi.simulate_other_axis(D.mouse, int(i))
        other = sim.D_other.astype(float) / sim.th_other.astype(float)
        rows = np.flatnonzero((T.i == i).to_numpy())
        D.W["SIM"][rows] = aligned(other, T.s.to_numpy()[rows], _S.pre, _S.post)
        fo = sim.fac_other.astype(float)
        T.loc[T.index[rows], "sim_factor"] = [fo[s] if s < len(fo) else np.nan
                                              for s in T.s.to_numpy()[rows]]
        if sim.val:
            val.append(sim.val)
    b0 = T[T.use & T.is_remap & (T.block == 0)].factor
    b1 = T[T.use & T.is_remap & (T.block == 1)].factor
    D.F_INT, D.F_NEW = float(b0.mode().iloc[0]), float(b1.mode().iloc[0])
    D.sim_val = pd.DataFrame(val)
    return D


# ------------------------------------------------------------------ examples
def pick_examples(T, mask, n, seed=0, by="session"):
    """``n`` row indices from the rows where ``mask`` holds, spread over the animal's sessions:
    the sessions are split into ``n`` consecutive groups and one trial is drawn from each (a
    fixed seed), so the examples cover early, middle and late training. Returned in session
    order. Fewer than ``n`` come back when fewer trials exist."""
    rng = np.random.default_rng(seed)
    cand = T.index[np.asarray(mask, bool)]
    if len(cand) <= n:
        return sorted(cand, key=lambda j: (T.loc[j, "i"], T.loc[j, "s"]))
    sess = np.sort(T.loc[cand, "i"].unique())
    groups = np.array_split(sess, min(n, len(sess)))
    quota = np.full(len(groups), n // len(groups))
    quota[:n % len(groups)] += 1                      # n trials in total, as even as possible
    out = []
    for g, q in zip(groups, quota):
        pool = cand[np.isin(T.loc[cand, "i"], g)]
        out.extend(rng.choice(pool, min(q, len(pool)), replace=False).tolist())
    return sorted(out, key=lambda j: (T.loc[j, "i"], T.loc[j, "s"]))


# ------------------------------------------------------------------ Q3: chance
CHANCE_NAMES = ["normal", "fake (brain)", "silent", "chance", "chance, >3 s after water",
                "chance, late start"]


def chance_conditions(D, late_s=3.0):
    """``name -> (duration s, event 0/1, session)`` for every condition the chance figures use.

    Real trials are scored on the BRAIN cursor with the rig's rule (``brain_dur`` /
    ``brain_event``), so a fake trial is scored on what the animal did, not on the library.
    "chance" is every virtual trial; "chance, >3 s after water" refuses starts within 3 s of
    water; "chance, late start" keeps virtual trials starting ``late_s`` or more after the last
    real trial ended (a silent trial starts at least an ITI after the previous one)."""
    T = D.T[D.T.use]
    V = D.V
    out = {}
    for nm, ty in [("normal", "normal"), ("fake (brain)", "fake"), ("silent", "silent")]:
        g = T[T.type == ty]
        out[nm] = (g.brain_dur.to_numpy(float), g.brain_event.to_numpy(int), g.i.to_numpy())
    for nm, kind in [("chance", "all"), ("chance, >3 s after water", "gap")]:
        g = V[V.kind == kind]
        out[nm] = (g.dur.to_numpy(float), g.event.to_numpy(int), g.i.to_numpy())
    g = V[(V.kind == "all") & (V.since_trial >= late_s)]
    out["chance, late start"] = (g.dur.to_numpy(float), g.event.to_numpy(int), g.i.to_numpy())
    return out


def km_band(d, e, g, grid, n_boot=300, seed=0):
    """95 % band of a Kaplan-Meier curve from resampling SESSIONS with replacement."""
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    idx = {u: np.flatnonzero(g == u) for u in ug}
    out = np.empty((n_boot, len(grid)))
    for b in range(n_boot):
        pick = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        out[b] = km(d[pick], e[pick], grid)[0]
    return np.percentile(out, [2.5, 97.5], axis=0)


def measured_window(nrisk, grid, min_risk):
    """The last time at which at least ``min_risk`` observations are still at risk."""
    ok = np.flatnonzero(np.asarray(nrisk) >= min_risk)
    return float(np.asarray(grid)[ok[-1]]) if ok.size else 0.0


def rate_ratio(CD, a, b, h, n_boot=1000, seed=0):
    """Pooled events per second at risk inside ``[0, h]`` for conditions ``a`` and ``b``, and
    a/b with a 95 % CI from resampling sessions (one draw of sessions serves both).
    Returns the bootstrap ratios too, so their distribution can be drawn."""
    rng = np.random.default_rng(seed)
    per = {}
    for nm in (a, b):
        d, e, g = CD[nm]
        per[nm] = {i: (int(((e[g == i] == 1) & (d[g == i] <= h)).sum()),
                       float(np.minimum(d[g == i], h).sum())) for i in np.unique(g)}
    ss = sorted(set(per[a]) & set(per[b]))
    EVa, EXa = (np.array([per[a][i][q] for i in ss], float) for q in (0, 1))
    EVb, EXb = (np.array([per[b][i][q] for i in ss], float) for q in (0, 1))
    ra = EVa.sum() / max(EXa.sum(), 1e-9)
    rb = EVb.sum() / max(EXb.sum(), 1e-9)
    bb = rng.integers(0, len(ss), size=(n_boot, len(ss)))
    num = EVa[bb].sum(1) / np.maximum(EXa[bb].sum(1), 1e-9)
    den = EVb[bb].sum(1) / np.maximum(EXb[bb].sum(1), 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        rat = num / den
    fin = np.isfinite(rat)
    lo, hi = (np.percentile(rat[fin], [2.5, 97.5]) if fin.mean() > 0.95 else (np.nan, np.nan))
    return dict(a=a, b=b, h=h, ra=ra, rb=rb, rr=(ra / rb if rb > 0 else np.inf), lo=lo, hi=hi,
                ea=int(EVa.sum()), eb=int(EVb.sum()), n_sess=len(ss), boot=rat)


def split_hazard(d, e, cuts):
    """Events per second at risk inside consecutive windows ``[cuts[k], cuts[k+1])`` of time
    since onset (a piecewise-constant hazard), with the events and the exposure of each."""
    d = np.asarray(d, float)
    e = np.asarray(e, int)
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        at = d > a                                     # still at risk when the window opens
        expo = np.clip(np.minimum(d[at], b) - a, 0, None).sum()
        ev = int(((e[at] == 1) & (d[at] <= b)).sum())
        out.append(dict(lo=a, hi=b, events=ev, expo=float(expo),
                        haz=(ev / expo if expo > 0 else np.nan)))
    return pd.DataFrame(out)


def remap_block_conditions(D, late_s=3.0):
    """Q3's conditions inside each block of the remapping sessions: ``{block: {"silent",
    "chance", "chance, late start"}}``, each ``(duration, event, session)``. A virtual trial
    belongs to the block whose span (first onset to last end) contains its onset; virtual
    trials in the changeover between blocks are left out. Every trial and virtual trial is
    scored on the LIVE axis with that block's own theta."""
    T = D.T[D.T.use & D.T.is_remap]
    V = D.V[(D.V.kind == "all") & D.V.i.isin(T.i.unique())].copy()
    blk = np.full(len(V), np.nan)
    for i, g in T.groupby("i"):
        for b, gb in g.groupby("block"):
            k = ((V.i.to_numpy() == i) & (V.onset.to_numpy() >= gb.s.min())
                 & (V.onset.to_numpy() < gb.e.max()))
            blk[k] = b
    V["block"] = blk
    out = {}
    for b in sorted(T.block.unique()):
        s_ = T[(T.block == b) & (T.type == "silent")]
        v_ = V[V.block == b]
        vl = v_[v_.since_trial >= late_s]
        out[int(b)] = {"silent": (s_.brain_dur.to_numpy(float), s_.brain_event.to_numpy(int),
                                  s_.i.to_numpy()),
                       "chance": (v_.dur.to_numpy(float), v_.event.to_numpy(int), v_.i.to_numpy()),
                       "chance, late start": (vl.dur.to_numpy(float), vl.event.to_numpy(int),
                                              vl.i.to_numpy())}
    return out


def chance_by_time_since_trial(D, edges):
    """Virtual-trial hazard (events per s at risk over the first ``h`` s) binned by how long
    after the last real trial the virtual trial started -- the confound the late-start
    version of chance controls."""
    V = D.V[D.V.kind == "all"]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = V[(V.since_trial >= lo) & (V.since_trial < hi)]
        h, nev, ex = hazard(g.dur, g.event, np.inf)
        rows.append(dict(lo=lo, hi=hi, n=len(g), haz=h, events=nev, expo=ex))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the neural pass
def _load_X(mouse, i):
    X = np.asarray(_S.R[mouse]["data_neural_aligned"][_S.DAYS[mouse][int(i)]].load(), np.float32)
    return X


def _session_bins(X):
    """Session-level binning and the per-neuron z-score statistics of the binned data."""
    b = _S.bin
    n = X.shape[1] // b
    Xb = X[:, :n * b].reshape(X.shape[0], n, b).mean(-1)
    mu = Xb.mean(1, keepdims=True)
    sd = Xb.std(1, keepdims=True)
    sd[sd == 0] = 1
    return Xb, mu, sd


def neural_pass(D, phase, k=10, endpoint_s=0.5, tag="v3"):
    """One pooled PCA space per animal and phase, every trial projected into it, and the
    landmarks the trajectory figures draw.

    Spikes are binned to 6 Hz (``bin`` frames) and z-scored per neuron within each session.
    **The space**: the top ``k`` components of the covariance pooled over every bin of every
    session in the phase (the same construction as notebook 02's pooled passes).
    **Trials**: every trial is binned on its own frame grid (bin 0 starts exactly on its onset
    frame), z-scored with its session's statistics, and projected. ``SPD`` is the speed of the
    population in the full space: the rms change per neuron from one bin to the next.
    **Landmarks**, per session, in the same k components:
      ``BASE``   the mean state over bins the task calls quiescent and that lie between trials
                 (ITI or waiting for baseline) -- the state the rig requires before a trial;
      ``T_INT``  the mean state over the last ``endpoint_s`` before the reward of normal hits on
                 the intuitive axis (block 0 on a remapping day): the intuitive solution;
      ``T_NEW``  the same over hits on the new axis in the LATE half of the rotated block: the
                 new solution once found (remapping phase only).
    ``phase`` is "stable" (every analysed non-remapping session) or "remap"."""
    T = D.T
    if phase == "stable":
        sess = sorted(T[T.use & ~T.is_remap].i.unique())
    elif phase == "remap":
        sess = sorted(T[T.use & T.is_remap].i.unique())
    else:
        raise ValueError(phase)
    b = _S.bin
    nbp, nbq = _S.pre // b, _S.post // b
    nbw = nbp + nbq
    fp = _S.cache / f"neu_{D.mouse}_{phase}_{tag}_b{b}_k{k}_pre{nbp}_post{nbq}.npz"
    if fp.exists() and not _S.recompute:
        z = np.load(fp, allow_pickle=True)
        out = SimpleNamespace(**{kk: z[kk] for kk in z.files if kk != "LAND"})
        out.LAND = unpack(z["LAND"])
        out.phase = phase
        return out
    t0 = time.time()
    C = S1 = None
    nb_tot = 0
    for i in sess:                                          # pass 1: the pooled covariance
        Xb, mu, sd = _session_bins(_load_X(D.mouse, i))
        Z = ((Xb - mu) / sd).astype(np.float64)
        C = Z @ Z.T if C is None else C + Z @ Z.T
        S1 = Z.sum(1) if S1 is None else S1 + Z.sum(1)
        nb_tot += Z.shape[1]
    mean = S1 / nb_tot
    cov = C / nb_tot - np.outer(mean, mean)
    ev, U = np.linalg.eigh(cov)
    o = np.argsort(ev)[::-1]
    ev, U = ev[o], U[:, o]
    basis = U[:, :k].T.astype(np.float32)
    mean32 = mean.astype(np.float32)
    PROJ = np.full((len(T), nbw, k), np.nan, np.float32)
    SPD = np.full((len(T), nbw), np.nan, np.float32)
    land = []
    w_end = max(int(round(endpoint_s * _S.sr / b)), 1)
    for i in sess:                                          # pass 2: trials and landmarks
        rows = np.flatnonzero((T.i == i).to_numpy())
        X = _load_X(D.mouse, i)
        Xb, mu, sd = _session_bins(X)
        Tn = X.shape[1]
        for c0 in range(0, len(rows), 48):
            rr = rows[c0:c0 + 48]
            idx = (T.s.to_numpy()[rr] - nbp * b)[:, None] + np.arange(nbw * b)[None, :]
            ok = (idx >= 0) & (idx < Tn)
            A = X[:, np.clip(idx, 0, Tn - 1)]
            A[:, ~ok] = np.nan
            A = A.reshape(X.shape[0], len(rr), nbw, b).mean(-1)
            Z = (A - mu[:, :, None]) / sd[:, :, None]
            vb = np.isfinite(Z).all(0)
            pr = np.einsum("kn,nqb->qbk", basis, np.nan_to_num(Z - mean32[:, None, None]))
            pr[~vb] = np.nan
            PROJ[rr] = pr
            sp = np.sqrt(np.nanmean(np.diff(Z, axis=2) ** 2, axis=0))
            sp[~(vb[:, 1:] & vb[:, :-1])] = np.nan
            SPD[rr, 1:] = sp
        # landmarks, on the session's own bin grid
        Zs = (Xb - mu) / sd
        Ps = (basis @ (Zs - mean32[:, None])).T              # (bins, k)
        nb = Zs.shape[1]
        F = frames(D.mouse, i)
        nfb = min(nb, F.nf // b)
        q = F.csq[:nfb * b].reshape(nfb, b).mean(1) > 0.5
        ep = F.epoch[:nfb * b].reshape(nfb, b)
        betw = np.isin(ep, (1, 2)).all(1)
        Ti = T.iloc[rows]
        intrial = np.zeros(nfb, bool)
        for s, e in zip(Ti.s, Ti.e):
            intrial[s // b:min(e // b + 1, nfb)] = True
        qb = q & betw & ~intrial
        rec = dict(i=i, n_base=int(qb.sum()))
        rec["BASE"] = Ps[:nfb][qb].mean(0) if qb.any() else np.full(k, np.nan)

        def endpoint(sel):
            pts = []
            for s, rf in zip(Ti[sel].s, Ti[sel].rig_fire):
                e_ = int(rf) // b
                if e_ - w_end >= s // b:
                    pts.append(Ps[max(e_ - w_end, 0):e_].mean(0))
            return (np.mean(pts, 0) if pts else np.full(k, np.nan)), len(pts)
        hits = (Ti.type == "normal") & Ti.success
        if phase == "remap":
            b0 = Ti.block == 0
            b1 = Ti.block == 1
            h1 = np.flatnonzero((hits & b1).to_numpy())
            late = np.zeros(len(Ti), bool)
            late[h1[len(h1) // 2:]] = True
            rec["T_INT"], rec["n_int"] = endpoint((hits & b0).to_numpy())
            rec["T_NEW"], rec["n_new"] = endpoint(late)
        else:
            rec["T_INT"], rec["n_int"] = endpoint(hits.to_numpy())
            rec["T_NEW"], rec["n_new"] = np.full(k, np.nan), 0
        land.append(rec)
        del X, Xb, Zs
    LAND = pd.DataFrame(land)
    out = SimpleNamespace(basis=basis, mean=mean32, ev=ev.astype(np.float32), PROJ=PROJ, SPD=SPD,
                          sess=np.array(sess), LAND=LAND, phase=phase,
                          bax=((np.arange(nbw) - nbp + 0.5) * b / _S.sr).astype(np.float32))
    np.savez(fp, basis=basis, mean=mean32, ev=out.ev, PROJ=PROJ, SPD=SPD, sess=out.sess,
             bax=out.bax, LAND=np.array(pack(LAND), dtype=object))
    print(f"   {D.mouse} {phase}: neural pass {time.time() - t0:.0f} s")
    return out


def landmark(NEU, i, name):
    """One session's landmark (``BASE``, ``T_INT`` or ``T_NEW``) as a k-vector."""
    L = NEU.LAND.set_index("i")
    return np.asarray(L.loc[int(i), name], float)


def trajectory(NEU, row, n_bins, smooth_bins=2.0):
    """A trial's path in the PCA space from its onset bin for ``n_bins`` bins, smoothed along
    time for display with a Gaussian of ``smooth_bins`` (the repo-wide 0.33 s at 6 Hz)."""
    nbp = int(np.argmin(np.abs(NEU.bax - 0.5 * _S.bin / _S.sr)))
    p = NEU.PROJ[row, nbp:nbp + int(n_bins)].astype(float)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 2:
        return p
    return gaussian_filter1d(p, smooth_bins, axis=0, mode="nearest") if smooth_bins > 0 else p


# ------------------------------------------------------------------ Q4: when do types split
def auc_over_time(Xw, rows_a, rows_b, valid, sess, n_boot=300, seed=0):
    """Single-trial discriminability over time: at every column, the AUC between the values of
    the ``rows_a`` trials and the ``rows_b`` trials that are still ``valid`` there (0.5 = the
    two groups overlap completely). The band resamples sessions."""
    rng = np.random.default_rng(seed)
    nT = Xw.shape[1]
    a = np.where(valid[rows_a], Xw[rows_a], np.nan)
    bb = np.where(valid[rows_b], Xw[rows_b], np.nan)
    mu = np.array([auc(a[:, t], bb[:, t]) for t in range(nT)])
    ga, gb = sess[rows_a], sess[rows_b]
    us = np.intersect1d(np.unique(ga), np.unique(gb))
    ia = {u: np.flatnonzero(ga == u) for u in us}
    ib = {u: np.flatnonzero(gb == u) for u in us}
    boot = np.empty((n_boot, nT))
    for k in range(n_boot):
        pick = rng.choice(us, len(us))
        pa = np.concatenate([ia[u] for u in pick])
        pb = np.concatenate([ib[u] for u in pick])
        boot[k] = [auc(a[pa, t], bb[pb, t]) for t in range(nT)]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return mu, lo, hi


def decode_over_time(PROJ, rows_a, rows_b, valid, sess, n_rep=20, n_folds=5, ridge=1.0,
                     seed=0):
    """Cross-validated population discriminability over time.

    At every bin, a linear discriminant (ridge-regularised LDA on the k PCs) is trained on
    folds of trials and scored on the held-out ones; the score is the held-out AUC. Each
    repetition subsamples the larger group **within each session** to the smaller group's
    count, so the two groups always come from the same sessions in the same numbers and the
    decoder cannot win by recognising the session. Also returns the same with the labels
    shuffled within session (the null)."""
    rng = np.random.default_rng(seed)
    nbw = PROJ.shape[1]
    out = np.full((n_rep, nbw), np.nan)
    null = np.full((n_rep, nbw), np.nan)
    ga, gb = sess[rows_a], sess[rows_b]
    us = np.intersect1d(np.unique(ga), np.unique(gb))
    for r in range(n_rep):
        A, B = [], []
        for u in us:
            xa, xb = rows_a[ga == u], rows_b[gb == u]
            n = min(len(xa), len(xb))
            if n == 0:
                continue
            A.extend(rng.choice(xa, n, replace=False))
            B.extend(rng.choice(xb, n, replace=False))
        rows = np.r_[A, B].astype(int)
        y = np.r_[np.ones(len(A)), np.zeros(len(B))]
        yn = y.copy()
        # shuffled labels for the null, within session
        su = sess[rows]
        for u in np.unique(su):
            j = np.flatnonzero(su == u)
            yn[j] = rng.permutation(yn[j])
        fold = rng.permutation(len(rows)) % n_folds
        for t in range(nbw):
            X = PROJ[rows, t]
            ok = np.isfinite(X).all(1) & valid[rows, t]
            for lab, store in [(y, out), (yn, null)]:
                sc = np.full(len(rows), np.nan)
                for f in range(n_folds):
                    tr = ok & (fold != f)
                    te = ok & (fold == f)
                    if tr.sum() < 10 or te.sum() < 2 or lab[tr].min() == lab[tr].max():
                        continue
                    m1, m0 = X[tr & (lab == 1)].mean(0), X[tr & (lab == 0)].mean(0)
                    Sw = np.cov(X[tr].T) + ridge * np.eye(X.shape[1]) * 1e-2
                    w = np.linalg.solve(Sw, m1 - m0)
                    sc[te] = X[te] @ w
                g = np.isfinite(sc)
                if g.sum() > 10 and lab[g].min() != lab[g].max():
                    store[r, t] = auc(sc[g & (lab == 1)], sc[g & (lab == 0)])
    return out, null


# ------------------------------------------------------------------ Q5: does the tone pull the brain
def xcorr_lag(b, o, lags):
    """r(brain shifted by L, played) for each lag L in frames; L > 0: the brain FOLLOWS."""
    out = np.full(len(lags), np.nan)
    for k, L in enumerate(lags):
        x, y = (b[L:], o[:len(o) - L]) if L >= 0 else (b[:L], o[-L:])
        g = np.isfinite(x) & np.isfinite(y)
        if g.sum() > 20 and x[g].std() > 1e-9 and y[g].std() > 1e-9:
            out[k] = np.corrcoef(x[g], y[g])[0, 1]
    return out


def fake_coupling(D, lags, min_len_s=2.0, n_null=3, seed=0):
    """Within each fake trial, the cross-correlation between the brain cursor and the played
    (library) cursor, against a null that pairs the trial's brain with the played trace of a
    DIFFERENT library trace. Fisher z. Rows are fake trials of analysed sessions lasting at
    least ``min_len_s``."""
    rng = np.random.default_rng(seed)
    T = D.T[D.T.use & (D.T.type == "fake")]
    T = T[T.dur >= min_len_s]
    W = D.W
    pre = _S.pre
    rows = T.index.to_numpy()
    lib = T.lib.to_numpy()
    n_ = (T.e - T.s).to_numpy().astype(int)
    match, null = [], []
    for j, n, lb in zip(rows, n_, lib):
        b = W["B"][j, pre:pre + n]
        match.append(xcorr_lag(b, W["O"][j, pre:pre + n], lags))
        cand = rows[(rows != j) & (lib != lb)]
        zz = []
        for jj in rng.choice(cand, min(n_null, len(cand)), replace=False):
            nn = min(n, int(D.T.loc[jj, "e"] - D.T.loc[jj, "s"]))
            zz.append(xcorr_lag(b[:nn], W["O"][jj, pre:pre + nn], lags))
        null.append(np.nanmean(np.arctanh(np.clip(zz, -0.999, 0.999)), 0))
    return dict(rows=rows, sess=T.i.to_numpy(),
                match=np.arctanh(np.clip(np.array(match), -0.999, 0.999)), null=np.array(null))


def library_repeats(D, min_rep=4, min_len_s=4.0):
    """Library traces played on at least ``min_rep`` fake trials that each ran ``min_len_s``.
    Returns one row per trace: id, count, sessions, rows (the trials), common length (s)."""
    T = D.T[D.T.use & (D.T.type == "fake") & (D.T.lib >= 0) & (D.T.dur >= min_len_s)]
    out = []
    for lid, g in T.groupby("lib"):
        if len(g) >= min_rep:
            out.append(dict(lib=int(lid), n=len(g), n_sess=g.i.nunique(),
                            rows=g.index.to_numpy(), len_s=float(g.dur.min())))
    return pd.DataFrame(out).sort_values("n", ascending=False).reset_index(drop=True) \
        if out else pd.DataFrame(columns=["lib", "n", "n_sess", "rows", "len_s"])


def repeat_reliability(D, rows_by_trace, t_s, lag_s=0.0, n_shuffle=200, seed=0):
    """For traces played several times: does the brain respond to the trace the same way on
    every repeat? Split-half reliability of the brain response across repeats of a trace (the
    mean of one random half against the mean of the other, over the first ``t_s`` seconds),
    against the same computed after pairing halves from DIFFERENT traces."""
    rng = np.random.default_rng(seed)
    pre = _S.pre
    n = int(round(t_s * _S.sr))
    B = D.W["B"][:, pre:pre + n].astype(float)
    same, diff = [], []
    keys = list(rows_by_trace)
    for kk in keys:
        r = np.asarray(rows_by_trace[kk])
        if len(r) < 4:
            continue
        for _ in range(n_shuffle // 10):
            p = rng.permutation(r)
            h1, h2 = np.nanmean(B[p[:len(p) // 2]], 0), np.nanmean(B[p[len(p) // 2:]], 0)
            g = np.isfinite(h1) & np.isfinite(h2)
            if g.sum() > 20:
                same.append(np.corrcoef(h1[g], h2[g])[0, 1])
            other = rows_by_trace[keys[rng.integers(len(keys))]]
            if other is rows_by_trace[kk]:
                continue
            q = rng.permutation(np.asarray(other))
            h3 = np.nanmean(B[q[:len(q) // 2]], 0)
            g = np.isfinite(h1) & np.isfinite(h3)
            if g.sum() > 20:
                diff.append(np.corrcoef(h1[g], h3[g])[0, 1])
    return np.array(same), np.array(diff)


# ------------------------------------------------------------------ Q6: licking at each success
def success_events(D, min_gap_s=2.0, water_quiet_s=5.0):
    """Every event at which the brain or the tone met the reward rule, with its context.

    ``normal hit``          the brain's own cursor met the rule: tone clamps, water comes
    ``fake: tone met``      the library trace met the rule: tone clamps, water comes; the brain
                            did nothing in particular
    ``fake: brain met``     the brain met the rule while a library trace played: nothing
                            changes, no water (kept only if the library reward is at least
                            ``min_gap_s`` later, so the window after it is clean)
    ``silent: brain met``   the brain met the rule with the speaker off: the trial ends in a
                            silent, dry reward epoch
    ``between trials``      the brain met the rule outside any trial (speaker off, no trial to
                            win): kept only with no water in the ``water_quiet_s`` before and no
                            trial onset within ``min_gap_s`` after

    Every event also needs ``water_quiet_s`` without water before it (except the two rewarded
    kinds, where water IS the event). Returns a DataFrame (kind, session, trial row or -1,
    offset) and windows ``{"L","RUN","B","WAT","F","V"}`` cut ``evp`` before to ``evq`` after
    (``F`` the commanded tone in Hz, ``V`` the speaker flag: ``heard_tone(F, V)`` is what the
    animal heard)."""
    T, W, sr = D.T, D.W, _S.sr
    use = T.use
    rows_l, kind_l, off_l = [], [], []

    def water_before_ok(r_, off):
        a = _S.pre + int(off) - int(water_quiet_s * sr)
        return not W["WAT"][r_, max(a, 0):_S.pre + int(off)].any()
    g = T[use & (T.type == "normal") & T.success]
    for r_, o in zip(g.index, g.rig_fire - g.s):
        rows_l.append(r_); kind_l.append("normal hit"); off_l.append(o)
    g = T[use & (T.type == "fake") & T.success]
    for r_, o in zip(g.index, g.rig_fire - g.s):
        rows_l.append(r_); kind_l.append("fake: tone met"); off_l.append(o)
    g = T[use & (T.type == "fake") & (T.brain_event == 1)]
    for r_, bf, rf, s, e in zip(g.index, g.brain_fire, g.rig_fire, g.s, g.e):
        nxt = rf if np.isfinite(rf) else e
        if (nxt - bf) / sr >= min_gap_s and water_before_ok(r_, bf - s):
            rows_l.append(r_); kind_l.append("fake: brain met"); off_l.append(bf - s)
    g = T[use & (T.type == "silent") & (T.brain_event == 1)]
    for r_, bf, s in zip(g.index, g.brain_fire, g.s):
        if water_before_ok(r_, bf - s):
            rows_l.append(r_); kind_l.append("silent: brain met"); off_l.append(bf - s)
    E = pd.DataFrame(dict(kind=kind_l, row=rows_l, off=np.asarray(off_l, float)))
    E["i"] = T.loc[E.row, "i"].to_numpy()
    win = {k: recut(W[k], E.row.to_numpy(), E.off.to_numpy())
           for k in ["L", "RUN", "B", "WAT", "F", "V"]}
    X = D.X
    keep = ((X.since_water >= water_quiet_s) & (X.to_onset >= min_gap_s)).to_numpy()
    Ex = pd.DataFrame(dict(kind="between trials", row=-1, off=np.nan, i=X.i.to_numpy()[keep]))
    E = pd.concat([E, Ex], ignore_index=True)
    for k in win:
        win[k] = np.concatenate([win[k], D.XW[k][keep]], axis=0)
    return E, win


def lick_bouts_between_trials(D, quiet_s=1.0, water_quiet_s=5.0, half_s=2.0, seed=0,
                              tag="v1", epochs=BETWEEN):
    """The brain cursor around the start of every lick bout that happens BETWEEN trials,
    against the same windows at random times.

    A bout starts with a tongue contact after at least ``quiet_s`` without one. It is kept only
    if the whole window (``half_s`` either side) lies in the speaker-off epochs ``epochs``, with
    no water in the ``water_quiet_s`` before it. The control draws the same number of window
    centres at random from frames meeting the same conditions, in the same sessions, excluding
    the second either side of any lick. Returns ``(bouts, control)``: dicts with the brain
    cursor (θ) and licks around each centre, and its session. Cached.

    ``epochs=TIMED`` (ITI and timeout only) removes a selection that ``BETWEEN`` carries:
    waitForBaseline lasts until the live cursor is quiescent, so a window that must stay inside
    it is kept more often when the live cursor is high."""
    etag = "" if tuple(epochs) == tuple(BETWEEN) else "_e" + "".join(str(int(e)) for e in epochs)
    fp = _S.cache / (f"lickbout_{D.mouse}_{tag}_q{quiet_s:g}_w{water_quiet_s:g}_h{half_s:g}"
                     f"{etag}.npz")
    if fp.exists() and not _S.recompute:
        z = np.load(fp)
        return ({"B": z["bB"], "L": z["bL"], "i": z["bi"]},
                {"B": z["cB"], "L": z["cL"], "i": z["ci"]})
    rng = np.random.default_rng(seed)
    h = int(half_s * _S.sr)
    q = int(quiet_s * _S.sr)
    wq = int(water_quiet_s * _S.sr)
    out = {k: [] for k in ["bB", "bL", "bi", "cB", "cL", "ci"]}
    for i in sorted(D.T[D.T.use].i.unique()):
        F = frames(D.mouse, i)
        elig = np.isin(F.epoch, epochs) & F.in_exp & np.isfinite(F.B) & (np.nan_to_num(F.vol) < 0.5)
        # a frame is a valid centre if the whole window is eligible and no water came before it
        okw = np.convolve(elig.astype(int), np.ones(2 * h + 1, int), "same") == 2 * h + 1
        wat = np.convolve(F.water.astype(int), np.ones(wq, int), "full")[:F.nf] > 0
        valid = okw & ~wat
        lon = F.lick_on
        prev_gap = np.r_[np.inf, np.diff(lon)]
        bouts = lon[(prev_gap >= q) & valid[np.clip(lon, 0, F.nf - 1)]]
        near_lick = np.convolve(F.lick.astype(int), np.ones(2 * int(_S.sr) + 1, int), "same") > 0
        pool = np.flatnonzero(valid & ~near_lick)
        Bt = F.B / F.thr
        if len(bouts):
            out["bB"].append(aligned(Bt, bouts, h, h + 1))
            out["bL"].append(aligned(F.lick.astype(float), bouts, h, h + 1))
            out["bi"].append(np.full(len(bouts), i))
            if len(pool):
                c = rng.choice(pool, min(len(bouts), len(pool)), replace=False)
                out["cB"].append(aligned(Bt, c, h, h + 1))
                out["cL"].append(aligned(F.lick.astype(float), c, h, h + 1))
                out["ci"].append(np.full(len(c), i))
    res = {k: (np.concatenate(v) if v else np.zeros((0, 2 * h + 1))) for k, v in out.items()}
    np.savez(fp, **res)
    return ({"B": res["bB"], "L": res["bL"], "i": res["bi"]},
            {"B": res["cB"], "L": res["cL"], "i": res["ci"]})


def same_sound_controls(D, E, win, clear_s=1.0, min_gap_s=2.0, water_quiet_s=5.0,
                        tone_tol=0.01):
    """Fake-trial brain crossings, each paired with the SAME moment of the SAME library trace on
    the other fake trials that played it, where the brain did NOT meet the rule.

    A library trace is replayed sample for sample, so at a fixed time after onset every playback
    of it plays the same tone. For each ``fake: brain met`` event of ``success_events`` (trace
    known, ``lib >= 0``) a control is every other playback of that trace, at the same offset
    after onset, that

    * is still running ``min_gap_s`` later (no library reward or time-out inside the window,
      the rule the event itself had to pass),
    * has no brain run of ``HOLD`` frames >= theta within ``clear_s`` either side,
    * had no water in the ``water_quiet_s`` before, and
    * played the same tone as the event, sample for sample, from ``clear_s`` before to
      ``min_gap_s`` after (heard tone within ``tone_tol`` theta, speaker state identical). This
      drops playbacks from sessions with a different theta: the library is stored in raw units,
      so the same trace at another theta is a different pitch.

    The event and its controls heard the same sound; only the brain differs. Returns
    ``(ev, ev_win, ctl, ctl_win)``: the events with >= 1 control (columns of ``E`` plus ``lib``
    and ``n_ctl``), their windows, the controls (``ev`` = position in ``ev``, ``row``, ``off``,
    ``i``) and theirs -- every window cut like ``success_events`` (keys ``L B F V RUN WAT``)."""
    T, W, sr, pre = D.T, D.W, _S.sr, _S.pre
    keys = ["L", "B", "F", "V", "RUN", "WAT"]
    sel = np.flatnonzero((E.kind == "fake: brain met").to_numpy())
    clear, gap, wq = int(round(clear_s * sr)), min_gap_s * sr, int(water_quiet_s * sr)
    span = max(clear, int(round(min_gap_s * sr)))
    fk = T[T.use & (T.type == "fake") & (T.lib >= 0)]
    by_lib = {k: g.index.to_numpy() for k, g in fk.groupby("lib")}
    ev_pos, ctl = [], []
    for p in sel:
        r_, off = int(E.row.iloc[p]), int(E.off.iloc[p])
        lid = int(T.loc[r_, "lib"])
        if lid < 0:
            continue
        ta, tb = pre + off - clear, min(pre + off + span + 1, W["F"].shape[1])
        h_ev = heard_tone(W["F"][r_, ta:tb], W["V"][r_, ta:tb])
        found = []
        for q in by_lib.get(lid, []):
            if q == r_:
                continue
            tq = T.loc[q]
            nxt = tq.rig_fire if np.isfinite(tq.rig_fire) else tq.e
            if (nxt - (tq.s + off)) < gap:
                continue
            a, b = pre + off - clear, pre + off + clear + 1
            if a < 0 or b > W["B"].shape[1] or not np.isfinite(W["B"][q, pre + off]):
                continue
            over = np.nan_to_num(W["B"][q, a:b].astype(float), nan=-np.inf) >= 1.0
            st_, en_ = runs(over)
            if np.any(en_ - st_ >= HOLD):
                continue
            if W["WAT"][q, max(pre + off - wq, 0):pre + off].any():
                continue
            h_q = heard_tone(W["F"][q, ta:tb], W["V"][q, ta:tb])
            if (np.isfinite(h_q) != np.isfinite(h_ev)).any() or                     np.nanmax(np.abs(np.nan_to_num(h_q) - np.nan_to_num(h_ev)), initial=0.0) > tone_tol:
                continue
            found.append(q)
        if found:
            k = len(ev_pos)
            ev_pos.append(p)
            ctl += [dict(ev=k, row=int(q), off=float(off), i=int(T.loc[q, "i"])) for q in found]
    ev = E.iloc[ev_pos].reset_index(drop=True)
    ev["lib"] = T.loc[ev.row, "lib"].to_numpy().astype(int)
    C = pd.DataFrame(ctl, columns=["ev", "row", "off", "i"])
    ev["n_ctl"] = C.groupby("ev").size().reindex(range(len(ev)), fill_value=0).to_numpy()
    ev_win = {k: win[k][ev_pos] for k in keys}
    ctl_win = {k: recut(W[k], C.row.to_numpy(), C.off.to_numpy()) for k in keys}
    return ev, ev_win, C, ctl_win


def lick_rate(Lw, t_s, edges):
    """(n, T) tongue-contact rows on the time axis ``t_s`` -> (n, bins) lick onsets per second
    in the bins ``edges`` (s)."""
    on = onsets(Lw)
    width = np.diff(edges)
    if not len(on):
        return np.zeros((0, len(width)))
    return np.stack([np.histogram(t_s[np.flatnonzero(r)], bins=edges)[0] / width for r in on])


def rows_mean_by(M, groups, n):
    """NaN-aware mean of the rows of ``M`` that share each integer label ``0 .. n-1`` ->
    ``(n, T)`` (NaN for a label with no finite value). Averages each event's controls."""
    M = np.asarray(M, float)
    g = np.asarray(groups, int)
    S = np.zeros((n, M.shape[1]))
    N = np.zeros((n, M.shape[1]))
    ok = np.isfinite(M)
    np.add.at(S, g, np.where(ok, M, 0.0))
    np.add.at(N, g, ok)
    return np.divide(S, N, out=np.full_like(S, np.nan), where=N > 0)


def same_sound_by_trace(ev, ev_win, ctl, ctl_win, t_s, win_s=(-0.3, 0.3)):
    """The same-sound comparison per library trace and per event, read in one window around the
    crossing: licks per second and the mean brain cursor, at the crossing and at its same-sound
    moments (each event's controls are averaged first, so every event counts once).

    Returns ``(per_trace, per_event)``. ``per_event``: lib, i, lick_ev, lick_ctl, brain_ev,
    brain_ctl. ``per_trace``: the mean of those over each trace's events, plus n_ev."""
    k = (t_s >= win_s[0]) & (t_s < win_s[1])
    dur = k.sum() / _S.sr
    lk_e = onsets(ev_win["L"])[:, k].sum(1) / dur
    lk_c = rows_mean_by((onsets(ctl_win["L"])[:, k].sum(1) / dur)[:, None], ctl.ev, len(ev))[:, 0]
    b_e = np.nanmean(ev_win["B"][:, k].astype(float), 1)
    b_c = rows_mean_by(np.nanmean(ctl_win["B"][:, k].astype(float), 1)[:, None], ctl.ev, len(ev))[:, 0]
    pe = pd.DataFrame(dict(lib=ev.lib.to_numpy(), i=ev.i.to_numpy(), lick_ev=lk_e, lick_ctl=lk_c,
                           brain_ev=b_e, brain_ctl=b_c))
    pt = pe.groupby("lib").agg(n_ev=("lib", "size"), lick_ev=("lick_ev", "mean"),
                               lick_ctl=("lick_ctl", "mean"), brain_ev=("brain_ev", "mean"),
                               brain_ctl=("brain_ctl", "mean"))
    return pt.sort_values("n_ev", ascending=False), pe


# ------------------------------------------------------------------ Q7: noticing lost control
def window_measures(D, NEU, rows, windows_s, coupling_lag_s=0.4):
    """Per trial, inside each time window after onset (s): the brain cursor's mean and
    standard deviation, the population speed, licks per second, running speed, and -- where a
    played trace differs from the brain -- the correlation of the brain with the played trace
    at ``coupling_lag_s``. A trial contributes to a window only if it ran through all of it."""
    W, sr, pre = D.W, _S.sr, _S.pre
    T = D.T.loc[rows]
    ntr = ((T.e - T.s).to_numpy()).astype(int)
    lag = int(round(coupling_lag_s * sr))
    out = []
    for j, (r_, n) in enumerate(zip(rows, ntr)):
        for wi, (a, b) in enumerate(windows_s):
            fa, fb = int(a * sr), int(b * sr)
            if n < fb:
                continue
            Bw = W["B"][r_, pre + fa:pre + fb].astype(float)
            Ow = W["O"][r_, pre + fa:pre + fb].astype(float)
            Lw = W["L"][r_, pre + fa:pre + fb]
            rec = dict(row=r_, win=wi, b_mean=np.nanmean(Bw), b_sd=np.nanstd(Bw),
                       lick=onsets(Lw[None])[0].sum() / ((fb - fa) / sr),
                       run=float(np.nanmean(W["RUN"][r_, pre + fa:pre + fb])))
            Bl = W["B"][r_, pre + fa + lag:pre + fb + lag].astype(float)
            g = np.isfinite(Bl) & np.isfinite(Ow)
            rec["coupling"] = (np.corrcoef(Bl[g], Ow[g])[0, 1]
                               if g.sum() > 20 and Ow[g].std() > 1e-9 and Bl[g].std() > 1e-9
                               else np.nan)
            if NEU is not None:
                ba, bb_ = np.searchsorted(NEU.bax, a), np.searchsorted(NEU.bax, b)
                rec["speed"] = float(np.nanmean(NEU.SPD[r_, ba:bb_]))
            out.append(rec)
    M = pd.DataFrame(out)
    if len(M):
        M = M.merge(D.T[["type", "success", "i", "rel"]], left_on="row", right_index=True)
    return M


# ------------------------------------------------------------------ Q8: the next trial
def next_trial_table(D):
    """Every normal trial of an analysed session, labelled by what the PREVIOUS trial was.

    ``after`` is one of: "hit", "miss" (normal trials), "fake, water" / "fake, no water" (the
    library decided), "silent, brain met" / "silent, not met". Also the gap from the previous
    trial's end to this onset (s), this trial's outcome and its time to target (s, hits)."""
    T = D.T[D.T.use].sort_values(["i", "k"]).copy()
    T["prev_row"] = pd.Series(T.index, index=T.index, dtype=float).groupby(T.i).shift(1)
    out = []
    for r_ in T.index:
        t = T.loc[r_]
        if t.type != "normal" or not np.isfinite(t.prev_row):
            continue
        p = T.loc[int(t.prev_row)]
        if p.type == "normal":
            lab = "hit" if p.success else "miss"
        elif p.type == "fake":
            lab = "fake, water" if p.water else "fake, no water"
        else:
            lab = "silent, brain met" if p.brain_event else "silent, not met"
        out.append(dict(row=r_, i=t.i, rel=t.rel, stage=t.stage, after=lab,
                        prev_row=int(t.prev_row), success=bool(t.success),
                        t_target=float(t.rig_dur) if t.success else np.nan,
                        gap=(t.s - p.e) / _S.sr))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Q9: which axis on a catch trial
def axis_levels(D, t_from_s=0.0, t_to_s=3.0):
    """Per trial of a remapping session: the mean of the live cursor and of the other axis's
    simulated cursor over ``[t_from_s, t_to_s]`` after onset (only frames inside the trial),
    each in units of its own theta. On a new-axis trial the live cursor is the new axis and
    the simulation is the intuitive one; on an intuitive-axis trial the reverse. Returns
    ``new``, ``intuitive`` and ``new_minus_int``."""
    T = D.T[D.T.use & D.T.is_remap].copy()
    pre, sr = _S.pre, _S.sr
    fa, fb = int(t_from_s * sr), int(t_to_s * sr)
    live, sim = [], []
    for r_, n in zip(T.index, (T.e - T.s).astype(int)):
        stop = min(fb, n)
        if stop <= fa:
            live.append(np.nan); sim.append(np.nan); continue
        live.append(np.nanmean(D.W["B"][r_, pre + fa:pre + stop]))
        sim.append(np.nanmean(D.W["SIM"][r_, pre + fa:pre + stop]))
    T["live"], T["sim"] = live, sim
    new_live = (T.factor == D.F_NEW).to_numpy()
    T["new"] = np.where(new_live, T.live, T.sim)
    T["intuitive"] = np.where(new_live, T.sim, T.live)
    T["new_minus_int"] = T.new - T.intuitive
    T["remap_n"] = T.i.rank(method="dense").astype(int)
    return T


def solution_index(D, NR, t_from_s=0.5, t_to_s=3.0):
    """Where the population sits on the line from the intuitive solution (0) to the new one (1),
    in that session's own landmarks and the full k-PC space.

    Every trial is read over the SAME window after onset (``t_from_s`` to ``t_to_s``, bins inside
    the trial only), so no trial is read at its reward. Also returns each session's quiescence
    baseline on the same line, the reference a trial that stays at rest would sit at."""
    T = D.T[D.T.use & D.T.is_remap]
    b = _S.bin
    nbp = int(np.argmin(np.abs(NR.bax - 0.5 * b / _S.sr)))
    out = pd.Series(np.nan, index=T.index)
    base = {}
    for i in T.i.unique():
        a_, n_, bs = landmark(NR, i, "T_INT"), landmark(NR, i, "T_NEW"), landmark(NR, i, "BASE")
        u = n_ - a_
        base[int(i)] = float((bs - a_) @ u / (u @ u))
        rows = T.index[T.i == i]
        for r_ in rows:
            n_tr = (T.loc[r_, "e"] - T.loc[r_, "s"]) / _S.sr
            lo = nbp + int(round(t_from_s * _S.sr / b))
            hi = nbp + int(round(min(t_to_s, n_tr) * _S.sr / b))
            if hi <= lo:
                continue
            x = np.nanmean(NR.PROJ[r_, lo:hi], 0)
            out[r_] = float((x - a_) @ u / (u @ u))
    return out, pd.Series(base)



# ================================================================== Q10 / Q11
# Q10  What carries the tone's pull on the brain cursor (fig13)?
# Q11  Licking and the decoder axis: which way does it run?
#
# Most tests rest on one estimator: a lagged linear regression -- a temporal kernel -- of a
# response on rectified changes of the HEARD tone, fitted on fake trials. There the tone is a
# library trace the brain cannot influence, so the kernel is the tone's effect on the response,
# not a closed loop. Each trial is demeaned on its own (a per-trial intercept), trials are
# pooled, and intervals come from resampling sessions.

STILL_RUN = 0.2           # running below this (session-normalised speed) counts as still


def lag_matrix(x, lags):
    """Column k holds ``x[t - lags[k]]``, zero where that index falls outside ``x``: with a
    positive lag the response at t is read against the signal that many frames EARLIER."""
    x = np.asarray(x, float)
    n = len(x)
    out = np.zeros((n, len(lags)))
    for k, L in enumerate(lags):
        L = int(L)
        if abs(L) >= n:
            continue
        if L >= 0:
            out[L:, k] = x[:n - L]
        else:
            out[:n + L, k] = x[-L:]
    return out


def tent_basis(lags, step_fr=3):
    """Piecewise-linear (tent) basis over ``lags``: knots every ``step_fr`` frames, each row
    sums to 1. A kernel is fitted as ``basis @ w``, so it is smooth at the knot spacing.

    Needed because neighbouring lags of a smoothed tone (or of a lick train at ~7 Hz) are nearly
    collinear: fitted lag by lag, the kernel is noisy and depends on the ridge; on the basis it is
    stable for any ridge from 1e-6 to 1e-2 (checked on simulated responses)."""
    lags = np.asarray(lags, float)
    knots = np.arange(lags[0], lags[-1] + 1e-9, step_fr)
    return np.clip(1.0 - np.abs(lags[:, None] - knots[None, :]) / step_fr, 0.0, None)


def near_any(mask, half):
    """True wherever any True of ``mask`` lies within ``half`` frames, either side (last axis)."""
    from scipy.ndimage import maximum_filter1d
    m = np.asarray(mask, bool).astype(np.uint8)
    return maximum_filter1d(m, size=2 * int(half) + 1, axis=-1, mode="constant") > 0


def still_frames(D, half_s=1.0, run_thr=STILL_RUN):
    """(trials, T) True where the animal neither touched the spout nor ran (speed below
    ``run_thr``) at any time within ``half_s`` either side. NaN running counts as running."""
    h = int(round(half_s * _S.sr))
    lick = near_any(D.W["L"] > 0, h)
    run = near_any(~(np.nan_to_num(D.W["RUN"], nan=np.inf) < run_thr), h)
    return ~lick & ~run


def tone_change_features(ht, sigma_fr=3.0, kind="updown", levels=(-0.5, 0.0)):
    """Rectified changes of one heard-tone segment (units of theta; NaN = silence).

    The tone is smoothed first (Gaussian, ``sigma_fr`` frames): the library traces jitter from
    frame to frame, and without smoothing a rise/fall split would mostly measure that jitter.
    The change is ``v[t] = s[t] - s[t-1]``, 0 where either frame is silent.

    ``kind="updown"``  columns [rise, fall] = [max(v, 0), min(v, 0)] (the fall column <= 0)
    ``kind="levels"``  the rise column split by the smoothed tone level at that frame (bands
                       cut at ``levels``, lowest first), then the fall column"""
    s = smooth_nan(ht, sigma_fr)
    v = np.r_[0.0, np.diff(s)]
    v[~np.isfinite(v)] = 0.0
    up, dn = np.maximum(v, 0.0), np.minimum(v, 0.0)
    if kind == "updown":
        return np.c_[up, dn]
    edges = np.r_[-np.inf, np.asarray(levels, float), np.inf]
    lev = np.nan_to_num(s, nan=-np.inf)
    cols = [up * ((lev >= a) & (lev < b)) for a, b in zip(edges[:-1], edges[1:])]
    return np.c_[np.stack(cols, 1), dn]


def null_tone_maps(D, rows, n_null=3, seed=0):
    """For the null: ``n_null`` maps, each pairing every fake trial with a random other fake
    trial from ``rows`` that played a DIFFERENT library trace. Its tone stands in for the
    trial's own tone, so whatever every trace shares (e.g. how traces move after onset) is in
    the null as well."""
    rng = np.random.default_rng(seed)
    rows = np.asarray(rows)
    lib = D.T.loc[rows, "lib"].to_numpy()
    maps = []
    for _ in range(n_null):
        m = {}
        for r_, lb in zip(rows, lib):
            cand = rows[(rows != r_) & ((lib != lb) | (lb < 0))]
            if len(cand):
                m[int(r_)] = int(rng.choice(cand))
        maps.append(m)
    return maps


def tone_kernel_pieces(D, rows, resp, *, lags, basis, sigma_fr=3.0, t0_s=1.0, kind="updown",
                       levels=(-0.5, 0.0), keep=None, behaviour=False, tone_from=None,
                       unit="session"):
    """The pieces of one tone-kernel regression, one per fake trial.

    ``resp``       response windows aligned with ``D.W`` (e.g. ``D.W["B"]``), one row per trial
    ``basis``      (len(lags), n_basis) basis each feature's kernel is fitted on (``tent_basis``)
    ``keep``       optional bool windows: response frames allowed (e.g. ``still_frames(D)``)
    ``behaviour``  add the animal's own licking (lick onsets, lags -1 to +1.5 s) and running
                   (lags -0.5 to +0.5 s) as regressors, so the tone kernel is read with them
                   held fixed
    ``tone_from``  optional {row: other row}: that trial's tone stands in (the null)
    ``unit``       what the bootstrap resamples: "session" or "trial"

    Columns, in order: each feature's lagged copies on the basis (the kernel: the response at
    each lag to a unit change of the tone); then, per feature, the change accumulated since
    onset up to just before the longest lag (the tone's history, so that a response which
    outlasts the window -- the brain follows the tone's LEVEL -- is not forced into the kernel);
    then time since onset (tents every 3 s: whatever every fake trial does over its course);
    then, if asked, licking and running. The response is read from ``t0_s`` after onset to the
    trial's end; the tone features run from onset (silence before it carries no change). Each
    piece is demeaned within its trial. Returns a list of ``(unit, y, X)``."""
    T, W, pre, sr = D.T, D.W, _S.pre, _S.sr
    t0 = int(round(t0_s * sr))
    lmax = int(np.max(lags))
    tbasis = tent_basis(np.arange(_S.post + 1), int(3 * sr))
    lick_lags = np.arange(-int(1.0 * sr), int(1.5 * sr) + 1)
    lick_basis = tent_basis(lick_lags, 3)
    run_lags = np.arange(-int(0.5 * sr), int(0.5 * sr) + 1, 3)
    out = []
    for r_ in np.asarray(rows):
        t = T.loc[r_]
        n = int(t.e - t.s)
        src = tone_from.get(int(r_), None) if tone_from is not None else int(r_)
        if src is None:
            continue
        nn = min(n, int(T.loc[src, "e"] - T.loc[src, "s"]))
        if nn <= t0 + 15:
            continue
        ht = heard_tone(W["F"][src, pre:pre + nn], W["V"][src, pre:pre + nn])
        Fe = tone_change_features(ht, sigma_fr, kind, levels)
        hist = np.zeros((nn, Fe.shape[1]))
        if nn > lmax + 1:
            hist[lmax + 1:] = np.cumsum(Fe, 0)[:nn - lmax - 1]
        X = np.c_[np.concatenate([lag_matrix(Fe[:, c], lags) @ basis for c in range(Fe.shape[1])], 1),
                  hist, tbasis[:nn]]
        if behaviour:
            lk = onsets(W["L"][r_][None])[0].astype(float)
            rn = np.nan_to_num(W["RUN"][r_].astype(float))
            XL = (lag_matrix(lk, lick_lags) @ lick_basis)[pre:pre + nn]
            XR = lag_matrix(rn, run_lags)[pre:pre + nn]
            X = np.c_[X, XL, XR]
        y = np.asarray(resp[r_, pre:pre + nn], float)
        k = (np.arange(nn) >= t0) & np.isfinite(y)
        if keep is not None:
            k &= np.asarray(keep[r_, pre:pre + nn], bool)
        if k.sum() < 15:
            continue
        Xk, yk = X[k], y[k]
        out.append((int(t.i) if unit == "session" else int(r_), yk - yk.mean(), Xk - Xk.mean(0)))
    return out


def kernel_fit(piece_sets, n_boot=1000, ridge=1e-3, seed=0, per_unit=False):
    """Pooled ridge least squares for one or more piece sets (e.g. matched and null) that share
    ONE set of bootstrap draws over the resampling units, so a difference between sets gets a
    valid interval.

    Columns are standardised by their pooled standard deviation before the ridge (lambda =
    ``ridge`` x rows), so regressors on different scales are shrunk alike, and the
    coefficients are returned on the original scale. Returns {name: dict(beta, boot, units,
    n_rows[, per_unit])}; ``per_unit`` adds one fit per unit (noisy; for box plots)."""
    rng = np.random.default_rng(seed)
    acc = {}
    for nm, pcs in piece_sets.items():
        d = {}
        for g, y, X in pcs:
            a = d.setdefault(g, [0.0, 0.0, 0])
            a[0] = a[0] + X.T @ X
            a[1] = a[1] + X.T @ y
            a[2] += len(y)
        acc[nm] = d
    units = sorted(set.intersection(*[set(d) for d in acc.values()]))
    if not units:
        return {nm: None for nm in acc}
    cnt = np.stack([np.bincount(dr, minlength=len(units))
                    for dr in rng.integers(0, len(units), size=(n_boot, len(units)))])
    out = {}
    for nm, d in acc.items():
        A = np.stack([d[u][0] for u in units])
        b = np.stack([d[u][1] for u in units])
        nr = np.array([d[u][2] for u in units], float)
        sd = np.sqrt(np.maximum(np.diag(A.sum(0)) / nr.sum(), 1e-30))
        Sd = 1.0 / sd
        p = A.shape[1]

        def solve(AA, bb, n_rows):
            As = AA * Sd[:, None] * Sd[None, :]
            return Sd * np.linalg.solve(As + ridge * n_rows * np.eye(p), bb * Sd)
        res = dict(beta=solve(A.sum(0), b.sum(0), nr.sum()),
                   boot=np.stack([solve(np.tensordot(c, A, 1), c @ b, c @ nr) for c in cnt]),
                   units=np.array(units), n_rows=int(nr.sum()))
        if per_unit:
            res["per_unit"] = np.stack([solve(A[k], b[k], nr[k]) for k in range(len(units))])
        out[nm] = res
    return out


def kernels_from_basis(beta, n_feat, basis):
    """Basis weights -> kernels by lag: ``beta`` (..., p) with the ``n_feat`` feature blocks
    first (``n_basis`` columns each) -> (..., n_feat, n_lags)."""
    nb = basis.shape[1]
    w = np.asarray(beta)[..., :n_feat * nb]
    w = w.reshape(w.shape[:-1] + (n_feat, nb))
    return w @ basis.T


def step_response(K, signs):
    """Kernels by lag (..., n_feat, n_lags) -> the response to a 1-theta STEP of the tone.

    The regressors are the tone's frame-to-frame changes, so a step of the tone is a single
    impulse in them and the response to it IS the kernel. ``signs`` per feature: +1 for a rise
    column, -1 for the fall column (that column holds negative changes, so a 1-theta fall is an
    impulse of -1): the result is the signed change of the response after a 1-theta rise, and
    after a 1-theta fall. A value at a negative lag is structure the tone cannot have caused."""
    return np.asarray(K) * np.asarray(signs, float)[:, None]


def step_amp(S, lags_s, win_s=(0.5, 1.0)):
    """Mean of a step response over a window of lags (s): the size of the tone's effect."""
    k = (np.asarray(lags_s) >= win_s[0]) & (np.asarray(lags_s) <= win_s[1])
    return np.asarray(S)[..., k].mean(-1)


def tone_kernels(D, rows, resp, *, lags, kind="updown", levels=(-0.5, 0.0), keep=None,
                 behaviour=False, n_null=3, n_boot=1000, seed=0, unit="session", ridge=1e-3,
                 per_unit=False, t0_s=1.0, sigma_fr=3.0, basis_step=6):
    """Matched and null tone kernels for one response, with shared bootstrap draws. Each
    kernel is fitted on a tent basis with knots every ``basis_step`` frames (0.2 s: the tone is
    smoothed with sigma = 0.1 s, so finer knots are not pinned down by the data and the kernel
    alternates from knot to knot; at 0.2 s it is smooth and a simulated response is recovered
    without bias, while a stronger ridge would bias the fall column).

    Returns dict: ``S`` matched-minus-null step responses (n_feat, n_lags) -- the change of the
    response at each lag after a 1-theta rise (rows for rises) or a 1-theta fall (last row) --,
    ``boot`` their bootstrap draws, ``S_match`` / ``S_null`` separately, ``late`` the response
    beyond the longest lag (the history terms, signed like ``S``), ``n_feat``, ``units``,
    ``n_rows``, ``per_unit`` (matched-minus-null per unit, if asked)."""
    basis = tent_basis(lags, basis_step)
    kw = dict(lags=lags, basis=basis, sigma_fr=sigma_fr, t0_s=t0_s, kind=kind, levels=levels,
              keep=keep, behaviour=behaviour, unit=unit)
    pm = tone_kernel_pieces(D, rows, resp, **kw)
    pn = []
    for mp in null_tone_maps(D, rows, n_null, seed):
        pn += tone_kernel_pieces(D, rows, resp, tone_from=mp, **kw)
    fit = kernel_fit({"m": pm, "n": pn}, n_boot=n_boot, ridge=ridge, seed=seed,
                     per_unit=per_unit)
    if fit["m"] is None:
        return None
    n_feat = 2 if kind == "updown" else len(levels) + 2
    signs = np.r_[np.ones(n_feat - 1), -1.0]

    nb = basis.shape[1]

    def S(b):
        return step_response(kernels_from_basis(b, n_feat, basis), signs)

    def late(b):
        return np.asarray(b)[..., n_feat * nb:n_feat * nb + n_feat] * signs
    Sm, Sn = S(fit["m"]["beta"]), S(fit["n"]["beta"])
    out = dict(S=Sm - Sn, S_match=Sm, S_null=Sn, n_feat=n_feat, units=fit["m"]["units"],
               n_rows=fit["m"]["n_rows"], boot=S(fit["m"]["boot"]) - S(fit["n"]["boot"]),
               late=late(fit["m"]["beta"]) - late(fit["n"]["beta"]),
               late_boot=late(fit["m"]["boot"]) - late(fit["n"]["boot"]))
    if per_unit:
        out["per_unit"] = S(fit["m"]["per_unit"]) - S(fit["n"]["per_unit"])
    return out


def tone_step_events(D, rows, sign=1, sigma_fr=3.0, min_step=0.3, within_s=0.3,
                     refractory_s=1.5, t0_s=1.0, post_s=1.5, stop_at_fire=False, source="tone"):
    """Clear steps of the heard tone: the smoothed tone climbs (``sign`` = +1) or drops
    (``sign`` = -1) by at least ``min_step`` theta within ``within_s``, with no such step in the
    ``refractory_s`` before, at least ``t0_s`` after onset and ``post_s`` before the trial ends
    (with ``stop_at_fire``: before the reward epoch starts, so a hit's own reward never enters).

    ``source="cursor"`` reads the brain cursor as the tone it commands instead (``theta_to_hz``,
    saturation included, back in theta), whether or not the speaker played it: on a normal
    trial that is the heard tone, on a silent trial the same signal unheard.

    ``off`` is the first frame of the step (from onset), ``amp`` its size (positive either way),
    ``level`` the tone it reaches. Labelled by what the body did: "still" (no tongue contact and
    running below STILL_RUN from 1 s before to ``post_s`` after), "licks" (a lick onset in the
    ``post_s`` after, none in the second before), "running" (still in the second before,
    running after), else "other"."""
    if source not in ("tone", "cursor"):
        raise ValueError(f"source must be 'tone' or 'cursor', not {source!r}")
    T, W, pre, sr = D.T, D.W, _S.pre, _S.sr
    sign = 1 if sign > 0 else -1
    w, rf, t0, pp = (int(round(x * sr)) for x in (within_s, refractory_s, t0_s, post_s))
    out = []
    for r_ in np.asarray(rows):
        n = int(T.loc[r_, "e"] - T.loc[r_, "s"])
        if stop_at_fire and np.isfinite(T.loc[r_, "rig_fire"]):
            n = min(n, int(T.loc[r_, "rig_fire"] - T.loc[r_, "s"]))
        if n <= w + 1:
            continue
        if source == "tone":
            ht = heard_tone(W["F"][r_, pre:pre + n], W["V"][r_, pre:pre + n])
        else:
            ht = hz_to_theta(theta_to_hz(W["B"][r_, pre:pre + n]))
        s = smooth_nan(ht, sigma_fr)
        climb = np.full(n, -np.inf)
        climb[:n - w] = np.nan_to_num(sign * (s[w:] - s[:n - w]), nan=-np.inf)
        lk = onsets(W["L"][r_][None])[0]
        run = np.nan_to_num(W["RUN"][r_], nan=np.inf) >= STILL_RUN
        last = -10 ** 9
        for c in np.flatnonzero(climb >= min_step):
            fresh = c - last >= rf
            last = c
            if not fresh or c < t0 or c + pp > n:
                continue
            a = pre + c
            lk_b, lk_a = lk[a - int(sr):a].any(), lk[a:a + pp].any()
            cont_b, cont_a = W["L"][r_, a - int(sr):a].any(), W["L"][r_, a:a + pp].any()
            run_b, run_a = run[a - int(sr):a].any(), run[a:a + pp].any()
            if not (cont_b or cont_a or run_b or run_a):
                grp = "still"
            elif lk_a and not lk_b:
                grp = "licks"
            elif not (run_b or cont_b) and run_a:
                grp = "running"
            else:
                grp = "other"
            seg = s[c:c + w + 1]
            ext = np.nanmax(seg) if sign > 0 else np.nanmin(seg)
            out.append(dict(row=int(r_), i=int(T.loc[r_, "i"]), off=int(c),
                            amp=float(sign * (ext - s[c])), level=float(ext), group=grp))
    return pd.DataFrame(out, columns=["row", "i", "off", "amp", "level", "group"])


def tone_rise_events(D, rows, sigma_fr=3.0, min_rise=0.3, within_s=0.3, refractory_s=1.5,
                     t0_s=1.0, post_s=1.5):
    """Clear rises of the heard tone on fake trials (``tone_step_events`` with ``sign`` = +1):
    the single examples of Q10.A and the events of the plain rise-locked averages."""
    return tone_step_events(D, rows, 1, sigma_fr, min_rise, within_s, refractory_s, t0_s, post_s)


# ------------------------------------------------------------------ Q10 C, Q11 E: both axes
def attach_axis_readouts(D, sim_cache, wrapup_dir=None):
    """Both decoder axes read THE SAME WAY on every remapping session: notebook 02's ridge
    readout ``Mhat`` of each factor (fitted inside the block where that factor was live; held
    out on the washout r(M) = 0.92-0.96), z-scored over the session's frames.

    Reading both axes through one estimator matters: the logged cursor is exact on the live
    axis while the simulation is only approximate on the other, so a logged-live vs
    simulated-other comparison would make whichever axis is live look better coupled to
    anything. Adds windows ``D.W["MINT"]`` / ``D.W["MNEW"]`` (NaN outside remapping sessions)
    and ``D.AXF[i]`` = dict(int, new, block) per session at frame level, where ``block`` is the
    remapping block (0 intuitive, 1 rotated, 2 washout) of the trial before each frame when the
    next trial belongs to the same block (NaN across a changeover)."""
    T = D.T
    D.W["MINT"] = np.full_like(D.W["B"], np.nan)
    D.W["MNEW"] = np.full_like(D.W["B"], np.nan)
    D.AXF = {}
    rm = sorted(T[T.use & T.is_remap].i.unique())
    if not rm:
        return D
    sys.path.insert(0, str(Path(wrapup_dir) if wrapup_dir else _S.repo / "wrapup_notebooks"))
    import _bmi
    _bmi.init(_S.repo, _S.data_root, [D.mouse], rep="theta", sim_cache=sim_cache,
              day0_override={D.mouse: _S.day0[D.mouse]})
    f_int = float(T[T.use & T.is_remap & (T.block == 0)].factor.mode().iloc[0])
    f_new = float(T[T.use & T.is_remap & (T.block == 1)].factor.mode().iloc[0])
    for i in rm:
        sim = _bmi.simulate_other_axis(D.mouse, int(i))
        pres = [float(v) for v in sim.present]
        ins = np.isfinite(sim.fac)
        z = {}
        for nm, f in [("int", f_int), ("new", f_new)]:
            m = sim.Mhat[pres.index(f)].astype(float)
            z[nm] = (m - np.nanmean(m[ins])) / np.nanstd(m[ins])
        g = T[T.i == i].sort_values("s")
        s_, b_ = g.s.to_numpy(), g.block.to_numpy()
        nf = len(z["int"])
        k = np.searchsorted(s_, np.arange(nf), side="right") - 1
        blk = np.full(nf, np.nan)
        ok = (k >= 0) & (k + 1 < len(s_))
        kk = k[ok]
        same = b_[kk] == b_[kk + 1]
        blk[np.flatnonzero(ok)[same]] = b_[kk][same]
        D.AXF[int(i)] = dict(int=z["int"].astype(np.float32), new=z["new"].astype(np.float32),
                             block=blk)
        rows = np.flatnonzero((T.i == i).to_numpy())
        D.W["MINT"][rows] = aligned(z["int"], T.s.to_numpy()[rows], _S.pre, _S.post)
        D.W["MNEW"][rows] = aligned(z["new"], T.s.to_numpy()[rows], _S.pre, _S.post)
    D.F_INT, D.F_NEW = f_int, f_new
    return D


def hit_axis_change(D, pre_s=1.0, end_s=0.5):
    """Normal hits of the remapping sessions: the change of each axis readout from the second
    before onset to the ``end_s`` before the rig fired (z units). The positive control for the
    axis comparison: hits are selected for crossing on the live axis, so this shows what a
    response that follows the decoder looks like in the same readouts."""
    T, W, pre, sr = D.T, D.W, _S.pre, _S.sr
    g = T[T.use & T.is_remap & (T.type == "normal") & T.success]
    out = []
    a0, e0 = int(pre_s * sr), int(end_s * sr)
    for r_, t in g.iterrows():
        f = int(t.rig_fire - t.s)
        if f < e0:
            continue
        rec = dict(row=r_, i=int(t.i), block=int(t.block))
        for nm, k in [("int", "MINT"), ("new", "MNEW")]:
            rec[nm] = float(np.nanmean(W[k][r_, pre + f - e0:pre + f])
                            - np.nanmean(W[k][r_, pre - a0:pre]))
        out.append(rec)
    return pd.DataFrame(out)


def plane_angle(x_int, y_new):
    """Direction of a response in the plane of the two axes, degrees: 0 = purely along the
    intuitive axis, 90 = purely along the new axis."""
    return np.degrees(np.arctan2(y_new, x_int))


# ------------------------------------------------------------------ Q10 D: before closed loop
def axis_readout_across_sessions(D, factor, tau=4.0, lam=0.1, cs_min=0.05, tag="v1",
                                 fit_on="stable"):
    """One fixed linear readout of decoder axis ``factor`` for EVERY session of the animal,
    including the sessions before it ever had closed-loop control (baseline mode: no decoder
    ran and ``cursor_brain`` is NaN), so the tone's effect on that axis can be measured before
    any learning.

    Target: the rig's own linear readout ``M = cursor_brain_raw / decoder_angles**2`` on frames
    where ``factor`` was live (``|decoder_angles| > cs_min``). Population: spks, per-neuron
    z-score over the session, causal exponential filter (``tau`` frames) -- the
    cursor-reconstruction recipe. One ridge fit (lambda = ``lam`` x frames) pools every analysed
    non-remapping session where ``factor`` was the cursor (the packet's neurons are the same
    tracked cells on every day). Each of those sessions is read with the fit that LEAVES IT OUT;
    every other session with the full fit. The readout is z-scored per session.

    Built this way, rather than from the packet's weights, because 0322R's analysed decoder is
    not in the packet (its weights are a decoder used only before 2023-05-03).

    ``fit_on="remap"`` fits on the REMAPPING sessions instead (frames where ``factor`` was live,
    i.e. its own block): the only way to read the new axis (live only in the rotated block) on
    every other session, day 0 included. Each remapping session is then read with the fit that
    leaves it out.

    Returns ``(windows, val)``: windows aligned with ``D.T`` and a table of the held-out r
    between the readout and the rig's M on each fitted session. Cached."""
    from scipy.signal import lfilter
    if fit_on not in ("stable", "remap"):
        raise ValueError(f"fit_on must be 'stable' or 'remap', not {fit_on!r}")
    ftag = "" if fit_on == "stable" else "_remapfit"
    fp = _S.cache / f"axread_{D.mouse}_{tag}_f{factor:g}_tau{tau:g}_lam{lam:g}{ftag}.npz"
    if fp.exists() and not _S.recompute:
        z = np.load(fp, allow_pickle=True)
        return z["W"], unpack(z["val"])
    na, r, days = _S.na, _S.R[D.mouse], _S.DAYS[D.mouse]
    T = D.T
    sess_all = sorted(T.i.unique())
    phase = T.is_remap if fit_on == "remap" else ~T.is_remap
    fit_sess = sorted(T[T.use & phase & (T.factor == factor)].i.unique())
    if not fit_sess:
        raise ValueError(f"{D.mouse}: no {fit_on} session where factor {factor:g} was the cursor")
    a = float(np.exp(-1.0 / tau))

    def popn(i):
        X = na.load_neural(r, days[int(i)]).astype(np.float32)
        X -= X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        sd[sd == 0] = 1
        X /= sd
        return lfilter(np.array([1.0 - a], np.float32), np.array([1.0, -a], np.float32), X,
                       axis=1)

    def target(F):
        good = (np.isfinite(F.Braw) & np.isfinite(F.CS) & (np.abs(F.CS) > cs_min) & F.in_exp
                & (np.round(np.nan_to_num(F.fac)) == factor))
        return good, F.Braw[good] / F.CS[good] ** 2
    G, h, nr = {}, {}, {}
    for i in fit_sess:
        F = frames(D.mouse, i)
        X = popn(i)[:, :F.nf]
        good, y = target(F)
        Xg = X[:, good].astype(np.float64)
        Xc = Xg - Xg.mean(1)[:, None]
        G[i], h[i], nr[i] = Xc @ Xc.T, Xc @ (y - y.mean()), int(good.sum())
    p = next(iter(G.values())).shape[0]

    def beta(excl=None):
        ss = [i for i in fit_sess if i != excl]
        return np.linalg.solve(sum(G[i] for i in ss) + lam * sum(nr[i] for i in ss) * np.eye(p),
                               sum(h[i] for i in ss))
    b_all = beta()
    Wout = np.full(D.W["B"].shape, np.nan, np.float32)
    val = []
    for i in sess_all:
        X = popn(i)
        bb = beta(i) if i in fit_sess else b_all
        rd = bb @ X.astype(np.float64)
        if i in fit_sess:
            F = frames(D.mouse, i)
            good, y = target(F)
            val.append(dict(i=int(i), r=float(np.corrcoef(rd[:F.nf][good], y)[0, 1]),
                            n=int(good.sum())))
        rz = (rd - np.nanmean(rd)) / np.nanstd(rd)
        rows = np.flatnonzero((T.i == i).to_numpy())
        Wout[rows] = aligned(rz, T.s.to_numpy()[rows], _S.pre, _S.post)
    val = pd.DataFrame(val)
    np.savez(fp, W=Wout, val=np.array(pack(val), dtype=object))
    return Wout, val


# ------------------------------------------------------------------ Q11: licking and the axis
def bout_starts_between_trials(D, quiet_s=1.0, water_quiet_s=5.0, half_s=2.0, epochs=BETWEEN,
                               sessions=None):
    """The frames of the lick-bout starts that ``lick_bouts_between_trials`` uses (identical
    rules), for reading other signals around them. Returns a DataFrame (i, frame)."""
    h, q, wq = int(half_s * _S.sr), int(quiet_s * _S.sr), int(water_quiet_s * _S.sr)
    out = []
    for i in (sorted(D.T[D.T.use].i.unique()) if sessions is None else sessions):
        F = frames(D.mouse, i)
        elig = (np.isin(F.epoch, epochs) & F.in_exp & np.isfinite(F.B)
                & (np.nan_to_num(F.vol) < 0.5))
        okw = np.convolve(elig.astype(int), np.ones(2 * h + 1, int), "same") == 2 * h + 1
        wat = np.convolve(F.water.astype(int), np.ones(wq, int), "full")[:F.nf] > 0
        valid = okw & ~wat
        lon = F.lick_on
        prev_gap = np.r_[np.inf, np.diff(lon)]
        b = lon[(prev_gap >= q) & valid[np.clip(lon, 0, F.nf - 1)]]
        out += [dict(i=int(i), frame=int(f)) for f in b]
    return pd.DataFrame(out, columns=["i", "frame"])


def boot_diff_curve(A, ga, B, gb, n_boot=1000, seed=0, ci=95):
    """Column-wise pooled mean of the rows of ``A`` minus that of ``B``, with an interval from
    resampling sessions (the union of both group labels) jointly."""
    rng = np.random.default_rng(seed)
    A, B = np.asarray(A, float), np.asarray(B, float)
    ga, gb = np.asarray(ga), np.asarray(gb)
    ug = np.unique(np.r_[ga, gb])

    def parts(M, g):
        S = np.stack([np.nansum(M[g == u], 0) if (g == u).any() else np.zeros(M.shape[1])
                      for u in ug])
        C = np.stack([np.sum(np.isfinite(M[g == u]), 0) for u in ug])
        return S, C
    Sa, Ca = parts(A, ga)
    Sb, Cb = parts(B, gb)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = Sa.sum(0) / Ca.sum(0) - Sb.sum(0) / Cb.sum(0)
        bs = []
        for _ in range(n_boot):
            k = rng.integers(0, len(ug), len(ug))
            bs.append(Sa[k].sum(0) / Ca[k].sum(0) - Sb[k].sum(0) / Cb[k].sum(0))
        lo, hi = np.nanpercentile(bs, [(100 - ci) / 2, 100 - (100 - ci) / 2], axis=0)
    return mu, lo, hi


def onset_before_peak(t, mu, lo, peak_win=(-0.5, 0.5)):
    """Where a significant rise begins: the peak of ``mu`` inside ``peak_win``, then back in
    time while the interval's lower bound ``lo`` stays above zero. Returns the first time of
    that run, or NaN if the peak itself is not above zero."""
    t, mu, lo = np.asarray(t), np.asarray(mu), np.asarray(lo)
    k = np.flatnonzero((t >= peak_win[0]) & (t <= peak_win[1]))
    pk = int(k[np.nanargmax(mu[k])])
    if not lo[pk] > 0:
        return np.nan
    j = pk
    while j - 1 >= 0 and lo[j - 1] > 0:
        j -= 1
    return float(t[j])


def bout_rise_times(Bw, t_s, base_win=(-2.0, -1.25), peak_win=(-0.5, 0.5), min_rise=0.3,
                    frac=0.3):
    """Per lick bout, when its cursor rise began relative to the first lick (s).

    Baseline = mean over ``base_win``; peak = the maximum in ``peak_win``; a bout whose peak is
    less than ``min_rise`` theta above baseline has no clear rise (NaN). The rise time is the
    last frame before the peak at which the cursor was still at or below baseline + ``frac``
    of the rise. On a noisy trace a fractional crossing errs LATE, so an early time is
    conservative. Returns (times, rise heights)."""
    t = np.asarray(t_s)
    kb = (t >= base_win[0]) & (t <= base_win[1])
    kp = np.flatnonzero((t >= peak_win[0]) & (t <= peak_win[1]))
    out, pk_h = [], []
    for row in np.asarray(Bw, float):
        b0 = np.nanmean(row[kb])
        if not np.isfinite(b0) or not np.isfinite(row[kp]).any():
            out.append(np.nan)
            pk_h.append(np.nan)
            continue
        p = int(kp[np.nanargmax(row[kp])])
        rise = row[p] - b0
        pk_h.append(rise)
        if rise < min_rise:
            out.append(np.nan)
            continue
        below = np.flatnonzero(row[:p] <= b0 + frac * rise)
        out.append(float(t[below[-1]]) if below.size else np.nan)
    return np.array(out), np.array(pk_h)


def licking_with_and_without_water(D, low_brain=0.3, after_s=3.0, water_quiet_s=5.0,
                                   rate_half_s=0.3, tag="v1", epochs=TIMED):
    """The brain cursor against how fast the animal is licking, with and without water in its
    mouth. Every frame is a between-trial frame with the speaker off.

    ``no water``                 no valve opening in the ``water_quiet_s`` before
    ``after water (fake)``       from the end of the reward epoch of a fake trial on which the
                                 LIBRARY earned water to ``after_s`` later, only when the brain
                                 cursor was low (mean < ``low_brain`` theta) in the second
                                 before that reward: the brain neither earned it nor was high
    ``after water (normal hit)`` the same after normal hits (the brain WAS high before)

    Lick count = lick onsets within ``rate_half_s`` either side. Only frames in ``epochs`` (by
    default the timer-ended ones, ``TIMED``: in waitForBaseline the cursor is above zero by the
    rig's own rule). Returns one row per session x condition x lick count (0, 1, 2, 3, >= 4):
    the mean cursor (theta) and the frames. Cached."""
    etag = "_e" + "".join(str(int(e)) for e in epochs)
    fp = _S.cache / (f"lickwater_{D.mouse}_{tag}_lb{low_brain:g}_a{after_s:g}"
                     f"_w{water_quiet_s:g}_r{rate_half_s:g}{etag}.npz")
    if fp.exists() and not _S.recompute:
        return unpack(np.load(fp, allow_pickle=True)["R"])
    sr = _S.sr
    rh, aft, wq = int(round(rate_half_s * sr)), int(round(after_s * sr)), int(water_quiet_s * sr)
    T = D.T
    out = []
    for i in sorted(T[T.use].i.unique()):
        F = frames(D.mouse, i)
        Bt = F.B / F.thr
        elig = (np.isin(F.epoch, epochs) & F.in_exp & np.isfinite(Bt)
                & (np.nan_to_num(F.vol) < 0.5))
        on = np.zeros(F.nf)
        on[F.lick_on] = 1
        cnt = np.convolve(on, np.ones(2 * rh + 1), "same").round().astype(int)
        wat = np.convolve(F.water.astype(int), np.ones(wq, int), "full")[:F.nf] > 0
        cond = np.full(F.nf, "", object)
        cond[elig & ~wat] = "no water"
        g = T[(T.i == i) & T.success & T.water & np.isfinite(T.rig_end)]
        for t in g.itertuples():
            rf, re_ = int(t.rig_fire), int(t.rig_end)
            if t.type == "fake":
                if not np.nanmean(Bt[max(rf - int(sr), 0):rf]) < low_brain:
                    continue
                lab = "after water (fake)"
            elif t.type == "normal":
                lab = "after water (normal hit)"
            else:
                continue
            k = np.arange(re_, min(re_ + aft, F.nf))
            cond[k[elig[k]]] = lab
        for c in ["no water", "after water (fake)", "after water (normal hit)"]:
            for nlk in range(5):
                k = (cond == c) & ((cnt >= 4) if nlk == 4 else (cnt == nlk))
                if k.sum():
                    out.append(dict(i=int(i), cond=c, licks=nlk, b=float(np.mean(Bt[k])),
                                    n=int(k.sum())))
    R = pd.DataFrame(out)
    np.savez(fp, R=np.array(pack(R), dtype=object))
    return R


def lick_kernel_pieces(D, lags, quiet_s=1.0, water_quiet_s=5.0, min_bout_s=1.0, n_long=12,
                       pre_s=1.5, post_s=3.0, basis_step=3, epochs=TIMED, resp=None, rows=None,
                       sessions=None, min_rows=300):
    """Between trials (speaker off, no water in the ``water_quiet_s`` before, frames in
    ``epochs`` -- by default the timer-ended ones, ``TIMED``): the brain cursor regressed on the
    lick train split in two -- an impulse at the START of every bout (first lick after
    >= ``quiet_s`` without one) and an impulse at EVERY lick (the first included) -- each with
    its own kernel over ``lags`` (on a tent basis, knots every ``basis_step`` frames: licks come
    at ~7 Hz, so single lags are collinear), plus running (lags -0.5 to +0.5 s) as a nuisance.

    If licking itself moves the axis (or the axis carries each lick's command), every lick
    adds the same kernel and the bout-start kernel is ~0. If the axis rises once per bout
    (anticipation, or a push the animal makes), the bout-start kernel carries it and the
    every-lick kernel is ~0. The two are separable because bouts differ in length. The lick
    train is read over the whole session; only the response frames are restricted.

    ``resp``  optional callable(i, F) -> per-frame response (default: the brain cursor in theta)
    ``rows``  optional callable(i, F) -> bool, more response frames to drop (False = drop)

    Also returns the ``n_long`` longest bouts (lick gaps < 0.5 s, at least ``min_bout_s``)
    whose window lies in the same frames, as single examples. Returns ``(pieces, examples)``;
    pieces are one per session (y, X demeaned), examples a dict of windows B, L, dur, i."""
    sr = _S.sr
    q, wq = int(quiet_s * sr), int(water_quiet_s * sr)
    run_lags = np.arange(-int(0.5 * sr), int(0.5 * sr) + 1, 3)
    basis = tent_basis(lags, basis_step)
    pa, pb = int(pre_s * sr), int(post_s * sr)
    pieces, ex = [], []
    for i in (sorted(D.T[D.T.use].i.unique()) if sessions is None else sessions):
        F = frames(D.mouse, i)
        Bt = F.B / F.thr
        yf = Bt if resp is None else resp(i, F)
        wat = np.convolve(F.water.astype(int), np.ones(wq, int), "full")[:F.nf] > 0
        elig = (np.isin(F.epoch, epochs) & F.in_exp & np.isfinite(Bt) & np.isfinite(yf)
                & (np.nan_to_num(F.vol) < 0.5) & ~wat)
        if rows is not None:
            elig &= rows(i, F)
        lon = F.lick_on
        if len(lon) < 3 or elig.sum() < min_rows:
            continue
        gap = np.r_[np.inf, np.diff(lon)]
        every = np.zeros(F.nf)
        every[lon] = 1
        start = np.zeros(F.nf)
        start[lon[gap >= q]] = 1
        X = np.c_[lag_matrix(start, lags) @ basis, lag_matrix(every, lags) @ basis,
                  lag_matrix(np.nan_to_num(F.run.astype(float)), run_lags)]
        y = yf[elig]
        Xe = X[elig]
        pieces.append((int(i), y - y.mean(), Xe - Xe.mean(0)))
        brk = np.flatnonzero(np.diff(lon) > 0.5 * sr)
        bs, be = np.r_[lon[0], lon[brk + 1]], np.r_[lon[brk], lon[-1]]
        pg = np.r_[np.inf, bs[1:] - be[:-1]]
        for s, e, g_ in zip(bs, be, pg):
            if g_ < q or (e - s) < min_bout_s * sr or s - pa < 0 or s + pb >= F.nf:
                continue
            if elig[s - pa:min(e + int(0.5 * sr), s + pb)].all():
                ex.append(dict(i=int(i), s=int(s), dur=(e - s) / sr,
                               B=Bt[s - pa:s + pb].astype(np.float32),
                               L=F.lick[s - pa:s + pb].astype(np.int8)))
    ex = sorted(ex, key=lambda d: -d["dur"])[:n_long]
    exd = dict(B=np.array([d["B"] for d in ex]) if ex else np.zeros((0, pa + pb)),
               L=np.array([d["L"] for d in ex]) if ex else np.zeros((0, pa + pb)),
               dur=np.array([d["dur"] for d in ex]), i=np.array([d["i"] for d in ex]))
    return pieces, exd


def lick_kernels(D, lags, n_boot=1000, seed=0, ridge=1e-3, basis_step=3, **kw):
    """Fit ``lick_kernel_pieces``: returns dict ``K`` (2, n_lags) -- row 0 the bout-start
    kernel, row 1 the every-lick kernel, in response units per lick --, ``boot`` (draws over
    sessions), ``units``, ``n_rows`` and the long-bout examples ``ex``. None if no session
    qualifies."""
    pieces, ex = lick_kernel_pieces(D, lags, basis_step=basis_step, **kw)
    if not pieces:
        return None
    basis = tent_basis(lags, basis_step)
    fit = kernel_fit({"m": pieces}, n_boot=n_boot, ridge=ridge, seed=seed)["m"]
    return dict(K=kernels_from_basis(fit["beta"], 2, basis),
                boot=kernels_from_basis(fit["boot"], 2, basis), units=fit["units"],
                n_rows=fit["n_rows"], ex=ex)


def axis_frames(D, i, F, which):
    """Frame-level readout of one axis (``"int"`` / ``"new"``) or the block label
    (``"block"``) of a remapping session, padded or cut to the session's frame count."""
    out = np.full(F.nf, np.nan)
    a = D.AXF[int(i)][which]
    n = min(len(a), F.nf)
    out[:n] = a[:n]
    return out


def bout_axis_changes(D, bouts, base_s=(-2.0, -1.25), resp_s=(-0.25, 0.5)):
    """Remapping sessions: the change of each axis readout around every between-trial lick-bout
    start (mean over ``resp_s`` minus mean over ``base_s``, z units), with the block the bout
    happened in (``D.AXF``, from ``attach_axis_readouts``)."""
    sr = _S.sr
    out = []
    for b in bouts.itertuples():
        ax = D.AXF.get(int(b.i)) if hasattr(D, "AXF") else None
        if ax is None:
            continue
        f = int(b.frame)
        blk = ax["block"][f] if f < len(ax["block"]) else np.nan
        if not np.isfinite(blk):
            continue
        rec = dict(i=int(b.i), frame=f, block=int(blk))
        for nm in ("int", "new"):
            x = ax[nm].astype(float)
            a0, a1 = f + int(base_s[0] * sr), f + int(base_s[1] * sr)
            r0, r1 = f + int(resp_s[0] * sr), f + int(resp_s[1] * sr)
            rec[nm] = (float(np.nanmean(x[r0:r1]) - np.nanmean(x[a0:a1]))
                       if a0 >= 0 and r1 <= len(x) else np.nan)
        out.append(rec)
    return pd.DataFrame(out, columns=["i", "frame", "block", "int", "new"])


def boot_plane(df, cols=("int", "new"), group="i", n_boot=1000, seed=0):
    """Pooled means of two columns (a response on the intuitive and on the new axis) with JOINT
    bootstrap draws over sessions, so the direction of the pair (``plane_angle``) gets an
    interval. Returns ``(mean (2,), draws (n_boot, 2), per-session means DataFrame)``."""
    rng = np.random.default_rng(seed)
    g = df.groupby(group)[list(cols)]
    S, N = g.sum(), g.count()
    ug = S.index.to_numpy()
    s_, n_ = S.to_numpy(float), N.to_numpy(float)
    mu = s_.sum(0) / n_.sum(0)
    k = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    draws = s_[k].sum(1) / n_[k].sum(1)
    return mu, draws, g.mean()


def lick_curve(R, cond, n_boot=1000, seed=0):
    """From ``licking_with_and_without_water``: the frame-weighted mean cursor at each lick
    count for one condition, with a 95 % interval from resampling sessions. Returns a
    DataFrame (licks, b, lo, hi, n_frames, n_sessions)."""
    rng = np.random.default_rng(seed)
    g = R[R.cond == cond]
    out = []
    for nlk, gg in g.groupby("licks"):
        bn, n = (gg.b * gg.n).to_numpy(), gg.n.to_numpy(float)
        k = rng.integers(0, len(gg), size=(n_boot, len(gg)))
        bs = bn[k].sum(1) / n[k].sum(1)
        out.append(dict(licks=int(nlk), b=bn.sum() / n.sum(), lo=np.percentile(bs, 2.5),
                        hi=np.percentile(bs, 97.5), n_frames=int(n.sum()), n_sessions=len(gg)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ plain averages (no model)
def event_windows(D, ev, resp, win_s=(-1.0, 2.0), base_s=(-0.5, 0.0), stop_at_fire=False):
    """Plain event-locked windows, no model: ``resp`` (windows aligned with ``D.W``) and the
    heard tone around each event of ``ev`` (columns ``row`` and ``off``, the frame from onset),
    each minus its own mean over ``base_s``. Frames after the trial's end -- or, with
    ``stop_at_fire``, from the start of its reward epoch on -- are NaN.

    Returns dict(t, R, H, i, row): R the response, H the heard tone (theta), i the session."""
    T, W, pre, sr = D.T, D.W, _S.pre, _S.sr
    k = np.arange(int(round(win_s[0] * sr)), int(round(win_s[1] * sr)) + 1)
    t = k / sr
    kb = (t >= base_s[0]) & (t < base_s[1])
    rows = np.asarray(ev["row"], int)
    off = np.asarray(ev["off"], int)
    R = np.full((len(rows), len(k)), np.nan)
    H = np.full((len(rows), len(k)), np.nan)
    width = W["B"].shape[1]
    for j, (r_, o) in enumerate(zip(rows, off)):
        n = int(T.loc[r_, "e"] - T.loc[r_, "s"])
        if stop_at_fire and np.isfinite(T.loc[r_, "rig_fire"]):
            n = min(n, int(T.loc[r_, "rig_fire"] - T.loc[r_, "s"]))
        idx = pre + o + k
        ok = (idx >= 0) & (idx < pre + n) & (idx < width)
        R[j, ok] = resp[r_, idx[ok]]
        H[j, ok] = heard_tone(W["F"][r_, idx[ok]], W["V"][r_, idx[ok]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        R -= np.nanmean(R[:, kb], 1, keepdims=True)
        H -= np.nanmean(H[:, kb], 1, keepdims=True)
    return dict(t=t, R=R, H=H, i=T.loc[rows, "i"].to_numpy(int) if len(rows) else np.zeros(0, int),
                row=rows)


def null_event_windows(D, ev, pool, resp, n_null=3, seed=0, post_s=1.5, **kw):
    """The null for ``event_windows``: the same frames (same offset from onset) on up to
    ``n_null`` other trials from ``pool`` of the SAME session that played a DIFFERENT library
    trace and last at least ``post_s`` past that offset -- what any fake trial does at that
    moment, without this event's tone. Same output as ``event_windows``."""
    rng = np.random.default_rng(seed)
    T, sr = D.T, _S.sr
    pool = np.asarray(pool, int)
    p_i = T.loc[pool, "i"].to_numpy()
    p_lib = T.loc[pool, "lib"].to_numpy()
    p_n = (T.loc[pool, "e"] - T.loc[pool, "s"]).to_numpy()
    pp = int(round(post_s * sr))
    rec = []
    for r_, o in zip(np.asarray(ev["row"], int), np.asarray(ev["off"], int)):
        i_, lb = T.loc[r_, "i"], T.loc[r_, "lib"]
        cand = pool[(p_i == i_) & (pool != r_) & ((p_lib != lb) | (lb < 0)) & (p_n >= o + pp)]
        if not len(cand):
            continue
        for q in rng.choice(cand, min(n_null, len(cand)), replace=False):
            rec.append(dict(row=int(q), off=int(o)))
    return event_windows(D, pd.DataFrame(rec, columns=["row", "off"]), resp, **kw)


def onset_axis_windows(D, RI, RN, rows, win_s=(-1.0, 2.0), base_s=(-1.0, 0.0),
                       early_s=(0.2, 0.4), end_s=0.5):
    """Trial-onset-locked windows of two axis readouts (``RI`` intuitive, ``RN`` new; windows
    aligned with ``D.T``), each minus its own mean over ``base_s`` before onset; NaN from the
    start of the reward epoch on (rewarded trials) and after the trial's end.

    Returns ``(t, I, N, table)``; the table has, per trial, the early change on each axis (mean
    over ``early_s`` after onset: ``e_int``, ``e_new``) and, on rewarded trials whose reward
    came at least ``end_s`` after onset, the late change (the ``end_s`` before the reward epoch:
    ``l_int``, ``l_new``), with row, i, block, type, success and fire_s (reward time from onset,
    s; NaN without one)."""
    T, pre, sr = D.T, _S.pre, _S.sr
    k = np.arange(int(round(win_s[0] * sr)), int(round(win_s[1] * sr)) + 1)
    t = k / sr
    ke = (t >= early_s[0]) & (t <= early_s[1])
    b0, b1, e0 = int(round(base_s[0] * sr)), int(round(base_s[1] * sr)), int(round(end_s * sr))
    rows = np.asarray(rows, int)
    I = np.full((len(rows), len(k)), np.nan)
    N = np.full((len(rows), len(k)), np.nan)
    rec = []
    for j, r_ in enumerate(rows):
        tr = T.loc[r_]
        n = int(tr.e - tr.s)
        fire = float(tr.rig_fire - tr.s) if (bool(tr.success) and np.isfinite(tr.rig_fire)) else np.nan
        stop = int(fire) if np.isfinite(fire) else n
        idx = pre + k
        ok = idx < pre + stop
        late = {}
        for nm, M, X in (("int", RI, I), ("new", RN, N)):
            base = np.nanmean(M[r_, pre + b0:pre + b1])
            X[j, ok] = M[r_, idx[ok]] - base
            if np.isfinite(fire) and fire >= e0:
                f = int(fire)
                late[nm] = float(np.nanmean(M[r_, pre + f - e0:pre + f]) - base)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            e_i, e_n = float(np.nanmean(I[j, ke])), float(np.nanmean(N[j, ke]))
        rec.append(dict(row=int(r_), i=int(tr.i), block=int(tr.block), type=tr.type,
                        success=bool(tr.success), fire_s=fire / sr, e_int=e_i, e_new=e_n,
                        l_int=late.get("int", np.nan), l_new=late.get("new", np.nan)))
    return t, I, N, pd.DataFrame(rec)


def bout_axis_windows(D, bouts, win_s=(-2.0, 2.0), base_s=(-2.0, -1.25)):
    """Plain average for Q11.E: each axis readout (``D.AXF``) around every between-trial
    lick-bout start of ``bouts`` (i, frame), minus its own mean over ``base_s`` (as
    ``bout_axis_changes``), with the remapping block the bout fell in. Returns dict(t, I, N,
    block, i)."""
    sr = _S.sr
    k = np.arange(int(round(win_s[0] * sr)), int(round(win_s[1] * sr)) + 1)
    t = k / sr
    kb = (t >= base_s[0]) & (t < base_s[1])
    I, N, blk, ii = [], [], [], []
    for b in bouts.itertuples():
        ax = D.AXF.get(int(b.i)) if hasattr(D, "AXF") else None
        if ax is None:
            continue
        f = int(b.frame)
        if f + k[0] < 0 or f + k[-1] >= len(ax["int"]):
            continue
        bl = ax["block"][f]
        if not np.isfinite(bl):
            continue
        xi, xn = ax["int"][f + k].astype(float), ax["new"][f + k].astype(float)
        I.append(xi - np.nanmean(xi[kb]))
        N.append(xn - np.nanmean(xn[kb]))
        blk.append(int(bl))
        ii.append(int(b.i))
    shp = (0, len(k))
    return dict(t=t, I=np.array(I) if I else np.zeros(shp), N=np.array(N) if N else np.zeros(shp),
                block=np.array(blk, int), i=np.array(ii, int))


def lick_locked_windows(D, epochs=TIMED, quiet_s=1.0, water_quiet_s=5.0, win_s=(-1.0, 1.5),
                        n_rand=200, seed=0, tag="v1"):
    """Plain averages for Q11.C: the brain cursor (theta) around every lick onset whose whole
    window lies in eligible between-trial frames (speaker off, ``epochs``, no water in the
    ``water_quiet_s`` before), split into bout starts (the first lick after >= ``quiet_s``
    without one) and later licks; and around up to ``n_rand`` random eligible moments per
    session. No baseline is subtracted: the level is the point -- a later lick sits inside a bout
    whose rise has already happened. Returns dict(t, first, later, rand), each dict(B, i).
    Cached."""
    etag = "_e" + "".join(str(int(e)) for e in epochs)
    fp = _S.cache / f"lickwin_{D.mouse}_{tag}_q{quiet_s:g}_w{water_quiet_s:g}{etag}.npz"
    sr = _S.sr
    k = np.arange(int(round(win_s[0] * sr)), int(round(win_s[1] * sr)) + 1)
    t = k / sr
    names = ("first", "later", "rand")
    if fp.exists() and not _S.recompute:
        z = np.load(fp, allow_pickle=True)
        return dict(t=t, **{nm: dict(B=z[f"{nm}_B"], i=z[f"{nm}_i"]) for nm in names})
    rng = np.random.default_rng(seed)
    q, wq = int(quiet_s * sr), int(water_quiet_s * sr)
    acc = {nm: ([], []) for nm in names}
    for i in sorted(D.T[D.T.use].i.unique()):
        F = frames(D.mouse, i)
        Bt = F.B / F.thr
        wat = np.convolve(F.water.astype(int), np.ones(wq, int), "full")[:F.nf] > 0
        elig = (np.isin(F.epoch, epochs) & F.in_exp & np.isfinite(Bt)
                & (np.nan_to_num(F.vol) < 0.5) & ~wat)
        okw = np.zeros(F.nf, bool)        # frame f is a valid window centre: every f + k eligible
        full = np.convolve(elig.astype(int), np.ones(len(k), int), "valid") == len(k)
        okw[-k[0]:-k[0] + len(full)] = full
        lon = F.lick_on
        gap = np.r_[np.inf, np.diff(lon)]
        rnd = (rng.choice(np.flatnonzero(okw), min(n_rand, int(okw.sum())), replace=False)
               if okw.any() else np.zeros(0, int))
        for nm, ff in (("first", lon[gap >= q]), ("later", lon[gap < q]), ("rand", rnd)):
            ff = np.asarray(ff, int)
            ff = ff[(ff + k[0] >= 0) & (ff + k[-1] < F.nf)]
            ff = ff[okw[ff]]
            if len(ff):
                acc[nm][0].append(Bt[ff[:, None] + k[None, :]].astype(np.float32))
                acc[nm][1].append(np.full(len(ff), int(i)))
    out = {}
    for nm, (B, ii) in acc.items():
        out[f"{nm}_B"] = np.concatenate(B) if B else np.zeros((0, len(k)), np.float32)
        out[f"{nm}_i"] = np.concatenate(ii) if ii else np.zeros(0, int)
    np.savez(fp, **out)
    return dict(t=t, **{nm: dict(B=out[f"{nm}_B"], i=out[f"{nm}_i"]) for nm in names})


# ------------------------------------------------------------------ Q11.B with time held fixed
def licking_water_pieces(D, cond, low_brain=0.3, after_s=3.0, water_quiet_s=5.0,
                         rate_half_s=0.3, tbin_s=0.5, max_t_s=6.0, epochs=TIMED, tag="v1"):
    """Q11.B as a regression, with the time since the reward held fixed and every comparison
    made within one reward. Frames are those of ``licking_with_and_without_water`` (between
    trials, speaker off, ``epochs``), cut into UNITS: for ``"after water (fake)"`` and ``"after
    water (normal hit)"`` one unit per reward (its ``after_s`` after the reward epoch ends; fake
    ones only when the brain was low, below ``low_brain`` theta, in the second before the
    reward); for ``"no water"`` one unit per unbroken run of eligible frames with no water in
    the ``water_quiet_s`` before.

    y = the brain cursor (theta). X = [licking (>= 1 lick onset within ``rate_half_s``) -- or
    dummies for 1, 2, 3 and >= 4 lick onsets --, then dummies for the time since the unit began
    (``tbin_s`` bins; the first bin is the reference; the last bin open-ended, at ``after_s``
    for the reward units and ``max_t_s`` for the no-water runs)]. y and X are demeaned within
    each unit, so how strongly a given reward moved the cursor, and its decay afterwards, cannot
    pass for an effect of licking. Returns ``{"any": pieces, "count": pieces, "tab": table}``:
    pieces for ``kernel_fit`` (one per session; column 0 of "any" is licking minus not licking,
    columns 0-3 of "count" are 1, 2, 3, >= 4 licks minus none) and, for display, the raw mean
    cursor per session x time bin x licking (0/1) with its frame count. Cached."""
    conds = {"no water": "none", "after water (fake)": "fake", "after water (normal hit)": "hit"}
    if cond not in conds:
        raise ValueError(f"cond must be one of {tuple(conds)}")
    etag = "_e" + "".join(str(int(e)) for e in epochs)
    fp = _S.cache / (f"lickwaterfe_{D.mouse}_{tag}_{conds[cond]}_lb{low_brain:g}_a{after_s:g}"
                     f"_w{water_quiet_s:g}_r{rate_half_s:g}_tb{tbin_s:g}_mx{max_t_s:g}{etag}.npz")
    if fp.exists() and not _S.recompute:
        z = np.load(fp, allow_pickle=True)
        return {"any": list(z["any"]), "count": list(z["count"]), "tab": unpack(z["tab"])}
    sr = _S.sr
    rh, aft, wq = int(round(rate_half_s * sr)), int(round(after_s * sr)), int(water_quiet_s * sr)
    tbf = int(round(tbin_s * sr))
    n_tb = int(np.ceil((after_s if cond != "no water" else max_t_s) / tbin_s))
    T = D.T
    out = {"any": [], "count": []}
    tab = []
    for i in sorted(T[T.use].i.unique()):
        F = frames(D.mouse, i)
        Bt = F.B / F.thr
        elig = (np.isin(F.epoch, epochs) & F.in_exp & np.isfinite(Bt)
                & (np.nan_to_num(F.vol) < 0.5))
        on = np.zeros(F.nf)
        on[F.lick_on] = 1
        cnt = np.convolve(on, np.ones(2 * rh + 1), "same").round().astype(int)
        unit = np.full(F.nf, -1)
        tsince = np.zeros(F.nf, int)
        if cond == "no water":
            wat = np.convolve(F.water.astype(int), np.ones(wq, int), "full")[:F.nf] > 0
            d = np.diff(np.r_[0, (elig & ~wat).astype(np.int8), 0])
            for u, (a, b) in enumerate(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))):
                unit[a:b] = u
                tsince[a:b] = np.arange(b - a)
        else:
            g = T[(T.i == i) & T.success & T.water & np.isfinite(T.rig_end)]
            u = 0
            for tr in g.itertuples():
                rf, re_ = int(tr.rig_fire), int(tr.rig_end)
                if cond == "after water (fake)":
                    if tr.type != "fake" or not np.nanmean(Bt[max(rf - int(sr), 0):rf]) < low_brain:
                        continue
                elif tr.type != "normal":
                    continue
                kk = np.arange(re_, min(re_ + aft, F.nf))
                kk = kk[elig[kk]]
                unit[kk] = u
                tsince[kk] = kk - re_
                u += 1
        sel = unit >= 0
        if sel.sum() < 30:
            continue
        y, uu, c = Bt[sel], unit[sel], cnt[sel]
        tb = np.minimum(tsince[sel] // tbf, n_tb - 1)
        Xt = (tb[:, None] == np.arange(1, n_tb)[None, :]).astype(float)
        Xa = np.c_[(c >= 1).astype(float), Xt]
        Xc = np.c_[np.stack([c == 1, c == 2, c == 3, c >= 4], 1).astype(float), Xt]
        _, inv = np.unique(uu, return_inverse=True)
        nu = np.bincount(inv).astype(float)

        def within(M):
            M = np.asarray(M, float)
            if M.ndim == 1:
                return M - (np.bincount(inv, M) / nu)[inv]
            return M - np.stack([np.bincount(inv, M[:, j]) / nu for j in range(M.shape[1])], 1)[inv]
        yd = within(y)
        out["any"].append((int(i), yd, within(Xa)))
        out["count"].append((int(i), yd, within(Xc)))
        for b_ in range(n_tb):
            for lk_ in (0, 1):
                k_ = (tb == b_) & ((c >= 1) == bool(lk_))
                if k_.any():
                    tab.append(dict(i=int(i), tbin=int(b_), t_s=(b_ + 0.5) * tbin_s, licking=lk_,
                                    b=float(y[k_].mean()), n=int(k_.sum())))
    pa = np.empty(len(out["any"]), object)
    pa[:] = out["any"]
    pc = np.empty(len(out["count"]), object)
    pc[:] = out["count"]
    out["tab"] = pd.DataFrame(tab, columns=["i", "tbin", "t_s", "licking", "b", "n"])
    np.savez(fp, any=pa, count=pc, tab=np.array(pack(out["tab"]), dtype=object))
    return out


def tone_kernel_prediction(D, rows, K, lags, sigma_fr=3.0):
    """What a fitted rise/fall model (``tone_kernels`` with kind="updown") predicts on each
    trial of ``rows``: its rise and fall kernels (``K["S"]``, matched minus null) and history
    terms (``K["late"]``) applied to that trial's OWN heard tone, from onset. Windows aligned
    with ``D.W``, NaN outside the trials. Read through ``event_windows`` it gives the plain
    average the fit expects for a set of events -- the check that the fit and the plain average
    tell the same story."""
    if K["n_feat"] != 2:
        raise ValueError("the prediction is defined for the rise/fall model only")
    T, W, pre = D.T, D.W, _S.pre
    lmax = int(np.max(lags))
    k_rise, k_fall = K["S"][0], -K["S"][1]          # the fall column holds negative changes
    h_rise, h_fall = K["late"][0], -K["late"][1]
    Y = np.full(W["B"].shape, np.nan)
    for r_ in np.asarray(rows, int):
        n = int(T.loc[r_, "e"] - T.loc[r_, "s"])
        ht = heard_tone(W["F"][r_, pre:pre + n], W["V"][r_, pre:pre + n])
        Fe = tone_change_features(ht, sigma_fr)
        yh = lag_matrix(Fe[:, 0], lags) @ k_rise + lag_matrix(Fe[:, 1], lags) @ k_fall
        if n > lmax + 1:
            cs = np.cumsum(Fe, 0)[:n - lmax - 1]
            yh[lmax + 1:] += h_rise * cs[:, 0] + h_fall * cs[:, 1]
        Y[r_, pre:pre + n] = yh
    return Y


# ------------------------------------------------------------------ Q12: is the early push the sound?
def tone_kernels_sets(D, sets, resp, *, lags, kind="updown", levels=(-0.5, 0.0), n_null=3,
                      n_boot=1000, seed=0, unit="session", ridge=1e-3, t0_s=1.0, sigma_fr=3.0,
                      basis_step=6, covariate=None, per_unit=False):
    """``tone_kernels`` for several selections fitted side by side with ONE set of bootstrap
    draws over the units they share, so the difference between two selections (still frames
    against every frame, one block against another on the same days) gets a paired interval.
    Selections must share their units (sessions): units missing from any selection are dropped
    from all of them.

    ``sets``       {name: dict(rows=fake-trial rows, keep=None or bool windows like D.W)}
    ``covariate``  optional {unit: value} (e.g. the remapping day of each session). Each
                   feature's lagged columns get a second copy multiplied by the unit's value
                   minus the mean over the selection's units: ``S`` is then the response at the
                   average value and ``S_trend`` its change per unit of the covariate (a linear
                   drift of the whole step response, read with the same null and bootstrap).

    ``per_unit``   adds ``per_unit``: one fit per unit, matched minus null (noisy; for display).

    Returns {name: dict(S, boot, late, late_boot, units, n_rows, n_feat[, S_trend,
    boot_trend][, per_unit])}, ``S`` matched minus null as in ``tone_kernels``."""
    basis = tent_basis(lags, basis_step)
    nb = basis.shape[1]
    n_feat = 2 if kind == "updown" else len(levels) + 2
    signs = np.r_[np.ones(n_feat - 1), -1.0]
    kw = dict(lags=lags, basis=basis, sigma_fr=sigma_fr, t0_s=t0_s, kind=kind, levels=levels,
              unit=unit)
    pieces, p0 = {}, None
    for nm, s in sets.items():
        rows, keep = np.asarray(s["rows"]), s.get("keep")
        pm = tone_kernel_pieces(D, rows, resp, keep=keep, **kw)
        pn = []
        for mp in null_tone_maps(D, rows, n_null, seed):
            pn += tone_kernel_pieces(D, rows, resp, keep=keep, tone_from=mp, **kw)
        if pm:
            p0 = pm[0][2].shape[1]
        if covariate is not None:
            us = sorted({g for g, _, _ in pm})
            c0 = float(np.mean([covariate[u] for u in us])) if us else 0.0

            def aug(pcs):
                return [(g, y, np.c_[X, (covariate[g] - c0) * X[:, :n_feat * nb]]) for g, y, X in pcs]
            pm, pn = aug(pm), aug(pn)
        pieces[f"{nm}|m"], pieces[f"{nm}|n"] = pm, pn
    fit = kernel_fit(pieces, n_boot=n_boot, ridge=ridge, seed=seed, per_unit=per_unit)

    def S(b):
        return step_response(kernels_from_basis(b, n_feat, basis), signs)

    def late(b):
        return np.asarray(b)[..., n_feat * nb:n_feat * nb + n_feat] * signs
    out = {}
    for nm in sets:
        m, n = fit[f"{nm}|m"], fit[f"{nm}|n"]
        if m is None or n is None:
            out[nm] = None
            continue
        d = dict(S=S(m["beta"]) - S(n["beta"]), boot=S(m["boot"]) - S(n["boot"]),
                 late=late(m["beta"]) - late(n["beta"]),
                 late_boot=late(m["boot"]) - late(n["boot"]), units=m["units"],
                 n_rows=m["n_rows"], n_feat=n_feat)
        if covariate is not None:
            d["S_trend"] = S(m["beta"][..., p0:]) - S(n["beta"][..., p0:])
            d["boot_trend"] = S(m["boot"][..., p0:]) - S(n["boot"][..., p0:])
        if per_unit:
            d["per_unit"] = S(m["per_unit"]) - S(n["per_unit"])
        out[nm] = d
    return out


def event_window_contrast(WA, WB, win_s, n_boot=1000, seed=0):
    """Plain contrast of two event sets: ``WA``, ``WB`` are {response name: ``event_windows``
    output} (the same names, e.g. both readouts and the cursor). Each event is reduced to its
    mean over ``win_s``; the result is the pooled mean of A minus that of B, with ONE set of
    bootstrap draws over the sessions of either set for every response, so the difference on
    two axes gets a direction interval (``plane_angle`` of the draws).

    Returns (mu {name: float}, draws {name: (n_boot,)}, n {name: (events A, events B)})."""
    rng = np.random.default_rng(seed)
    names = list(WA)
    ug = np.unique(np.r_[WA[names[0]]["i"], WB[names[0]]["i"]])
    k = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    mu, draws, n = {}, {}, {}
    for nm in names:
        parts = []
        for W_ in (WA[nm], WB[nm]):
            t = W_["t"]
            sel = (t >= win_s[0]) & (t <= win_s[1])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                v = np.nanmean(W_["R"][:, sel], 1) if len(W_["R"]) else np.zeros(0)
            ok = np.isfinite(v)
            g = np.asarray(W_["i"])
            Sg = np.array([v[ok & (g == u)].sum() for u in ug])
            Cg = np.array([(ok & (g == u)).sum() for u in ug], float)
            parts.append((Sg, Cg, int(ok.sum())))
        (Sa, Ca, na), (Sb, Cb, nb_) = parts
        with np.errstate(invalid="ignore", divide="ignore"):
            mu[nm] = Sa.sum() / Ca.sum() - Sb.sum() / Cb.sum()
            draws[nm] = Sa[k].sum(1) / Ca[k].sum(1) - Sb[k].sum(1) / Cb[k].sum(1)
        n[nm] = (na, nb_)
    return mu, draws, n
