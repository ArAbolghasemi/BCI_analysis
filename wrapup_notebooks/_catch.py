"""Catch-trial data layer for the wrap-up notebooks (notebook 04 first).

Only primitives live here -- loading one session's per-frame task signals, cutting it into
trials with the rig's own reward rule, building the chance baseline's virtual trials, and a
few numerical tools (Kaplan-Meier, aligned windows, binning). Every analysis step and every
line of plotting stays visible in the notebook.

What the rig does, measured on the packets (notebook 04 section 1 re-measures each point on
every run, so a change in the data shows up as a FAIL, not as a silently wrong figure):

* Three trial types, from the per-frame bits
  ``(trialType_cursorOn, trialType_feedbackLinked, trialType_rewardOn)``:
  ``(1,1,1)`` normal, ``(1,0,1)`` fake, ``(0,1,0)`` silent.
* On a **fake** trial ``fakeFeedback_inUse`` is 1 and ``cursor_output`` -- and therefore
  ``freqToOutput``, the speaker and the WaveSurfer ``cursor`` readback -- is replaced by a trace
  from a fixed library that recurs across trials and days. ``cursor_brain`` (and
  ``cursor_brain_raw``) keep reporting the animal's own decoder. That is the uncoupling.
* **The reward rule is 3 consecutive frames with ``cursor_output >= theta``**; the reward epoch
  (``CE_rewardDelivery``) starts on the 3rd frame. 100.00 % of rewarded trials, both mice.
  On a fake trial the rule therefore runs on the library trace, not on the brain.
* On a **silent** trial ``soundVolume`` is 0 for the whole trial *and* its reward epoch, and
  the reward epoch delivers no water: the trial just ends when the brain satisfies the rule.
* The speaker is **off in every inter-trial epoch** (ITI, timeout, waitForBaseline): the tone
  onset is the only auditory trial-start cue.
* Every trial starts inside ``CE_waitForBaseline`` after ``CS_quiescence`` has held for at
  least 3 frames, with the brain cursor at or below 0.
* A ``baseline``-mode session (day 0) runs **no decoder**: ``cursor_brain`` is all NaN and every
  trial is a fake trial with sound and water.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ the rig's constants
TYPES = {(1, 1, 1): "normal", (1, 0, 1): "fake", (0, 1, 0): "silent"}
TYPE_ORDER = ["normal", "fake", "silent"]
HOLD = 3                 # consecutive frames over threshold that end a trial in a reward epoch
GATE = 3                 # quiescent frames that precede every trial onset
WATER_THR = 5000.0       # data_ws "rewards": ~14,700 when the valve opens, ~20 otherwise
LICK_THR = 8000.0        # data_ws "lickometer": ~12,200 at rest, ~3,000 on tongue contact
TONE_F0, TONE_SLOPE = 2962.635, 1.5669        # log2 f = log2 F0 + SLOPE * D/theta
HZ_REWARD, HZ_FLOOR, HZ_CEIL = 8777.2, 1000.0, 15107.6

# epoch codes, one per frame; the first matching flag wins in this order
EPOCHS = {0: "off", 1: "ITI", 2: "waitForBaseline", 3: "timeout", 4: "reward", 5: "trial",
          6: "buildingUpStats"}
_EPOCH_FLAGS = [(6, "CE_buildingUpStats"), (1, "CE_ITI_withZ"), (2, "CE_waitForBaseline"),
                (3, "CE_timeout"), (4, "CE_rewardDelivery"), (5, "CE_trial")]

_S = SimpleNamespace(na=None, ca=None, rfs=None, R={}, DAYS={}, data_root=None, sr=30.0,
                     day0_override={})


def init(repo_root, data_root, mice, *, day0_override=None, sr=30.0):
    """Open the packets. ``day0_override`` maps a mouse to the date that counts as its day 0."""
    repo_root, data_root = Path(repo_root), Path(data_root)
    sys.path.insert(0, str(repo_root / "utilities"))
    import neural_analysis_utils as na
    import cursor_analysis_utils as ca
    import richfile as rfs
    na.register_richfile_types(rfs)
    _S.na, _S.ca, _S.rfs = na, ca, rfs
    _S.data_root, _S.sr = data_root, float(sr)
    _S.day0_override = dict(day0_override or {})
    _S.R = {m: na.open_mouse(rfs, data_root, m) for m in mice}
    _S.DAYS = {m: na.get_day_list(_S.R[m]) for m in mice}
    return _S


def state():
    return _S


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


def d_to_hz(d_over_theta):
    """A cursor in units of theta as the tone the rig would command, in Hz."""
    return np.clip(TONE_F0 * 2.0 ** (TONE_SLOPE * np.asarray(d_over_theta, float)),
                   HZ_FLOOR, HZ_CEIL)


def aligned(x, frames, pre, post):
    """Rows of ``x`` around each frame: shape ``(len(frames), pre + post)``, NaN off the ends.

    Column ``pre`` is the frame itself, so the time axis is ``(arange(pre+post) - pre) / sr``.
    Works on 1-D ``x`` (returns 2-D) and on 2-D ``(T, K)`` ``x`` (returns 3-D)."""
    x = np.asarray(x)
    frames = np.asarray(frames, float)
    T = x.shape[0]
    n = pre + post
    shape = (len(frames), n) + x.shape[1:]
    out = np.full(shape, np.nan, dtype=np.float32 if x.dtype.kind == "f" else np.float32)
    for i, f in enumerate(frames):
        if not np.isfinite(f):
            continue
        a = int(f) - pre
        lo, hi = max(a, 0), min(a + n, T)
        if hi > lo:
            out[i, lo - a:hi - a] = x[lo:hi]
    return out


def bin_mean(X, b):
    """Mean over consecutive groups of ``b`` frames along the LAST axis (drops the remainder)."""
    X = np.asarray(X, np.float32)
    n = X.shape[-1] // b
    return X[..., :n * b].reshape(X.shape[:-1] + (n, b)).mean(-1)


def zscore_rows(X, eps=1e-6):
    """Per-row z-score (rows = neurons), NaN-safe."""
    mu = np.nanmean(X, axis=1, keepdims=True)
    sd = np.nanstd(X, axis=1, keepdims=True)
    return (X - mu) / np.maximum(sd, eps)


def km(dur, event, grid):
    """Kaplan-Meier estimate of P(event by t) on ``grid`` (seconds), with the number at risk.

    ``dur`` is time to the event or to censoring, ``event`` is 1 for an event, 0 for censored.
    Ties: events at a time are processed before censorings at that time (the usual rule)."""
    dur = np.asarray(dur, float)
    event = np.asarray(event, int)
    ok = np.isfinite(dur)
    dur, event = dur[ok], event[ok]
    order = np.lexsort((1 - event, dur))
    dur, event = dur[order], event[order]
    n = len(dur)
    S = 1.0
    t_ev, S_ev = [0.0], [1.0]
    i = 0
    while i < n:
        t = dur[i]
        j = i
        d = 0
        while j < n and dur[j] == t:
            d += event[j]
            j += 1
        at_risk = n - i
        if d > 0:
            S *= 1.0 - d / at_risk
            t_ev.append(t)
            S_ev.append(S)
        i = j
    t_ev, S_ev = np.array(t_ev), np.array(S_ev)
    grid = np.asarray(grid, float)
    idx = np.searchsorted(t_ev, grid, side="right") - 1
    F = 1.0 - S_ev[np.clip(idx, 0, None)]
    nrisk = np.array([(dur >= g).sum() for g in grid])
    return F, nrisk


def hazard(dur, event, horizon):
    """Events per second of at-risk time, counting only time in ``[0, horizon]``."""
    dur = np.asarray(dur, float)
    event = np.asarray(event, int)
    ok = np.isfinite(dur)
    dur, event = dur[ok], event[ok]
    expo = np.minimum(dur, horizon).sum()
    ev = ((event == 1) & (dur <= horizon)).sum()
    return (ev / expo if expo > 0 else np.nan), int(ev), float(expo)


# ------------------------------------------------------------------ sessions
def session_table(mouse):
    """One row per session: mode, trial counts by type, whether a decoder was live, day number."""
    r, days = _S.R[mouse], _S.DAYS[mouse]
    d0 = _S.day0_override.get(mouse) or str(np.asarray(r["date_day0"].load()).ravel()[0])
    z = days.index(d0)
    rows = []
    for i, d in enumerate(days):
        tt = _S.na.get_trials_df(r, d)
        bits = ["trialType_cursorOn", "trialType_feedbackLinked", "trialType_rewardOn"]
        tt = tt[tt[bits].notna().all(axis=1)]
        key = [TYPES.get(tuple(int(v) for v in row), "other") for row in tt[bits].to_numpy()]
        cnt = pd.Series(key).value_counts()
        fac = tt["factor_to_use"].dropna().unique()
        rows.append(dict(i=i, day=d, rel=i - z,
                         mode=str(r["extras"]["expParams"][d]["params"]["mode"].load()),
                         n=len(tt), n_normal=int(cnt.get("normal", 0)),
                         n_fake=int(cnt.get("fake", 0)), n_silent=int(cnt.get("silent", 0)),
                         n_other=int(cnt.get("other", 0)),
                         factors=",".join(f"{v:g}" for v in sorted(fac)),
                         is_remap=len(fac) > 1))
    return pd.DataFrame(rows)


def frames(mouse, i):
    """Every per-frame signal one session needs, aligned to the imaging frame index."""
    na, ca = _S.na, _S.ca
    r, d = _S.R[mouse], _S.DAYS[mouse][int(i)]
    ts, dec = ca.get_timeseries_df(r, d), ca.get_decoder_df(r, d)
    nf = min(len(ts), len(dec))

    def g(df, c):
        return np.asarray(pd.to_numeric(df[c], errors="coerce"), float)[:nf]

    ws = r["data_ws"][d].load()
    # The logger occasionally skips writing a row: every column of that frame is NaN,
    # frameNum included. Task FLAGS are carried across such a row from the frame before
    # (a 1-2 frame dropout would otherwise cut a trial in two); cursor VALUES stay NaN.
    dropped = ~np.isfinite(g(ts, "frameNum"))
    keep = np.where(~dropped, np.arange(nf), 0)
    np.maximum.accumulate(keep, out=keep)
    valid = np.flatnonzero(~dropped)
    outside = np.ones(nf, bool)          # before the first / after the last logged row
    if valid.size:
        outside[valid[0]:valid[-1] + 1] = False

    def gf(df, c):                       # a task flag / setting, carried across INTERIOR dropouts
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
    F = SimpleNamespace(
        mouse=mouse, i=int(i), day=d, nf=nf, sr=_S.sr, dropped=dropped,
        mode=str(r["extras"]["expParams"][d]["params"]["mode"].load()),
        B=g(dec, "cursor_brain"), Braw=g(dec, "cursor_brain_raw"), Bo=g(dec, "cursor_output"),
        CS=g(dec, "decoder_angles"),
        f=np.where(in_exp & (f > 0), f, np.nan),
        vol=gf(ts, "soundVolume"), fake=gf(ts, "fakeFeedback_inUse") > 0.5,
        bits=np.c_[gf(ts, "trialType_cursorOn"), gf(ts, "trialType_feedbackLinked"),
                   gf(ts, "trialType_rewardOn")],
        thr=gf(ts, "cursor_threshold_reward"), fac=gf(ts, "cursor_factor_to_use"),
        cst=g(ts, "CS_threshold") > 0.5, csq=gf(ts, "CS_quiescence") > 0.5,
        epoch=epoch, in_exp=in_exp,
        water_raw=np.asarray(ws["rewards"], float)[:nf],
        lick_raw=lick_raw, lick=lick_raw < LICK_THR,
        ws_cursor=np.asarray(ws["cursor"], float)[:nf],
        treadmill=np.asarray(ws["treadmill"], float)[:nf])
    F.water = F.water_raw > WATER_THR
    F.lick_on = np.flatnonzero(np.diff(np.r_[False, F.lick].astype(np.int8)) == 1)
    F.ce = F.epoch == 5
    F.rd = F.epoch == 4
    F.trials_table = na.get_trials_df(r, d)
    return F


def trials(F):
    """One row per trial, with the rig's outcome and the brain re-scored.

    **The trials table defines a trial** (it is what ``success_outcome`` and the type bits come
    from): first frame ``s = frameNum_trialStart - 1``, exclusive end
    ``e = frameNum_trialEnd - 1`` (MATLAB indices; verified frame-exact against ``CE_trial``).
    Rows with no end (a trial still running when the session stopped) are dropped. The
    per-frame flags are kept as independent cross-checks: ``ce_frac`` is the share of the
    trial's frames flagged ``CE_trial`` (1.0 once logger dropouts are carried over), and
    ``type_frames`` is the type read from the per-frame bits.

    ``rig_fire``   first frame of the reward epoch that ends the trial (NaN if it timed out)
    ``brain_fire`` first frame t in ``[s+HOLD-1, e]`` with ``cursor_brain >= theta`` on
                   frames t-2..t -- the frame the rig *would* have started a reward on had the
                   brain been driving the speaker. Frame ``e`` is allowed because the rig's own
                   3rd frame is the first frame after the trial.
    ``out_fire``   the same on ``cursor_output`` (what the rig actually scored).
    Durations are measured from ``s`` in seconds; ``brain_dur`` is censored at the trial end.
    """
    sr = F.sr
    bits_c = ["trialType_cursorOn", "trialType_feedbackLinked", "trialType_rewardOn"]
    tt = F.trials_table
    tt = tt[tt[bits_c].notna().all(axis=1)].reset_index(drop=True)
    n_unfinished = int(tt["frameNum_trialEnd"].isna().sum())
    tt = tt[tt["frameNum_trialEnd"].notna()].reset_index(drop=True)
    above_b = run_end_mask(np.nan_to_num(F.B, nan=-np.inf) >= F.thr, HOLD)
    above_o = run_end_mask(np.nan_to_num(F.Bo, nan=-np.inf) >= F.thr, HOLD)
    rs, re_ = runs(F.rd)
    covered = np.zeros(F.nf, bool)
    rows = []
    for k, row in enumerate(tt.itertuples()):
        s = int(row.frameNum_trialStart) - 1
        e = int(row.frameNum_trialEnd) - 1
        if s < 0 or e > F.nf or e <= s:
            continue
        covered[s:e] = True
        key = tuple(int(getattr(row, c)) for c in bits_c)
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
        th = float(np.nanmedian(F.thr[s:e]))
        seg = slice(s, e)
        ok = np.isfinite(F.B[seg]) & np.isfinite(F.Bo[seg])
        r_ob = (float(np.corrcoef(F.Bo[seg][ok], F.B[seg][ok])[0, 1])
                if ok.sum() > 5 and np.std(F.B[seg][ok]) > 0 and np.std(F.Bo[seg][ok]) > 0
                else np.nan)
        # which logged cursor does the commanded tone follow? (unsaturated frames only)
        fs = F.f[seg]
        okf = np.isfinite(fs) & (fs > HZ_FLOOR + 1) & (fs < HZ_CEIL - 1) & np.isfinite(F.thr[seg])

        def _law(x):
            g = okf & np.isfinite(x[seg])
            if g.sum() < 5:
                return np.nan
            pred = d_to_hz(x[seg][g] / F.thr[seg][g])
            return float(np.mean(np.abs(np.log2(pred) - np.log2(fs[g])) < 1e-3))
        # the speaker's analog readback follows the command one frame later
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
            vol=float(np.nanmean(F.vol[seg])), fake_flag=float(np.mean(F.fake[seg])),
            r_out_brain=r_ob, law_out=_law(F.Bo), law_brain=_law(F.B), ws_r=ws_r,
            max_out_brain=float(np.nanmax(np.abs(F.Bo[seg] - F.B[seg]))) if ok.any() else np.nan,
            gate_len=int(_quiet_run_before(F.csq, s)),
            b_at_onset=float(F.B[s] / F.thr[s]) if np.isfinite(F.B[s]) else np.nan,
            n_licks_trial=int(((F.lick_on >= s) & (F.lick_on < e)).sum())))
    T = pd.DataFrame(rows)
    T.attrs["n_unfinished"] = n_unfinished
    T.attrs["ce_outside_trials"] = int((F.ce & ~covered).sum())
    if not len(T):
        return T
    T["brain_dur"] = np.where(np.isfinite(T.brain_fire), (T.brain_fire - T.s) / sr,
                              (T.e - T.s) / sr)
    T["brain_event"] = np.isfinite(T.brain_fire).astype(int)
    T["rig_dur"] = np.where(T.success, (T.rig_fire - T.s) / sr, (T.e - T.s) / sr)
    # the trial that came before (for post-catch analyses)
    T["prev_type"] = T["type"].shift(1)
    T["prev_success"] = T["success"].shift(1)
    T["prev_water"] = T["water"].shift(1)
    T["prev_brain_event"] = T["brain_event"].shift(1)
    T["gap_prev"] = (T.s - T.e.shift(1)) / sr
    return T


def _quiet_run_before(csq, s):
    """Length of the CS_quiescence run that ends on frame s-1."""
    n, j = 0, s - 1
    while j >= 0 and csq[j]:
        n += 1
        j -= 1
    return n


def pack(df):
    """A DataFrame as a dict of column arrays, so it can live inside an .npz cache."""
    return {c: df[c].to_numpy() for c in df.columns}


def unpack(obj):
    """Inverse of :func:`pack` (pass ``z["name"]`` straight from ``np.load``)."""
    d = obj.item() if hasattr(obj, "item") and getattr(obj, "shape", None) == () else obj
    return pd.DataFrame(d)


def library_key(Bo, s, n=12, skip=5):
    """A fingerprint of a fake trial's played trace: its first ``n`` values after ``skip``."""
    seg = np.asarray(Bo[s + skip:s + skip + n], float)
    if seg.size < n or not np.all(np.isfinite(seg)):
        return None
    return tuple(np.round(seg, 9))


# ------------------------------------------------------------------ the chance baseline
def virtual_trials(F, T=None, *, gate=GATE, hold=HOLD, water_gap_s=0.0):
    """Virtual trials for the chance baseline, built exactly like real trial onsets.

    Eligible frames are the speaker-off, between-trial epochs (ITI, timeout, waitForBaseline)
    with the experiment running and a finite brain cursor. A virtual trial starts on frame
    ``v`` when frames ``v-gate .. v-1`` were all quiescent (``CS_quiescence``) and eligible and
    the brain cursor at ``v`` is at or below 0 -- the state every real trial starts from (a
    real trial's first frame ``s`` follows >= 3 quiescent frames, with the cursor <= 0 at
    ``s``). From ``v`` the brain cursor is scored with the rig's rule (``hold`` consecutive
    frames >= theta, all at or after ``v``), exactly as a real trial is scored from ``s``. The
    virtual trial is **censored** the moment a frame stops being eligible (a real trial
    starts, a reward epoch begins, the session ends). The next one may only start after this
    one ends, so virtual trials never overlap.

    ``water_gap_s`` > 0 additionally refuses starts within that many seconds after water.
    Given the session's trials ``T``, ``since_trial`` is the time since the last real trial
    ended (a silent trial starts at least an ITI after the previous one; most virtual trials
    start sooner, and the late ones are the closer match).
    Returns a DataFrame: start frame, event (1 = rule fired), dur (s), epoch at the start."""
    sr = F.sr
    elig = (np.isin(F.epoch, (1, 2, 3)) & F.in_exp & np.isfinite(F.B)
            & (np.nan_to_num(F.vol) < 0.5))
    gate_prev = np.zeros(F.nf, bool)
    gate_prev[1:] = run_end_mask(F.csq & elig, gate)[:-1]          # frames v-gate..v-1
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
    cand = np.flatnonzero(gate_ok)
    ci = 0
    while ci < len(cand):
        v = int(cand[ci])
        if v < t:
            ci += 1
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
        ci += 1
    V = pd.DataFrame(rows)
    if T is not None and len(V) and len(T):
        ends = np.sort(T.e.to_numpy())
        k = np.searchsorted(ends, V.onset.to_numpy(), side="right") - 1
        V["since_trial"] = np.where(k >= 0, (V.onset.to_numpy() - ends[np.clip(k, 0, None)]) / sr,
                                    np.nan)
    return V
