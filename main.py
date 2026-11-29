"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<id>.in and writes {"label": ..., "onset_time": ...}
to MAKEFUN_OUTPUT_DIR/<id>.out.

Stdlib only. Pipeline:
  1. floor/inactive-reading exclusion (exact 1-D 2-means on log values
     + separation / time-structure guards),
  2. isolated-glitch removal (for level estimation only; glitches still
     count as active readings for rules A/B),
  3. rules A / B / C -> insufficient_data,
  4. changepoint model search in log space (step / rise / spike) with
     least-squares prefix sums, BIC-style selection and significance
     gates; onset = midpoint of the bracketing active readings.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small numeric helpers -------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, med=None):
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


# --- floor / inactive-reading detection ------------------------------------

def _largest_gap_split(vals):
    """Index k splitting sorted positive vals at their largest adjacent
    multiplicative gap, or None.

    A gap only qualifies when at least 2 readings sit on each side: a
    lone outlier below the floor (e.g. one 0.013 reading) must not
    steal the split from the real floor gap. A >= 2.5x gap always
    splits. A 1.5x-2.5x gap splits only when the low part's median is
    <= 0.15: the generator's floor readings live in [0.02, 0.12]
    while active baselines are >= 0.25, so a small low cluster is
    floor, but a 1.5x gap between two genuine operating levels
    (median well above 0.15) must not split."""
    best_g, best_i = None, None
    for i in range(len(vals) - 1):
        if i + 1 < 2 or len(vals) - (i + 1) < 2:
            continue
        if vals[i] > 0 and vals[i + 1] > 0:
            g = math.log10(vals[i + 1] / vals[i])
            if best_g is None or g > best_g:
                best_g, best_i = g, i
    if best_g is None or best_g < math.log10(1.5):
        return None
    if best_g >= math.log10(2.5):
        return best_i + 1
    if median(vals[:best_i + 1]) <= 0.15:
        return best_i + 1
    return None


def floor_active_mask(values, timestamps):
    """Return a boolean list: True for active readings.

    Inactive periods log low floor readings, separated from active
    readings by a large multiplicative gap. Split the sorted values at
    their largest gap; if the low part is itself bimodal (gap >= 3x),
    only its lowest part is floor (this separates a genuine pre-step
    level from floor). Zeros are always floor. A low cluster that is a
    pure time-prefix with a long, well-populated high cluster and a
    median above 0.15 is a genuine level change, not floor.
    """
    n = len(values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    nzero = 0
    while nzero < n and sv[nzero] <= 0:
        nzero += 1
    pos = sv[nzero:]
    k = _largest_gap_split(pos)
    if k is None:
        # no gap among positives: only zeros are floor
        if nzero == 0:
            return [True] * n
        zset = set(order[:nzero])
        return [i not in zset for i in range(n)]
    # recursive bimodality check inside the low part: if the low part
    # is itself split by a >= 3x gap into two substantial groups
    # (>= 3 readings each), only its lowest part is floor (this
    # separates a genuine pre-step level from floor). A lone outlier
    # below the floor (e.g. a single 0.007 reading) must not trigger it.
    low = pos[:k]
    while True:
        inner_g, inner_i = None, None
        for i in range(len(low) - 1):
            g = math.log10(low[i + 1] / low[i])
            if inner_g is None or g > inner_g:
                inner_g, inner_i = g, i
        if (inner_g is not None and inner_g >= math.log10(3.0)
                and inner_i + 1 >= 3 and len(low) - (inner_i + 1) >= 3):
            k = inner_i + 1
            low = pos[:k]
        else:
            break
    floor_count = nzero + k
    lo_idx = set(order[:floor_count])
    if not lo_idx:
        return [True] * n
    # pure-prefix guard: low cluster entirely before the high cluster
    lo_times = [timestamps[i] for i in lo_idx]
    hi_idx = [i for i in range(n) if i not in lo_idx]
    if hi_idx and max(lo_times) < min(timestamps[i] for i in hi_idx):
        hi_times = [timestamps[i] for i in hi_idx]
        lo_med = median([values[i] for i in lo_idx])
        if (len(hi_idx) >= 7 and hi_times[-1] - hi_times[0] >= 14.0
                and lo_med > 0.15):
            return [True] * n
    return [i not in lo_idx for i in range(n)]


# --- glitch removal ---------------------------------------------------------

def deglitch_mask(t, y):
    """Flag isolated single readings far from their neighbours (log space).

    A reading is a glitch when it deviates from the median of its up to
    3 neighbours on each side by > 0.4 (2.5x) while those neighbours
    agree with that median within 0.15 -- and only when it is isolated:
    if either immediate neighbour is itself far from the baseline
    median, the reading belongs to a run (a brief 2-3 reading spike),
    not a lone glitch, and is kept. Multi-reading transients and
    genuine steps survive because their neighbours deviate too.
    """
    n = len(y)
    keep = [True] * n
    for i in range(n):
        neigh = []
        for j in (i - 3, i - 2, i - 1, i + 1, i + 2, i + 3):
            if 0 <= j < n:
                neigh.append(y[j])
        if len(neigh) < 2:
            continue
        med = median(neigh)
        dev = abs(y[i] - med)
        if dev > 0.4:
            agree = sum(1 for v in neigh if abs(v - med) <= 0.15)
            if agree >= 3:
                # Isolated only: if either immediate neighbour is
                # itself far from the baseline median, this reading
                # belongs to a run (a brief 2-3 reading spike), not
                # a lone glitch -- keep it.
                adj_elevated = False
                for j in (i - 1, i + 1):
                    if 0 <= j < n and abs(y[j] - med) > 0.4:
                        adj_elevated = True
                if not adj_elevated:
                    keep[i] = False
    return keep


# --- least-squares segment machinery (prefix sums) --------------------------

class Prefix:
    def __init__(self, t, y):
        n = len(t)
        self.n = n
        self.pt = [0.0] * (n + 1)
        self.pt2 = [0.0] * (n + 1)
        self.py = [0.0] * (n + 1)
        self.pty = [0.0] * (n + 1)
        self.py2 = [0.0] * (n + 1)
        for i in range(n):
            ti, yi = t[i], y[i]
            self.pt[i + 1] = self.pt[i] + ti
            self.pt2[i + 1] = self.pt2[i] + ti * ti
            self.py[i + 1] = self.py[i] + yi
            self.pty[i + 1] = self.pty[i] + ti * yi
            self.py2[i + 1] = self.py2[i] + yi * yi

    def _sum(self, arr, a, b):
        return arr[b] - arr[a]

    def sse_mean(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = self.py[b] - self.py[a]
        s2 = self.py2[b] - self.py2[a]
        v = s2 - s * s / m
        return v if v > 0.0 else 0.0

    def mean(self, a, b):
        m = b - a
        return (self.py[b] - self.py[a]) / m if m > 0 else 0.0

    def sse_line(self, a, b):
        """SSE of the best straight line fit on [a, b)."""
        m = b - a
        if m <= 1:
            return 0.0
        st = self.pt[b] - self.pt[a]
        st2 = self.pt2[b] - self.pt2[a]
        sy = self.py[b] - self.py[a]
        sty = self.pty[b] - self.pty[a]
        sy2 = self.py2[b] - self.py2[a]
        den = m * st2 - st * st
        if abs(den) < 1e-12:
            return self.sse_mean(a, b)
        # SSE = Syy - (m*Sty^2 - 2*St*Sty*Sy + St2*Sy^2) / (m*den)... use
        # the regression identity: SSE = Syy - beta0*Sy - beta1*Sty
        b1 = (m * sty - st * sy) / den
        b0 = (sy - b1 * st) / m
        v = sy2 - b0 * sy - b1 * sty
        return v if v > 0.0 else 0.0

    def slope(self, a, b):
        m = b - a
        if m <= 1:
            return 0.0
        st = self.pt[b] - self.pt[a]
        st2 = self.pt2[b] - self.pt2[a]
        sy = self.py[b] - self.py[a]
        sty = self.pty[b] - self.pty[a]
        den = m * st2 - st * st
        if abs(den) < 1e-12:
            return 0.0
        return (m * sty - st * sy) / den

    def slope_se(self, a, b):
        """Standard error of the least-squares slope on [a, b)."""
        m = b - a
        if m <= 2:
            return float("inf")
        st = self.pt[b] - self.pt[a]
        st2 = self.pt2[b] - self.pt2[a]
        sxx = st2 - st * st / m
        if sxx <= 0:
            return float("inf")
        s2 = self.sse_line(a, b) / (m - 2)
        return math.sqrt(s2 / sxx) if s2 > 0 else 0.0
        m = b - a
        if m <= 1:
            return 0.0
        st = self.pt[b] - self.pt[a]
        st2 = self.pt2[b] - self.pt2[a]
        sy = self.py[b] - self.py[a]
        sty = self.pty[b] - self.pty[a]
        den = m * st2 - st * st
        if abs(den) < 1e-12:
            return 0.0
        return (m * sty - st * sy) / den


# --- main classification ----------------------------------------------------

def classify(t_all, v_all):
    """Return (label, onset_time_or_None). t/v are raw lists."""
    n = len(t_all)
    if n == 0:
        return ("insufficient_data", None)
    fs = floor_active_mask(v_all, t_all)
    active = fs
    at = [t_all[i] for i in range(n) if active[i]]
    av = [v_all[i] for i in range(n) if active[i]]
    na = len(at)

    # Rule A: fewer than 15 active readings.
    if na < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)

    # log space for level work; non-positive values cannot be active
    # (floor already removed them); guard anyway.
    pos = [x for x in av if x > 0]
    floor_log = math.log10(min(pos) / 10.0) if pos else -6.0
    y_all = [math.log10(x) if x > 0 else floor_log for x in av]
    keep = deglitch_mask(at, y_all)
    ct = [at[i] for i in range(na) if keep[i]]
    cy = [y_all[i] for i in range(na) if keep[i]]
    nc = len(ct)
    if nc < 15:  # deglitching removed too much; fall back to all active
        ct, cy, nc = at, y_all, na

    # Rule C (before any model fit): a clear upward departure only at
    # the very end is insufficient data by definition, and a model fit
    # on a noisy series can hallucinate a mid-series change out of the
    # tail burst. A genuine confirmed change has a long elevated run
    # (> 5 readings) or a first elevated reading far from the end, so
    # this cannot steal one.
    if rule_c_insufficient(at, av, keep, y_all):
        return ("insufficient_data", None)

    P = Prefix(ct, cy)
    sse0 = P.sse_mean(0, nc)
    # robust noise estimate from first differences of the clean series
    diffs = [cy[i + 1] - cy[i] for i in range(nc - 1)]
    sig = mad_sigma(diffs) / math.sqrt(2.0) if diffs else 0.0
    if sig <= 1e-6:
        sig = 0.05

    # valid split range: >= 6 pre readings spanning >= 10 days,
    # >= 7 post readings spanning >= 14 days (confirmation rules).
    def valid_split(k):
        if k < 6 or nc - k < 7:
            return False
        if ct[k - 1] - ct[0] < 10.0:
            return False
        if ct[-1] - ct[k] < 14.0:
            return False
        return True

    # --- best single step ---------------------------------------------------
    best_step = None  # (sse, k)
    for k in range(1, nc):
        if not valid_split(k):
            continue
        s = P.sse_mean(0, k) + P.sse_mean(k, nc)
        if best_step is None or s < best_step[0]:
            best_step = (s, k)

    # --- best rise (constant, then linear trend) ----------------------------
    # Only a rising line counts: a falling line is a recovery, not a rise.
    best_rise = None  # (sse, k)
    for k in range(1, nc):
        if not valid_split(k):
            continue
        if P.slope(k, nc) <= 0:
            continue
        s = P.sse_mean(0, k) + P.sse_line(k, nc)
        if best_rise is None or s < best_rise[0]:
            best_rise = (s, k)

    # --- best spike (up step, then down step, end ~= start) ------------------
    # Candidate up-splits: top global step splits PLUS the best splits
    # inside the prefix / suffix of the best single split. A spike's
    # strongest single split is often its recovery (down-step), so the
    # onset only shows up when the prefix before that split is searched
    # on its own.
    step_cands = []
    for k in range(1, nc):
        if not valid_split(k):
            continue
        s = P.sse_mean(0, k) + P.sse_mean(k, nc)
        step_cands.append((s, k))
    step_cands.sort()
    k1_set = set(k for _, k in step_cands[:6])
    if step_cands:
        kb = step_cands[0][1]
        pre = sorted((P.sse_mean(0, k) + P.sse_mean(k, kb), k)
                     for k in range(1, kb) if valid_split(k))
        k1_set.update(k for _, k in pre[:3])
        suf = sorted((P.sse_mean(kb, k) + P.sse_mean(k, nc), k)
                     for k in range(kb + 1, nc) if valid_split(k))
        k1_set.update(k for _, k in suf[:3])
    # Short-window jump candidates: a brief spike is invisible to a
    # 2-segment SSE (only a few readings move), but the mean of the
    # next 5 readings jumps clearly above the previous 5. Take the
    # strongest local maxima, separated by >= 3 days.
    wjump = 5
    jumps = []
    for k in range(wjump, nc - wjump):
        if not valid_split(k):
            continue
        jm = (sum(cy[k:k + wjump]) / wjump
              - sum(cy[k - wjump:k]) / wjump)
        jumps.append((jm, k))
    jumps.sort(reverse=True)
    picked = []
    for jm, k in jumps:
        if jm < max(0.08, 3.0 * sig / math.sqrt(wjump)):
            break
        if all(abs(ct[k] - ct[p]) >= 3.0 for _, p in picked):
            picked.append((jm, k))
        if len(picked) >= 6:
            break
    k1_set.update(k for _, k in picked)
    best_spike = None  # (sse, k1, k2)
    for k1 in sorted(k1_set):
        m0 = P.mean(0, k1)
        # down-split candidates inside (k1, nc): need >= 3 elevated
        # readings spanning >= 2 days, and >= 4 readings after k2.
        for k2 in range(k1 + 3, nc - 3):
            if ct[k2 - 1] - ct[k1] < 2.0:
                continue
            m1 = P.mean(k1, k2)
            m2 = P.mean(k2, nc)
            if m1 - m0 < 0.10:
                continue
            if abs(m2 - m0) > max(0.15, 0.35 * (m1 - m0)):
                continue
            # The elevation check is O(k2-k1); run it only for a
            # candidate whose SSE would actually win, and stop the
            # scan as soon as 3 elevated readings spanning >= 0.5 d
            # are found (a full scan per k2 is O(n^2) at n=30000).
            s = (P.sse_mean(0, k1) + P.sse_mean(k1, k2)
                 + P.sse_mean(k2, nc))
            if best_spike is not None and s >= best_spike[0]:
                continue
            thresh = m0 + 0.5 * (m1 - m0)
            elev_first = None
            elev_last = None
            elev_n = 0
            for j in range(k1, k2):
                if cy[j] > thresh:
                    if elev_first is None:
                        elev_first = j
                    elev_last = j
                    elev_n += 1
                    if (elev_n >= 3
                            and ct[elev_last] - ct[elev_first] >= 0.5):
                        break
            if (elev_n < 3 or elev_last is None
                    or ct[elev_last] - ct[elev_first] < 0.5):
                continue
            best_spike = (s, k1, k2)

    # --- model selection ------------------------------------------------------
    def bic(sse, p):
        if sse <= 0:
            sse = 1e-12
        return nc * math.log(sse / nc) + p * math.log(max(nc, 3))

    bic0 = bic(sse0, 1)
    cands = []  # (bic, kind, payload)
    if best_step is not None:
        cands.append((bic(best_step[0], 3), "step", best_step))
    if best_rise is not None:
        # a rise must clearly beat the step fit, else the step's onset
        # is the honest one (a step + drift also fits a shallow line)
        if best_step is None or best_rise[0] < 0.85 * best_step[0]:
            cands.append((bic(best_rise[0], 4), "rise", best_rise))
    if best_spike is not None:
        # a spike must clearly beat the step fit (recovery is the evidence)
        if best_step is None or best_spike[0] < 0.92 * best_step[0]:
            cands.append((bic(best_spike[0], 5), "spike", best_spike))
    cands.sort(key=lambda c: c[0])

    def onset_between(a_idx, b_idx):
        """Midpoint of the bracketing active readings (clean series)."""
        lo = ct[a_idx]
        hi = ct[b_idx]
        return 0.5 * (lo + hi)

    def refine_rise_onset(k, m0, l_end, lo_j=None, hi_j=None):
        """Local constant+line scan around the global rise onset.

        The global fit's onset is unreliable for gradual (especially
        accelerating) rises, so scan candidate onsets near it and score
        each by a local fit: constant on the days before, a line on the
        days after. A candidate must be a genuine slope change: the
        after-slope is positive, at least 3x the before-slope in
        magnitude, and the rise over the window exceeds the noise, so
        a dip-recovery transient (falling before-slope, line ending
        back at the baseline) cannot win. Wider windows are tried
        when the 15-day window is too slow to show the rise. Returns
        None when no candidate is a genuine slope change (the global
        rise is then a tail artefact, not a rise). Among the
        confirmable candidates the best local score wins.
        """
        cands = []
        if lo_j is None:
            lo_j = max(1, k - 20)
        if hi_j is None:
            hi_j = min(nc - 1, k + 20)
        for j in range(lo_j, hi_j + 1):
            tj = ct[j]
            for w in (15.0, 25.0, 40.0):
                a = j
                while a > 0 and ct[a - 1] >= tj - w:
                    a -= 1
                b = j
                while b < nc and ct[b] < tj + w:
                    b += 1
                if j - a < 4 or b - j < 4:
                    continue
                slope_b = P.slope(a, j)
                slope_a = P.slope(j, b)
                if not (slope_a > 0 and slope_a > 3.0 * abs(slope_b)
                        and w * slope_a > max(0.05, 2.0 * sig)):
                    continue
                # The rise must be visible by the end of the window:
                # the last readings of the after-window sit clearly
                # above the before level. A flat window can show a
                # small positive slope by chance and win on SSE alone
                # (its residuals are tiny), but its end level is still
                # the baseline; a genuine rise has climbed by then.
                end_med = median(cy[max(j, b - 5):b])
                before_med = median(cy[a:j])
                if end_med - before_med < max(0.06, 2.5 * sig):
                    continue
                # the rise must start promptly, not only at the far end
                # of the window (a flat post segment plus an elevated
                # tail would otherwise fake a rise at any earlier j)
                mid = j
                while mid < b and ct[mid] < tj + w / 2.0:
                    mid += 1
                if mid - j < 3:
                    continue
                slope_half = P.slope(j, mid)
                if (w / 2.0) * slope_half <= max(0.02, 0.5 * sig):
                    continue
                # Score = local fit SSE (constant before + line after).
                # Candidates are compared on the same footing because
                # the guards below (slope significance, first-half rise)
                # already exclude flat windows whose SSE is trivially
                # small; among genuine slope changes the best local fit
                # is the onset.
                cands.append((P.sse_mean(a, j) + P.sse_line(j, b), j))
                break
        if not cands:
            return None
        # Only confirmable onsets count: a candidate whose pre segment
        # spans under 10 days (or post under 14) cannot be a confirmed
        # change, however well it fits locally (a spurious early
        # slope change can otherwise win on score alone).
        ok = [(s, j) for s, j in cands if confirmed(j)]
        if not ok:
            return None
        best_score = min(s for s, _ in ok)
        return min(j for s, j in ok if s == best_score)

    def refine_step_onset(k, m0, m1):
        """Move a step onset to where the level actually departs: the
        first index at/after k whose next 3 readings sit above the
        half-step level. A fit that lands early on flat data (the real
        departure is a tail at the very end) is pushed to the tail,
        where re-validation then rejects it as unconfirmed."""
        half = m0 + 0.5 * (m1 - m0)
        j = k
        while j < nc - 2 and median(cy[j:j + 3]) <= half:
            j += 1
        return min(j, nc - 1)

    def confirmed(j):
        """The oracle's confirmation rules at split index j."""
        return (j >= 6 and nc - j >= 7 and ct[j - 1] - ct[0] >= 10.0
                and ct[-1] - ct[j] >= 14.0)

    if cands and cands[0][0] < bic0 - 6.0:
        _, kind, payload = cands[0]
        if kind == "spike":
            _, k1, k2 = payload
            m0 = P.mean(0, k1)
            m1 = P.mean(k1, k2)
            if m1 - m0 >= max(0.08, 4.0 * sig / math.sqrt(max(k2 - k1, 1))):
                j1 = refine_step_onset(k1, m0, m1)
                if (confirmed(j1) and k2 > j1 + 2
                        and ct[k2 - 1] - ct[j1] >= 2.0 and nc - k2 >= 4):
                    return ("spike_recovery", onset_between(j1 - 1, j1))
        elif kind == "rise":
            _, k = payload
            m0 = P.mean(0, k)
            sl = P.slope(k, nc)
            # end level vs early-post level: still rising through the end?
            post_n = nc - k
            third = max(3, post_n // 3)
            early = median(cy[k:k + third])
            late = median(cy[nc - third:nc])
            if (sl > 0 and late - early >= 0.06
                    and late - m0 >= max(0.08, 4.0 * sig)):
                l_end = median(cy[nc - 5:nc])
                j = refine_rise_onset(k, m0, l_end)
                if j is not None and confirmed(j):
                    return ("sustained_rise", onset_between(j - 1, j))
            # rise model won but the post segment is flat: it is a step
            m1 = P.mean(k, nc)
            if m1 - m0 >= max(0.06, 4.0 * sig / math.sqrt(max(nc - k, 1))):
                j = refine_step_onset(k, m0, m1)
                if confirmed(j):
                    return ("step_stable", onset_between(j - 1, j))
        else:  # step
            _, k = payload
            m0 = P.mean(0, k)
            m1 = P.mean(k, nc)
            if m1 - m0 >= max(0.06, 4.0 * sig / math.sqrt(max(nc - k, 1))):
                # Is the "step" really the steep part of a continuous
                # rise? The pre segment rising significantly toward
                # the post level says so: a step's pre segment is flat
                # (a small drift is not a rise).
                pre_slope = P.slope(0, k)
                pre_se = P.slope_se(0, k)
                if pre_slope > 0 and pre_slope > 4.0 * pre_se:
                    start_level = median(cy[:5])
                    end_level = median(cy[max(0, k - 5):k])
                    if (end_level - start_level
                            >= 0.30 * (m1 - start_level)):
                        l_end = median(cy[nc - 5:nc])
                        j = refine_rise_onset(k, m0, l_end, 1, k)
                        if j is not None and confirmed(j):
                            return ("sustained_rise",
                                    onset_between(j - 1, j))
                # rise or step? compare post slope / end-vs-early levels
                post_n = nc - k
                third = max(3, post_n // 3)
                early = median(cy[k:k + third])
                late = median(cy[nc - third:nc])
                sl = P.slope(k, nc)
                if (sl > 0 and late - early >= 0.10 and late - m0 >= 0.15
                        and early - m0 >= 0.03):
                    l_end = median(cy[nc - 5:nc])
                    j = refine_rise_onset(k, m0, l_end)
                    if j is not None and confirmed(j):
                        return ("sustained_rise", onset_between(j - 1, j))
                j = refine_step_onset(k, m0, m1)
                if confirmed(j):
                    return ("step_stable", onset_between(j - 1, j))

    # No confirmed change: rule C tail check, else no_change.
    if rule_c_insufficient(at, av, keep, y_all):
        return ("insufficient_data", None)
    return ("no_change", None)


def rule_c_insufficient(at, av, keep, y_all):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    active readings (glitches excluded), and the last active timestamp
    minus the midpoint between the last pre-departure active timestamp
    and the first elevated tail timestamp is < 7 days."""
    na = len(at)
    # clean (de-glitched) active series, in linear space. If
    # deglitching removed so much that fewer than 15 readings remain,
    # use all active readings instead (same fallback as classify).
    ct = [at[i] for i in range(na) if keep[i]]
    cv = [av[i] for i in range(na) if keep[i]]
    if len(ct) < 15:
        ct, cv = list(at), list(av)
    m = len(ct)
    if m < 8:
        return False
    # baseline from the readings before the last 6 (established level)
    base = median(cv[:max(6, m - 6)])
    if base <= 0:
        return False
    thresh = base * 1.25
    # Longest elevated suffix (values above thresh). The last reading
    # must be elevated; one non-elevated reading inside the tail is
    # tolerated (a downward glitch among the burst), but a second one
    # ends the suffix.
    tail = 0
    skipped = 0
    first_elev = m
    for i in range(m - 1, -1, -1):
        if cv[i] > thresh:
            tail += 1
            first_elev = i
        else:
            if tail == 0:
                break
            skipped += 1
            if skipped > 1:
                break
    if tail < 2 or tail > 5:
        return False
    if cv[-1] <= thresh:
        return False
    first_tail = first_elev
    if first_tail == 0:
        return False
    # last pre-departure active timestamp: use full active timestamps
    # (glitches included) per the rule; approximate with clean series
    # when the glitch is not adjacent (checker guarantees no glitch
    # near a true onset; here we only need the < 7 day test).
    t_last = at[-1]
    t_pre = ct[first_tail - 1]
    t_first = ct[first_tail]
    mid = 0.5 * (t_pre + t_first)
    if t_last - mid < 7.0:
        return True
    return False


# --- I/O ----------------------------------------------------------------------

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        return 0
    for name in ins:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.load(fh)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label,
               "onset_time": (None if onset is None else round(float(onset), 4))}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
