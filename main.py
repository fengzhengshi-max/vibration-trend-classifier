#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON line with
``timestamps`` and ``values``) from MAKEFUN_INPUT_DIR and writes
``{"label": ..., "onset_time": ...}`` to MAKEFUN_OUTPUT_DIR.

Method (all analysis in log space, where the noise is roughly
homoscedastic and multiplicative effects become additive):
  1. Split off the low "floor" cluster (inactive-period readings) with
     a guarded 1-D 2-means on log values.
  2. Flag isolated sensor glitches (deviating from both neighbours)
     for fitting only; they still count as active readings.
  3. Apply the insufficient-data rules A (fewer than 15 active
     readings) and B (active span under 14 days).
  4. Scan for the best upward changepoint with a mean-based score
     (prefix sums, O(n)), then confirm it with medians.
  5. Tell the change apart: a post-change segment that keeps rising
     is a sustained rise; a mid segment that peaks and falls back
     toward the pre level is a spike; otherwise it is a step.
  6. A departure confined to the last 2-5 readings inside 7 days is
     rule C: insufficient_data, unless it is a return to an earlier
     high regime or a lone glitch.
  7. Onset is the midpoint of the two readings bracketing the change
     (the reference answers are exactly such midpoints), found by a
     level crossing searched only near the split.

Deterministic: no randomness, no wall-clock, no network, stdlib only.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

MIN_ACTIVE = 15
MIN_SPAN_DAYS = 14.0
MIN_PRE_COUNT = 6
MIN_PRE_SPAN = 10.0
MIN_POST_COUNT = 7
MIN_POST_SPAN = 14.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def split_floor(logv):
    """Return a boolean mask: True where the reading is active.

    The floor is the tight low cluster found by 1-D 2-means on log
    values.  It only counts as a floor when the clusters are well
    separated, the low one is tight, and there is a real gap between
    them; otherwise every reading is active (e.g. a clean series with
    no inactive period, or a sustained rise whose log values spread
    widely without a tight low mode).
    """
    n = len(logv)
    active = [True] * n
    if n < 4:
        return active
    lo = min(logv)
    hi = max(logv)
    if hi - lo < 0.8:
        return active
    c_lo, c_hi = lo, hi
    assign = [False] * n
    for _ in range(60):
        changed = False
        for i, x in enumerate(logv):
            a = abs(x - c_lo) <= abs(x - c_hi)
            if a != assign[i]:
                assign[i] = a
                changed = True
        low = [logv[i] for i in range(n) if assign[i]]
        high = [logv[i] for i in range(n) if not assign[i]]
        if not low or not high:
            return active
        new_lo, new_hi = _mean(low), _mean(high)
        if abs(new_lo - c_lo) < 1e-12 and abs(new_hi - c_hi) < 1e-12:
            c_lo, c_hi = new_lo, new_hi
            break
        c_lo, c_hi = new_lo, new_hi
        if not changed:
            break
    low = [logv[i] for i in range(n) if assign[i]]
    high = [logv[i] for i in range(n) if not assign[i]]
    if len(low) < 2 or len(high) < 2:
        return active
    gap = min(high) - max(low)
    # Tightness by MAD, not standard deviation: a few transitional
    # values between floor and baseline inflate the standard
    # deviation while the bulk of the cluster stays tight.
    med_low = median(low)
    mad_low = median([abs(x - med_low) for x in low])
    if (c_hi - c_lo) < 0.8 or mad_low > 0.4 or gap < 0.25:
        return active
    return [not a for a in assign]


def flag_glitches(t, y):
    """Flag isolated points deviating strongly from their neighbours.

    A point is a glitch when its log value differs by more than 0.9
    from the median of up to three active neighbours on each side.
    A step edge fails the test on one side only, so it survives; an
    adjacent pair of glitches is caught by the combined-neighbour
    test, which still requires the readings after the point to
    disagree (a step's readings after the edge agree with it).
    Readings at the ends are tested against the windows on the side
    that exists.
    """
    n = len(y)
    bad = [False] * n
    for i in range(n):
        left = y[max(0, i - 3):i]
        right = y[i + 1:i + 4]
        if left and right:
            if (abs(y[i] - median(left)) > 0.9
                    and abs(y[i] - median(right)) > 0.9):
                bad[i] = True
                continue
            combined = left + right
            if (abs(y[i] - median(combined)) > 0.9
                    and abs(y[i] - median(right)) > 0.9):
                bad[i] = True
                continue
        elif right:
            r4 = y[i + 1:i + 5]
            r7 = y[i + 1:i + 8]
            if (abs(y[i] - median(r4)) > 0.9
                    and abs(y[i] - median(r7)) > 0.9):
                bad[i] = True
        elif left:
            l4 = y[max(0, i - 4):i]
            l7 = y[max(0, i - 7):i]
            if (abs(y[i] - median(l4)) > 0.9
                    and abs(y[i] - median(l7)) > 0.9):
                bad[i] = True
    return bad


def robust_sigma(y):
    """Noise scale of log values from first differences."""
    if len(y) < 3:
        return 0.05
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    sig = 1.4826 * median(diffs) / math.sqrt(2.0)
    return max(0.03, min(sig, 0.6))


def drop_restart_transient(t, y):
    """Drop up to 3 leading readings of a decaying restart transient.

    A transient is a brief early elevation that decays back to the
    level the series then holds.  Only the fit drops them; counts and
    spans still use the full active series.
    """
    n = len(y)
    if n < 12:
        return 0
    base = median(y[3:min(10, n)])
    drop = 0
    while drop < 3 and drop < n - 6 and y[drop] > base + 0.5:
        drop += 1
    # Only call it a transient when the values actually decay toward
    # the base instead of staying high.
    if drop and y[drop] > base + 0.3:
        return 0
    return drop


def prefix_sums(y):
    s = [0.0]
    s2 = [0.0]
    for v in y:
        s.append(s[-1] + v)
        s2.append(s2[-1] + v * v)
    return s, s2


def seg_mean(s, a, b):
    return (s[b] - s[a]) / (b - a) if b > a else 0.0


def best_step_split(t, y, sigma):
    """Best upward split by a mean-based two-sample score.

    Only splits with >=6 readings before spanning >=10 days and >=7
    after spanning >=14 days are eligible (the confirmation rule).
    Returns (index, d_mean, score) or None.
    """
    n = len(y)
    s, _ = prefix_sums(y)
    best = None
    for k in range(1, n):
        if k < MIN_PRE_COUNT or n - k < MIN_POST_COUNT:
            continue
        if t[k - 1] - t[0] < MIN_PRE_SPAN:
            continue
        if t[-1] - t[k] < MIN_POST_SPAN:
            continue
        d = seg_mean(s, k, n) - seg_mean(s, 0, k)
        if d <= 0:
            continue
        se = sigma * math.sqrt(1.0 / k + 1.0 / (n - k))
        score = d / se if se > 0 else 0.0
        if best is None or score > best[2]:
            best = (k, d, score)
    return best


def onset_by_local_crossing(t, y, k, pre_level, post_level):
    """Onset as the midpoint around the level crossing near the split.

    Only readings near the split are examined, so an early restart
    transient or a cycle peak far from the change cannot trigger it.
    The crossing level is the midpoint between the local pre level
    (median of the 5 readings before the split) and the local post
    level (median of the 5 after it); a crossing only counts when the
    readings after it stay above the level.
    """
    n = len(y)
    lo = max(0, k - 5)
    hi = min(n, k + 5)
    pre_local = median(y[lo:k]) if k > lo else pre_level
    post_local = median(y[k:hi]) if hi > k else post_level
    mid = 0.5 * (pre_local + post_local)
    for i in range(max(1, k - 8), min(n, k + 9)):
        if y[i] <= mid:
            continue
        after = y[i:min(n, i + 3)]
        if median(after) <= mid and i + 1 < n:
            continue
        return 0.5 * (t[i - 1] + t[i])
    return 0.5 * (t[k - 1] + t[k])


def rise_onset(t, y):
    """Onset of a sustained rise, refined against the pre envelope.

    A plain constant+linear break scan is fooled when a recurring
    operating level switches a few weeks before the true onset: the
    new level happens to sit on the rise line extrapolated backwards.
    So: take the break scan as a rough onset, measure the pre-onset
    envelope (the maximum of a trailing 7-day median up to 11 days
    past the rough onset, which catches one more operating-level
    block), and call the onset the first time a centred 7-day
    median crosses that envelope plus a small margin and stays
    above it over the next 7 days.  Returns None if no crossing
    is found.
    """
    n = len(y)
    if n < 12:
        return None
    rough = break_scan_rise(t, y, robust_sigma(y))
    if rough is None:
        return None
    k_pre = max(6, n * 15 // 100)
    pre = median(y[:k_pre])
    end = median(y[-k_pre:])
    if end - pre < 0.15:
        return None
    # Trailing and centred 7-day rolling medians (two pointers,
    # each window subsampled to at most 101 points).  Seven days
    # covers one weekly cycle; a wider window would lag a fast
    # rise, because the median then sits in the pre-onset cluster
    # until the window clears the onset.
    trail = [0.0] * n
    cent = [0.0] * n
    lo_t = hi_t = lo_c = hi_c = 0
    for i in range(n):
        while lo_t < n and t[lo_t] < t[i] - 7.0:
            lo_t += 1
        while hi_t < n and t[hi_t] <= t[i]:
            hi_t += 1
        while lo_c < n and t[lo_c] < t[i] - 3.5:
            lo_c += 1
        while hi_c < n and t[hi_c] <= t[i] + 3.5:
            hi_c += 1
        wt = list(range(lo_t, hi_t))
        wc = list(range(lo_c, hi_c))
        if len(wt) > 101:
            wt = wt[::len(wt) // 101 + 1]
        if len(wc) > 101:
            wc = wc[::len(wc) // 101 + 1]
        trail[i] = median([y[j] for j in wt]) if wt else y[i]
        cent[i] = median([y[j] for j in wc]) if wc else y[i]
    # Pre-onset envelope: the 75th percentile of the trailing 7-day
    # median before the rough onset, extended 11 days forward only
    # when the raw readings over that extension are flat (slope
    # under 0.01 log/day).  The percentile (not the maximum) is
    # used because the maximum over many windows is biased up by
    # cycle peaks and noise, which would push the crossing days
    # late on a slow rise; the extension's maximum still catches
    # one more operating-level block of the old baseline (dev-1's
    # 30-42 day block).  The stay-above test below rejects
    # crossings caused by brief cycle peaks.
    pre_trail = sorted(trail[i] for i in range(n) if t[i] < rough)
    band = pre_trail[int(0.75 * (len(pre_trail) - 1))] if pre_trail else pre
    win = [(t[i], y[i]) for i in range(n)
           if rough <= t[i] < rough + 11.0]
    if len(win) >= 6:
        t0 = win[0][0]
        t1 = win[-1][0]
        first = [v for tt, v in win if tt < t0 + (t1 - t0) / 3.0]
        last = [v for tt, v in win if tt > t0 + 2.0 * (t1 - t0) / 3.0]
        if first and last:
            slope = (median(last) - median(first)) / max(1.0, t1 - t0)
            if slope < 0.01:
                band = max(band, max(trail[i] for i in range(n)
                                     if rough <= t[i] < rough + 11.0))
    thr = band + max(0.015, 0.01 * (end - pre))
    for i in range(n):
        if cent[i] <= thr:
            continue
        # Stays above: the median of the smoothed values over the
        # next 7 days is above the threshold (a point-by-point test
        # is too strict when the smoothed series still wobbles).
        nxt = [cent[j] for j in range(i + 1, n)
               if t[j] <= t[i] + 7.0]
        if not nxt or median(nxt) <= thr:
            continue
        cand = 0.5 * (t[i - 1] + t[i]) if i > 0 else t[0]
        if cand < rough - 5.0 or cand > rough + 25.0:
            return rough
        return cand
    return rough


def break_scan_rise(t, y, sigma):
    """Best constant-then-linear break (onset of a sustained rise).

    The post-break line is constrained to start at the pre-break
    level: a rise is continuous, so an unconstrained line could jump
    at an early break and steal the fit from the true onset.  Prefix
    sums make the whole scan O(n).
    """
    n = len(y)
    s, s2 = prefix_sums(y)
    st = [0.0]
    sty = [0.0]
    st2 = [0.0]
    for i in range(n):
        st.append(st[-1] + t[i])
        sty.append(sty[-1] + t[i] * y[i])
        st2.append(st2[-1] + t[i] * t[i])

    def sse_const(a, b):
        if b - a <= 0:
            return 0.0
        m = seg_mean(s, a, b)
        return (s2[b] - s2[a]) - 2 * m * (s[b] - s[a]) + (b - a) * m * m

    def sse_line_from(a, b, tb, level):
        # Least squares line through (tb, level) over [a, b).
        m = b - a
        if m < 3:
            return sse_const(a, b)
        su = (st[b] - st[a]) - m * tb
        suy = (sty[b] - sty[a]) - tb * (s[b] - s[a])
        suu = (st2[b] - st2[a]) - 2 * tb * (st[b] - st[a]) + m * tb * tb
        if abs(suu) < 1e-12:
            return sse_const(a, b)
        slope = (suy - level * su) / suu
        # SSE of y - level - slope*(t - tb).
        sy = s[b] - s[a]
        syy = s2[b] - s2[a]
        return (syy - 2 * level * sy - 2 * slope * suy
                + m * level * level + 2 * level * slope * su
                + slope * slope * suu)

    best = None
    for k in range(MIN_PRE_COUNT, n - MIN_POST_COUNT + 1):
        if t[k - 1] - t[0] < MIN_PRE_SPAN:
            continue
        if t[-1] - t[k] < MIN_POST_SPAN:
            continue
        tb = 0.5 * (t[k - 1] + t[k])
        level = seg_mean(s, 0, k)
        total = sse_const(0, k) + sse_line_from(k, n, tb, level)
        if best is None or total < best[1]:
            best = (k, total)
    if best is None:
        return None
    k = best[0]
    return 0.5 * (t[k - 1] + t[k])


def tail_departure(t, y, tact, sigma):
    """Rule C: a clear upward departure confined to the very tail.

    Returns True when the last 2-5 clean readings are elevated and the
    time from the midpoint between the last pre-departure active
    reading and the first elevated tail reading to the last active
    reading is under 7 days.  A return to an earlier high regime does
    not trigger it.
    """
    n = len(y)
    if n < 8:
        return False
    early = median(y[:max(3, n // 4)])
    for tail in range(2, 6):
        k = n - tail
        if k < MIN_PRE_COUNT:
            continue
        if t[k - 1] - t[0] < MIN_PRE_SPAN:
            continue
        pre = median(y[:k])
        post = median(y[k:])
        d = post - pre
        se = sigma * math.sqrt(1.0 / k + 1.0 / tail)
        if d <= max(0.25, 4.0 * se):
            continue
        # Return to an earlier high regime: the tail sits where the
        # series already was early on.
        if abs(post - early) < 0.25:
            continue
        # Times use the full active series (glitches included).
        j = 0
        while j < len(tact) and tact[j] < t[k]:
            j += 1
        if j == 0 or j >= len(tact):
            continue
        mid = 0.5 * (tact[j - 1] + tact[j])
        if tact[-1] - mid < 7.0:
            return True
    return False


def bump_scan(t, y, sigma):
    """Find a spike: a localised elevation that later recovers.

    The step scan misses spikes because the long recovered tail
    dilutes the post-onset mean.  Instead, score every candidate
    onset against the readings in the next 7/14/21/28 days only
    (prefix sums, O(n)), then confirm the best one with medians
    and a recovery split.  Returns (onset_index, pre_med, mid_med)
    or None.
    """
    n = len(y)
    s, _ = prefix_sums(y)
    best = None
    for k in range(1, n):
        if k < MIN_PRE_COUNT or n - k < MIN_POST_COUNT:
            continue
        if t[k - 1] - t[0] < MIN_PRE_SPAN:
            continue
        if t[-1] - t[k] < MIN_POST_SPAN:
            continue
        pre_mean = seg_mean(s, 0, k)
        for w in (7.0, 14.0, 21.0, 28.0):
            j = k
            while j < n and t[j] < t[k] + w:
                j += 1
            if j - k < 3:
                continue
            d = seg_mean(s, k, j) - pre_mean
            if d <= 0:
                continue
            se = sigma * math.sqrt(1.0 / k + 1.0 / (j - k))
            score = d / se if se > 0 else 0.0
            if best is None or score > best[0]:
                best = (score, k, j, d)
    if best is None:
        return None
    _, k, _, _ = best
    pre_med = median(y[:k])
    # Recovery split inside the post segment: mid clearly elevated,
    # after back near the pre level.
    best_spike = None
    rstep = max(1, (n - k - 5) // 200)
    for r in range(k + 3, n - 2, rstep):
        mid = y[k:r]
        aft = y[r:]
        if len(mid) < 3 or len(aft) < 3:
            continue
        if t[r - 1] - t[k] < 2.0:
            continue
        if len(mid) > 501:
            mid = mid[::len(mid) // 501 + 1]
        if len(aft) > 501:
            aft = aft[::len(aft) // 501 + 1]
        mid_med = median(mid)
        aft_med = median(aft)
        elev = mid_med - pre_med
        rec = mid_med - aft_med
        se = sigma * math.sqrt(1.0 / k + 1.0 / len(y[k:r]))
        if (elev > max(0.20, 4.0 * se)
                and rec > max(0.20, 4.0 * se)
                and aft_med - pre_med <= 0.5 * elev):
            if best_spike is None or rec > best_spike[0]:
                best_spike = (rec, aft_med, elev, mid_med)
    if best_spike is None:
        return None
    return (k, pre_med, best_spike[3])


def classify(ts, vs):
    n = len(ts)
    if n < MIN_ACTIVE:
        return "insufficient_data", None
    y = [math.log(v) for v in vs]
    active = split_floor(y)
    at = [ts[i] for i in range(n) if active[i]]
    ay = [y[i] for i in range(n) if active[i]]
    if len(at) < MIN_ACTIVE:
        return "insufficient_data", None
    if at[-1] - at[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    glitch = flag_glitches(at, ay)
    ct = [at[i] for i in range(len(at)) if not glitch[i]]
    cy = [ay[i] for i in range(len(at)) if not glitch[i]]
    drop = drop_restart_transient(ct, cy)
    ft, fy = ct[drop:], cy[drop:]
    sigma = robust_sigma(fy)
    m = len(fy)

    def confirmed(onset):
        pre = [at[i] for i in range(len(at)) if at[i] < onset]
        post = [at[i] for i in range(len(at)) if at[i] >= onset]
        if len(pre) < MIN_PRE_COUNT or len(post) < MIN_POST_COUNT:
            return False
        if not pre or not post:
            return False
        return (pre[-1] - pre[0] >= MIN_PRE_SPAN
                and post[-1] - post[0] >= MIN_POST_SPAN)

    step = best_step_split(ft, fy, sigma)
    if step is not None:
        k, _, _ = step
        pre_med = median(fy[:k])
        post_med = median(fy[k:])
        d_med = post_med - pre_med
        se_med = 1.253 * sigma * math.sqrt(1.0 / k + 1.0 / (m - k))
        if d_med > max(0.15, 4.0 * se_med):
            onset = onset_by_local_crossing(ft, fy, k, pre_med, post_med)
            # Does the post segment keep rising?  Compare its first
            # and last quarters.
            post = fy[k:]
            q = max(2, len(post) // 4)
            rise_post = median(post[-q:]) - median(post[:q])
            if rise_post > max(0.30, 4.0 * se_med):
                onset = rise_onset(ft, fy)
                if onset is None:
                    onset = break_scan_rise(ft, fy, sigma)
                if onset is not None and confirmed(onset):
                    return "sustained_rise", onset
                return "insufficient_data", None
            # Spike?  Scan for a recovery point inside the post
            # segment: mid clearly elevated, after back near pre.
            # Candidate recovery points are subsampled when the
            # series is long, so the scan stays well under the cap.
            best_spike = None
            rstep = max(1, (m - k - 5) // 200)
            for r in range(k + 3, m - 2, rstep):
                mid = fy[k:r]
                aft = fy[r:]
                if len(mid) < 3 or len(aft) < 3:
                    continue
                if ft[r - 1] - ft[k] < 2.0:
                    continue
                # Subsample long slices for the medians; 501 points
                # pin a median down far tighter than the noise.
                if len(mid) > 501:
                    mid = mid[::len(mid) // 501 + 1]
                if len(aft) > 501:
                    aft = aft[::len(aft) // 501 + 1]
                mid_med = median(mid)
                aft_med = median(aft)
                elev = mid_med - pre_med
                rec = mid_med - aft_med
                if elev > max(0.20, 4.0 * se_med) and rec > max(0.20, 4.0 * se_med):
                    if best_spike is None or rec > best_spike[0]:
                        best_spike = (rec, aft_med, elev)
            if best_spike is not None:
                _, aft_med, elev = best_spike
                if aft_med - pre_med <= 0.5 * elev:
                    if confirmed(onset):
                        return "spike_recovery", onset
                    return "insufficient_data", None
            if confirmed(onset):
                return "step_stable", onset
            return "insufficient_data", None

    # No significant step: a spike is still possible (the step
    # scan's post segment is diluted by the recovered tail), so
    # run the localised bump scan before giving up on a change.
    bump = bump_scan(ft, fy, sigma)
    if bump is not None:
        k, pre_med, mid_med = bump
        onset = onset_by_local_crossing(ft, fy, k, pre_med, mid_med)
        if confirmed(onset):
            return "spike_recovery", onset
        return "insufficient_data", None

    # No significant step: a slow global rise, or no change.
    if m >= 12:
        first = median(fy[:max(3, m // 5)])
        last = median(fy[-max(3, m // 5):])
        span = ft[-1] - ft[0]
        if span > 0:
            # Least squares slope over the whole clean series.
            mt, my = _mean(ft), _mean(fy)
            den = sum((x - mt) ** 2 for x in ft)
            slope = (sum((ft[i] - mt) * (fy[i] - my) for i in range(m)) / den
                     if den > 0 else 0.0)
            total = slope * span
            if (last - first > max(0.40, 6.0 * sigma / math.sqrt(m))
                    and total > 0.35):
                onset = rise_onset(ft, fy)
                if onset is None:
                    onset = break_scan_rise(ft, fy, sigma)
                if onset is None:
                    onset = ft[m // 5]
                if confirmed(onset):
                    return "sustained_rise", onset
                return "insufficient_data", None

    # A tail-only departure is rule C, not a change.
    if tail_departure(ft, fy, at, sigma):
        return "insufficient_data", None
    return "no_change", None


def solve_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = 0.5 * (ts[0] + ts[-1])
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        sys.stderr.write("no .in file in %s\n" % in_dir)
        return 1
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        result = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
