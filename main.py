"""Exact 0/1 knapsack solver for the make.fun Knapsack Blitz bounty.

Reads a batch of cases from /input/<id>.in and writes one answer per case
to /output/<id>.out.  Pure Python 3.13 standard library, no network.

Method per case (cheapest exact method wins):
  * everything fits            -> sum of values
  * n <= 30                    -> meet in the middle
  * n * W small                -> DP over capacities (sliced list updates)
  * n * total value small      -> DP over values (sliced list updates)
Before the DP/MITM dispatch, a Lagrangian relaxation fixes items that
cannot be in (or out of) any solution beating the current lower bound,
and a branch-and-bound with a fractional upper bound tries to close the
reduced problem outright.  A case that meets one of the four bounds in
RULES.txt always has a fast exact method available.

Dispatch table (costs are rough work estimates on the reduced problem):
  cap   = n_kept * W_left        (DP over capacities)
  val   = n_kept * min(V_kept, ub_left)  (DP over values)
  mitm  = 2 ** ceil(n_kept / 2)  (meet in the middle, n_kept <= 30)
The method with the smallest estimate runs.  A second Lagrangian pass
runs first when the branch-and-bound improved the lower bound and more
than 20 items are still undecided.
"""

import os
import sys

from itertools import repeat
from operator import add


def sort_by_density(items):
    """Sort (weight, value) pairs by value/weight, descending, exactly.

    A float sort first (fast), then an insertion pass that repairs the
    order with cross-multiplication, so two densities that are distinct
    but round to the same float can never end up swapped.  The bounds in
    the reduction and in branch-and-bound rely on densities being
    non-increasing.
    """
    items.sort(key=lambda it: it[1] / it[0], reverse=True)
    n = len(items)
    for i in range(1, n):
        wi, vi = items[i]
        if items[i - 1][1] * wi < vi * items[i - 1][0]:
            j = i - 1
            while j >= 0 and items[j][1] * wi < vi * items[j][0]:
                items[j + 1] = items[j]
                j -= 1
            items[j + 1] = (wi, vi)


def lagrangian_reduce(items, W, init_lb):
    """Shrink a density-sorted problem with a Lagrangian fixing test.

    items must be sorted by density descending, every weight <= W and
    every value > 0.  Returns (kept, new_W, fixed_v, lb, sub_ub, solved,
    answer): kept items still undecided, new_W the capacity left after
    the fixed-in items, fixed_v their value, lb a lower bound on the
    whole problem, sub_ub an upper bound on the kept subproblem.  When
    solved is True, answer is the exact optimum of the whole problem.

    The test is the classic one: with the greedy break item b, the
    fractional upper bound is v_bar + r * v_b / w_b.  Forcing an item
    that the greedy took out of the solution lowers that bound by a
    known amount; if the lowered bound cannot beat lb, the item must be
    in.  Forcing an item the greedy left out in raises the bound; if it
    still cannot beat lb, the item must be out.
    """
    if not items:
        return [], 0, 0, init_lb, 0, True, init_lb
    n = len(items)
    r = W
    v_bar = 0
    b = 0
    while b < n and items[b][0] <= r:
        r -= items[b][0]
        v_bar += items[b][1]
        b += 1
    if b == n:
        return [], 0, v_bar, v_bar, 0, True, v_bar

    wb, vb = items[b]
    ub = v_bar + (r * vb) // wb

    lb = init_lb if init_lb > v_bar else v_bar
    # Second lower bound: greedy fill of the items after the break item.
    r2 = r
    v2 = v_bar
    for k in range(b + 1, n):
        wk, vk = items[k]
        if wk <= r2:
            r2 -= wk
            v2 += vk
    if v2 > lb:
        lb = v2
    # Third lower bound: swap the last taken item out, take the break
    # item instead, then greedy-fill the rest.
    if b >= 1:
        r3 = r + items[b - 1][0]
        if wb <= r3:
            v3 = v_bar - items[b - 1][1] + vb
            r3 -= wb
            for k in range(b + 1, n):
                wk, vk = items[k]
                if wk <= r3:
                    r3 -= wk
                    v3 += vk
            if v3 > lb:
                lb = v3
    mv = 0
    for _, v in items:
        if v > mv:
            mv = v
    if mv > lb:
        lb = mv

    if ub <= lb:
        return [], 0, lb, lb, 0, True, lb

    # Scaled bounds: s is ub * wb, thresh is (lb + 1) * wb.
    s = wb * v_bar + r * vb
    thresh = (lb + 1) * wb
    fixed_v = 0
    new_W = W
    kept = []
    for idx in range(b):
        wi, vi = items[idx]
        if s - vi * wb + vb * wi < thresh:
            fixed_v += vi
            new_W -= wi
        else:
            kept.append((wi, vi))
    kept.append((wb, vb))
    for idx in range(b + 1, n):
        wi, vi = items[idx]
        if s + vi * wb - vb * wi >= thresh:
            kept.append((wi, vi))

    kept = [it for it in kept if it[0] <= new_W]
    if not kept:
        return [], 0, lb, lb, 0, True, lb
    tw = 0
    tv = 0
    for w, v in kept:
        tw += w
        tv += v
    if tw <= new_W:
        ans = fixed_v + tv
        if lb > ans:
            ans = lb
        return [], 0, ans, ans, 0, True, ans
    return kept, new_W, fixed_v, lb, ub - fixed_v, False, 0


def branch_and_bound(items, W, node_limit, init_best):
    """Depth-first branch and bound over density-sorted items.

    Returns (proven, best): proven True means the search finished and
    best is the exact optimum of this subproblem; proven False means
    the node budget ran out and best is only a lower bound.  The bound
    at a node is the fractional fill of the remaining capacity at the
    current item's density (the highest density left), and a greedy
    fill from the node keeps the lower bound sharp.
    """
    n = len(items)
    if n == 0 or W == 0:
        return True, init_best
    ws = [w for w, _ in items]
    vs = [v for _, v in items]
    suf_w = [0] * (n + 1)
    suf_v = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suf_w[i] = suf_w[i + 1] + ws[i]
        suf_v[i] = suf_v[i + 1] + vs[i]
    if suf_w[0] <= W:
        tot = suf_v[0]
        return True, tot if tot > init_best else init_best

    best = init_best
    nodes = 0
    stack = [(0, W, 0)]
    pop = stack.pop
    push = stack.append
    while stack:
        i, rem, cur = pop()
        if rem == 0 or i == n:
            if cur > best:
                best = cur
            continue
        if suf_w[i] <= rem:
            tot = cur + suf_v[i]
            if tot > best:
                best = tot
            continue
        nodes += 1
        if nodes > node_limit:
            return False, best
        if cur + (rem * vs[i]) // ws[i] <= best:
            continue
        r = rem
        acc = cur
        j = i
        while j < n and ws[j] <= r:
            r -= ws[j]
            acc += vs[j]
            j += 1
        if acc > best:
            best = acc
        if j == n or r == 0:
            continue
        push((i + 1, rem, cur))
        if ws[i] <= rem:
            push((i + 1, rem - ws[i], cur + vs[i]))
    return True, best


def dp_capacity(items, W):
    """DP over capacities with sliced list updates.

    dp[c] is the best value using capacity at most c.  Items are
    processed heaviest first; after each item, rem is the total weight
    of the items still to come, and only capacities c >= W - rem can
    still change the final answer dp[W] (a lighter optimal prefix could
    always be extended with all remaining items, so it is never
    optimal).  The slice update builds a fresh list first, so each
    item is used at most once.
    """
    ordered = sorted(items, key=lambda it: it[0], reverse=True)
    dp = [0] * (W + 1)
    rem = 0
    for w, _ in ordered:
        rem += w
    for w, v in ordered:
        rem -= w
        lo = W - rem
        if lo < w:
            lo = w
        if lo <= W:
            seg = dp[lo:]
            src = dp[lo - w:W + 1 - w]
            dp[lo:] = [a if a >= b else b
                       for a, b in zip(seg, map(add, src, repeat(v)))]
    return dp[W]


def dp_value(items, W, vmax):
    """DP over values: dp[x] is the least weight reaching value x.

    Items are processed cheapest-value first so the reachable frontier
    grows gradually.  Only values up to vmax matter (the answer cannot
    exceed it), and hi tracks the largest value reachable within W.
    """
    ordered = sorted(items, key=lambda it: it[1])
    INF = W + 1
    dp = [INF] * (vmax + 1)
    dp[0] = 0
    hi = 0
    for w, v in ordered:
        top = hi + v
        if top > vmax:
            top = vmax
        seg = dp[v:top + 1]
        src = dp[:top + 1 - v]
        dp[v:top + 1] = [a if a <= b else b
                         for a, b in zip(seg, map(add, src, repeat(w)))]
        hi = top
        while dp[hi] > W:
            hi -= 1
    return hi


def meet_in_middle(items, W):
    """Meet in the middle for at most ~30 items.

    Enumerates every subset of each half (dropping overweight ones),
    sorts the right half and keeps its Pareto frontier (increasing
    weight, strictly increasing value), then binary-searches the best
    right partner for every left subset.
    """
    n = len(items)
    if n == 0 or W == 0:
        return 0
    mid = n // 2
    left = [(0, 0)]
    for w, v in items[:mid]:
        left += [(a + w, b + v) for a, b in left if a + w <= W]
    right = [(0, 0)]
    for w, v in items[mid:]:
        right += [(a + w, b + v) for a, b in right if a + w <= W]
    right.sort()
    fw = []
    fv = []
    top = -1
    for w, v in right:
        if v > top:
            fw.append(w)
            fv.append(v)
            top = v
    # Keep only the record-value left subsets too (a dominated left
    # subset can never beat its dominator: any right partner that fits
    # beside it also fits beside the lighter, at-least-as-valuable one).
    # Then a single two-pointer sweep pairs them: as the left weight
    # grows, the room left for the right half only shrinks.
    left.sort()
    lw = []
    lv = []
    top = -1
    for w, v in left:
        if v > top:
            lw.append(w)
            lv.append(v)
            top = v
    best = 0
    j = len(fw) - 1
    for w, v in zip(lw, lv):
        lim = W - w
        while fw[j] > lim:
            j -= 1
        cand = v + fv[j]
        if cand > best:
            best = cand
    return best


def bucket_filter(ws, vs, W):
    """Reduce a case with far more items than capacity.

    Only used when N > 2*W and W <= 4000.  For a weight w <= W/2, at
    most W//w items of that weight can ever fit, so only the W//w most
    valuable ones matter.  For a weight w > W/2, at most one such item
    fits in total, so only the most valuable one per weight matters.
    """
    half = W // 2
    buckets = [[] for _ in range(half + 1)]
    big = {}
    for w, v in zip(ws, vs):
        if w > W or v == 0:
            continue
        if w > half:
            if v > big.get(w, 0):
                big[w] = v
        else:
            buckets[w].append(v)
    items = []
    for w in range(1, half + 1):
        b = buckets[w]
        if b:
            cap = W // w
            if len(b) > cap:
                b.sort(reverse=True)
                b = b[:cap]
            for v in b:
                items.append((w, v))
    for w in sorted(big):
        items.append((w, big[w]))
    return items


def estimate_costs(kept, new_W, sub_ub):
    """Rough work estimates for the three exact methods on a reduced
    problem; INF means the method is not usable there."""
    nk = len(kept)
    tvk = 0
    for _, v in kept:
        tvk += v
    max_vk = tvk if tvk < sub_ub else sub_ub
    INF = 1 << 62
    c_cap = nk * new_W if (new_W <= 2_000_000
                           and nk * new_W <= 2_500_000) else INF
    c_val = nk * max_vk if (max_vk <= 2_000_000
                            and nk * max_vk <= 2_500_000) else INF
    c_mitm = (1 << ((nk + 1) >> 1)) * 20 if nk <= 30 else INF
    return c_cap, c_val, c_mitm, max_vk


def solve_case(N, W, ws, vs):
    """Exact optimum value for one case."""
    if N == 0 or W == 0:
        return 0
    if sum(ws) <= W:
        return sum(vs)

    if N > (W << 1) and W <= 4000:
        items = bucket_filter(ws, vs, W)
    else:
        items = [(w, v) for w, v in zip(ws, vs) if w <= W and v > 0]
    n = len(items)
    if n == 0:
        return 0
    tw = 0
    tv = 0
    for w, v in items:
        tw += w
        tv += v
    if tw <= W:
        return tv
    if n == 1:
        return items[0][1]
    if n == 2:
        a = items[0][1]
        b = items[1][1]
        return a if a >= b else b

    sort_by_density(items)

    kept, new_W, fixed_v, lb, sub_ub, solved, answer = lagrangian_reduce(
        items, W, 0)
    if solved:
        return answer

    c_cap, c_val, c_mitm, max_vk = estimate_costs(kept, new_W, sub_ub)
    cheapest = c_cap
    if c_val < cheapest:
        cheapest = c_val
    if c_mitm < cheapest:
        cheapest = c_mitm
    budget = 500 if cheapest <= 10_000 else 4000

    prev_lb = lb
    ok, best = branch_and_bound(kept, new_W, budget, lb - fixed_v)
    cand = fixed_v + best
    if cand > lb:
        lb = cand
    if ok:
        return lb

    if lb > prev_lb and len(kept) > 20:
        kept2, new_W2, fixed_v2, lb2, sub_ub2, solved2, _ = \
            lagrangian_reduce(kept, new_W, lb - fixed_v)
        cand2 = fixed_v + lb2
        if cand2 > lb:
            lb = cand2
        if solved2:
            return lb
        fixed_v += fixed_v2
        kept = kept2
        new_W = new_W2
        sub_ub = sub_ub2
        c_cap, c_val, c_mitm, max_vk = estimate_costs(kept, new_W, sub_ub)

    if c_mitm <= c_cap and c_mitm <= c_val and len(kept) <= 30:
        sub = meet_in_middle(kept, new_W)
    elif c_cap <= c_val and c_cap < (1 << 62):
        sub = dp_capacity(kept, new_W)
    elif c_val < (1 << 62):
        sub = dp_value(kept, new_W, max_vk)
    else:
        _, sub = branch_and_bound(kept, new_W, 1 << 60, lb - fixed_v)
    ans = fixed_v + sub
    return ans if ans > lb else lb


def solve_file(in_path, out_path):
    """Solve every case in one .in file, write answers to the .out file."""
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    if not nums:
        return
    t = nums[0]
    pos = 1
    out_lines = []
    append = out_lines.append
    for _ in range(t):
        n = nums[pos]
        w_cap = nums[pos + 1]
        pos += 2
        end = pos + (n << 1)
        if n == 0 or w_cap == 0:
            append("0")
        else:
            append(str(solve_case(
                n, w_cap, nums[pos:end:2], nums[pos + 1:end:2])))
        pos = end
    with open(out_path, "wb") as f:
        f.write(("\n".join(out_lines) + "\n").encode())


def main():
    if len(sys.argv) == 3:
        solve_file(sys.argv[1], sys.argv[2])
        return
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            solve_file(os.path.join(in_dir, name),
                       os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main()
