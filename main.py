#!/usr/bin/env python3
import sys
import os
import glob

sys.setrecursionlimit(10000)


def solve_one(n, grid, cons):
    # cons list of (a, b) cell indices, val[a] < val[b]
    less = [[] for _ in range(n * n)]    # less[a] = cells that must be > a
    greater = [[] for _ in range(n * n)]  # greater[b] = cells that must be < b
    for a, b in cons:
        less[a].append(b)
        greater[b].append(a)

    full = (1 << n) - 1

    # Initial domains from givens
    init = []
    for r in range(n):
        for c in range(n):
            v = grid[r][c]
            if v:
                init.append(1 << (v - 1))
            else:
                init.append(full)

    # Chain-length bounds: a cell with a chain of L cells forced below it
    # must be >= L+1; with L cells forced above it must be <= N-L.
    # Compute longest paths in the inequality DAG (memoised DFS).
    from functools import lru_cache

    sys.setrecursionlimit(10000)

    def longest_below(i, seen):
        # longest chain ending at i (number of predecessors)
        best = 0
        for p in greater[i]:
            if p in seen:
                continue
            seen.add(p)
            cand = 1 + longest_below(p, seen)
            seen.discard(p)
            if cand > best:
                best = cand
        return best

    def longest_above(i, seen):
        best = 0
        for q in less[i]:
            if q in seen:
                continue
            seen.add(q)
            cand = 1 + longest_above(q, seen)
            seen.discard(q)
            if cand > best:
                best = cand
        return best

    for i in range(n * n):
        lo = longest_below(i, {i}) + 1  # minimum feasible value
        hi = n - longest_above(i, {i})  # maximum feasible value
        if lo > hi:
            return None
        mask = ((1 << hi) - 1) & ~((1 << (lo - 1)) - 1)
        init[i] &= mask
        if init[i] == 0:
            return None

    units = []
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
    for c in range(n):
        units.append(tuple(r * n + c for r in range(n)))

    row_of = [i // n for i in range(n * n)]
    col_of = [i % n for i in range(n * n)]
    peers = []
    for i in range(n * n):
        r, c = row_of[i], col_of[i]
        s = set()
        for k in range(n):
            s.add(r * n + k)
            s.add(k * n + c)
        s.discard(i)
        peers.append(tuple(s))

    def propagate(dom):
        # dom: list of masks, mutate copy; return None if contradiction
        changed = True
        while changed:
            changed = False
            # Row/col singleton elimination
            for i in range(n * n):
                d = dom[i]
                if d == 0:
                    return None
                if d & (d - 1) == 0:  # singleton
                    for p in peers[i]:
                        if dom[p] & d:
                            if dom[p] == d:
                                return None
                            dom[p] &= ~d
                            if dom[p] == 0:
                                return None
                            changed = True
            # Inequality bound pruning
            for a, b in cons:
                da, db = dom[a], dom[b]
                if da == 0 or db == 0:
                    return None
                # min possible of a, max possible of b etc.
                min_a = (da & -da).bit_length()  # value = bit index+1; lowest set bit
                # Actually compute values properly:
                # lowest set bit position (0-indexed)
                min_a_val = (da & -da).bit_length()  # since 1<<(v-1), bit_length == v
                max_b_val = db.bit_length()  # highest bit: 1<<(v-1) -> bit_length v
                max_a_val = da.bit_length()
                min_b_val = (db & -db).bit_length()
                # a < b so a <= max_b-1, b >= min_a+1
                # mask allowed for a: values < max_b_val
                if max_b_val <= 1:
                    return None
                mask_a = (1 << (max_b_val - 1)) - 1
                new_da = da & mask_a
                if new_da == 0:
                    return None
                if new_da != da:
                    dom[a] = new_da
                    da = new_da
                    changed = True
                # b > min_a
                mask_b = full & ~((1 << min_a_val) - 1)
                new_db = db & mask_b
                if new_db == 0:
                    return None
                if new_db != db:
                    dom[b] = new_db
                    db = new_db
                    changed = True
                # stronger: if a is singleton, b > a; if b singleton, a < b
                # already covered by bounds, but also chain length handled iteratively
            # Hidden singles in rows/cols: if a value fits only one cell in unit, assign
            for cells in units:
                for v in range(n):
                    bit = 1 << v
                    place = -1
                    count = 0
                    for i in cells:
                        if dom[i] & bit:
                            count += 1
                            place = i
                            if count > 1:
                                break
                    if count == 0:
                        return None
                    if count == 1 and dom[place] != bit:
                        dom[place] = bit
                        changed = True
        return dom

    def search(dom):
        dom = propagate(dom[:])
        if dom is None:
            return None
        # MRV, tie-break by degree (most constrained neighbours first)
        best = -1
        best_cnt = n + 1
        best_deg = -1
        for i in range(n * n):
            cnt = dom[i].bit_count()
            if cnt > 1 and cnt <= best_cnt:
                deg = len(less[i]) + len(greater[i])
                for p in peers[i]:
                    if dom[p].bit_count() > 1:
                        deg += 1
                if cnt < best_cnt or deg > best_deg:
                    best_cnt = cnt
                    best_deg = deg
                    best = i
        if best == -1:
            return dom
        d = dom[best]
        # try values in order
        while d:
            bit = d & -d
            d &= d - 1
            nd = dom[:]
            nd[best] = bit
            res = search(nd)
            if res is not None:
                return res
        return None

    sol = search(init)
    if sol is None:
        return None
    out = []
    for r in range(n):
        row = []
        for c in range(n):
            mask = sol[r * n + c]
            row.append(str(mask.bit_length()))
        out.append(" ".join(row))
    return out


def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    idx = 0
    t = data[idx]; idx += 1
    lines = []
    for _ in range(t):
        if idx >= len(data):
            break
        n = data[idx]; k = data[idx + 1]; idx += 2
        grid = []
        for r in range(n):
            row = data[idx:idx + n]; idx += n
            grid.append(row)
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = data[idx:idx + 4]; idx += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        solved = solve_one(n, grid, cons)
        if solved:
            lines.extend(solved)
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    in_files = []
    if os.path.isdir("/input"):
        in_files = sorted(glob.glob(os.path.join("/input", "*.in")))
    if in_files:
        os.makedirs("/output", exist_ok=True)
        for path in in_files:
            with open(path, "r") as f:
                text = f.read()
            result = solve_text(text)
            base = os.path.splitext(os.path.basename(path))[0]
            out_path = os.path.join("/output", base + ".out")
            with open(out_path, "w") as f:
                f.write(result)
    else:
        text = sys.stdin.read()
        sys.stdout.write(solve_text(text))


if __name__ == "__main__":
    main()
