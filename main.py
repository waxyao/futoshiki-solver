import os
import sys

# Futoshiki solver: bitmask domains, queue-driven propagation.
# A singleton removes its value from row/column peers; each inequality
# a < b trims b to values above a's minimum and a to values below b's
# maximum, carried through empty cells. Branch on fewest-values cell.
# After propagation, hidden singles in rows/columns are assigned too.

PEERS = {}


def tables(n):
    t = PEERS.get(n)
    if t is None:
        peers = []
        for r in range(n):
            for c in range(n):
                ps = [r * n + cc for cc in range(n) if cc != c]
                ps += [rr * n + c for rr in range(n) if rr != r]
                peers.append(tuple(ps))
        units = []
        for r in range(n):
            units.append(tuple(range(r * n, r * n + n)))
        for c in range(n):
            units.append(tuple(rr * n + c for rr in range(n)))
        t = (peers, units)
        PEERS[n] = t
    return t


def solve(n, grid, ineq):
    peers, units = tables(n)
    m = n * n
    full = (1 << n) - 1
    # adjacency: for cell x, list of (other, x_is_smaller)
    adj = [[] for _ in range(m)]
    for a, b in ineq:
        adj[a].append((b, 1))
        adj[b].append((a, 0))
    adj = [tuple(x) for x in adj]
    dom0 = [full] * m
    for i, v in enumerate(grid):
        if v:
            dom0[i] = 1 << (v - 1)

    sys.setrecursionlimit(10000)

    def propagate(dom, queue):
        inq = bytearray(m)
        for x in queue:
            inq[x] = 1
        head = 0
        while head < len(queue):
            x = queue[head]
            head += 1
            inq[x] = 0
            dx = dom[x]
            if dx == 0:
                return False
            if dx & (dx - 1) == 0:
                for y in peers[x]:
                    dy = dom[y]
                    if dy & dx:
                        dy &= ~dx
                        if dy == 0:
                            return False
                        dom[y] = dy
                        if not inq[y]:
                            inq[y] = 1
                            queue.append(y)
            for y, smaller in adj[x]:
                dy = dom[y]
                if smaller:
                    # x < y: y must exceed min(x)
                    keep = full ^ ((1 << ((dx & -dx).bit_length())) - 1)
                    ny = dy & keep
                else:
                    # y < x: y must be below max(x)
                    ny = dy & ((1 << (dx.bit_length() - 1)) - 1)
                if ny != dy:
                    if ny == 0:
                        return False
                    dom[y] = ny
                    if not inq[y]:
                        inq[y] = 1
                        queue.append(y)
        return True

    def search(dom):
        # hidden singles loop
        while True:
            found = -1
            found_bit = 0
            for unit in units:
                seen = 0
                twice = 0
                for x in unit:
                    d = dom[x]
                    twice |= seen & d
                    seen |= d
                if seen != full:
                    return None
                singles = seen & ~twice
                # remove values already placed as singleton in unit:
                # a singleton's bit is in singles but already assigned;
                # only act if the sole holder is not yet singleton.
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for x in unit:
                        if dom[x] & bit:
                            if dom[x] != bit:
                                found = x
                                found_bit = bit
                            break
                    if found >= 0:
                        break
                if found >= 0:
                    break
            if found < 0:
                break
            dom[found] = found_bit
            if not propagate(dom, [found]):
                return None
        # MRV branch; ties go to the cell with most inequality neighbours,
        # which prunes the subtree earliest.
        best = -1
        best_cnt = 99
        best_deg = -1
        for i, d in enumerate(dom):
            c = d.bit_count()
            if 1 < c < best_cnt or (c == best_cnt and len(adj[i]) > best_deg):
                best_cnt = c
                best_deg = len(adj[i])
                best = i
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            nd = dom[:]
            nd[best] = bit
            if propagate(nd, [best]):
                r = search(nd)
                if r is not None:
                    return r
        return None

    dom = dom0[:]
    if not propagate(dom, list(range(m))):
        return dom
    r = search(dom)
    return r if r is not None else dom


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        name = os.listdir(indir)[0]
    except Exception:
        name = None
    if name:
        with open(os.path.join(indir, name), "rb") as f:
            a = list(map(int, f.read().split()))
    else:
        a = list(map(int, sys.stdin.buffer.read().split()))
    out = []
    p = 1
    for _ in range(a[0]):
        n = a[p]
        k = a[p + 1]
        p += 2
        grid = a[p:p + n * n]
        p += n * n
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = a[p], a[p + 1], a[p + 2], a[p + 3]
            p += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        dom = solve(n, grid, ineq)
        vals = [str(d.bit_length()) for d in dom]
        for r in range(n):
            out.append(" ".join(vals[r * n:(r + 1) * n]))
    text = "\n".join(out) + "\n"
    if name:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, name[:-3] + ".out"), "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


main()
