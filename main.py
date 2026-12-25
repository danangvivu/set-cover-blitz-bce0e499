import os
from array import array


def solve_one(U, masks):
    full = (1 << U) - 1
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full in masks:
        return 1
    target = full
    base = 0
    # Reductions: dominated sets, dominated/equivalent elements, essential sets.
    while True:
        masks.sort(key=int.bit_count, reverse=True)
        kept = []
        for m in masks:
            mm = m & target
            if not mm:
                continue
            for k in kept:
                if mm | k == k:
                    break
            else:
                kept.append(mm)
        masks = kept
        es = [0] * U
        inter = [full] * U
        for i, m in enumerate(masks):
            mm = m
            bit = 1 << i
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                es[e] |= bit
                inter[e] &= m
                mm ^= b
        seen = {}
        drop = 0
        mm = target
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            if es[e] in seen:
                drop |= b
            else:
                seen[es[e]] = e
            mm ^= b
        strict = 0
        mm = target & ~drop
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            strict |= inter[e] & ~b
            mm ^= b
        drop |= strict & target
        forced = 0
        mm = target & ~drop
        while mm:
            b = mm & -mm
            s = es[b.bit_length() - 1]
            if s and s & (s - 1) == 0:
                forced |= 1 << (s.bit_length() - 1)
            mm ^= b
        if drop:
            target &= ~drop
            if not target:
                return base
            continue
        if forced:
            cover = 0
            f = forced
            while f:
                b = f & -f
                cover |= masks[b.bit_length() - 1]
                base += 1
                f ^= b
            target &= ~cover
            if not target:
                return base
            masks = [m for m in masks if m & target]
            continue
        break
    cand = masks
    n = len(cand)
    es = [0] * U
    conflict = [0] * U
    for i, m in enumerate(cand):
        mm = m
        bit = 1 << i
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            es[e] |= bit
            conflict[e] |= m
            mm ^= b
    maxsz = max(m.bit_count() for m in cand)
    # Upper bound: weighted greedy (uniform and 1/degree) with packed
    # 16-bit score fields, then redundant removal and 2-to-1 swaps.
    deg = [es[e].bit_count() for e in range(U)]
    incidence = [0] * U
    for i, m in enumerate(cand):
        mm = m
        bit = 1 << (16 * i)
        while mm:
            b = mm & -mm
            incidence[b.bit_length() - 1] |= bit
            mm ^= b
    best_cover = None
    for p in (0, 1):
        if p == 0:
            W = [incidence[e] * 36 for e in range(U)]
        else:
            W = [incidence[e] * (360 // max(1, deg[e])) for e in range(U)]
        scores = 0
        mm = target
        while mm:
            b = mm & -mm
            scores += W[b.bit_length() - 1]
            mm ^= b
        unc = target
        chosen = []
        while unc:
            arr = array("H")
            arr.frombytes(scores.to_bytes(2 * n, "little"))
            i = arr.index(max(arr))
            m = cand[i]
            newly = m & unc
            while newly:
                b = newly & -newly
                scores -= W[b.bit_length() - 1]
                newly ^= b
            unc &= ~m
            chosen.append(i)
        if best_cover is None or len(chosen) < len(best_cover):
            best_cover = chosen
    chosen = list(best_cover)
    changed = True
    while changed:
        changed = False
        c = len(chosen)
        pref = [0] * (c + 1)
        suff = [0] * (c + 1)
        for idx in range(c):
            pref[idx + 1] = pref[idx] | cand[chosen[idx]]
        for idx in range(c - 1, -1, -1):
            suff[idx] = suff[idx + 1] | cand[chosen[idx]]
        for idx in range(c):
            if pref[idx] | suff[idx + 1] == target:
                chosen.pop(idx)
                changed = True
                break
        if changed:
            continue
        done = False
        for x in range(c):
            for y in range(x + 1, c):
                rest = pref[x] | suff[y + 1]
                for z in range(x + 1, y):
                    rest |= cand[chosen[z]]
                need = target & ~rest
                if not need:
                    continue
                b = need & -need
                s = es[b.bit_length() - 1]
                while s:
                    bb = s & -s
                    i = bb.bit_length() - 1
                    if i not in chosen and cand[i] & need == need:
                        chosen = [chosen[t] for t in range(c) if t != x and t != y] + [i]
                        changed = True
                        done = True
                        break
                    s ^= bb
                if done:
                    break
            if done:
                break
    ub = len(chosen)
    elems = [e for e in range(U) if target >> e & 1]
    porder = sorted(elems, key=lambda e: (conflict[e] & target).bit_count())
    pbits = [1 << e for e in porder]
    pconf = [conflict[e] for e in porder]
    eorder = sorted(elems, key=lambda e: es[e].bit_count())
    ebits = [1 << e for e in eorder]
    cand_of = [None] * U
    for e in elems:
        lst = []
        s = es[e]
        while s:
            bb = s & -s
            i = bb.bit_length() - 1
            lst.append((i, cand[i]))
            s ^= bb
        lst.sort(key=lambda t: -t[1].bit_count())
        cand_of[e] = lst

    def packing(unc, cap):
        c = 0
        for bit, cf in zip(pbits, pconf):
            if unc & bit:
                c += 1
                if c > cap:
                    return c
                unc &= ~cf
                if not unc:
                    break
        return c

    lb = packing(target, 99)
    c2 = -(-target.bit_count() // maxsz)
    if c2 > lb:
        lb = c2
    if lb >= ub:
        return base + ub
    # Chunk AND tables: sets containing every element of a byte chunk.
    allsets = (1 << n) - 1
    and_tables = []
    for c in range((U + 7) // 8):
        t = [allsets] * 256
        for v in range(1, 256):
            b = v & -v
            e = c * 8 + b.bit_length() - 1
            t[v] = t[v ^ b] & (es[e] if e < U else allsets)
        and_tables.append(t)

    def dfs(unc, k, banned):
        if not unc:
            return True
        if k == 1:
            allowed = allsets
            uu = unc
            for t in and_tables:
                allowed &= t[uu & 255]
                uu >>= 8
                if not allowed:
                    return False
            return (allowed & ~banned) != 0
        if k == 2:
            if unc.bit_count() > 2 * maxsz:
                return False
            be = -1
            for bit, e in zip(ebits, eorder):
                if unc & bit:
                    be = e
                    break
            ban = banned
            for i, m in cand_of[be]:
                if ban >> i & 1:
                    continue
                rem = unc & ~m
                if not rem:
                    return True
                if rem.bit_count() <= maxsz:
                    allowed = allsets
                    uu = rem
                    for t in and_tables:
                        allowed &= t[uu & 255]
                        uu >>= 8
                        if not allowed:
                            break
                    if allowed & ~ban:
                        return True
                ban |= 1 << i
            return False
        if unc.bit_count() > k * maxsz:
            return False
        if packing(unc, k) > k:
            return False
        be = -1
        for bit, e in zip(ebits, eorder):
            if unc & bit:
                be = e
                break
        if es[be] & ~banned == 0:
            return False
        branches = []
        for i, m in cand_of[be]:
            if banned >> i & 1:
                continue
            branches.append((-(m & unc).bit_count(), i, m))
        branches.sort()
        if len(branches) > 1:
            keep = []
            kept_gains = []
            for ng, i, m in branches:
                g = m & unc
                dom = False
                for g2 in kept_gains:
                    if g | g2 == g2:
                        dom = True
                        break
                if not dom:
                    keep.append((ng, i, m))
                    kept_gains.append(g)
            branches = keep
        ban = banned
        for _, i, m in branches:
            if dfs(unc & ~m, k - 1, ban):
                return True
            ban |= 1 << i
        return False

    k = ub - 1
    while k >= lb:
        if not dfs(target, k, 0):
            return base + k + 1
        k -= 1
    return base + lb


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for f in os.listdir(indir):
        if f.endswith(".in"):
            name = f
            break
    with open(os.path.join(indir, name), "rb") as fh:
        data = fh.read()
    it = iter(map(int, data.split()))
    T = next(it)
    out = []
    for _ in range(T):
        U = next(it)
        M = next(it)
        masks = []
        for _ in range(M):
            k = next(it)
            m = 0
            for _ in range(k):
                m |= 1 << next(it)
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    with open(os.path.join(outdir, name[:-3] + ".out"), "wb") as fh:
        fh.write(("\n".join(out) + "\n").encode())


main()
