#!/usr/bin/env python3
"""Compare re-run result files with the stored reference results.

usage: python tools/compare_results.py <rerun_dir> [<reference_dir>] [--tol 1e-6] [files...]
Walks both JSON trees, reports the largest absolute numeric difference per file and any structural mismatch.
"""
import json, sys, os, math

def walk(a, b, path, diffs, struct):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a or k not in b:
                struct.append(f'{path}/{k}: key only in one file'); continue
            walk(a[k], b[k], f'{path}/{k}', diffs, struct)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): struct.append(f'{path}: length {len(a)} vs {len(b)}'); return
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f'{path}[{i}]', diffs, struct)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if math.isnan(a) and math.isnan(b): return
        diffs.append((abs(a - b), path))
    elif a != b:
        struct.append(f'{path}: {a!r} != {b!r}')

def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    tol = float(sys.argv[sys.argv.index('--tol') + 1]) if '--tol' in sys.argv else 1e-6
    if '--tol' in sys.argv: args.remove(sys.argv[sys.argv.index('--tol') + 1])
    rer = args[0]; ref = args[1] if len(args) > 1 and os.path.isdir(args[1]) else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    files = [a for a in args[1:] if a.endswith('.json')] or sorted(f for f in os.listdir(rer) if f.endswith('.json') and os.path.exists(os.path.join(ref, f)))
    bad = 0
    for f in files:
        d, s = [], []
        walk(json.load(open(os.path.join(rer, f))), json.load(open(os.path.join(ref, f))), '', d, s)
        m = max(d) if d else (0.0, '')
        ok = m[0] <= tol and not s
        bad += (not ok)
        print(f'{"OK " if ok else "DIFF"} {f}: max |diff| = {m[0]:.3e} at {m[1]}  structural issues: {len(s)}' + ('' if ok else f'  e.g. {s[:2]}'))
    sys.exit(1 if bad else 0)

if __name__ == '__main__':
    main()
