import argparse
import csv
import json
import multiprocessing as mp
import random as pyrandom

import numpy as np
import stim

from codes_q import create_bivariate_bicycle_codes
from stim_circ import bb_mem_circuit, dem_to_check_matrices


# Fork-inherited globals (set in parent before Pool creation)
_DET_DATA = _OBS_DATA = _ERR_DATA = None
_ERROR_TO_COL = _CHK = _OBS = _PRIORS = None


def parse_list(s):
    """Accept scalar ('10') or JSON list ('[10,20,50]')."""
    s = s.strip()
    return json.loads(s) if s.startswith("[") else [json.loads(s)]


def dem_key(dets, obs):
    return " ".join(
        [f"D{s}" for s in sorted(dets)] + [f"L{s}" for s in sorted(obs)]
    )


def build_dem_error_to_col(dem, col_dict):
    """Map DEM error-instruction index -> merged H column."""
    mapping = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs.append(t.val)
        key = dem_key(dets, obs)
        if key not in col_dict:
            raise KeyError(f"DEM error key not in col_dict: {key!r}")
        mapping.append(col_dict[key])
    return np.asarray(mapping, dtype=np.int64)


def true_error_vector(err_row, error_to_col, n_cols):
    """Map fired DEM errors to merged H columns, XOR modulo 2."""
    e = np.zeros(n_cols, dtype=np.uint8)
    for j in np.flatnonzero(err_row):
        e[error_to_col[j]] ^= 1
    return e


def worker_run(topk, n_sample, method, start, stop,
               w_min, w_max, max_iter, scheduling, base_seed):
    """Process shots [start, stop) for one (method, topk, n_sample)."""
    from mybp import FullBP

    decoder = FullBP(
        pcm=_CHK, i_max=max_iter, priors=_PRIORS,
        topk=topk, w_min=w_min, w_max=w_max, n_sample=n_sample,
        max_procs=1, scheduling=scheduling, rank=method,
    )

    stats = {
        "logical_failures": 0, "bp_failures": 0,
        "total_trials": 0, "precisions": [], "recalls": [],
    }

    for i in range(start, stop):
        seed = base_seed + 1000003 * (i + 1)
        pyrandom.seed(seed)
        np.random.seed(seed % (2**32 - 1))

        true_err = true_error_vector(_ERR_DATA[i], _ERROR_TO_COL, _CHK.shape[1])
        true_weight = int(true_err.sum())

        success, decoded = decoder.flip_decode(_DET_DATA[i])
        bp_failed = bool(decoder.last_bp_failed)
        trials_used = int(decoder.last_trial_count)

        pred = np.asarray(_OBS @ decoded).ravel() % 2
        residual = (pred + _OBS_DATA[i]) % 2
        logical_failure = (not bool(success)) or bool(np.any(residual))

        stats["logical_failures"] += int(logical_failure)
        stats["bp_failures"] += int(bp_failed)
        stats["total_trials"] += trials_used

        if bp_failed and len(decoder.last_candidates):
            cand = np.asarray(decoder.last_candidates, dtype=np.int64)
            hit = int(true_err[cand].sum())
            stats["precisions"].append(hit / len(cand))
            if true_weight > 0:
                stats["recalls"].append(hit / true_weight)

    return (method, topk, n_sample, stats)


def aggregate(results):
    agg = {}
    for method, topk, n_sample, st in results:
        key = (method, topk, n_sample)
        a = agg.setdefault(key, {
            "logical_failures": 0, "bp_failures": 0,
            "total_trials": 0, "precisions": [], "recalls": [],
        })
        a["logical_failures"] += st["logical_failures"]
        a["bp_failures"] += st["bp_failures"]
        a["total_trials"] += st["total_trials"]
        a["precisions"].extend(st["precisions"])
        a["recalls"].extend(st["recalls"])
    return agg


def main():
    global _DET_DATA, _OBS_DATA, _ERR_DATA, _ERROR_TO_COL, _CHK, _OBS, _PRIORS

    ap = argparse.ArgumentParser(
        description="Compare BP-SF rank rules on identical Stim shots."
    )
    ap.add_argument("--d", type=int, default=12)
    ap.add_argument("--num_processes", type=int, default=32)
    ap.add_argument("--l", type=int, default=12)
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--p_list", type=str, default="[0.001]")
    ap.add_argument("--topk_list", type=str, default="[10, 20, 50]")
    ap.add_argument("--n_sample_list", type=str, default="[1, 3, 10]")
    ap.add_argument("--methods", type=str, default="flip,llr,hybrid,random")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max_iter", type=int, default=100)
    ap.add_argument("--w_min", type=int, default=1)
    ap.add_argument("--w_max", type=int, default=10)
    ap.add_argument("--scheduling", type=str, default="parallel")
    ap.add_argument("--out", type=str, default="compare_results.csv")
    ap.add_argument("--a_x", type=str, default="[3]")
    ap.add_argument("--a_ys", type=str, default="[1, 2]")
    ap.add_argument("--b_y", type=str, default="[3]")
    ap.add_argument("--b_xs", type=str, default="[1, 2]")
    args = ap.parse_args()

    p_list = parse_list(args.p_list)
    topk_list = parse_list(args.topk_list)
    n_sample_list = parse_list(args.n_sample_list)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    a_x = parse_list(args.a_x)
    a_ys = parse_list(args.a_ys)
    b_y = parse_list(args.b_y)
    b_xs = parse_list(args.b_xs)

    BBObj = create_bivariate_bicycle_codes(args.l, args.m, a_x, a_ys, b_xs, b_y)
    n = 2 * args.l * args.m

    fieldnames = [
        "p", "method", "topk", "n_sample", "shots",
        "logical_failures", "logical_error_rate",
        "bp_failures", "total_trials",
        "mean_trials_per_bp_failure",
        "mean_precision", "mean_recall",
    ]

    ctx = mp.get_context("fork")
    csv_file = open(args.out, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    try:
        for p in p_list:
            print(f"\n=== p = {p} ===")

            circ = bb_mem_circuit(BBObj, n, args.d, None, p)
            dem = circ.detector_error_model()
            chk, obs, priors, col_dict = dem_to_check_matrices(
                dem, return_col_dict=True
            )
            sampler = dem.compile_sampler(seed=args.seed)
            det_data, obs_data, err_data = sampler.sample(
                shots=args.shots, return_errors=True, bit_packed=False
            )
            error_to_col = build_dem_error_to_col(dem, col_dict)

            # Set globals BEFORE Pool creation -> forked workers inherit.
            _DET_DATA, _OBS_DATA, _ERR_DATA = det_data, obs_data, err_data
            _ERROR_TO_COL, _CHK, _OBS, _PRIORS = (
                error_to_col, chk, obs, priors
            )

            # Chunk shots for per-worker load balancing.
            n_chunks = max(args.num_processes, 1)
            chunk_size = (args.shots + n_chunks - 1) // n_chunks
            chunks = [(c * chunk_size, min((c + 1) * chunk_size, args.shots))
                      for c in range(n_chunks)]
            chunks = [(a, b) for a, b in chunks if a < b]

            tasks = [
                (topk, n_sample, method, start, stop,
                 args.w_min, args.w_max, args.max_iter,
                 args.scheduling, args.seed)
                for topk in topk_list
                for n_sample in n_sample_list
                for method in methods
                for start, stop in chunks
            ]

            print(f"{len(tasks)} tasks across {args.num_processes} workers")
            with ctx.Pool(args.num_processes) as pool:
                results = pool.starmap(worker_run, tasks)

            agg = aggregate(results)

            for method in methods:
                for topk in topk_list:
                    for n_sample in n_sample_list:
                        st = agg[(method, topk, n_sample)]
                        bp_failures = st["bp_failures"]
                        mean_prec = (float(np.mean(st["precisions"]))
                                     if st["precisions"] else float("nan"))
                        mean_rec = (float(np.mean(st["recalls"]))
                                    if st["recalls"] else float("nan"))
                        row = {
                            "p": p, "method": method,
                            "topk": topk, "n_sample": n_sample,
                            "shots": args.shots,
                            "logical_failures": st["logical_failures"],
                            "logical_error_rate":
                                st["logical_failures"] / args.shots,
                            "bp_failures": bp_failures,
                            "total_trials": st["total_trials"],
                            "mean_trials_per_bp_failure":
                                st["total_trials"] / bp_failures
                                if bp_failures else 0.0,
                            "mean_precision": mean_prec,
                            "mean_recall": mean_rec,
                        }
                        writer.writerow(row)
                        csv_file.flush()
                        print(
                            f"{method:6s} topk={topk:2d} n_sample={n_sample:2d} "
                            f"LER={row['logical_error_rate']:.4e} "
                            f"BPfail={bp_failures:4d} "
                            f"trials={row['total_trials']:6d} "
                            f"prec={mean_prec:.3f} rec={mean_rec:.3f}"
                        )
    finally:
        csv_file.close()

    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()