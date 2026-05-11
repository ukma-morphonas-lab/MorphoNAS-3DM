#!/usr/bin/env python3
"""Quick analysis of experiment progress for v3 fair comparison experiment."""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict
from scipy.stats import fisher_exact, mannwhitneyu

def analyze_results(results_dir: str):
    """Analyze completed experiment results."""
    results_path = Path(results_dir)

    if not results_path.exists():
        print(f"Results directory not found: {results_dir}")
        return

    # Collect results
    results_2d = []
    results_3d = []

    for run_dir in sorted(results_path.iterdir()):
        if not run_dir.is_dir():
            continue

        stats_file = run_dir / "stats.json"
        if not stats_file.exists():
            continue

        try:
            with open(stats_file, 'r') as f:
                # Read only first part to get key metrics
                content = f.read()
                stats = json.loads(content)

            run_name = run_dir.name
            is_3d = "_3D_" in run_name

            result = {
                'name': run_name,
                'best_fitness': stats.get('best_fitness', 0),
                'generations': stats.get('generations', 0),
                'evaluations': stats.get('evaluations', 0),
                'elapsed_time': stats.get('elapsed_time', 0),
            }

            if is_3d:
                results_3d.append(result)
            else:
                results_2d.append(result)

        except Exception as e:
            print(f"Error reading {run_dir.name}: {e}")

    # Print summary
    print("=" * 70)
    print("EXPERIMENT PROGRESS ANALYSIS (v3 - Fair Comparison)")
    print("=" * 70)

    print(f"\nCompleted runs: {len(results_2d)} 2D, {len(results_3d)} 3D")
    print(f"Expected: 150 2D, 150 3D (50 configs × 3 seeds)")
    print(f"Progress: {(len(results_2d) + len(results_3d)) / 300 * 100:.1f}%")

    # Categorize by outcome
    def categorize(results):
        success = [r for r in results if r['best_fitness'] >= 0.95]
        failure = [r for r in results if r['best_fitness'] < 0.1]
        stagnation = [r for r in results if 0.1 <= r['best_fitness'] < 0.95]
        return success, failure, stagnation

    success_2d, failure_2d, stagnation_2d = categorize(results_2d)
    success_3d, failure_3d, stagnation_3d = categorize(results_3d)

    print("\n" + "-" * 70)
    print("OUTCOMES (fitness >= 0.95 = success, < 0.1 = failure)")
    print("-" * 70)

    if results_2d:
        print(f"\n2D Results (n={len(results_2d)}):")
        print(f"  Success:    {len(success_2d):3d} ({len(success_2d)/len(results_2d)*100:5.1f}%)")
        print(f"  Failure:    {len(failure_2d):3d} ({len(failure_2d)/len(results_2d)*100:5.1f}%)")
        print(f"  Stagnation: {len(stagnation_2d):3d} ({len(stagnation_2d)/len(results_2d)*100:5.1f}%)")

    if results_3d:
        print(f"\n3D Results (n={len(results_3d)}):")
        print(f"  Success:    {len(success_3d):3d} ({len(success_3d)/len(results_3d)*100:5.1f}%)")
        print(f"  Failure:    {len(failure_3d):3d} ({len(failure_3d)/len(results_3d)*100:5.1f}%)")
        print(f"  Stagnation: {len(stagnation_3d):3d} ({len(stagnation_3d)/len(results_3d)*100:5.1f}%)")

    # Fitness statistics
    print("\n" + "-" * 70)
    print("FITNESS STATISTICS")
    print("-" * 70)

    def fitness_stats(results, label):
        if not results:
            return
        fitnesses = [r['best_fitness'] for r in results]
        print(f"\n{label}:")
        print(f"  Mean:   {sum(fitnesses)/len(fitnesses):.4f}")
        print(f"  Min:    {min(fitnesses):.4f}")
        print(f"  Max:    {max(fitnesses):.4f}")

    fitness_stats(results_2d, "2D")
    fitness_stats(results_3d, "3D")

    # Conditional success rate (key metric)
    print("\n" + "-" * 70)
    print("CONDITIONAL SUCCESS RATE (success | non-failure)")
    print("-" * 70)

    non_failed_2d = [r for r in results_2d if r['best_fitness'] >= 0.1]
    non_failed_3d = [r for r in results_3d if r['best_fitness'] >= 0.1]

    if non_failed_2d:
        cond_success_2d = len(success_2d) / len(non_failed_2d) * 100
        print(f"\n2D: {len(success_2d)}/{len(non_failed_2d)} = {cond_success_2d:.1f}%")

    if non_failed_3d:
        cond_success_3d = len(success_3d) / len(non_failed_3d) * 100
        print(f"3D: {len(success_3d)}/{len(non_failed_3d)} = {cond_success_3d:.1f}%")

    # Time statistics
    print("\n" + "-" * 70)
    print("TIME STATISTICS (seconds)")
    print("-" * 70)

    def time_stats(results, label):
        if not results:
            return
        times = [r['elapsed_time'] for r in results]
        print(f"\n{label}:")
        print(f"  Mean: {sum(times)/len(times):.1f}s ({sum(times)/len(times)/60:.1f} min)")
        print(f"  Min:  {min(times):.1f}s")
        print(f"  Max:  {max(times):.1f}s")

    time_stats(results_2d, "2D")
    time_stats(results_3d, "3D")

    # Compute analysis
    print("\n" + "-" * 70)
    print("COMPUTATIONAL COST ANALYSIS")
    print("-" * 70)

    def compute_stats(results, label):
        if not results:
            return None
        times = [r['elapsed_time'] for r in results]
        evals = [r['evaluations'] for r in results]
        gens = [r['generations'] for r in results]
        total_time = sum(times)
        total_evals = sum(evals)
        total_gens = sum(gens)
        print(f"\n{label} (n={len(results)}):")
        print(f"  Total wall time:     {total_time:,.0f}s  ({total_time/3600:.1f} hours)")
        print(f"  Total evaluations:   {total_evals:,}")
        print(f"  Total generations:   {total_gens:,}")
        print(f"  Mean time/run:       {total_time/len(results):,.0f}s  ({total_time/len(results)/60:.1f} min)")
        print(f"  Mean evals/run:      {total_evals/len(results):,.0f}")
        print(f"  Mean gens/run:       {total_gens/len(results):.0f}")
        print(f"  Mean time/eval:      {total_time/total_evals:.3f}s")
        return total_time, total_evals, total_gens

    t2d = compute_stats(results_2d, "2D")
    t3d = compute_stats(results_3d, "3D")

    if t2d and t3d:
        print(f"\nComparison:")
        print(f"  Wall time ratio (3D/2D):     {t3d[0]/t2d[0]:.2f}x")
        print(f"  Evaluations ratio (3D/2D):   {t3d[1]/t2d[1]:.2f}x")
        print(f"  Cost per eval ratio (3D/2D): {(t3d[0]/t3d[1])/(t2d[0]/t2d[1]):.2f}x")
        print(f"  Combined compute:            {(t2d[0]+t3d[0])/3600:.1f} hours, {(t2d[1]+t3d[1]):,} evals")

    # Compute by outcome
    print("\n" + "-" * 70)
    print("COMPUTATIONAL COST BY OUTCOME")
    print("-" * 70)

    def compute_by_outcome(success, failure, stagnation, label):
        if not (success or failure or stagnation):
            return
        print(f"\n{label}:")
        for name, group in [("Success", success), ("Failure", failure), ("Stagnation", stagnation)]:
            if group:
                times = [r['elapsed_time'] for r in group]
                evals = [r['evaluations'] for r in group]
                gens = [r['generations'] for r in group]
                print(f"  {name:12s} (n={len(group):3d}): "
                      f"mean {sum(times)/len(times):7.0f}s, "
                      f"mean {sum(evals)//len(evals):6d} evals, "
                      f"mean {sum(gens)//len(gens):4d} gens")

    compute_by_outcome(success_2d, failure_2d, stagnation_2d, "2D")
    compute_by_outcome(success_3d, failure_3d, stagnation_3d, "3D")

    # Efficiency: compute per successful run
    print("\n" + "-" * 70)
    print("EFFICIENCY (total compute / number of successes)")
    print("-" * 70)

    if results_2d and success_2d:
        total_time_2d = sum(r['elapsed_time'] for r in results_2d)
        total_evals_2d = sum(r['evaluations'] for r in results_2d)
        print(f"\n2D: {total_time_2d/len(success_2d):,.0f}s per success "
              f"({total_evals_2d/len(success_2d):,.0f} evals per success)")

    if results_3d and success_3d:
        total_time_3d = sum(r['elapsed_time'] for r in results_3d)
        total_evals_3d = sum(r['evaluations'] for r in results_3d)
        print(f"3D: {total_time_3d/len(success_3d):,.0f}s per success "
              f"({total_evals_3d/len(success_3d):,.0f} evals per success)")

    if results_2d and results_3d and success_2d and success_3d:
        eff_time_2d = sum(r['elapsed_time'] for r in results_2d) / len(success_2d)
        eff_time_3d = sum(r['elapsed_time'] for r in results_3d) / len(success_3d)
        eff_evals_2d = sum(r['evaluations'] for r in results_2d) / len(success_2d)
        eff_evals_3d = sum(r['evaluations'] for r in results_3d) / len(success_3d)
        print(f"\n3D is {eff_time_2d/eff_time_3d:.2f}x more time-efficient per success")
        print(f"3D is {eff_evals_2d/eff_evals_3d:.2f}x more eval-efficient per success")

    # Statistical tests
    print("\n" + "-" * 70)
    print("STATISTICAL TESTS (Fisher's exact / Mann-Whitney U)")
    print("-" * 70)

    if results_2d and results_3d:
        n2d, n3d = len(results_2d), len(results_3d)

        # Failure rate
        table_fail = [[len(failure_2d), n2d - len(failure_2d)],
                      [len(failure_3d), n3d - len(failure_3d)]]
        _, p_fail = fisher_exact(table_fail)
        print(f"\nFailure rate:        2D={len(failure_2d)/n2d*100:.1f}%  3D={len(failure_3d)/n3d*100:.1f}%  p={p_fail:.4f}"
              f"  {'✓ SIG' if p_fail < 0.05 else 'n.s.'}")

        # Success rate (overall)
        table_suc = [[len(success_2d), n2d - len(success_2d)],
                     [len(success_3d), n3d - len(success_3d)]]
        _, p_suc = fisher_exact(table_suc)
        print(f"Overall success:     2D={len(success_2d)/n2d*100:.1f}%  3D={len(success_3d)/n3d*100:.1f}%  p={p_suc:.4f}"
              f"  {'✓ SIG' if p_suc < 0.05 else 'n.s.'}")

        # Conditional success (success | non-failure)
        nf2d, nf3d = len(non_failed_2d), len(non_failed_3d)
        if nf2d > 0 and nf3d > 0:
            table_cond = [[len(success_2d), nf2d - len(success_2d)],
                          [len(success_3d), nf3d - len(success_3d)]]
            _, p_cond = fisher_exact(table_cond)
            print(f"Cond. success:       2D={len(success_2d)/nf2d*100:.1f}%  3D={len(success_3d)/nf3d*100:.1f}%  p={p_cond:.4f}"
                  f"  {'✓ SIG' if p_cond < 0.05 else 'n.s.'}")

        # Stagnation rate
        table_stag = [[len(stagnation_2d), n2d - len(stagnation_2d)],
                      [len(stagnation_3d), n3d - len(stagnation_3d)]]
        _, p_stag = fisher_exact(table_stag)
        print(f"Stagnation rate:     2D={len(stagnation_2d)/n2d*100:.1f}%  3D={len(stagnation_3d)/n3d*100:.1f}%  p={p_stag:.4f}"
              f"  {'✓ SIG' if p_stag < 0.05 else 'n.s.'}")

        # Mann-Whitney U on generations to success (among successful runs only)
        if success_2d and success_3d:
            gens_s2d = [r['generations'] for r in success_2d]
            gens_s3d = [r['generations'] for r in success_3d]
            u_stat, p_gens = mannwhitneyu(gens_s2d, gens_s3d, alternative='two-sided')
            print(f"Gens to success:     2D mean={sum(gens_s2d)/len(gens_s2d):.0f}  3D mean={sum(gens_s3d)/len(gens_s3d):.0f}  "
                  f"Mann-Whitney p={p_gens:.4f}  {'✓ SIG' if p_gens < 0.05 else 'n.s.'}")

            # Mann-Whitney U on wall time to success
            time_s2d = [r['elapsed_time'] for r in success_2d]
            time_s3d = [r['elapsed_time'] for r in success_3d]
            _, p_time = mannwhitneyu(time_s2d, time_s3d, alternative='two-sided')
            print(f"Time to success:     2D mean={sum(time_s2d)/len(time_s2d):.0f}s  3D mean={sum(time_s3d)/len(time_s3d):.0f}s  "
                  f"Mann-Whitney p={p_time:.4f}  {'✓ SIG' if p_time < 0.05 else 'n.s.'}")

    # List failures
    print("\n" + "-" * 70)
    print("FAILED RUNS (fitness < 0.1)")
    print("-" * 70)

    if failure_2d:
        print(f"\n2D Failures ({len(failure_2d)}):")
        for r in sorted(failure_2d, key=lambda x: x['best_fitness']):
            print(f"  {r['name']}: fitness={r['best_fitness']:.6f}")
    else:
        print("\n2D: No failures!")

    if failure_3d:
        print(f"\n3D Failures ({len(failure_3d)}):")
        for r in sorted(failure_3d, key=lambda x: x['best_fitness']):
            print(f"  {r['name']}: fitness={r['best_fitness']:.6f}")
    else:
        print("\n3D: No failures!")

    # Stagnation details
    print("\n" + "-" * 70)
    print("STAGNATED RUNS (0.1 <= fitness < 0.95)")
    print("-" * 70)

    if stagnation_2d:
        print(f"\n2D Stagnation ({len(stagnation_2d)}):")
        for r in sorted(stagnation_2d, key=lambda x: -x['best_fitness'])[:10]:
            print(f"  {r['name']}: fitness={r['best_fitness']:.4f}")
        if len(stagnation_2d) > 10:
            print(f"  ... and {len(stagnation_2d) - 10} more")
    else:
        print("\n2D: No stagnation!")

    if stagnation_3d:
        print(f"\n3D Stagnation ({len(stagnation_3d)}):")
        for r in sorted(stagnation_3d, key=lambda x: -x['best_fitness'])[:10]:
            print(f"  {r['name']}: fitness={r['best_fitness']:.4f}")
        if len(stagnation_3d) > 10:
            print(f"  ... and {len(stagnation_3d) - 10} more")
    else:
        print("\n3D: No stagnation!")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        # Default path
        results_dir = os.path.join(os.path.dirname(__file__), "..", "experiments", "_Exp2Dvs3D_v3", "results")

    analyze_results(results_dir)
