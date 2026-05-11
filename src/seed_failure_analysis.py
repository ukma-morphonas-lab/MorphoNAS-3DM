"""
Statistical analysis of seed-dependent failures in 2D vs 3D experiments.

Tests whether certain random seeds are responsible for the higher 3D failure rate.
"""

from scipy.stats import fisher_exact
import json
import glob
import os


def analyze_seed_failures(results_dir: str):
    """Analyze failure patterns by seed."""

    # Collect data by seed and dimension
    seed_data = {}
    for folder in sorted(glob.glob(os.path.join(results_dir, 'K*_*D_R*'))):
        name = os.path.basename(folder)
        dim = '2D' if '_2D_' in name else '3D'

        stats_file = os.path.join(folder, 'stats.json')
        if not os.path.exists(stats_file):
            continue

        with open(stats_file) as f:
            s = json.load(f)

        seed = s['configuration']['ga_params']['seed']
        fitness = s['best_fitness']
        failed = fitness < 0.1

        if seed not in seed_data:
            seed_data[seed] = {'2D': {'total': 0, 'failed': 0}, '3D': {'total': 0, 'failed': 0}}

        seed_data[seed][dim]['total'] += 1
        if failed:
            seed_data[seed][dim]['failed'] += 1

    print('=' * 60)
    print('STATISTICAL TESTS FOR SEED-DEPENDENT FAILURES')
    print('=' * 60)

    # Show raw data first
    print('\nRaw failure data by seed:')
    print('Seed     | 2D fails/total | 3D fails/total')
    print('-' * 45)
    for seed in sorted(seed_data.keys()):
        s = seed_data[seed]
        print(f'{seed:6d}   | {s["2D"]["failed"]:2d}/{s["2D"]["total"]:2d}          | {s["3D"]["failed"]:2d}/{s["3D"]["total"]:2d}')

    # Test 1: Is seed 26226 (R03) significantly worse than other seeds?
    print()
    print('=' * 60)
    print('TEST 1: Is seed 26226 a "bad seed"?')
    print('H0: Seed 26226 has the same failure rate as other seeds')
    print('=' * 60)

    fail_26226 = seed_data[26226]['2D']['failed'] + seed_data[26226]['3D']['failed']
    total_26226 = seed_data[26226]['2D']['total'] + seed_data[26226]['3D']['total']
    success_26226 = total_26226 - fail_26226

    fail_others = sum(seed_data[s]['2D']['failed'] + seed_data[s]['3D']['failed']
                      for s in seed_data if s != 26226)
    total_others = sum(seed_data[s]['2D']['total'] + seed_data[s]['3D']['total']
                       for s in seed_data if s != 26226)
    success_others = total_others - fail_others

    contingency_seed = [[fail_26226, fail_others], [success_26226, success_others]]
    odds_ratio, p_value = fisher_exact(contingency_seed)

    print(f'Seed 26226: {fail_26226}/{total_26226} failures ({fail_26226/total_26226*100:.1f}%)')
    print(f'Other seeds: {fail_others}/{total_others} failures ({fail_others/total_others*100:.1f}%)')
    print(f"Fisher's exact test: p = {p_value:.4f}")
    print(f'Odds ratio: {odds_ratio:.2f}')
    if p_value < 0.05:
        print('=> SIGNIFICANT: Seed 26226 has higher failure rate')
    else:
        print('=> Not significant')

    # Test 2: Does seed 288390 (R05) only affect 3D?
    print()
    print('=' * 60)
    print('TEST 2: Does seed 288390 interact with dimension?')
    print('H0: Seed 288390 failure rate is same for 2D and 3D')
    print('=' * 60)

    fail_288_2d = seed_data[288390]['2D']['failed']
    total_288_2d = seed_data[288390]['2D']['total']
    fail_288_3d = seed_data[288390]['3D']['failed']
    total_288_3d = seed_data[288390]['3D']['total']

    contingency_288 = [[fail_288_2d, fail_288_3d],
                       [total_288_2d - fail_288_2d, total_288_3d - fail_288_3d]]
    odds_ratio_288, p_value_288 = fisher_exact(contingency_288)

    print(f'Seed 288390 in 2D: {fail_288_2d}/{total_288_2d} failures ({fail_288_2d/total_288_2d*100:.1f}%)')
    print(f'Seed 288390 in 3D: {fail_288_3d}/{total_288_3d} failures ({fail_288_3d/total_288_3d*100:.1f}%)')
    print(f"Fisher's exact test: p = {p_value_288:.4f}")
    if p_value_288 < 0.05:
        print('=> SIGNIFICANT: Seed 288390 affects 3D more than 2D')
    else:
        print('=> Not significant (sample size may be too small)')

    # Test 3: Are "bad seeds" responsible for all 3D failures?
    print()
    print('=' * 60)
    print('TEST 3: Bad seeds vs good seeds in 3D')
    print('=' * 60)

    bad_seeds = {26226, 288390}
    fail_3d_bad = sum(seed_data[s]['3D']['failed'] for s in bad_seeds if s in seed_data)
    total_3d_bad = sum(seed_data[s]['3D']['total'] for s in bad_seeds if s in seed_data)
    fail_3d_good = sum(seed_data[s]['3D']['failed'] for s in seed_data if s not in bad_seeds)
    total_3d_good = sum(seed_data[s]['3D']['total'] for s in seed_data if s not in bad_seeds)

    print(f'3D with bad seeds (26226, 288390): {fail_3d_bad}/{total_3d_bad} failures ({fail_3d_bad/total_3d_bad*100:.1f}%)')
    print(f'3D with good seeds: {fail_3d_good}/{total_3d_good} failures ({fail_3d_good/total_3d_good*100:.1f}%)')

    contingency_3d_seeds = [[fail_3d_bad, fail_3d_good],
                            [total_3d_bad - fail_3d_bad, total_3d_good - fail_3d_good]]
    odds_ratio_3d, p_value_3d = fisher_exact(contingency_3d_seeds)
    print(f"Fisher's exact test: p = {p_value_3d:.4f}")
    if p_value_3d < 0.05:
        print('=> SIGNIFICANT: Bad seeds cause significantly more 3D failures')

    # Test 4: If we exclude bad seeds, does 3D still fail more than 2D?
    print()
    print('=' * 60)
    print('TEST 4: 2D vs 3D with bad seeds excluded')
    print('H0: With good seeds only, 2D and 3D have equal failure rates')
    print('=' * 60)

    fail_2d_good = sum(seed_data[s]['2D']['failed'] for s in seed_data if s not in bad_seeds)
    total_2d_good = sum(seed_data[s]['2D']['total'] for s in seed_data if s not in bad_seeds)

    print(f'2D (good seeds only): {fail_2d_good}/{total_2d_good} failures ({fail_2d_good/total_2d_good*100:.1f}%)')
    print(f'3D (good seeds only): {fail_3d_good}/{total_3d_good} failures ({fail_3d_good/total_3d_good*100:.1f}%)')

    contingency_good = [[fail_2d_good, fail_3d_good],
                        [total_2d_good - fail_2d_good, total_3d_good - fail_3d_good]]
    odds_ratio_good, p_value_good = fisher_exact(contingency_good)
    print(f"Fisher's exact test: p = {p_value_good:.4f}")
    if p_value_good >= 0.05:
        print('=> NOT SIGNIFICANT: With good seeds, 2D and 3D have similar failure rates!')
        print('=> CONCLUSION: The 3D failure problem is ENTIRELY due to initialization sensitivity')
    else:
        print('=> SIGNIFICANT: 3D still fails more even with good seeds')

    # Summary
    print()
    print('=' * 60)
    print('SUMMARY')
    print('=' * 60)
    print()
    print('Key findings:')
    print(f'1. Seed 26226 is a "bad seed": p = {p_value:.4f}')
    print(f'2. Seed 288390 affects 3D specifically: p = {p_value_288:.4f}')
    print(f'3. Bad seeds cause 3D failures: p = {p_value_3d:.4f}')
    print(f'4. With good seeds, 2D ≈ 3D: p = {p_value_good:.4f}')

    return {
        'seed_26226_bad': {'p': p_value, 'odds_ratio': odds_ratio},
        'seed_288390_3d_specific': {'p': p_value_288, 'odds_ratio': odds_ratio_288},
        'bad_seeds_cause_3d_failures': {'p': p_value_3d, 'odds_ratio': odds_ratio_3d},
        '2d_vs_3d_good_seeds': {'p': p_value_good, 'odds_ratio': odds_ratio_good},
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default='experiments/_Exp2Dvs3D/results')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = args.results_dir
    if not os.path.isabs(results_dir):
        results_dir = os.path.join(script_dir, '..', results_dir)

    analyze_seed_failures(results_dir)
