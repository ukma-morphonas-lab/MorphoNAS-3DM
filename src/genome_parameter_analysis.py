"""
Analyze genome parameters from successful vs failed runs to find optimal 3D initialization values.
"""

import json
import glob
import os
import numpy as np
from collections import defaultdict


def extract_params(runs):
    """Extract key parameters from a list of runs."""
    params = defaultdict(list)
    for run in runs:
        g = run['genome']
        params['diffusion_rate'].append(g.get('diffusion_rate', 0))
        params['division_threshold'].append(g.get('division_threshold', 0))
        params['cell_differentiation_threshold'].append(g.get('cell_differentiation_threshold', 0))
        params['axon_growth_threshold'].append(g.get('axon_growth_threshold', 0))
        params['max_axon_length'].append(g.get('max_axon_length', 0))
        params['axon_connect_threshold'].append(g.get('axon_connect_threshold', 0))
        params['max_growth_steps'].append(g.get('max_growth_steps', 0))

        # Secretion rates
        prog_rates = g.get('progenitor_secretion_rates', [])
        neur_rates = g.get('neuron_secretion_rates', [])
        if prog_rates:
            params['prog_secretion_mean'].append(np.mean(prog_rates))
            params['prog_secretion_max'].append(np.max(prog_rates))
            params['prog_secretion_min'].append(np.min(prog_rates))
        if neur_rates:
            params['neur_secretion_mean'].append(np.mean(neur_rates))
            params['neur_secretion_max'].append(np.max(neur_rates))

        # Check threshold vs secretion constraint (Pattern B failure indicator)
        diff_thresh = g.get('cell_differentiation_threshold', 0)
        if prog_rates:
            params['threshold_minus_max_secretion'].append(diff_thresh - np.max(prog_rates))
            params['secretion_headroom'].append(np.max(prog_rates) - diff_thresh)

    return params


def analyze_genomes(results_dir: str):
    """Analyze genome parameters from experiment results."""

    # Collect data from all runs
    successful_3d = []
    failed_3d = []
    successful_2d = []
    failed_2d = []

    for folder in sorted(glob.glob(os.path.join(results_dir, 'K*_*D_R*'))):
        name = os.path.basename(folder)
        dim = '2D' if '_2D_' in name else '3D'

        stats_file = os.path.join(folder, 'stats.json')
        genome_file = os.path.join(folder, 'best_genome.json')

        if not os.path.exists(stats_file) or not os.path.exists(genome_file):
            continue

        with open(stats_file) as f:
            stats = json.load(f)

        with open(genome_file) as f:
            genome = json.load(f)

        fitness = stats.get('best_fitness', 0)

        data = {
            'name': name,
            'fitness': fitness,
            'genome': genome
        }

        if dim == '3D':
            if fitness == 1.0:
                successful_3d.append(data)
            elif fitness < 0.1:
                failed_3d.append(data)
        else:
            if fitness == 1.0:
                successful_2d.append(data)
            elif fitness < 0.1:
                failed_2d.append(data)

    print('=' * 70)
    print('GENOME PARAMETER ANALYSIS')
    print('=' * 70)
    print(f'Successful 3D runs: {len(successful_3d)}')
    print(f'Failed 3D runs: {len(failed_3d)}')
    print(f'Successful 2D runs: {len(successful_2d)}')
    print(f'Failed 2D runs: {len(failed_2d)}')

    # Extract parameters
    succ_3d_params = extract_params(successful_3d)
    fail_3d_params = extract_params(failed_3d)
    succ_2d_params = extract_params(successful_2d)

    param_names = [
        'diffusion_rate', 'division_threshold', 'cell_differentiation_threshold',
        'axon_growth_threshold', 'max_axon_length', 'axon_connect_threshold',
        'max_growth_steps', 'prog_secretion_mean', 'prog_secretion_max',
        'neur_secretion_mean', 'neur_secretion_max'
    ]

    print()
    print('=' * 70)
    print('COMPARING SUCCESSFUL vs FAILED 3D RUNS')
    print('=' * 70)
    print()
    print('{:<32} {:>10} {:>10} {:>10} {:>10}'.format(
        'Parameter', 'Succ Mean', 'Succ Std', 'Fail Mean', 'Fail Std'))
    print('-' * 75)

    for param in param_names:
        if succ_3d_params[param] and fail_3d_params[param]:
            s_mean = np.mean(succ_3d_params[param])
            s_std = np.std(succ_3d_params[param])
            f_mean = np.mean(fail_3d_params[param])
            f_std = np.std(fail_3d_params[param])
            # Highlight significant differences
            diff = abs(s_mean - f_mean)
            marker = ' ***' if diff > 0.1 else ''
            print('{:<32} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}{}'.format(
                param, s_mean, s_std, f_mean, f_std, marker))

    print()
    print('=' * 70)
    print('KEY INSIGHT: DIFFERENTIATION THRESHOLD vs SECRETION RATE')
    print('=' * 70)
    print()
    print('If cell_differentiation_threshold > max(progenitor_secretion_rates),')
    print('cells can NEVER differentiate into neurons (Pattern B failure).')
    print()

    if succ_3d_params['threshold_minus_max_secretion']:
        vals = succ_3d_params['threshold_minus_max_secretion']
        print(f'Successful 3D: mean={np.mean(vals):.4f}, min={np.min(vals):.4f}, max={np.max(vals):.4f}')
        positive = sum(1 for v in vals if v > 0)
        print(f'  Runs where threshold > max_secretion: {positive}/{len(vals)} ({positive/len(vals)*100:.1f}%)')

    if fail_3d_params['threshold_minus_max_secretion']:
        vals = fail_3d_params['threshold_minus_max_secretion']
        print(f'Failed 3D: mean={np.mean(vals):.4f}, min={np.min(vals):.4f}, max={np.max(vals):.4f}')
        positive = sum(1 for v in vals if v > 0)
        print(f'  Runs where threshold > max_secretion: {positive}/{len(vals)} ({positive/len(vals)*100:.1f}%)')

    print()
    print('=' * 70)
    print('COMPARING SUCCESSFUL 3D vs SUCCESSFUL 2D')
    print('=' * 70)
    print()
    print('{:<32} {:>10} {:>10} {:>10} {:>10}'.format(
        'Parameter', '3D Mean', '3D Std', '2D Mean', '2D Std'))
    print('-' * 75)

    for param in param_names:
        if succ_3d_params[param] and succ_2d_params[param]:
            s3_mean = np.mean(succ_3d_params[param])
            s3_std = np.std(succ_3d_params[param])
            s2_mean = np.mean(succ_2d_params[param])
            s2_std = np.std(succ_2d_params[param])
            diff = abs(s3_mean - s2_mean)
            marker = ' ***' if diff > 0.1 else ''
            print('{:<32} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}{}'.format(
                param, s3_mean, s3_std, s2_mean, s2_std, marker))

    print()
    print('=' * 70)
    print('RECOMMENDED INITIAL VALUES FOR 3D (based on successful 3D runs)')
    print('=' * 70)
    print()
    print('{:<35} {:>10} {:>10} {:>10}'.format(
        'Parameter', 'Median', 'Q25', 'Q75'))
    print('-' * 70)

    for param in param_names:
        if succ_3d_params[param]:
            vals = succ_3d_params[param]
            print('{:<35} {:>10.4f} {:>10.4f} {:>10.4f}'.format(
                param, np.median(vals), np.percentile(vals, 25), np.percentile(vals, 75)))

    # Secretion headroom recommendation
    print()
    print('=' * 70)
    print('RECOMMENDATION: ENSURE SECRETION HEADROOM')
    print('=' * 70)
    if succ_3d_params['secretion_headroom']:
        vals = succ_3d_params['secretion_headroom']
        print(f'Successful 3D secretion headroom (max_secretion - threshold):')
        print(f'  Median: {np.median(vals):.4f}')
        print(f'  Q25-Q75: [{np.percentile(vals, 25):.4f}, {np.percentile(vals, 75):.4f}]')
        print()
        print('SUGGESTION: Initialize with max(progenitor_secretion) > cell_differentiation_threshold')
        print('            to avoid Pattern B developmental deadlock.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default='experiments/_Exp2Dvs3D/results')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = args.results_dir
    if not os.path.isabs(results_dir):
        results_dir = os.path.join(script_dir, '..', results_dir)

    analyze_genomes(results_dir)
