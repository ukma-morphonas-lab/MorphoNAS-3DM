#!/usr/bin/env python3
"""
Generate all figures for the diploma thesis.

Produces PDF figures referenced in diploma.tex:
  1. fitness_distribution.pdf    - Side-by-side histogram showing bimodal distribution
  2. outcome_rates.pdf           - Grouped bars: outcome rates with p-values
  3. success_rate_by_k.pdf       - Paired scatter: 2D vs 3D success per config
  4. convergence_trajectories.pdf - Mean convergence over generations

Usage:
    python generate_diploma_figures.py <results_dir>

Example:
    python generate_diploma_figures.py experiments/_Exp2Dvs3D_v3_full/_Exp2Dvs3D_v3/results/
"""

import os
import sys
import json
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact, mannwhitneyu

# Publication-quality settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.5,
})

COLOR_2D = '#0072B2'
COLOR_3D = '#D55E00'


def load_results(results_dir):
    """Load all experiment results from stats.json files."""
    runs = []
    generations = {}

    for folder in sorted(glob.glob(os.path.join(results_dir, 'K*_*D_R*'))):
        name = os.path.basename(folder)
        parts = name.split('_')
        if len(parts) < 3:
            continue

        stats_file = os.path.join(folder, 'stats.json')
        if not os.path.exists(stats_file):
            continue

        with open(stats_file, 'r') as f:
            data = json.load(f)

        gen_data = data.get('generations_data', [])
        generations[name] = gen_data

        runs.append({
            'name': name,
            'K': int(parts[0][1:]),
            'dim': parts[1],
            'fitness': data.get('best_fitness', 0),
            'generations': data.get('generations', 0),
            'evaluations': data.get('evaluations', 0),
            'elapsed_time': data.get('elapsed_time', 0),
        })

    return runs, generations


def _sig_label(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    return 'n.s.'


def fig_fitness_distribution(runs, output_path):
    """Side-by-side histogram showing bimodal fitness distribution."""
    data_2d = np.array([r['fitness'] for r in runs if r['dim'] == '2D'])
    data_3d = np.array([r['fitness'] for r in runs if r['dim'] == '3D'])

    fig, ax = plt.subplots(figsize=(5, 3.5))

    bins = np.linspace(0, 1.0, 30)
    width = (bins[1] - bins[0]) / 2.2

    counts_2d, _ = np.histogram(data_2d, bins=bins)
    counts_3d, _ = np.histogram(data_3d, bins=bins)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    ax.bar(bin_centers - width / 2, counts_2d, width=width, color=COLOR_2D,
           label='2D', alpha=0.85, edgecolor='white', linewidth=0.3)
    ax.bar(bin_centers + width / 2, counts_3d, width=width, color=COLOR_3D,
           label='3D', alpha=0.85, edgecolor='white', linewidth=0.3)

    ax.axvline(x=0.1, color='red', linestyle='--', linewidth=1, alpha=0.7,
               label='Failure threshold')
    ax.axvline(x=0.95, color='green', linestyle='--', linewidth=1, alpha=0.7,
               label='Success threshold')

    ax.set_xlabel('Final Fitness')
    ax.set_ylabel('Number of Runs')
    ax.legend(loc='upper center', fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.close()
    print(f'Saved {output_path}')


def fig_outcome_rates(runs, output_path):
    """Grouped bar chart of outcome rates with p-values.

    Shows all 4 rate comparisons: overall success, conditional success,
    stagnation, and failure, with significance annotations.
    """
    r2d = [r for r in runs if r['dim'] == '2D']
    r3d = [r for r in runs if r['dim'] == '3D']
    n2d, n3d = len(r2d), len(r3d)

    succ_2d = sum(1 for r in r2d if r['fitness'] >= 0.95)
    succ_3d = sum(1 for r in r3d if r['fitness'] >= 0.95)
    fail_2d = sum(1 for r in r2d if r['fitness'] < 0.1)
    fail_3d = sum(1 for r in r3d if r['fitness'] < 0.1)
    stag_2d = n2d - succ_2d - fail_2d
    stag_3d = n3d - succ_3d - fail_3d
    nonfail_2d = n2d - fail_2d
    nonfail_3d = n3d - fail_3d

    # Rates as percentages
    metrics = [
        ('Overall\nSuccess', succ_2d / n2d * 100, succ_3d / n3d * 100),
        ('Conditional\nSuccess', succ_2d / nonfail_2d * 100, succ_3d / nonfail_3d * 100),
        ('Stagnation', stag_2d / n2d * 100, stag_3d / n3d * 100),
        ('Failure', fail_2d / n2d * 100, fail_3d / n3d * 100),
    ]

    # p-values via Fisher's exact
    _, p_succ = fisher_exact([[succ_2d, n2d - succ_2d], [succ_3d, n3d - succ_3d]])
    _, p_cond = fisher_exact([[succ_2d, nonfail_2d - succ_2d], [succ_3d, nonfail_3d - succ_3d]])
    _, p_stag = fisher_exact([[stag_2d, n2d - stag_2d], [stag_3d, n3d - stag_3d]])
    _, p_fail = fisher_exact([[fail_2d, n2d - fail_2d], [fail_3d, n3d - fail_3d]])
    pvals = [p_succ, p_cond, p_stag, p_fail]

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(metrics))
    w = 0.3

    vals_2d = [m[1] for m in metrics]
    vals_3d = [m[2] for m in metrics]
    labels = [m[0] for m in metrics]

    bars_2d = ax.bar(x - w / 2, vals_2d, w, color=COLOR_2D, label='2D', alpha=0.85)
    bars_3d = ax.bar(x + w / 2, vals_3d, w, color=COLOR_3D, label='3D', alpha=0.85)

    # Add percentage labels on bars
    for bar in bars_2d:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=7.5)
    for bar in bars_3d:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=7.5)

    # Add p-value annotations between each pair
    for i, p in enumerate(pvals):
        max_h = max(vals_2d[i], vals_3d[i])
        y = max_h + 7
        sig = _sig_label(p)
        color = 'black' if p < 0.05 else 'gray'
        ax.text(x[i], y, f'p={p:.4f} ({sig})', ha='center', va='bottom',
                fontsize=7, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Rate (%)')
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.close()
    print(f'Saved {output_path}')


def fig_success_rate_by_k(runs, output_path):
    """Paired scatter plot: 2D vs 3D success rate per configuration."""
    from collections import defaultdict
    counts = defaultdict(lambda: {'total': 0, 'success': 0})
    for r in runs:
        key = (r['K'], r['dim'])
        counts[key]['total'] += 1
        if r['fitness'] >= 0.95:
            counts[key]['success'] += 1

    ks = sorted({r['K'] for r in runs})
    rate_2d = np.array([counts[(k, '2D')]['success'] / counts[(k, '2D')]['total']
                        if counts[(k, '2D')]['total'] > 0 else 0 for k in ks])
    rate_3d = np.array([counts[(k, '3D')]['success'] / counts[(k, '3D')]['total']
                        if counts[(k, '3D')]['total'] > 0 else 0 for k in ks])

    fig, ax = plt.subplots(figsize=(4.5, 4.5))

    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

    above = rate_3d > rate_2d
    below = rate_3d < rate_2d
    equal = rate_3d == rate_2d

    ax.scatter(rate_2d[above], rate_3d[above], color=COLOR_3D, s=40, alpha=0.7,
               label=f'3D > 2D ({above.sum()} configs)', zorder=3)
    ax.scatter(rate_2d[below], rate_3d[below], color=COLOR_2D, s=40, alpha=0.7,
               label=f'2D > 3D ({below.sum()} configs)', zorder=3)
    if equal.any():
        ax.scatter(rate_2d[equal], rate_3d[equal], color='gray', s=40, alpha=0.7,
                   label=f'Equal ({equal.sum()} configs)', zorder=3)

    ax.set_xlabel('2D Success Rate')
    ax.set_ylabel('3D Success Rate')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.legend(loc='lower right', fontsize=8, frameon=True, fancybox=False, edgecolor='black')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.close()
    print(f'Saved {output_path}')


def fig_stagnation(runs, output_path):
    """Side-by-side histogram of stagnated runs' fitness values.

    Text says: "Rather than becoming trapped at intermediate fitness values,
    3D runs tend to either converge decisively or fail at initialization."
    Shows 2D has many more runs stuck at intermediate fitness.
    """
    stag_2d = np.array([r['fitness'] for r in runs
                        if r['dim'] == '2D' and 0.1 <= r['fitness'] < 0.95])
    stag_3d = np.array([r['fitness'] for r in runs
                        if r['dim'] == '3D' and 0.1 <= r['fitness'] < 0.95])

    fig, ax = plt.subplots(figsize=(5, 3.5))

    bins = np.linspace(0.1, 0.95, 20)
    width = (bins[1] - bins[0]) / 2.2
    counts_2d, _ = np.histogram(stag_2d, bins=bins)
    counts_3d, _ = np.histogram(stag_3d, bins=bins)
    centers = (bins[:-1] + bins[1:]) / 2

    ax.bar(centers - width / 2, counts_2d, width=width, color=COLOR_2D,
           label=f'2D (n={len(stag_2d)})', alpha=0.85, edgecolor='white', linewidth=0.3)
    ax.bar(centers + width / 2, counts_3d, width=width, color=COLOR_3D,
           label=f'3D (n={len(stag_3d)})', alpha=0.85, edgecolor='white', linewidth=0.3)

    ax.set_xlabel('Final Fitness')
    ax.set_ylabel('Number of Stagnated Runs')
    ax.legend(loc='upper right', fontsize=8, frameon=True, fancybox=False, edgecolor='black')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.close()
    print(f'Saved {output_path}')


def fig_generations_to_success(runs, output_path):
    """Side-by-side histogram of generations to success for successful runs.

    Text says: "3D required significantly fewer generations
    (mean 114 vs 138, Mann-Whitney U, p=0.048)."
    """
    gens_2d = np.array([r['generations'] for r in runs
                        if r['dim'] == '2D' and r['fitness'] >= 0.95])
    gens_3d = np.array([r['generations'] for r in runs
                        if r['dim'] == '3D' and r['fitness'] >= 0.95])

    fig, ax = plt.subplots(figsize=(5, 3.5))

    bins = np.linspace(0, 500, 25)
    width = (bins[1] - bins[0]) / 2.2
    counts_2d, _ = np.histogram(gens_2d, bins=bins)
    counts_3d, _ = np.histogram(gens_3d, bins=bins)
    centers = (bins[:-1] + bins[1:]) / 2

    ax.bar(centers - width / 2, counts_2d, width=width, color=COLOR_2D,
           label=f'2D (n={len(gens_2d)}, mean={np.mean(gens_2d):.0f})',
           alpha=0.85, edgecolor='white', linewidth=0.3)
    ax.bar(centers + width / 2, counts_3d, width=width, color=COLOR_3D,
           label=f'3D (n={len(gens_3d)}, mean={np.mean(gens_3d):.0f})',
           alpha=0.85, edgecolor='white', linewidth=0.3)

    # Mean lines
    ax.axvline(x=np.mean(gens_2d), color=COLOR_2D, linestyle='--', linewidth=1.5, alpha=0.8)
    ax.axvline(x=np.mean(gens_3d), color=COLOR_3D, linestyle='--', linewidth=1.5, alpha=0.8)

    ax.set_xlabel('Generations to Success')
    ax.set_ylabel('Number of Runs')
    ax.legend(loc='upper right', fontsize=8, frameon=True, fancybox=False, edgecolor='black')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', alpha=0.3, linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.close()
    print(f'Saved {output_path}')


def fig_computational_efficiency(runs, output_path):
    """Two-panel bar chart: mean evaluations and mean time per run (all runs)."""
    r2d = [r for r in runs if r['dim'] == '2D']
    r3d = [r for r in runs if r['dim'] == '3D']

    mean_evals_2d = np.mean([r['evaluations'] for r in r2d]) / 1000
    mean_evals_3d = np.mean([r['evaluations'] for r in r3d]) / 1000
    mean_time_2d = np.mean([r['elapsed_time'] for r in r2d]) / 60
    mean_time_3d = np.mean([r['elapsed_time'] for r in r3d]) / 60

    # Per-evaluation cost
    cost_2d = sum(r['elapsed_time'] for r in r2d) / sum(r['evaluations'] for r in r2d)
    cost_3d = sum(r['elapsed_time'] for r in r3d) / sum(r['evaluations'] for r in r3d)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3.5))

    x = np.arange(1)
    w = 0.3

    # Left panel: mean evaluations per run
    b1 = ax1.bar(x - w / 2, [mean_evals_2d], w, color=COLOR_2D, label='2D', alpha=0.85)
    b2 = ax1.bar(x + w / 2, [mean_evals_3d], w, color=COLOR_3D, label='3D', alpha=0.85)
    ax1.set_ylabel('Mean Evaluations (thousands)')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'All runs\n(n={len(r2d)}+{len(r3d)})'])
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax1.legend(fontsize=8, frameon=True, fancybox=False, edgecolor='black')

    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                 f'{bar.get_height():.1f}k', ha='center', va='bottom', fontsize=8)
    for bar in b2:
        ax2_val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                 f'{bar.get_height():.1f}k', ha='center', va='bottom', fontsize=8)

    ratio_e = mean_evals_2d / mean_evals_3d if mean_evals_3d > 0 else 0
    ax1.set_title(f'3D uses {ratio_e:.2f}× fewer evals', fontsize=9)

    # Right panel: mean wall-clock time per run
    b3 = ax2.bar(x - w / 2, [mean_time_2d], w, color=COLOR_2D, label='2D', alpha=0.85)
    b4 = ax2.bar(x + w / 2, [mean_time_3d], w, color=COLOR_3D, label='3D', alpha=0.85)
    ax2.set_ylabel('Mean Time per Run (minutes)')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'All runs\n(n={len(r2d)}+{len(r3d)})'])
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.grid(True, axis='y', alpha=0.3, linewidth=0.5)
    ax2.legend(fontsize=8, frameon=True, fancybox=False, edgecolor='black')

    for bar in b3:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                 f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8)
    for bar in b4:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                 f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8)

    ratio_t = mean_time_2d / mean_time_3d if mean_time_3d > 0 else 0
    ax2.set_title(f'3D is {ratio_t:.2f}× faster overall', fontsize=9)

    # Per-eval cost annotation spanning both panels
    fig.text(0.5, 0.01,
             f'Per-evaluation cost: 2D = {cost_2d:.3f}s,  3D = {cost_3d:.3f}s  '
             f'(3D is {(cost_3d/cost_2d - 1)*100:.0f}% more expensive per eval)',
             ha='center', fontsize=8,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(output_path, format='pdf')
    plt.close()
    print(f'Saved {output_path}')


def fig_convergence_trajectories(generations, output_path):
    """Mean convergence trajectories over generations with std shading."""
    max_gens = 500
    common_gens = np.arange(0, max_gens + 1)

    def collect_and_interpolate(dim_tag):
        interpolated = []
        for name, gen_data in generations.items():
            if f'_{dim_tag}_' not in name or len(gen_data) < 2:
                continue
            gens = [g.get('generation', i) for i, g in enumerate(gen_data)]
            fitness = [g['best_fitness'] for g in gen_data]
            extended_gens = list(gens) + [max_gens]
            extended_fitness = list(fitness) + [fitness[-1]]
            interpolated.append(np.interp(common_gens, extended_gens, extended_fitness))
        return np.array(interpolated) if interpolated else None

    fig, ax = plt.subplots(figsize=(5, 3.5))

    for dim_tag, color, label in [('2D', COLOR_2D, '2D'), ('3D', COLOR_3D, '3D')]:
        interp = collect_and_interpolate(dim_tag)
        if interp is None:
            continue
        mean = np.mean(interp, axis=0)
        std = np.std(interp, axis=0)
        ax.plot(common_gens, mean, color=color, label=label, linewidth=2)
        ax.fill_between(common_gens, mean - std, mean + std, color=color, alpha=0.15)

    ax.set_xlabel('Generation')
    ax.set_ylabel('Mean Best Fitness')
    ax.set_xlim(0, max_gens)
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.close()
    print(f'Saved {output_path}')


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    results_dir = sys.argv[1]
    if not os.path.isabs(results_dir):
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', results_dir)

    figures_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'docs', 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    print(f'Loading results from: {results_dir}')
    runs, generations = load_results(results_dir)

    n2d = sum(1 for r in runs if r['dim'] == '2D')
    n3d = sum(1 for r in runs if r['dim'] == '3D')
    print(f'Loaded {len(runs)} runs ({n2d} 2D, {n3d} 3D)')

    fig_fitness_distribution(runs, os.path.join(figures_dir, 'fitness_distribution.pdf'))
    fig_success_rate_by_k(runs, os.path.join(figures_dir, 'success_rate_by_k.pdf'))
    fig_stagnation(runs, os.path.join(figures_dir, 'stagnation_distribution.pdf'))
    fig_generations_to_success(runs, os.path.join(figures_dir, 'generations_to_success.pdf'))
    fig_convergence_trajectories(generations, os.path.join(figures_dir, 'convergence_trajectories.pdf'))
    fig_computational_efficiency(runs, os.path.join(figures_dir, 'computational_efficiency.pdf'))

    print('\nAll diploma figures generated.')


if __name__ == '__main__':
    main()
