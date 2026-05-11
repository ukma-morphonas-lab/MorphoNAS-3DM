"""
Comparative Experiment: 2D vs 3D Neural Development

This script runs controlled experiments comparing 2D and 3D neural development,
measuring convergence speed (evaluations to target fitness) and diversity of 
resulting topologies.

Usage:
    python experiment_2d_vs_3d.py --generate-configs --num-configs 10 --seed 42
    python experiment_2d_vs_3d.py --run-experiments --num-runs 5 --seed 42
    python experiment_2d_vs_3d.py --analyze --output-dir reports/2d_vs_3d
"""

import json
import os
import random
import argparse
import numpy as np
import glob
from typing import Dict
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiment_runner import ExperimentRunner
import networkx as nx

try:
    from detailed_analysis_2d_vs_3d import detailed_analyze_results
except ImportError:
    detailed_analyze_results = None

import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde
import warnings
warnings.filterwarnings('ignore')


# Fitness thresholds to track evaluations for (focusing on high fitness)
# Updated to track only high fitness thresholds
FITNESS_THRESHOLDS = [0.8, 0.85, 0.9, 0.95, 1.0]


def generate_matched_configs(
    stub_2d_path: str,
    stub_3d_path: str,
    num_configs: int = 10,
    seed: int = None
):
    """
    Generate matching 2D/3D config pairs with identical fitness targets.
    
    Args:
        stub_2d_path: Path to the 2D STUB.json file
        stub_3d_path: Path to the 3D STUB.json file
        num_configs: Number of config pairs to generate
        seed: Random seed for reproducibility
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    # Load stub configurations
    with open(stub_2d_path, 'r') as f:
        stub_2d = json.load(f)
    with open(stub_3d_path, 'r') as f:
        stub_3d = json.load(f)
    
    config_dir = os.path.dirname(stub_2d_path)
    
    # Define network size ranges (moderate sizes for fair comparison)
    min_neurons = 12
    max_neurons = 25
    
    for i in range(1, num_configs + 1):
        # Generate random network properties
        num_neurons = random.randint(min_neurons, max_neurons)
        
        # Calculate connections with moderate density
        min_density = 1.5 / (num_neurons - 1)
        max_density = 0.3
        density = random.uniform(min_density, max_density)
        max_possible_connections = num_neurons * (num_neurons - 1)
        num_connections = int(density * max_possible_connections)
        num_connections = max(num_connections, int(1.5 * num_neurons))
        
        # Generate a reference graph to get no_incoming count
        for attempt in range(10):
            G = nx.gnm_random_graph(num_neurons, num_connections, directed=True)
            no_incoming = sum(1 for node in G.nodes() if G.in_degree(node) == 0)
            if no_incoming > 0 and nx.is_weakly_connected(G):
                break
        
        # Create 2D config
        config_2d = json.loads(json.dumps(stub_2d))  # Deep copy
        config_2d['fitness_targets']['neurons'] = num_neurons
        config_2d['fitness_targets']['connections'] = num_connections
        config_2d['fitness_targets']['no_incoming'] = no_incoming
        
        # Create 3D config (identical targets)
        config_3d = json.loads(json.dumps(stub_3d))  # Deep copy
        config_3d['fitness_targets']['neurons'] = num_neurons
        config_3d['fitness_targets']['connections'] = num_connections
        config_3d['fitness_targets']['no_incoming'] = no_incoming
        
        # Save configs
        config_2d_path = os.path.join(config_dir, f"K{i:02d}_2D.json")
        config_3d_path = os.path.join(config_dir, f"K{i:02d}_3D.json")
        
        with open(config_2d_path, 'w') as f:
            json.dump(config_2d, f, indent=4)
        with open(config_3d_path, 'w') as f:
            json.dump(config_3d, f, indent=4)
        
        print(f"Generated config pair {i}: neurons={num_neurons}, "
              f"connections={num_connections}, no_incoming={no_incoming}")


def run_comparative_experiments(
    config_dir: str,
    num_runs: int = 5,
    experiment_seed: int = None,
    force: bool = False
):
    """
    Run experiments for all 2D/3D config pairs.
    
    Args:
        config_dir: Directory containing config files
        num_runs: Number of runs per config
        experiment_seed: Seed for generating experiment seeds
        force: Whether to force re-run even if results exist
    """
    if experiment_seed is not None:
        random.seed(experiment_seed)
    
    # Generate experiment seeds
    experiment_seeds = [random.randint(1, 1000000) for _ in range(num_runs)]
    
    # Find all 2D config files (will pair with 3D)
    config_files_2d = sorted(glob.glob(os.path.join(config_dir, "K*_2D.json")))
    config_files_2d = [f for f in config_files_2d if "_R" not in os.path.basename(f)]
    
    if not config_files_2d:
        print(f"No K*_2D.json configs found in {config_dir}")
        return
    
    print(f"Found {len(config_files_2d)} 2D config files")
    print(f"Will run {num_runs} experiments for each 2D/3D pair")
    print(f"Experiment seeds: {experiment_seeds}")
    
    for config_2d_path in config_files_2d:
        base_name = os.path.basename(config_2d_path).replace("_2D.json", "")
        config_3d_path = config_2d_path.replace("_2D.json", "_3D.json")
        
        if not os.path.exists(config_3d_path):
            print(f"Warning: No matching 3D config for {base_name}")
            continue
        
        # Run experiments for both 2D and 3D with same seeds
        for dim_type, config_path in [("2D", config_2d_path), ("3D", config_3d_path)]:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            for run_idx, seed in enumerate(experiment_seeds, 1):
                run_config = json.loads(json.dumps(config))
                run_config['ga_params']['seed'] = seed
                
                run_name = f"{base_name}_{dim_type}_R{run_idx:02d}"
                run_config_path = os.path.join(config_dir, f"{run_name}.json")
                
                with open(run_config_path, 'w') as f:
                    json.dump(run_config, f, indent=4)
                
                print(f"\nRunning {run_name} with seed {seed}")
                
                try:
                    runner = ExperimentRunner(run_config_path, force=force)
                    runner.run()
                except Exception as e:
                    print(f"Error running experiment: {e}")
                    import traceback
                    traceback.print_exc()


def extract_metrics_from_stats(stats: Dict) -> Dict:
    """
    Extract key metrics from experiment stats.
    
    Returns dict with:
        - evaluations_to_threshold_X: evaluations to reach each fitness threshold
        - final_fitness: best fitness achieved
        - final_evaluations: total evaluations
        - final_distinct_genomes: diversity metric
        - final_distinct_fitness_scores: diversity metric
        - final_neurons: neuron count
        - final_connections: connection count
    """
    metrics = {
        'final_fitness': stats.get('best_fitness', 0),
        'final_evaluations': stats.get('evaluations', 0),
    }
    
    generations_data = stats.get('generations_data', [])
    
    if generations_data:
        # Get final generation metrics
        final_gen = generations_data[-1]
        metrics['final_distinct_genomes'] = final_gen.get('distinct_genomes', 0)
        metrics['final_distinct_fitness_scores'] = final_gen.get('distinct_fitness_scores', 0)
        metrics['final_neurons'] = final_gen.get('neurons', 0)
        metrics['final_connections'] = final_gen.get('connections', 0)
        
        # Calculate variance across generations for diversity analysis
        neuron_counts = [g.get('neurons', 0) for g in generations_data]
        connection_counts = [g.get('connections', 0) for g in generations_data]
        metrics['neuron_count_variance'] = np.var(neuron_counts) if neuron_counts else 0
        metrics['connection_count_variance'] = np.var(connection_counts) if connection_counts else 0
        
        # Find evaluations to reach each fitness threshold
        for threshold in FITNESS_THRESHOLDS:
            key = f'evaluations_to_{str(threshold).replace(".", "_")}'
            metrics[key] = None  # Default: threshold not reached
            
            for gen_data in generations_data:
                if gen_data.get('best_fitness', 0) >= threshold:
                    metrics[key] = gen_data.get('evaluations', 0)
                    break
    
    return metrics


def generate_comparison_report(
    df_2d,
    df_3d,
    output_dir: str
) -> Dict:
    """Generate statistical comparison report."""
    
    report = {
        'n_2d': len(df_2d),
        'n_3d': len(df_3d),
        'metrics': {}
    }
    
    # Metrics to compare
    metric_keys = [
        'final_fitness',
        'final_evaluations',
        'final_distinct_genomes',
        'final_distinct_fitness_scores',
        'final_neurons',
        'final_connections',
    ]
    
    # Add threshold metrics
    for threshold in FITNESS_THRESHOLDS:
        key = f'evaluations_to_{str(threshold).replace(".", "_")}'
        metric_keys.append(key)
    
    for metric_key in metric_keys:
        # Get non-null values
        values_2d = df_2d[metric_key].dropna().tolist()
        values_3d = df_3d[metric_key].dropna().tolist()
        
        if not values_2d or not values_3d:
            continue
        
        # Calculate statistics
        mean_2d = np.mean(values_2d)
        std_2d = np.std(values_2d)
        mean_3d = np.mean(values_3d)
        std_3d = np.std(values_3d)
        
        # Perform t-test
        if len(values_2d) >= 2 and len(values_3d) >= 2:
            t_stat, p_value = stats.ttest_ind(values_2d, values_3d)
        else:
            t_stat, p_value = None, None
        
        report['metrics'][metric_key] = {
            '2d_mean': float(mean_2d),
            '2d_std': float(std_2d),
            '2d_n': len(values_2d),
            '3d_mean': float(mean_3d),
            '3d_std': float(std_3d),
            '3d_n': len(values_3d),
            't_statistic': float(t_stat) if t_stat is not None else None,
            'p_value': float(p_value) if p_value is not None else None
        }
    
    return report


def generate_comparison_plots(
    df_2d,
    df_3d,
    output_dir: str
):
    """Generate comparison visualization plots with improved styling."""
    
    # Set plot style
    plt.rcParams.update({
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 12,
        'figure.titlesize': 20
    })
    
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    
    # Combine dataframes for easier plotting
    df_2d_plot = df_2d.copy()
    df_2d_plot['dimension'] = '2D'
    df_3d_plot = df_3d.copy()
    df_3d_plot['dimension'] = '3D'
    df_combined = pd.concat([df_2d_plot, df_3d_plot], ignore_index=True)
    
    # Plot 1: Box plots for key metrics
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('2D vs 3D Comparison: Key Metrics', fontsize=20, fontweight='bold')
    
    # Fitness comparison
    sns.boxplot(data=df_combined, x='dimension', y='final_fitness', ax=axes[0, 0], 
                palette=['steelblue', 'darkorange'])
    axes[0, 0].set_ylabel('Final Fitness')
    axes[0, 0].set_xlabel('')
    axes[0, 0].set_title('Final Fitness Comparison')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Evaluations comparison
    sns.boxplot(data=df_combined, x='dimension', y='final_evaluations', ax=axes[0, 1],
                palette=['steelblue', 'darkorange'])
    axes[0, 1].set_ylabel('Total Evaluations')
    axes[0, 1].set_xlabel('')
    axes[0, 1].set_title('Computational Cost Comparison')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Diversity comparison (distinct genomes)
    if 'final_distinct_genomes' in df_combined.columns:
        sns.boxplot(data=df_combined, x='dimension', y='final_distinct_genomes', ax=axes[1, 0],
                    palette=['steelblue', 'darkorange'])
        axes[1, 0].set_ylabel('Distinct Genomes')
        axes[1, 0].set_xlabel('')
        axes[1, 0].set_title('Population Diversity Comparison')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Topology: Neurons
    if 'final_neurons' in df_combined.columns:
        sns.boxplot(data=df_combined, x='dimension', y='final_neurons', ax=axes[1, 1],
                    palette=['steelblue', 'darkorange'])
        axes[1, 1].set_ylabel('Neuron Count')
        axes[1, 1].set_xlabel('')
        axes[1, 1].set_title('Final Neuron Count Comparison')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_boxplots.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Evaluations to Fitness Thresholds
    fig, ax = plt.subplots(figsize=(12, 7))
    
    thresholds = []
    evals_2d_means = []
    evals_2d_stds = []
    evals_3d_means = []
    evals_3d_stds = []
    
    for threshold in FITNESS_THRESHOLDS:
        key = f'evaluations_to_{str(threshold).replace(".", "_")}'
        vals_2d = df_2d[key].dropna().tolist()
        vals_3d = df_3d[key].dropna().tolist()
        
        if vals_2d and vals_3d:
            thresholds.append(threshold)
            evals_2d_means.append(np.mean(vals_2d))
            evals_2d_stds.append(np.std(vals_2d))
            evals_3d_means.append(np.mean(vals_3d))
            evals_3d_stds.append(np.std(vals_3d))
    
    if thresholds:
        x = np.arange(len(thresholds))
        width = 0.35
        
        ax.bar(x - width/2, evals_2d_means, width, label='2D', 
               yerr=evals_2d_stds, capsize=5, color='steelblue', alpha=0.8)
        ax.bar(x + width/2, evals_3d_means, width, label='3D',
               yerr=evals_3d_stds, capsize=5, color='darkorange', alpha=0.8)
        
        ax.set_xlabel('Fitness Threshold', fontsize=16)
        ax.set_ylabel('Evaluations Required', fontsize=16)
        ax.set_title('Evaluations to Reach Fitness Thresholds', fontsize=18, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([str(t) for t in thresholds])
        ax.legend(fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'evaluations_to_threshold.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Topology Distribution (Neurons and Connections) - Histogram with KDE
    if 'final_neurons' in df_combined.columns and 'final_connections' in df_combined.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Topology Distribution Comparison', fontsize=18, fontweight='bold')
        
        # Neuron distribution - use histogram with KDE overlay
        for dim in ['2D', '3D']:
            data = df_combined[df_combined['dimension'] == dim]['final_neurons']
            color = 'steelblue' if dim == '2D' else 'darkorange'
            axes[0].hist(data, bins=20, alpha=0.6, label=dim, color=color, density=True)
            # Add KDE line
            if len(data) > 1:
                kde = gaussian_kde(data)
                x_range = np.linspace(data.min(), data.max(), 200)
                axes[0].plot(x_range, kde(x_range), color=color, linewidth=2, alpha=0.8)
        
        axes[0].set_xlabel('Neuron Count', fontsize=14)
        axes[0].set_ylabel('Density', fontsize=14)
        axes[0].set_title('Final Neuron Count Distribution', fontsize=16)
        axes[0].legend(fontsize=12)
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_xlim(left=0)  # Ensure no negative values shown
        
        # Connection distribution - use histogram with KDE overlay
        for dim in ['2D', '3D']:
            data = df_combined[df_combined['dimension'] == dim]['final_connections']
            color = 'steelblue' if dim == '2D' else 'darkorange'
            axes[1].hist(data, bins=20, alpha=0.6, label=dim, color=color, density=True)
            # Add KDE line
            if len(data) > 1:
                kde = gaussian_kde(data)
                x_range = np.linspace(data.min(), data.max(), 200)
                axes[1].plot(x_range, kde(x_range), color=color, linewidth=2, alpha=0.8)
        
        axes[1].set_xlabel('Connection Count', fontsize=14)
        axes[1].set_ylabel('Density', fontsize=14)
        axes[1].set_title('Final Connection Count Distribution', fontsize=16)
        axes[1].legend(fontsize=12)
        axes[1].grid(True, alpha=0.3, axis='y')
        axes[1].set_xlim(left=0)  # Ensure no negative values shown
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'topology_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 4: Scatter plot - Neurons vs Connections colored by dimension
    if 'final_neurons' in df_combined.columns and 'final_connections' in df_combined.columns:
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Use log scale if values span large ranges
        max_neurons = df_combined['final_neurons'].max()
        max_connections = df_combined['final_connections'].max()
        
        if max_neurons > 100 or max_connections > 100:
            ax.set_xscale('log')
            ax.set_yscale('log')
        
        sns.scatterplot(data=df_combined, x='final_neurons', y='final_connections', 
                       hue='dimension', style='dimension', s=100, alpha=0.6, ax=ax,
                       palette=['steelblue', 'darkorange'])
        
        ax.set_xlabel('Number of Neurons', fontsize=16)
        ax.set_ylabel('Number of Connections', fontsize=16)
        ax.set_title('Network Topology: Neurons vs Connections', fontsize=18, fontweight='bold')
        ax.legend(title='Dimension', fontsize=12, title_fontsize=14)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'topology_scatter.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 5: Success rate by K (if K is available)
    if 'K' in df_combined.columns and df_combined['K'].notna().any():
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Calculate success rate (fitness >= 1.0) by K and dimension
        success_data = df_combined.groupby(['K', 'dimension']).agg({
            'final_fitness': lambda x: (x >= 1.0).mean()
        }).reset_index()
        success_data.columns = ['K', 'dimension', 'success_rate']
        
        sns.barplot(data=success_data, x='K', y='success_rate', hue='dimension', ax=ax,
                   palette=['steelblue', 'darkorange'])
        
        ax.set_xlabel('Experiment K', fontsize=16)
        ax.set_ylabel('Success Rate (Fitness ≥ 1.0)', fontsize=16)
        ax.set_title('Success Rate by Experiment', fontsize=18, fontweight='bold')
        ax.legend(title='Dimension', fontsize=12, title_fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'success_rate_by_k.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Saved plots to {output_dir}")


def print_summary_table(report: Dict):
    """Print formatted summary table to console."""
    
    print("\n" + "="*80)
    print("2D vs 3D COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Metric':<35} {'2D (mean ± std)':<20} {'3D (mean ± std)':<20} {'p-value':<10}")
    print("-"*80)
    
    metric_names = {
        'final_fitness': 'Final Fitness',
        'final_evaluations': 'Total Evaluations',
        'final_distinct_genomes': 'Distinct Genomes',
        'final_distinct_fitness_scores': 'Distinct Fitness Scores',
        'final_neurons': 'Final Neurons',
        'final_connections': 'Final Connections',
    }
    
    # Add threshold names
    for threshold in FITNESS_THRESHOLDS:
        key = f'evaluations_to_{str(threshold).replace(".", "_")}'
        metric_names[key] = f'Evals to Fitness {threshold}'
    
    for key, name in metric_names.items():
        if key in report['metrics']:
            m = report['metrics'][key]
            val_2d = f"{m['2d_mean']:.4f} ± {m['2d_std']:.4f}"
            val_3d = f"{m['3d_mean']:.4f} ± {m['3d_std']:.4f}"
            p_val = f"{m['p_value']:.4f}" if m['p_value'] is not None else "N/A"
            
            # Highlight significant differences
            sig = "*" if m['p_value'] is not None and m['p_value'] < 0.05 else ""
            print(f"{name:<35} {val_2d:<20} {val_3d:<20} {p_val:<10}{sig}")
    
    print("-"*80)
    print("* indicates p < 0.05 (statistically significant difference)")
    print("="*80 + "\n")


def analyze_results(config_dir: str, output_dir: str = None):
    """Load stats.json from every run, build 2D/3D DataFrames, and emit
    report.json, plots, and a printed summary using the in-file helpers.

    Layout assumed (created by ExperimentRunner):
        <config_dir>/../results/<run_name>/stats.json
    where run_name looks like 'K01_2D_R03' or 'K01_3D_R03'.
    """
    results_dir = os.path.normpath(os.path.join(config_dir, '..', 'results'))
    if output_dir is None:
        output_dir = os.path.normpath(os.path.join(config_dir, '..', 'reports'))
    os.makedirs(output_dir, exist_ok=True)

    stats_files = sorted(glob.glob(os.path.join(results_dir, '*', 'stats.json')))
    if not stats_files:
        print(f"No stats.json files found under {results_dir}")
        return

    rows_2d, rows_3d = [], []
    for stats_path in stats_files:
        run_name = os.path.basename(os.path.dirname(stats_path))
        # Run names look like 'K01_2D_R03'
        parts = run_name.split('_')
        dim = next((p for p in parts if p in ('2D', '3D')), None)
        k_token = next((p for p in parts if p.startswith('K') and p[1:].isdigit()), None)
        if dim is None:
            continue
        with open(stats_path, 'r') as f:
            stats = json.load(f)
        row = extract_metrics_from_stats(stats)
        row['run_name'] = run_name
        row['dimension'] = dim
        row['K'] = k_token
        (rows_2d if dim == '2D' else rows_3d).append(row)

    if not rows_2d or not rows_3d:
        print(f"Need at least one 2D and one 3D run; found {len(rows_2d)} 2D and {len(rows_3d)} 3D.")
        return

    df_2d = pd.DataFrame(rows_2d)
    df_3d = pd.DataFrame(rows_3d)

    report = generate_comparison_report(df_2d, df_3d, output_dir)
    with open(os.path.join(output_dir, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    generate_comparison_plots(df_2d, df_3d, output_dir)
    print_summary_table(report)
    print(f"Saved report and plots to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='2D vs 3D Comparative Experiment Runner and Analyzer'
    )
    
    parser.add_argument('--generate-configs', action='store_true',
                        help='Generate matched 2D/3D config pairs')
    parser.add_argument('--run-experiments', action='store_true',
                        help='Run experiments for all configs')
    parser.add_argument('--analyze', action='store_true',
                        help='Analyze results and generate report')
    
    parser.add_argument('--config-dir', type=str,
                        default='experiments/_Exp2Dvs3D/configs',
                        help='Directory containing config files')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory to save analysis report')
    
    parser.add_argument('--num-configs', type=int, default=3,
                        help='Number of config pairs to generate (default: 3 for ~1 hour runtime)')
    parser.add_argument('--num-runs', type=int, default=5,
                        help='Number of runs per config')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--force', action='store_true',
                        help='Force re-run of experiments')
    
    args = parser.parse_args()
    
    # Resolve config directory path
    config_dir = args.config_dir
    if not os.path.isabs(config_dir):
        # Try relative to script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_dir = os.path.join(script_dir, '..', config_dir)
    
    if args.generate_configs:
        stub_2d = os.path.join(config_dir, 'STUB_2D.json')
        stub_3d = os.path.join(config_dir, 'STUB_3D.json')
        
        if not os.path.exists(stub_2d) or not os.path.exists(stub_3d):
            print(f"Error: STUB files not found in {config_dir}")
            print("Please create STUB_2D.json and STUB_3D.json first.")
            return
        
        generate_matched_configs(stub_2d, stub_3d, args.num_configs, args.seed)
        print(f"\nGenerated {args.num_configs} config pairs in {config_dir}")
    
    if args.run_experiments:
        run_comparative_experiments(
            config_dir, args.num_runs, args.seed, args.force
        )
    
    if args.analyze:
        if detailed_analyze_results is not None:
            detailed_analyze_results(config_dir, args.output_dir)
        else:
            analyze_results(config_dir, args.output_dir)
    
    if not any([args.generate_configs, args.run_experiments, args.analyze]):
        parser.print_help()


if __name__ == "__main__":
    main()