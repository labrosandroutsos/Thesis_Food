#!/usr/bin/env python3
"""
Figure 4.15: Performance Hierarchy and Effect Sizes Summary
==========================================================
This script generates Figure 4.15 for the thesis, providing a final high-level
summary of the comparative performance across all approaches and the statistical
significance of these differences.

Layout: 1x2 figure
- Left: Performance Hierarchy Across All Approaches (Bar Chart)
- Right: Effect Sizes (Cohen's d Bar Chart)
"""

from thesis import paths
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
if __name__ == "__main__":
    warnings.filterwarnings('ignore')

    # Set style for publication-quality plots
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 11,
        'figure.titlesize': 16
    })

def load_data():
    """Load and prepare the clustering results data"""
    # Load the datasets
    file_path_embedding = paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")
    file_path_presence = paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")

    # Read CSVs
    df_embedding = pd.read_csv(file_path_embedding, delimiter=';', decimal=',')
    df_presence = pd.read_csv(file_path_presence, delimiter=';', decimal=',')

    # Add data type identifier
    df_embedding['data_type'] = 'Embedding-based'
    df_presence['data_type'] = 'Presence-based'

    # Extract algorithm names (remove parameters)
    df_embedding['algorithm_clean'] = df_embedding['algorithm'].str.split('(').str[0].str.strip()
    df_presence['algorithm_clean'] = df_presence['algorithm'].str.split('(').str[0].str.strip()

    # Add spectral indicator
    df_embedding['is_spectral'] = df_embedding['algorithm_clean'].str.contains('Spectral', case=False)
    df_presence['is_spectral'] = df_presence['algorithm_clean'].str.contains('Spectral', case=False)

    return df_embedding, df_presence

def calculate_effect_size(data1, data2):
    """Calculate Cohen's d effect size"""
    try:
        pooled_std = np.sqrt(((len(data1)-1)*data1.var() + (len(data2)-1)*data2.var()) / (len(data1) + len(data2) - 2))
        cohens_d = (data1.mean() - data2.mean()) / pooled_std if pooled_std != 0 else 0
        return cohens_d
    except:
        return 0

def create_figure_4_15():
    """Create Figure 4.15: Performance Hierarchy and Effect Sizes Summary"""

    # Load data
    df_embedding, df_presence = load_data()

    print("=== FIGURE 4.15: PERFORMANCE HIERARCHY AND EFFECT SIZES ===")
    print(f"Total embedding models: {len(df_embedding)}")
    print(f"Total presence models: {len(df_presence)}")

    # Create the figure with 1x2 layout
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle('Figure 4.15: Performance Hierarchy and Statistical Effect Sizes',
                 fontsize=16, fontweight='bold')

    # ========================================
    # SUBPLOT 1: Performance Hierarchy
    # ========================================
    ax1 = axes[0]

    # Calculate performance for different model groups
    spectral_emb = df_embedding[df_embedding['is_spectral']]['f1'].mean()
    spectral_pres = df_presence[df_presence['is_spectral']]['f1'].mean()
    non_spectral_pres = df_presence[~df_presence['is_spectral']]['f1'].mean()

    # Create categories and their F1 means
    categories = [
        'All Embedding\nModels',
        'All Presence\nModels',
        'Spectral\n(Embedding)',
        'Spectral\n(Presence)',
        'Non-Spectral\n(Presence)'
    ]

    f1_means = [
        df_embedding['f1'].mean(),
        df_presence['f1'].mean(),
        spectral_emb,
        spectral_pres,
        non_spectral_pres
    ]

    # Define colors for different categories
    colors = ['#2E86AB', '#A23B72', '#1B5E7F', '#7A1B4F', '#D1477A']

    # Create bar chart
    bars = ax1.bar(categories, f1_means, color=colors, alpha=0.8, edgecolor='black', linewidth=1)

    ax1.set_ylabel('Mean F1 Score')
    ax1.set_title('Performance Hierarchy Across All Approaches', fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.tick_params(axis='x', rotation=45)
    for label in ax1.get_xticklabels():
        label.set_ha('right')

    # Add value labels on bars
    for bar, value in zip(bars, f1_means):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # ========================================
    # SUBPLOT 2: Effect Sizes
    # ========================================
    ax2 = axes[1]

    # Calculate effect sizes for key comparisons
    effect_comparisons = {
        'Embedding vs\nPresence\n(All Models)': calculate_effect_size(
            df_embedding['f1'], df_presence['f1']
        ),
        'Spectral vs\nNon-Spectral\n(Presence)': calculate_effect_size(
            df_presence[df_presence['is_spectral']]['f1'],
            df_presence[~df_presence['is_spectral']]['f1']
        ),
        'Spectral Embedding\nvs Spectral Presence': calculate_effect_size(
            df_embedding[df_embedding['is_spectral']]['f1'],
            df_presence[df_presence['is_spectral']]['f1']
        ),
        'Best Embedding\nvs Best Presence': calculate_effect_size(
            pd.Series([df_embedding['f1'].max()]),
            pd.Series([df_presence['f1'].max()])
        )
    }

    # Create bar chart for effect sizes
    comparison_names = list(effect_comparisons.keys())
    effect_values = list(effect_comparisons.values())

    # Color bars based on effect size magnitude
    bar_colors = []
    for effect in effect_values:
        abs_effect = abs(effect)
        if abs_effect < 0.2:
            bar_colors.append('#90EE90')  # Light green for negligible
        elif abs_effect < 0.5:
            bar_colors.append('#FFD700')  # Gold for small
        elif abs_effect < 0.8:
            bar_colors.append('#FFA500')  # Orange for medium
        else:
            bar_colors.append('#FF6347')  # Red for large

    bars = ax2.bar(comparison_names, effect_values, color=bar_colors, alpha=0.8,
                   edgecolor='black', linewidth=1)

    ax2.set_ylabel("Cohen's d (Effect Size)")
    ax2.set_title('Statistical Effect Sizes', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.tick_params(axis='x', rotation=45)
    for label in ax2.get_xticklabels():
        label.set_ha('right')

    # Add horizontal reference lines for effect size interpretation
    ax2.axhline(y=0.2, color='green', linestyle='--', alpha=0.7, label='Small Effect')
    ax2.axhline(y=0.5, color='orange', linestyle='--', alpha=0.7, label='Medium Effect')
    ax2.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='Large Effect')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)

    # Add value labels on bars
    for bar, value in zip(bars, effect_values):
        height = bar.get_height()
        y_pos = height + 0.05 if height >= 0 else height - 0.05
        ax2.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{value:.3f}', ha='center', va='bottom' if height >= 0 else 'top',
                fontweight='bold', fontsize=10)

    # Add effect size interpretation labels
    for i, (bar, value) in enumerate(zip(bars, effect_values)):
        abs_value = abs(value)
        if abs_value < 0.2:
            interpretation = 'Negligible'
        elif abs_value < 0.5:
            interpretation = 'Small'
        elif abs_value < 0.8:
            interpretation = 'Medium'
        else:
            interpretation = 'Large'

        ax2.text(i, min(effect_values) - 0.2, interpretation, ha='center', va='top',
                fontsize=9, style='italic',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))

    ax2.legend(loc='best', fontsize=9)

    plt.tight_layout()

    # Save the figure
    plt.savefig(paths.write("figures/fig_4_15_performance_hierarchy_and_effects.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Print comprehensive analysis
    print("\n=== PERFORMANCE HIERARCHY ANALYSIS ===")

    # Sort and display performance hierarchy
    performance_data = list(zip(categories, f1_means))
    performance_data.sort(key=lambda x: x[1], reverse=True)

    print("Performance Ranking (F1 Score):")
    for rank, (category, f1_score) in enumerate(performance_data):
        print(f"{rank+1:2d}. {category:25s}: {f1_score:.4f}")

    print(f"\n=== EFFECT SIZE ANALYSIS ===")
    print("Effect Size Comparisons (Cohen's d):")

    for comparison, effect in effect_comparisons.items():
        abs_effect = abs(effect)
        if abs_effect < 0.2:
            magnitude = "Negligible"
        elif abs_effect < 0.5:
            magnitude = "Small"
        elif abs_effect < 0.8:
            magnitude = "Medium"
        else:
            magnitude = "Large"

        direction = "favors first group" if effect > 0 else "favors second group"
        print(f"• {comparison:30s}: {effect:+.3f} ({magnitude}, {direction})")

    print(f"\n=== KEY STATISTICAL INSIGHTS ===")

    # Performance spread analysis
    f1_range = max(f1_means) - min(f1_means)
    print(f"• Performance range across all approaches: {f1_range:.4f}")
    print(f"• Best performing approach: {performance_data[0][0]} ({performance_data[0][1]:.4f})")
    print(f"• Worst performing approach: {performance_data[-1][0]} ({performance_data[-1][1]:.4f})")

    # Effect size summary
    large_effects = sum(1 for effect in effect_values if abs(effect) >= 0.8)
    medium_effects = sum(1 for effect in effect_values if 0.5 <= abs(effect) < 0.8)
    small_effects = sum(1 for effect in effect_values if 0.2 <= abs(effect) < 0.5)
    negligible_effects = sum(1 for effect in effect_values if abs(effect) < 0.2)

    print(f"• Effect size distribution: {large_effects} Large, {medium_effects} Medium, {small_effects} Small, {negligible_effects} Negligible")

    # Statistical significance implications
    significant_effects = sum(1 for effect in effect_values if abs(effect) >= 0.5)
    print(f"• Practically significant differences (|d| ≥ 0.5): {significant_effects}/{len(effect_values)}")

    # Algorithm-specific insights
    spectral_advantage_emb = spectral_emb - df_embedding['f1'].mean()
    spectral_advantage_pres = spectral_pres - df_presence['f1'].mean()

    print(f"• Spectral clustering advantage in embedding models: {spectral_advantage_emb:+.4f}")
    print(f"• Spectral clustering advantage in presence models: {spectral_advantage_pres:+.4f}")

    # Cross-method comparison
    overall_emb_advantage = df_embedding['f1'].mean() - df_presence['f1'].mean()
    print(f"• Overall embedding-based advantage: {overall_emb_advantage:+.4f}")

    print("\n" + "="*60)
    print("✅ FIGURE 4.15 GENERATED SUCCESSFULLY!")
    print("📊 File saved: fig_4_15_performance_hierarchy_and_effects.png")
    print("="*60)

if __name__ == "__main__":
    create_figure_4_15()
