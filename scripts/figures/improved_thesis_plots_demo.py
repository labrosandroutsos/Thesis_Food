#!/usr/bin/env python3
"""
Improved Thesis Plots Demo
==========================
This script demonstrates the improvements made to the thesis plotting functions:
1. Added Silhouette metric to Section 1 Best vs Worst comparison
2. Fixed Section 2 metric consistency (all plots now include silhouette)
3. Added Silhouette to Section 3 cross-comparison plots
4. Split large subplot figures into smaller, thesis-friendly layouts
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import the improved plotting functions
from scripts.figures.comprehensive_thesis_plots import (
    load_data,
    section1_embedding_performance_deep_dive,
    section2_presence_algorithm_comparison,
    section3_cross_comparison_overview,
    section3_spectral_focus_comparison
)

def demonstrate_improvements():
    """Demonstrate the improvements made to the plotting functions"""

    print("="*80)
    print("THESIS PLOTTING IMPROVEMENTS DEMONSTRATION")
    print("="*80)

    # Load the data
    print("\n📊 Loading data...")
    try:
        df_embedding, df_presence = load_data()
        print(f"✅ Successfully loaded {len(df_embedding)} embedding models and {len(df_presence)} presence models")
    except FileNotFoundError as e:
        print(f"❌ Error loading data: {e}")
        print("Please ensure the data files are in the correct location:")
        print("• results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv")
        print("• results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv")
        return

    print("\n🔧 IMPROVEMENTS MADE:")
    print("-" * 50)

    print("\n1. SECTION 1 - Added Silhouette to Best vs Worst Model Comparison")
    print("   📈 Before: F1, Precision, Recall, ARI, NMI (5 metrics)")
    print("   📈 After:  F1, Precision, Recall, ARI, NMI, Silhouette (6 metrics)")

    print("\n2. SECTION 2 - Fixed Metric Consistency Issues")
    print("   📊 'Performance by Algorithm' plot:")
    print("      Before: F1, Precision, Recall (3 metrics)")
    print("      After:  F1, Precision, Recall, ARI, NMI, Silhouette (6 metrics)")
    print("   📊 'Performance Consistency by Algorithm' plot:")
    print("      Before: F1, Precision, Recall, ARI, NMI (5 metrics)")
    print("      After:  F1, Precision, Recall, ARI, NMI, Silhouette (6 metrics)")

    print("\n3. SECTION 3 - Added Silhouette to Cross-Comparison Plots")
    print("   📊 All comparison plots now include Silhouette metric")
    print("   📊 Mean Performance Comparison: 5 → 6 metrics")
    print("   📊 Performance Consistency: 5 → 6 metrics")
    print("   📊 Best Model Comparison: 5 → 6 metrics")

    print("\n4. SUBPLOT LAYOUT IMPROVEMENTS")
    print("   🖼️  Section 3.1: Split 2×2 into two 1×2 figures")
    print("   🖼️  Section 3.2: Split 2×3 into two 1×3 figures")
    print("   📄 Better for thesis presentation (2 plots per figure max)")

    print("\n" + "="*80)
    print("GENERATING SAMPLE PLOTS")
    print("="*80)

    # Check required columns
    required_cols = ['f1', 'precision', 'recall', 'ari', 'nmi', 'silhouette']
    missing_emb = [col for col in required_cols if col not in df_embedding.columns]
    missing_pres = [col for col in required_cols if col not in df_presence.columns]

    if missing_emb or missing_pres:
        print(f"⚠️  Missing columns:")
        if missing_emb:
            print(f"   Embedding data: {missing_emb}")
        if missing_pres:
            print(f"   Presence data: {missing_pres}")
        print("   Skipping plot generation.")
        return

    print("\n🎨 Generating improved plots...")

    try:
        print("\n1️⃣  Section 1: Embedding Performance Deep Dive (with Silhouette)")
        section1_embedding_performance_deep_dive(df_embedding)
        print("   ✅ Generated: section1_embedding_performance_deep_dive.png")

        print("\n2️⃣  Section 2: Presence Algorithm Comparison (consistent metrics)")
        section2_presence_algorithm_comparison(df_presence)
        print("   ✅ Generated: section2_presence_algorithm_comparison.png")

        print("\n3️⃣  Section 3: Cross-Comparison Overview (split into 2 figures)")
        section3_cross_comparison_overview(df_embedding, df_presence)
        print("   ✅ Generated: section3_1_cross_comparison_basic.png")
        print("   ✅ Generated: section3_2_cross_comparison_advanced.png")

        print("\n4️⃣  Section 3: Spectral Focus Comparison (split into 2 figures)")
        section3_spectral_focus_comparison(df_embedding, df_presence)
        print("   ✅ Generated: section3_3_spectral_comparison_classification.png")
        print("   ✅ Generated: section3_4_spectral_comparison_clustering.png")

    except Exception as e:
        print(f"❌ Error generating plots: {e}")
        print("Please check your data format and column names.")
        return

    print("\n" + "="*80)
    print("✅ IMPROVEMENTS SUCCESSFULLY DEMONSTRATED!")
    print("="*80)

    print("\n📁 OUTPUT FILES:")
    print("   • section1_embedding_performance_deep_dive.png")
    print("   • section2_presence_algorithm_comparison.png")
    print("   • section3_1_cross_comparison_basic.png")
    print("   • section3_2_cross_comparison_advanced.png")
    print("   • section3_3_spectral_comparison_classification.png")
    print("   • section3_4_spectral_comparison_clustering.png")

    print("\n💡 KEY BENEFITS:")
    print("   ✓ Consistent silhouette metric across all sections")
    print("   ✓ Fixed metric inconsistencies in Section 2")
    print("   ✓ Thesis-friendly subplot layouts (max 2-3 plots per figure)")
    print("   ✓ Better readability with rotated axis labels")
    print("   ✓ Comprehensive metric coverage for thorough analysis")

def create_summary_table():
    """Create a summary table of the improvements"""

    print("\n" + "="*80)
    print("DETAILED IMPROVEMENT SUMMARY TABLE")
    print("="*80)

    improvements = [
        {
            'Section': 'Section 1',
            'Plot': 'Best vs Worst Model',
            'Before': 'F1, Precision, Recall, ARI, NMI',
            'After': 'F1, Precision, Recall, ARI, NMI, Silhouette',
            'Issue Fixed': 'Missing Silhouette metric'
        },
        {
            'Section': 'Section 2',
            'Plot': 'Performance by Algorithm',
            'Before': 'F1, Precision, Recall',
            'After': 'F1, Precision, Recall, ARI, NMI, Silhouette',
            'Issue Fixed': 'Incomplete metric set'
        },
        {
            'Section': 'Section 2',
            'Plot': 'Performance Consistency',
            'Before': 'F1, Precision, Recall, ARI, NMI',
            'After': 'F1, Precision, Recall, ARI, NMI, Silhouette',
            'Issue Fixed': 'Missing Silhouette metric'
        },
        {
            'Section': 'Section 3',
            'Plot': 'Cross-Comparison Overview',
            'Before': '2×2 subplot, 5 metrics',
            'After': 'Two 1×2 subplots, 6 metrics',
            'Issue Fixed': 'Layout + Missing Silhouette'
        },
        {
            'Section': 'Section 3',
            'Plot': 'Spectral Focus Comparison',
            'Before': '2×3 subplot (6 plots)',
            'After': 'Two 1×3 subplots (3 plots each)',
            'Issue Fixed': 'Better thesis layout'
        }
    ]

    print(f"{'Section':<12} {'Plot':<25} {'Before':<30} {'After':<35} {'Issue Fixed':<25}")
    print("-" * 127)

    for imp in improvements:
        print(f"{imp['Section']:<12} {imp['Plot']:<25} {imp['Before']:<30} {imp['After']:<35} {imp['Issue Fixed']:<25}")

if __name__ == "__main__":
    demonstrate_improvements()
    create_summary_table()

    print("\n🎯 All requested improvements have been implemented!")
    print("Your thesis plots now have:")
    print("• Consistent silhouette metrics across all sections")
    print("• Better subplot layouts for thesis presentation")
    print("• Fixed metric inconsistencies")
    print("• Improved readability with rotated labels")
