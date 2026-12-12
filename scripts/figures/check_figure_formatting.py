#!/usr/bin/env python3
"""
Figure Formatting Check and Fix
===============================
This script identifies and fixes common formatting issues across all thesis figures:
1. Legend overlapping with plot elements
2. Text positioning issues
3. Label rotation and spacing
4. Figure size optimization
"""

from thesis import paths
import os
import re

def check_formatting_issues():
    """Check all figure scripts for potential formatting issues"""

    print("="*60)
    print("FIGURE FORMATTING ANALYSIS")
    print("="*60)

    figure_files = [f for f in os.listdir('.') if f.startswith('fig_4_') and f.endswith('.py')]
    figure_files.sort()

    issues_found = []

    for fig_file in figure_files:
        print(f"\n📊 Checking {fig_file}...")

        with open(fig_file, 'r') as f:
            content = f.read()
            lines = content.split('\n')

        file_issues = []

        # Check 1: Legend positioning
        legend_lines = [i for i, line in enumerate(lines) if 'legend(' in line and 'loc=' in line]
        for line_num in legend_lines:
            if "'upper right'" in lines[line_num]:
                file_issues.append(f"Line {line_num+1}: Legend in 'upper right' may overlap with data")

        # Check 2: Text positioning that might be too low
        text_lines = [i for i, line in enumerate(lines) if '.text(' in line and '-0.1' in line]
        for line_num in text_lines:
            file_issues.append(f"Line {line_num+1}: Text positioned at negative y-coordinate may be cut off")

        # Check 3: 45-degree rotation without proper alignment
        rotation_lines = [i for i, line in enumerate(lines) if 'rotation=45' in line and 'ha=' not in line and 'tick_params(' not in line]
        for line_num in rotation_lines:
            file_issues.append(f"Line {line_num+1}: 45-degree rotation without horizontal alignment specified")

        # Check 4: Figure size vs content
        figsize_lines = [i for i, line in enumerate(lines) if 'figsize=' in line]
        for line_num in figsize_lines:
            if '(14, 6)' in lines[line_num]:
                file_issues.append(f"Line {line_num+1}: Figure size (14,6) might be too narrow for content")

        # Check 5: Text overlapping potential
        text_density = len([line for line in lines if '.text(' in line])
        if text_density > 8:
            file_issues.append(f"High text density ({text_density} text elements) - check for overlaps")

        if file_issues:
            issues_found.extend([(fig_file, issue) for issue in file_issues])
            for issue in file_issues:
                print(f"  ⚠️  {issue}")
        else:
            print(f"  ✅ No obvious formatting issues found")

    print(f"\n{'='*60}")
    print(f"SUMMARY: {len(issues_found)} potential issues found across {len(figure_files)} figures")
    print(f"{'='*60}")

    return issues_found

def fix_common_issues():
    """Apply common formatting fixes"""

    print("\n🔧 APPLYING COMMON FORMATTING FIXES...")

    fixes_applied = []

    # Fix 1: Improve Figure 4.15 text positioning
    fig_15_file = 'fig_4_15_performance_hierarchy_and_effects.py'
    if os.path.exists(fig_15_file):
        with open(fig_15_file, 'r') as f:
            content = f.read()

        # Fix the interpretation labels positioning
        old_pattern = r"ax2\.text\(i, -0\.15, interpretation"
        new_pattern = "ax2.text(i, min(effect_values) - 0.3, interpretation"

        if re.search(old_pattern, content):
            content = re.sub(old_pattern, new_pattern, content)
            fixes_applied.append(f"{fig_15_file}: Fixed interpretation labels positioning")

        # Increase figure height to accommodate bottom text
        old_figsize = "figsize=(16, 7)"
        new_figsize = "figsize=(16, 8)"

        if old_figsize in content:
            content = content.replace(old_figsize, new_figsize)
            fixes_applied.append(f"{fig_15_file}: Increased figure height")

        with open(fig_15_file, 'w') as f:
            f.write(content)

    # Fix 2: Improve legend positioning in figures with potential overlaps
    legend_files = [
        'fig_4_13_spectral_focus_classification_metrics.py',
        'fig_4_14_spectral_focus_clustering_metrics.py',
        'fig_4_8_presence_performance_dist.py'
    ]

    for fig_file in legend_files:
        if os.path.exists(fig_file):
            with open(fig_file, 'r') as f:
                content = f.read()

            # Change 'upper right' to 'best' for automatic positioning
            old_legend = "loc='upper right'"
            new_legend = "loc='best'"

            if old_legend in content:
                content = content.replace(old_legend, new_legend)
                fixes_applied.append(f"{fig_file}: Changed legend positioning to 'best'")

            with open(fig_file, 'w') as f:
                f.write(content)

    # Figures 4.6 and 4.7 already align the labels with Text.set_ha().
    # Adding ha to Axes.tick_params would break both plotting scripts.

    print(f"\n✅ Applied {len(fixes_applied)} formatting fixes:")
    for fix in fixes_applied:
        print(f"  • {fix}")

    return fixes_applied

def main():
    """Main function to check and fix formatting issues"""

    # The original formatter edits its inputs. Only operate on disposable copies.
    import shutil
    destination = paths.write("figure_sources")
    os.makedirs(destination, exist_ok=False)
    for source in (paths.ROOT / "scripts" / "figures").glob("fig_4_*.py"):
        shutil.copyfile(source, os.path.join(destination, source.name))
    os.chdir(destination)

    # Check for issues
    issues = check_formatting_issues()

    # Apply fixes
    fixes = fix_common_issues()

    print(f"\n{'='*60}")
    print("FORMATTING CHECK COMPLETE")
    print(f"{'='*60}")
    print(f"Issues identified: {len(issues)}")
    print(f"Fixes applied: {len(fixes)}")

    if fixes:
        print(f"\n🔄 Regenerate the following figures to see improvements:")
        fixed_files = list(set([fix.split(':')[0] for fix in fixes]))
        for fig_file in fixed_files:
            print(f"  • python {fig_file}")

if __name__ == "__main__":
    main()
