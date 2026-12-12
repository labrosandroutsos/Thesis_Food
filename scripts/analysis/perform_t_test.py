from thesis import paths
import pandas as pd
from scipy import stats

# Data from averaged_10_runs_best_Models_f1.csv

if __name__ == "__main__":
    df1 = pd.read_csv(paths.read("results/thesis/clustering_comparison_results/averaged_10_runs_best_Models_f1.csv"), sep=';', decimal=',')
    f1_scores1 = df1['f1']

    # Data from presence_10_runs_best_Model_f1.csv

    df2 = pd.read_csv(paths.read("results/thesis/clustering_comparison_results/presence_10_runs_best_Model_f1.csv"), sep=';', decimal=',')
    f1_scores2 = df2['f1']

    # Perform t-test
    # Using equal_var=False for Welch's t-test, which doesn't assume equal population variance
    t_statistic, p_value = stats.ttest_ind(f1_scores1, f1_scores2, equal_var=False)

    print(f"T-statistic: {t_statistic}")
    print(f"P-value: {p_value}")

    alpha = 0.05  # Significance level
    if p_value < alpha:
        print("The difference in F1 scores is statistically significant (reject null hypothesis).")
    else:
        print("The difference in F1 scores is not statistically significant (fail to reject null hypothesis).")

    print(f"Mean F1 score for averaged_10_runs_best_Models_f1.csv: {f1_scores1.mean()}")
    print(f"Mean F1 score for presence_10_runs_best_Model_f1.csv: {f1_scores2.mean()}")
