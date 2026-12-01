| config | split | n_seeds | seeds | n_test | BLEU | ROUGE-1 | ROUGE-L | BERTScore-F1 | CWE_acc | CWE_macroF1 | detection_F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| codet5p-770m_random_cwe | random | 3 | 1,2,3 | 411 | 25.75 ± 3.73 | 43.57 ± 2.78 | 42.85 ± 2.68 | 46.39 ± 2.62 | 41.33 ± 3.01 | 25.20 ± 3.85 |  |
| codet5-base_repo_disjoint_cwe | repo_disjoint | 3 | 1,2,3 | 433 | 1.75 ± 0.67 | 20.90 ± 0.60 | 20.15 ± 0.66 | 24.75 ± 1.17 | 11.71 ± 1.36 | 2.03 ± 1.28 |  |
| codet5-small_repo_disjoint_cwe | repo_disjoint | 3 | 1,2,3 | 433 | 1.34 ± 0.45 | 19.35 ± 0.43 | 18.74 ± 0.39 | 22.35 ± 1.59 | 8.02 ± 4.19 | 0.79 ± 0.65 |  |
| codet5p-220m_repo_disjoint_cwe | repo_disjoint | 3 | 1,2,3 | 433 | 2.13 ± 0.79 | 21.84 ± 2.07 | 21.19 ± 2.02 | 24.20 ± 3.20 | 11.48 ± 7.94 | 2.43 ± 2.64 |  |
| codet5p-770m_repo_disjoint_cwe | repo_disjoint | 3 | 1,2,3 | 433 | 2.10 ± 0.57 | 23.39 ± 1.36 | 22.70 ± 1.44 | 25.36 ± 2.29 | 14.07 ± 1.30 | 3.17 ± 0.68 |  |
| codet5p-770m_repo_disjoint_cwe_len1024 | repo_disjoint | 1 | 1 | 433 | 2.83 | 24.48 | 23.86 | 23.78 | 14.62 | 3.68 |  |
| codet5p-770m_repo_disjoint_cwe_len256 | repo_disjoint | 1 | 1 | 433 | 1.99 | 21.81 | 21.12 | 24.62 | 12.97 | 2.26 |  |
| codet5p-770m_repo_disjoint_cwe_neg | repo_disjoint | 1 | 1 | 433 | 0.00 | 4.63 | 4.63 | -4.12 | 0.00 | 0.00 | 0.00 |
| codet5p-770m_repo_disjoint_summaryonly | repo_disjoint | 1 | 1 | 433 | 2.30 | 15.13 | 14.34 | 6.20 | 0.00 | 0.00 |  |
| codet5-base_temporal_cwe | temporal | 3 | 1,2,3 | 424 | 1.41 ± 0.08 | 17.43 ± 1.05 | 16.96 ± 0.82 | 21.76 ± 2.25 | 7.80 ± 0.14 | 0.75 ± 0.21 |  |
| codet5-small_temporal_cwe | temporal | 3 | 1,2,3 | 424 | 1.15 ± 0.17 | 16.90 ± 0.75 | 16.57 ± 0.65 | 23.80 ± 0.53 | 12.17 ± 3.44 | 1.23 ± 0.45 |  |
| codet5p-220m_temporal_cwe | temporal | 3 | 1,2,3 | 424 | 2.26 ± 0.76 | 18.62 ± 2.15 | 18.20 ± 2.16 | 21.34 ± 4.22 | 16.15 ± 4.54 | 3.92 ± 2.62 |  |
| codet5p-770m_temporal_cwe | temporal | 3 | 1,2,3 | 424 | 1.19 ± 0.07 | 17.75 ± 0.22 | 17.52 ± 0.22 | 23.39 ± 3.56 | 15.51 ± 0.72 | 3.20 ± 0.86 |  |
