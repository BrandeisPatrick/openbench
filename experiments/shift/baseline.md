# Matched-prompt distance as a point of comparison

Extra descriptive analysis motivated by [Gao, Liang and Guestrin](https://arxiv.org/abs/2410.20247). Specified after checking pilot completion, capping and budget, before reading the Opus replies or computing release contrasts. This is a standard unbiased squared maximum mean discrepancy (MMD) estimator for independent draws, applied to our opening kernel within prompt. It is not a reproduction of the authors' provider test or a new decision rule.

For a prompt with two replies from each release A and B use

    50 × [k(A1,A2) + k(B1,B2) − 2 × mean_ij k(Ai,Bj)].

Use the same feature kernel and range of characters as the primary score. Average equally across tasks and specifications and report individual task means. Allow negative estimates. Report all adjacent distances, the 4.8 to 5.5 distance, and the middle step minus the mean of its neighbors, using the same paired situation bootstrap. Also give results for the 24-case sample and the extra settings. Large distances can reflect common changes across tasks or changes confined to one specification. Compare this baseline with the task-centered cross-specification statistic, keeping the original decision fixed.
