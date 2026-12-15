# Graph only with log<sub>10</sub> K<sub>H</sub> clipped to [-6, 0] vs the standard Graph only (regression)

Splits used: 1, 2, 3, 4, 5 (5/5).

## ROC-AUC per split (seed mean)

|         |   clip [-6, 0] |   normal |   diff (clip - normal) |
|:--------|---------------:|---------:|-----------------------:|
| Split 1 |         0.8754 |   0.8481 |                 0.0273 |
| Split 2 |         0.8584 |   0.8658 |                -0.0074 |
| Split 3 |         0.8767 |   0.862  |                 0.0147 |
| Split 4 |         0.8602 |   0.8609 |                -0.0006 |
| Split 5 |         0.8546 |   0.856  |                -0.0013 |
| mean    |         0.865  |   0.8585 |                 0.0065 |
| SD      |         0.0102 |   0.0068 |                 0.0142 |

Difference clip - normal: +0.0065, clip higher in 2/5 splits, NB p 0.5459 (information only).

## Other metrics (mean (SD) over splits; MAE / RMSE / Spearman vs the unclipped log<sub>10</sub> K<sub>H</sub>)

| model        |   acc_mean |   acc_std |   mcc_mean |   mcc_std |   mae_unclipped_mean |   mae_unclipped_std |   rmse_unclipped_mean |   rmse_unclipped_std |   spearman_unclipped_mean |   spearman_unclipped_std |   mae_stored_target_mean |   mae_stored_target_std |
|:-------------|-----------:|----------:|-----------:|----------:|---------------------:|--------------------:|----------------------:|---------------------:|--------------------------:|-------------------------:|-------------------------:|------------------------:|
| clip [-6, 0] |      0.791 |     0.021 |      0.53  |     0.054 |                0.964 |               0.066 |                 1.386 |                0.088 |                     0.717 |                    0.031 |                    0.879 |                   0.065 |
| normal       |      0.776 |     0.029 |      0.515 |     0.048 |                1.004 |               0.079 |                 1.447 |                0.069 |                     0.705 |                    0.032 |                    1.004 |                   0.079 |
