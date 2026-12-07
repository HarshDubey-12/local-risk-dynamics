| Target | Model | MSE / benchmark, calm | MSE / benchmark, volatile | MSE / benchmark, crisis |
|---|---|---|---|---|
| return | Oracle (true conditional mean) | 0.938 | 0.976 | 0.913 |
| return | Historical mean | 1.000 | 1.000 | 1.000 |
| return | HAR (realised-vol history) | 1.004 | 1.005 | 0.996 |
| return | Ridge, 5 factors (global) | 0.998 | 1.005 | 1.017 |
| return | Local ridge, factor space (det.) | 0.998 | 1.009 | 1.054 |
| return | MCLLR, factor space (stoch.) | 0.995 | 1.004 | 1.038 |
| return | Local ridge, regime space (det.) | 1.052 | 1.105 | 1.057 |
| return | MCLLR, regime space (stoch.) | 0.990 | 1.001 | 1.001 |
| return | MCLLR, regime space, + RV (stoch.) | 0.989 | 1.008 | 0.973 |
| realized_vol | Oracle (true conditional mean) | 0.288 | 0.679 | 0.273 |
| realized_vol | Historical mean | 1.000 | 1.000 | 1.000 |
| realized_vol | HAR (realised-vol history) | 0.377 | 0.840 | 0.371 |
| realized_vol | Ridge, 5 factors (global) | 1.001 | 1.023 | 0.985 |
| realized_vol | Local ridge, factor space (det.) | 0.883 | 1.064 | 0.866 |
| realized_vol | MCLLR, factor space (stoch.) | 0.906 | 1.050 | 0.869 |
| realized_vol | Local ridge, regime space (det.) | 0.774 | 1.131 | 0.964 |
| realized_vol | MCLLR, regime space (stoch.) | 0.739 | 1.047 | 0.982 |
| realized_vol | MCLLR, regime space, + RV (stoch.) | 0.383 | 0.861 | 0.410 |
