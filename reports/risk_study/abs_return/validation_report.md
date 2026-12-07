# Data validation report

- Source: `data\raw\F-F_Research_Data_5_Factors_2x3.csv` (hash `3bd08ad9`)
- Status: **PASSED**
- Monthly rows: 749 (1963-07 to 2025-11)
- Non-monthly rows dropped by the loader: 63 (e.g. Annual Factors: January-December, 1964, 1965)
- Missing values: 0
- Non-numeric values: 0
- Duplicate months: 0
- Missing months: 0
- Chronological order: yes

## Extreme values (|robust z| > 5, flagged, not removed)

| month | column | value | robust_z |
| --- | --- | --- | --- |
| 2000-02 | RMW | -0.1895 | -12.1032 |
| 2000-11 | RMW | 0.1305 | 8.0688 |
| 2000-03 | RMW | 0.1165 | 7.1863 |
| 2000-02 | SMB | 0.1846 | 6.8717 |
| 2020-03 | HML | -0.1383 | -6.0275 |
| 2002-11 | RMW | -0.0925 | -5.9886 |
| 1987-10 | Mkt-RF | -0.2319 | -5.9381 |
| 2000-10 | RMW | 0.0954 | 5.8562 |
| 2000-03 | SMB | -0.1554 | -5.7985 |
| 2001-02 | RMW | 0.0912 | 5.5914 |
| 2022-01 | HML | 0.1286 | 5.4390 |
| 2000-06 | RMW | -0.0831 | -5.3960 |
| 1999-12 | RMW | -0.0800 | -5.2006 |
| 2000-11 | HML | 0.1224 | 5.1726 |
| 2001-02 | HML | 0.1223 | 5.1683 |

## Summary statistics (decimal returns)

| column | mean | std | min | max |
| --- | --- | --- | --- | --- |
| Mkt-RF | 0.0060 | 0.0446 | -0.2319 | 0.1610 |
| SMB | 0.0018 | 0.0303 | -0.1554 | 0.1846 |
| HML | 0.0028 | 0.0297 | -0.1383 | 0.1286 |
| RMW | 0.0026 | 0.0222 | -0.1895 | 0.1305 |
| CMA | 0.0024 | 0.0206 | -0.0708 | 0.0901 |
| RF | 0.0036 | 0.0026 | 0.0000 | 0.0135 |
