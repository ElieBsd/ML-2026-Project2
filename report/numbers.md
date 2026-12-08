# Numbers of the report with their 95 % intervals

Written by `python -m experiments.report_numbers` from the result files below; do not edit by hand. Rates in %. Intervals 95 %: bootstrap over templates for the noise and flip-model numbers, Clopper-Pearson for rates of images. Target P_miss 5 % unless stated.

## Inputs

| experiment | file | commit |
|---|---|---|
| noise_sources | noise_sources_46af6de4.json | 46ab114 |
| noise_sources_no_frame | noise_sources_no_frame_c700a9ec.json | de32123 |
| flip_models | flip_models_5d790c8a.json | 46ab114 |
| threshold_transfer | threshold_transfer_0e700071.json | fede38d |
| session_change | session_change_b31c53db.json | 46ab114 |
| threshold_transfer_fakes | threshold_transfer_fakes_6d73497b_test.json | d9b576a |
| announced_tests | announced_tests_7296d483.json | d9b576a |
| fake_free_detection | fake_free_detection_9cf8e64f_test.json | d9b576a |
| supervised_oracle | supervised_oracle_22649601_test.json | d9b576a |
| two_pass_prediction | two_pass_prediction_da8d244e_test.json | d9b576a |
| best_of_three | best_of_three_9ab82b5b_test.json | d9b576a |

## Noise of originals that the 3x3 model misses

rho: share of the flip noise predicted by the 3x3 model (BPC) that is reproducible between two reads of the same template (prints, scans or captures). Null: 200 draws from the 3x3 model on the same templates.

| set | templates x reads | rho [95 % CI] | null: 2.5 to 97.5 % of 200 draws |
|---|---|---|---|
| Indigo, prints_HPI55_s1 | 1355 x 10 | 0.248 [0.247, 0.250] | -0.0001 to 0.0001 |
| Indigo, prints_HPI76_s1 | 1429 x 3 | 0.190 [0.188, 0.192] | -0.0002 to 0.0002 |
| Indigo, scans_HPI55_s1 | 1289 x 4 | 0.554 [0.551, 0.557] | -0.0001 to 0.0002 |
| Indigo, scans_HPI55_s0 | 720 x 3 | 0.510 [0.500, 0.521] | -0.0003 to 0.0003 |
| Indigo, scans_HPI76_s0 | 720 x 3 | 0.338 [0.335, 0.341] | -0.0002 to 0.0003 |
| Indigo, captures_iPhone | 1413 x 6 | 0.576 [0.572, 0.579] | -0.0001 to 0.0001 |
| Indigo, captures_Samsung | 1435 x 6 | 0.556 [0.553, 0.559] | -0.0001 to 0.0001 |
| Scantrust batch_cdp, between prints | 50 x 50 | 0.232 [0.224, 0.238] | -0.0001 to 0.0003 |
| Scantrust batch_cdp, same sheet | 50 x 50 | 0.237 [0.228, 0.242] | -0.0004 to 0.0005 |
| Scantrust batch_cdp, other sheets | 50 x 50 | 0.231 [0.223, 0.237] | -0.0001 to 0.0003 |

Sets of prints (Indigo prints_*, Scantrust batch_cdp between prints): largest absolute bound of the null range: 0.00030.

### Split of the noise (%)

| split | template | print | capture |
|---|---|---|---|
| HPI55 | 24.8 [24.7, 25.0] | 30.6 [30.2, 30.9] | 44.6 [44.3, 44.9] |
| HPI55_scans_session0 | 24.8 [24.7, 25.0] | 26.2 [25.1, 27.3] | 49.0 [47.9, 50.0] |
| HPI76_scans_session0 | 19.0 [18.8, 19.2] | 14.8 [14.4, 15.1] | 66.2 [65.9, 66.5] |

### rho between prints by reliability class

| P_b class | prints_HPI55_s1 | prints_HPI76_s1 | Scantrust batch_cdp |
|---|---|---|---|
| 0.00 to 0.01 | 0.036 [0.032, 0.036] | 0.035 [0.028, 0.038] | -0.061 [-0.249, -0.037] |
| 0.01 to 0.05 | 0.081 [0.079, 0.083] | 0.085 [0.082, 0.087] | 0.088 [0.062, 0.098] |
| 0.05 to 0.15 | 0.186 [0.183, 0.188] | 0.126 [0.124, 0.129] | 0.168 [0.154, 0.174] |
| 0.15 to 0.30 | 0.263 [0.261, 0.265] | 0.191 [0.188, 0.193] | 0.233 [0.224, 0.244] |
| 0.30 to 0.50 | 0.308 [0.305, 0.309] | 0.235 [0.232, 0.237] | 0.272 [0.263, 0.281] |
| 0.50 to 0.70 | 0.308 [0.306, 0.311] | 0.243 [0.240, 0.245] | 0.269 [0.261, 0.281] |
| 0.70 to 0.90 | 0.276 [0.274, 0.277] | 0.208 [0.206, 0.210] | 0.235 [0.222, 0.242] |
| 0.90 to 1.00 | 0.156 [0.155, 0.158] | - | 0.121 [0.085, 0.140] |

### Image effect

Standard deviation of the flip rate of an image beyond the binomial noise, over the binomial standard deviation, per file. Scantrust templates have a black frame two symbols wide: "pattern only" leaves out the 196 frame symbols of the 2500 counted.

| files | n files | lowest [95 % CI] to highest [95 % CI] |
|---|---|---|
| Indigo scans | 24 | 7.9 [7.6, 8.2] to 15.4 [14.7, 16.2] |
| Indigo phone captures | 12 | 6.4 [6.1, 6.6] to 13.1 [12.3, 13.9] |

| set | image / binomial [95 % CI] | null: 2.5 to 97.5 % | total / binomial |
|---|---|---|---|
| Scantrust batch_cdp | 0.90 [0.75, 1.05] | 0.00 to 0.24 | 1.35 [1.25, 1.45] |
| Scantrust batch_cdp, pattern only (no frame) | 0.76 [0.61, 0.90] | 0.00 to 0.25 | 1.26 [1.17, 1.34] |
| Scantrust unique_cdp (templates of the pool) | 0.68 [0.62, 0.72] | 0.00 to 0.22 | 1.21 [1.18, 1.23] |
| Scantrust unique_cdp (templates of the pool), pattern only (no frame) | 0.66 [0.60, 0.71] | 0.00 to 0.21 | 1.20 [1.17, 1.22] |

## Flip models with a larger context

Log-loss per symbol read on templates never used for fitting; gain and reproducible part left are relative to the 3x3 table of the same test set.

### Indigo HPI55 session 1, held-out templates (275 x 10)

| model | log-loss (nats) [95 % CI] | gain over the 3x3 table, % [95 % CI] | reproducible part left, rho [95 % CI] |
|---|---|---|---|
| constant rate | 0.4716 [0.4698, 0.4734] | -95.3 [-96.3, -94.3] | 0.627 [0.625, 0.630] |
| 3x3 table (BPC codebook) | 0.2414 [0.2401, 0.2428] | 0.0 [0.0, 0.0] | 0.246 [0.241, 0.251] |
| 13-cell table with back-off | 0.2229 [0.2216, 0.2244] | 7.7 [7.6, 7.8] | 0.179 [0.173, 0.184] |
| 21-cell table with back-off | 0.2131 [0.2117, 0.2147] | 11.7 [11.6, 11.9] | 0.139 [0.133, 0.144] |
| 5x5 table with back-off | 0.2131 [0.2117, 0.2146] | 11.7 [11.6, 11.9] | 0.138 [0.132, 0.144] |
| logistic regression on the ring | 0.2317 [0.2304, 0.2331] | 4.0 [4.0, 4.1] | 0.208 [0.202, 0.213] |
| boosted trees, 5x5 window | 0.2119 [0.2105, 0.2134] | 12.2 [12.1, 12.4] | 0.140 [0.134, 0.146] |
| boosted trees, 7x7 window | 0.2107 [0.2094, 0.2122] | 12.7 [12.5, 12.9] | 0.141 [0.135, 0.146] |
| per-position ceiling | 0.1980 [0.1968, 0.1994] | 18.0 | - |

### Indigo HPI55 session 0, models of session 1 (275 x 1)

| model | log-loss (nats) [95 % CI] | gain over the 3x3 table, % [95 % CI] | reproducible part left, rho [95 % CI] |
|---|---|---|---|
| constant rate | 0.4827 [0.4809, 0.4846] | -101.3 [-102.8, -99.9] | - |
| 3x3 table (BPC codebook) | 0.2398 [0.2377, 0.2418] | 0.0 [0.0, 0.0] | - |
| 13-cell table with back-off | 0.2200 [0.2178, 0.2221] | 8.3 [8.1, 8.4] | - |
| 21-cell table with back-off | 0.2082 [0.2061, 0.2105] | 13.1 [13.0, 13.3] | - |
| 5x5 table with back-off | 0.2082 [0.2060, 0.2104] | 13.2 [13.0, 13.4] | - |
| logistic regression on the ring | 0.2308 [0.2287, 0.2329] | 3.7 [3.6, 3.8] | - |
| boosted trees, 5x5 window | 0.2068 [0.2047, 0.2089] | 13.8 [13.6, 13.9] | - |
| boosted trees, 7x7 window | 0.2054 [0.2033, 0.2076] | 14.3 [14.1, 14.5] | - |

### Indigo HPI55 session 2, models of session 1 (256 x 1)

| model | log-loss (nats) [95 % CI] | gain over the 3x3 table, % [95 % CI] | reproducible part left, rho [95 % CI] |
|---|---|---|---|
| constant rate | 0.5159 [0.5140, 0.5178] | -97.3 [-98.8, -95.9] | - |
| 3x3 table (BPC codebook) | 0.2614 [0.2593, 0.2636] | 0.0 [0.0, 0.0] | - |
| 13-cell table with back-off | 0.2426 [0.2404, 0.2449] | 7.2 [7.1, 7.3] | - |
| 21-cell table with back-off | 0.2318 [0.2293, 0.2343] | 11.3 [11.1, 11.6] | - |
| 5x5 table with back-off | 0.2317 [0.2293, 0.2342] | 11.4 [11.1, 11.6] | - |
| logistic regression on the ring | 0.2529 [0.2506, 0.2552] | 3.3 [3.1, 3.4] | - |
| boosted trees, 5x5 window | 0.2285 [0.2262, 0.2308] | 12.6 [12.4, 12.8] | - |
| boosted trees, 7x7 window | 0.2265 [0.2242, 0.2288] | 13.4 [13.2, 13.6] | - |

### Indigo HPI76 session 1, models of HPI55 (275 x 3)

| model | log-loss (nats) [95 % CI] | gain over the 3x3 table, % [95 % CI] | reproducible part left, rho [95 % CI] |
|---|---|---|---|
| constant rate | 0.4556 [0.4540, 0.4573] | -8.4 [-9.4, -7.5] | 0.443 [0.439, 0.447] |
| 3x3 table (BPC codebook) | 0.4202 [0.4172, 0.4232] | 0.0 [0.0, 0.0] | -0.126 [-0.135, -0.118] |
| 13-cell table with back-off | 0.4104 [0.4070, 0.4138] | 2.3 [2.2, 2.5] | -0.227 [-0.237, -0.218] |
| 21-cell table with back-off | 0.4088 [0.4050, 0.4125] | 2.7 [2.5, 3.0] | -0.287 [-0.298, -0.278] |
| 5x5 table with back-off | 0.4090 [0.4052, 0.4127] | 2.7 [2.4, 2.9] | -0.288 [-0.298, -0.279] |
| logistic regression on the ring | 0.4144 [0.4112, 0.4176] | 1.4 [1.3, 1.5] | -0.184 [-0.194, -0.175] |
| boosted trees, 5x5 window | 0.4041 [0.4005, 0.4077] | 3.8 [3.6, 4.0] | -0.285 [-0.295, -0.275] |
| boosted trees, 7x7 window | 0.4064 [0.4028, 0.4099] | 3.3 [3.1, 3.5] | -0.284 [-0.295, -0.275] |

### Scantrust, same session (unique_cdp), held-out templates (1000 x 1)

| model | log-loss (nats) [95 % CI] | gain over the 3x3 table, % [95 % CI] | reproducible part left, rho [95 % CI] |
|---|---|---|---|
| constant rate | 0.5987 [0.5982, 0.5992] | -78.1 [-78.6, -77.6] | - |
| 3x3 table (BPC codebook) | 0.3362 [0.3352, 0.3372] | 0.0 [0.0, 0.0] | - |
| 13-cell table with back-off | 0.3093 [0.3082, 0.3103] | 8.0 [7.9, 8.1] | - |
| 21-cell table with back-off | 0.3022 [0.3011, 0.3033] | 10.1 [10.0, 10.2] | - |
| 5x5 table with back-off | 0.3022 [0.3011, 0.3033] | 10.1 [10.0, 10.2] | - |
| logistic regression on the ring | 0.2775 [0.2762, 0.2786] | 17.5 [17.3, 17.7] | - |
| boosted trees, 5x5 window | 0.2737 [0.2726, 0.2748] | 18.6 [18.4, 18.8] | - |
| boosted trees, 7x7 window | 0.2664 [0.2652, 0.2675] | 20.8 [20.6, 21.0] | - |

### Scantrust, other session (batch_cdp) (50 x 50)

| model | log-loss (nats) [95 % CI] | gain over the 3x3 table, % [95 % CI] | reproducible part left, rho [95 % CI] |
|---|---|---|---|
| constant rate | 0.6125 [0.6108, 0.6141] | -60.8 [-62.6, -59.0] | 0.563 [0.556, 0.571] |
| 3x3 table (BPC codebook) | 0.3810 [0.3760, 0.3859] | 0.0 [0.0, 0.0] | 0.169 [0.159, 0.180] |
| 13-cell table with back-off | 0.3579 [0.3526, 0.3631] | 6.1 [5.8, 6.3] | 0.098 [0.088, 0.109] |
| 21-cell table with back-off | 0.3531 [0.3477, 0.3587] | 7.3 [7.0, 7.7] | 0.076 [0.066, 0.086] |
| 5x5 table with back-off | 0.3532 [0.3477, 0.3587] | 7.3 [6.9, 7.7] | 0.075 [0.065, 0.085] |
| logistic regression on the ring | 0.3320 [0.3257, 0.3381] | 12.9 [12.2, 13.5] | -0.030 [-0.040, -0.020] |
| boosted trees, 5x5 window | 0.3270 [0.3210, 0.3329] | 14.2 [13.5, 14.8] | -0.016 [-0.027, -0.006] |
| boosted trees, 7x7 window | 0.3177 [0.3118, 0.3237] | 16.6 [15.9, 17.3] | 0.018 [0.008, 0.028] |
| per-position ceiling | 0.2919 [0.2871, 0.2965] | 23.4 | - |

## A threshold set on originals, applied to another condition

Realized P_miss of the fixed threshold. Per group, the range over pairs and the lowest and highest bounds of their intervals.

| change | group | pairs | `hamming` | `masked_hamming` |
|---|---|---|---|---|
| none (same file, other templates) | HPI55_session1 | 10 | 3.9 to 6.1 (CI from 2.6 to 8.1) | 2.6 to 9.0 (CI from 1.6 to 11.2) |
| none (same file, other templates) | HPI76_session1 | 3 | 3.5 to 7.0 (CI from 2.3 to 9.0) | 4.7 to 6.6 (CI from 3.4 to 8.6) |
| none (same file, other templates) | iPhone | 6 | 3.8 to 6.7 (CI from 2.6 to 8.7) | 4.3 to 8.3 (CI from 3.0 to 10.4) |
| none (same file, other templates) | Samsung | 6 | 3.2 to 5.8 (CI from 2.1 to 7.7) | 3.5 to 6.5 (CI from 2.4 to 8.4) |
| other pages | HPI55_session1 | 3 | 4.5 to 7.4 (CI from 3.1 to 9.5) | 2.1 to 7.1 (CI from 1.2 to 9.2) |
| other scan | HPI55_session1_print1 | 12 | 0.25 to 14.3 (CI from 0.03 to 17.0) | 0.89 to 15.5 (CI from 0.36 to 18.3) |
| other capture | iPhone | 30 | 0.38 to 15.3 (CI from 0.08 to 18.0) | 2.4 to 8.6 (CI from 1.5 to 10.8) |
| other capture | Samsung | 30 | 1.9 to 8.0 (CI from 1.1 to 10.1) | 2.4 to 8.1 (CI from 1.5 to 10.2) |
| other print run | HPI55_session1 | 90 | 0.0 to 29.9 (CI from 0.0 to 33.2) | 1.1 to 16.3 (CI from 0.52 to 19.1) |
| other print run | HPI76_session1 | 6 | 3.4 to 7.8 (CI from 2.3 to 9.9) | 4.4 to 8.0 (CI from 3.1 to 10.2) |
| other session | HPI55_1_to_0 | 10 | 20.8 to 47.2 (CI from 16.9 to 52.3) | 3.8 to 9.9 (CI from 2.1 to 13.3) |
| other session | HPI55_1_to_2 | 10 | 45.6 to 94.5 (CI from 41.7 to 96.1) | 8.4 to 17.4 (CI from 6.4 to 20.6) |
| other session | HPI55_0_to_1 | 9 | 0.0 to 0.64 (CI from 0.0 to 1.5) | 5.0 to 10.6 (CI from 3.6 to 13.0) |
| other session | HPI55_0_to_2 | 3 | 3.9 to 58.4 (CI from 2.6 to 62.1) | 10.6 to 17.1 (CI from 8.4 to 20.1) |
| other session | HPI76_1_to_0 | 3 | 31.5 to 33.7 (CI from 26.9 to 38.5) | 4.9 to 8.2 (CI from 3.0 to 11.4) |
| other session | HPI76_1_to_2 | 3 | 48.3 to 58.8 (CI from 44.7 to 62.3) | 18.9 to 24.5 (CI from 16.2 to 27.6) |
| other session | HPI76_0_to_1 | 9 | 0.13 to 1.5 (CI from 0.00 to 2.6) | 18.0 to 37.2 (CI from 15.4 to 40.7) |
| other session | HPI76_0_to_2 | 3 | 7.6 to 25.6 (CI from 5.9 to 28.8) | 63.2 to 89.6 (CI from 59.8 to 91.6) |
| other printer | HPI55_to_HPI76 | 12 | 0.0 to 1.9 (CI from 0.0 to 3.1) | 99.9 to 100.0 (CI from 99.3 to 100.0) |
| other printer | HPI76_to_HPI55 | 12 | 12.7 to 44.1 (CI from 10.5 to 47.6) | 9.0 to 22.9 (CI from 7.1 to 26.0) |
| other phone | iPhone_to_Samsung | 9 | 27.3 to 50.9 (CI from 24.3 to 54.4) | 46.3 to 50.9 (CI from 42.8 to 54.4) |
| other phone | Samsung_to_iPhone | 9 | 0.13 to 0.89 (CI from 0.00 to 1.8) | 0.13 to 0.89 (CI from 0.00 to 1.8) |
| Scantrust, same session (unique_cdp) | unique | 10 | 3.9 to 6.4 (CI from 2.8 to 8.1) | 4.0 to 7.3 (CI from 2.9 to 9.1) |
| Scantrust, other group of sheets (batch_cdp) | batch | 20 | 0.0 to 29.6, no CI (rate per template) | 0.20 to 25.6, no CI (rate per template) |
| Scantrust, other session | unique_to_batch | 10 | 51.0 to 55.6, no CI (rate per template) | 58.7 to 67.7, no CI (rate per template) |
| Scantrust, other session | batch_to_unique | 5 | 0.0 to 0.31 (CI from 0.0 to 0.56) | 0.26 to 1.2 (CI from 0.12 to 1.6) |

### After recalibration on K = 100 originals of the target

Over all draws of all pairs of a change. On batch_cdp the threshold is redone on whole templates, so the Beta band of K images does not apply.

| change | score | pairs | draws | mean | q10 to q90 | Beta band 90 % | % of draws in band |
|---|---|---|---|---|---|---|---|
| none (same file, other templates) | `hamming` | 25 | 1250 | 4.9 | 2.2 to 8.1 | [2.0, 8.9] | 85.9 |
| none (same file, other templates) | `masked_hamming` | 25 | 1250 | 4.9 | 2.2 to 8.1 | [2.0, 8.9] | 86.5 |
| other pages | `hamming` | 3 | 150 | 4.7 | 2.3 to 7.5 | [2.0, 8.9] | 85.3 |
| other pages | `masked_hamming` | 3 | 150 | 4.9 | 2.3 to 7.8 | [2.0, 8.9] | 87.3 |
| other scan | `hamming` | 12 | 600 | 5.0 | 2.3 to 8.3 | [2.0, 8.9] | 87.7 |
| other scan | `masked_hamming` | 12 | 600 | 4.9 | 2.2 to 7.9 | [2.0, 8.9] | 87.5 |
| other capture | `hamming` | 60 | 3000 | 5.0 | 2.3 to 8.1 | [2.0, 8.9] | 88.1 |
| other capture | `masked_hamming` | 60 | 3000 | 4.9 | 2.2 to 8.0 | [2.0, 8.9] | 86.7 |
| other print run | `hamming` | 96 | 4800 | 4.9 | 2.3 to 7.9 | [2.0, 8.9] | 88.1 |
| other print run | `masked_hamming` | 96 | 4800 | 5.0 | 2.3 to 8.1 | [2.0, 8.9] | 87.3 |
| other session | `hamming` | 50 | 2500 | 5.0 | 2.2 to 8.2 | [2.0, 8.9] | 87.2 |
| other session | `masked_hamming` | 50 | 2500 | 4.9 | 2.2 to 8.0 | [2.0, 8.9] | 86.8 |
| other printer | `hamming` | 24 | 1200 | 4.9 | 2.3 to 7.8 | [2.0, 8.9] | 89.8 |
| other printer | `masked_hamming` | 24 | 1200 | 4.9 | 2.3 to 7.7 | [2.0, 8.9] | 88.2 |
| other phone | `hamming` | 18 | 900 | 5.0 | 2.2 to 8.3 | [2.0, 8.9] | 88.3 |
| other phone | `masked_hamming` | 18 | 900 | 5.0 | 2.2 to 7.8 | [2.0, 8.9] | 87.3 |
| Scantrust, same session (unique_cdp) | `hamming` | 10 | 500 | 4.6 | 2.4 to 7.2 | [2.0, 8.9] | 90.4 |
| Scantrust, same session (unique_cdp) | `masked_hamming` | 10 | 500 | 4.9 | 2.4 to 7.9 | [2.0, 8.9] | 88.2 |
| Scantrust, other group of sheets (batch_cdp) | `hamming` | 20 | 1000 | 7.1 | 1.0 to 16.0 | [2.0, 8.9], not valid (2 templates) | 53.7 |
| Scantrust, other group of sheets (batch_cdp) | `masked_hamming` | 20 | 1000 | 5.9 | 2.0 to 10.8 | [2.0, 8.9], not valid (2 templates) | 72.5 |
| Scantrust, other session, unique_to_batch | `hamming` | 10 | 500 | 8.9 | 1.0 to 17.5 | [2.0, 8.9], not valid (2 templates) | 28.2 |
| Scantrust, other session, unique_to_batch | `masked_hamming` | 10 | 500 | 6.9 | 1.2 to 13.8 | [2.0, 8.9], not valid (2 templates) | 56.2 |
| Scantrust, other session, batch_to_unique | `hamming` | 5 | 250 | 4.4 | 2.1 to 7.1 | [2.0, 8.9] | 88.0 |
| Scantrust, other session, batch_to_unique | `masked_hamming` | 5 | 250 | 5.1 | 2.6 to 8.0 | [2.0, 8.9] | 89.2 |

## Every pair

### none (same file, other templates)

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print1_scan1 | 754 | 6.1 [4.5, 8.1] | 5.4 [3.9, 7.3] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print2_scan1 | 780 | 5.1 [3.7, 6.9] | 4.4 [3.0, 6.0] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print3_scan1 | 767 | 4.3 [3.0, 6.0] | 5.3 [3.9, 7.2] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print4_scan1 | 788 | 5.3 [3.9, 7.1] | 9.0 [7.1, 11.2] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print5_scan1 | 779 | 3.9 [2.6, 5.5] | 2.6 [1.6, 3.9] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print6_scan1 | 789 | 5.1 [3.6, 6.8] | 3.8 [2.6, 5.4] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print7_scan1 | 785 | 4.5 [3.1, 6.1] | 6.4 [4.8, 8.3] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print8_scan1 | 785 | 4.2 [2.9, 5.9] | 4.3 [3.0, 6.0] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print9_scan1 | 786 | 4.2 [2.9, 5.8] | 5.7 [4.2, 7.6] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print10_scan1 | 787 | 4.4 [3.1, 6.1] | 5.0 [3.5, 6.7] |
| HPI76_session1 | variability_HPI76_session1_print1_scan1 | variability_HPI76_session1_print1_scan1 | 780 | 3.5 [2.3, 5.0] | 4.7 [3.4, 6.5] |
| HPI76_session1 | variability_HPI76_session1_print2_scan1 | variability_HPI76_session1_print2_scan1 | 789 | 4.7 [3.3, 6.4] | 6.6 [5.0, 8.6] |
| HPI76_session1 | variability_HPI76_session1_print3_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 7.0 [5.3, 9.0] | 4.8 [3.4, 6.5] |
| iPhone | mobile_original_iPhone12Pro_run1 | mobile_original_iPhone12Pro_run1 | 785 | 6.2 [4.7, 8.2] | 5.2 [3.8, 7.0] |
| iPhone | mobile_original_iPhone12Pro_run2 | mobile_original_iPhone12Pro_run2 | 785 | 4.1 [2.8, 5.7] | 5.6 [4.1, 7.5] |
| iPhone | mobile_original_iPhone12Pro_run3 | mobile_original_iPhone12Pro_run3 | 785 | 6.2 [4.7, 8.2] | 4.3 [3.0, 6.0] |
| iPhone | mobile_original_iPhone12Pro_run4 | mobile_original_iPhone12Pro_run4 | 784 | 3.8 [2.6, 5.4] | 5.4 [3.9, 7.2] |
| iPhone | mobile_original_iPhone12Pro_run5 | mobile_original_iPhone12Pro_run5 | 788 | 6.7 [5.1, 8.7] | 7.1 [5.4, 9.1] |
| iPhone | mobile_original_iPhone12Pro_run6 | mobile_original_iPhone12Pro_run6 | 785 | 4.8 [3.4, 6.6] | 8.3 [6.4, 10.4] |
| Samsung | mobile_original_SamsungGN20U_run1 | mobile_original_SamsungGN20U_run1 | 790 | 3.9 [2.7, 5.5] | 4.7 [3.3, 6.4] |
| Samsung | mobile_original_SamsungGN20U_run2 | mobile_original_SamsungGN20U_run2 | 787 | 3.4 [2.3, 5.0] | 4.1 [2.8, 5.7] |
| Samsung | mobile_original_SamsungGN20U_run3 | mobile_original_SamsungGN20U_run3 | 790 | 3.2 [2.1, 4.6] | 3.5 [2.4, 5.1] |
| Samsung | mobile_original_SamsungGN20U_run4 | mobile_original_SamsungGN20U_run4 | 790 | 5.8 [4.3, 7.7] | 6.5 [4.8, 8.4] |
| Samsung | mobile_original_SamsungGN20U_run5 | mobile_original_SamsungGN20U_run5 | 790 | 3.4 [2.3, 4.9] | 3.7 [2.5, 5.2] |
| Samsung | mobile_original_SamsungGN20U_run6 | mobile_original_SamsungGN20U_run6 | 788 | 4.9 [3.5, 6.7] | 5.5 [4.0, 7.3] |

### other pages

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print2_scan1 | 720 | 7.4 [5.6, 9.5] | 7.1 [5.3, 9.2] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print5_scan1 | 720 | 6.7 [5.0, 8.7] | 2.1 [1.2, 3.4] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print8_scan1 | 715 | 4.5 [3.1, 6.3] | 2.4 [1.4, 3.8] |

### other scan

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print1_scan2 | 750 | 6.1 [4.5, 8.1] | 6.1 [4.5, 8.1] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print1_scan3 | 789 | 6.1 [4.5, 8.0] | 2.7 [1.7, 4.0] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print1_scan4 | 741 | 13.5 [11.1, 16.2] | 11.6 [9.4, 14.1] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan2 | variability_HPI55_session1_print1_scan1 | 760 | 6.1 [4.5, 8.0] | 2.9 [1.8, 4.3] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan2 | variability_HPI55_session1_print1_scan3 | 788 | 8.8 [6.9, 11.0] | 2.2 [1.3, 3.4] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan2 | variability_HPI55_session1_print1_scan4 | 735 | 14.3 [11.8, 17.0] | 8.7 [6.8, 11.0] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan3 | variability_HPI55_session1_print1_scan1 | 769 | 4.2 [2.9, 5.8] | 8.2 [6.4, 10.4] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan3 | variability_HPI55_session1_print1_scan2 | 755 | 4.1 [2.8, 5.8] | 9.9 [7.9, 12.3] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan3 | variability_HPI55_session1_print1_scan4 | 747 | 11.9 [9.7, 14.5] | 15.5 [13.0, 18.3] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan4 | variability_HPI55_session1_print1_scan1 | 768 | 0.91 [0.37, 1.9] | 1.7 [0.90, 2.9] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan4 | variability_HPI55_session1_print1_scan2 | 753 | 0.80 [0.29, 1.7] | 1.9 [1.0, 3.1] |
| HPI55_session1_print1 | variability_HPI55_session1_print1_scan4 | variability_HPI55_session1_print1_scan3 | 788 | 0.25 [0.03, 0.91] | 0.89 [0.36, 1.8] |

### other capture

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| iPhone | mobile_original_iPhone12Pro_run1 | mobile_original_iPhone12Pro_run2 | 785 | 3.1 [2.0, 4.5] | 4.2 [2.9, 5.9] |
| iPhone | mobile_original_iPhone12Pro_run1 | mobile_original_iPhone12Pro_run3 | 787 | 3.4 [2.3, 5.0] | 5.5 [4.0, 7.3] |
| iPhone | mobile_original_iPhone12Pro_run1 | mobile_original_iPhone12Pro_run4 | 788 | 8.0 [6.2, 10.1] | 6.3 [4.7, 8.3] |
| iPhone | mobile_original_iPhone12Pro_run1 | mobile_original_iPhone12Pro_run5 | 789 | 10.9 [8.8, 13.3] | 7.4 [5.6, 9.4] |
| iPhone | mobile_original_iPhone12Pro_run1 | mobile_original_iPhone12Pro_run6 | 787 | 4.8 [3.4, 6.6] | 5.7 [4.2, 7.6] |
| iPhone | mobile_original_iPhone12Pro_run2 | mobile_original_iPhone12Pro_run1 | 788 | 7.6 [5.9, 9.7] | 5.8 [4.3, 7.7] |
| iPhone | mobile_original_iPhone12Pro_run2 | mobile_original_iPhone12Pro_run3 | 786 | 3.2 [2.1, 4.7] | 6.0 [4.4, 7.9] |
| iPhone | mobile_original_iPhone12Pro_run2 | mobile_original_iPhone12Pro_run4 | 788 | 9.8 [7.8, 12.1] | 7.1 [5.4, 9.1] |
| iPhone | mobile_original_iPhone12Pro_run2 | mobile_original_iPhone12Pro_run5 | 788 | 12.4 [10.2, 14.9] | 6.9 [5.2, 8.8] |
| iPhone | mobile_original_iPhone12Pro_run2 | mobile_original_iPhone12Pro_run6 | 788 | 6.5 [4.9, 8.4] | 5.8 [4.3, 7.7] |
| iPhone | mobile_original_iPhone12Pro_run3 | mobile_original_iPhone12Pro_run1 | 786 | 9.0 [7.1, 11.3] | 4.8 [3.4, 6.6] |
| iPhone | mobile_original_iPhone12Pro_run3 | mobile_original_iPhone12Pro_run2 | 787 | 6.2 [4.6, 8.1] | 4.1 [2.8, 5.7] |
| iPhone | mobile_original_iPhone12Pro_run3 | mobile_original_iPhone12Pro_run4 | 786 | 13.6 [11.3, 16.2] | 7.5 [5.8, 9.6] |
| iPhone | mobile_original_iPhone12Pro_run3 | mobile_original_iPhone12Pro_run5 | 789 | 15.3 [12.9, 18.0] | 6.6 [5.0, 8.6] |
| iPhone | mobile_original_iPhone12Pro_run3 | mobile_original_iPhone12Pro_run6 | 788 | 9.3 [7.3, 11.5] | 6.7 [5.1, 8.7] |
| iPhone | mobile_original_iPhone12Pro_run4 | mobile_original_iPhone12Pro_run1 | 788 | 1.3 [0.61, 2.3] | 3.6 [2.4, 5.1] |
| iPhone | mobile_original_iPhone12Pro_run4 | mobile_original_iPhone12Pro_run2 | 785 | 0.38 [0.08, 1.1] | 3.1 [2.0, 4.5] |
| iPhone | mobile_original_iPhone12Pro_run4 | mobile_original_iPhone12Pro_run3 | 787 | 0.64 [0.21, 1.5] | 3.4 [2.3, 5.0] |
| iPhone | mobile_original_iPhone12Pro_run4 | mobile_original_iPhone12Pro_run5 | 788 | 4.2 [2.9, 5.8] | 4.6 [3.2, 6.3] |
| iPhone | mobile_original_iPhone12Pro_run4 | mobile_original_iPhone12Pro_run6 | 787 | 1.3 [0.61, 2.3] | 2.4 [1.5, 3.7] |
| iPhone | mobile_original_iPhone12Pro_run5 | mobile_original_iPhone12Pro_run1 | 787 | 3.4 [2.3, 5.0] | 5.2 [3.8, 7.0] |
| iPhone | mobile_original_iPhone12Pro_run5 | mobile_original_iPhone12Pro_run2 | 788 | 2.3 [1.4, 3.6] | 4.4 [3.1, 6.1] |
| iPhone | mobile_original_iPhone12Pro_run5 | mobile_original_iPhone12Pro_run3 | 789 | 1.6 [0.88, 2.8] | 4.3 [3.0, 6.0] |
| iPhone | mobile_original_iPhone12Pro_run5 | mobile_original_iPhone12Pro_run4 | 788 | 4.8 [3.4, 6.6] | 6.7 [5.1, 8.7] |
| iPhone | mobile_original_iPhone12Pro_run5 | mobile_original_iPhone12Pro_run6 | 785 | 3.4 [2.3, 5.0] | 5.2 [3.8, 7.0] |
| iPhone | mobile_original_iPhone12Pro_run6 | mobile_original_iPhone12Pro_run1 | 787 | 4.7 [3.3, 6.4] | 7.1 [5.4, 9.1] |
| iPhone | mobile_original_iPhone12Pro_run6 | mobile_original_iPhone12Pro_run2 | 788 | 3.3 [2.2, 4.8] | 6.0 [4.4, 7.9] |
| iPhone | mobile_original_iPhone12Pro_run6 | mobile_original_iPhone12Pro_run3 | 789 | 2.7 [1.7, 4.0] | 6.5 [4.9, 8.4] |
| iPhone | mobile_original_iPhone12Pro_run6 | mobile_original_iPhone12Pro_run4 | 787 | 8.3 [6.4, 10.4] | 8.6 [6.8, 10.8] |
| iPhone | mobile_original_iPhone12Pro_run6 | mobile_original_iPhone12Pro_run5 | 788 | 9.9 [7.9, 12.2] | 7.9 [6.1, 10.0] |
| Samsung | mobile_original_SamsungGN20U_run1 | mobile_original_SamsungGN20U_run2 | 787 | 3.3 [2.2, 4.8] | 4.2 [2.9, 5.8] |
| Samsung | mobile_original_SamsungGN20U_run1 | mobile_original_SamsungGN20U_run3 | 790 | 2.2 [1.3, 3.4] | 2.4 [1.5, 3.7] |
| Samsung | mobile_original_SamsungGN20U_run1 | mobile_original_SamsungGN20U_run4 | 790 | 2.7 [1.7, 4.0] | 2.9 [1.9, 4.3] |
| Samsung | mobile_original_SamsungGN20U_run1 | mobile_original_SamsungGN20U_run5 | 790 | 2.3 [1.4, 3.6] | 2.4 [1.5, 3.7] |
| Samsung | mobile_original_SamsungGN20U_run1 | mobile_original_SamsungGN20U_run6 | 788 | 1.9 [1.1, 3.1] | 2.7 [1.7, 4.0] |
| Samsung | mobile_original_SamsungGN20U_run2 | mobile_original_SamsungGN20U_run1 | 790 | 4.3 [3.0, 6.0] | 4.4 [3.1, 6.1] |
| Samsung | mobile_original_SamsungGN20U_run2 | mobile_original_SamsungGN20U_run3 | 790 | 2.7 [1.7, 4.0] | 2.8 [1.8, 4.2] |
| Samsung | mobile_original_SamsungGN20U_run2 | mobile_original_SamsungGN20U_run4 | 790 | 2.7 [1.7, 4.0] | 2.7 [1.7, 4.0] |
| Samsung | mobile_original_SamsungGN20U_run2 | mobile_original_SamsungGN20U_run5 | 790 | 2.4 [1.5, 3.7] | 2.4 [1.5, 3.7] |
| Samsung | mobile_original_SamsungGN20U_run2 | mobile_original_SamsungGN20U_run6 | 790 | 2.3 [1.4, 3.6] | 3.0 [2.0, 4.5] |
| Samsung | mobile_original_SamsungGN20U_run3 | mobile_original_SamsungGN20U_run1 | 790 | 7.0 [5.3, 9.0] | 6.8 [5.2, 8.8] |
| Samsung | mobile_original_SamsungGN20U_run3 | mobile_original_SamsungGN20U_run2 | 787 | 5.1 [3.7, 6.9] | 5.3 [3.9, 7.1] |
| Samsung | mobile_original_SamsungGN20U_run3 | mobile_original_SamsungGN20U_run4 | 790 | 3.4 [2.3, 4.9] | 3.8 [2.6, 5.4] |
| Samsung | mobile_original_SamsungGN20U_run3 | mobile_original_SamsungGN20U_run5 | 790 | 3.2 [2.1, 4.6] | 3.5 [2.4, 5.1] |
| Samsung | mobile_original_SamsungGN20U_run3 | mobile_original_SamsungGN20U_run6 | 789 | 4.9 [3.5, 6.7] | 5.6 [4.1, 7.4] |
| Samsung | mobile_original_SamsungGN20U_run4 | mobile_original_SamsungGN20U_run1 | 790 | 7.7 [6.0, 9.8] | 6.7 [5.1, 8.7] |
| Samsung | mobile_original_SamsungGN20U_run4 | mobile_original_SamsungGN20U_run2 | 789 | 8.0 [6.2, 10.1] | 8.1 [6.3, 10.2] |
| Samsung | mobile_original_SamsungGN20U_run4 | mobile_original_SamsungGN20U_run3 | 790 | 4.6 [3.2, 6.3] | 4.9 [3.5, 6.7] |
| Samsung | mobile_original_SamsungGN20U_run4 | mobile_original_SamsungGN20U_run5 | 790 | 5.1 [3.6, 6.8] | 5.8 [4.3, 7.7] |
| Samsung | mobile_original_SamsungGN20U_run4 | mobile_original_SamsungGN20U_run6 | 789 | 7.6 [5.9, 9.7] | 7.1 [5.4, 9.1] |
| Samsung | mobile_original_SamsungGN20U_run5 | mobile_original_SamsungGN20U_run1 | 790 | 6.3 [4.7, 8.3] | 6.5 [4.8, 8.4] |
| Samsung | mobile_original_SamsungGN20U_run5 | mobile_original_SamsungGN20U_run2 | 789 | 5.2 [3.8, 7.0] | 5.3 [3.9, 7.1] |
| Samsung | mobile_original_SamsungGN20U_run5 | mobile_original_SamsungGN20U_run3 | 790 | 4.2 [2.9, 5.8] | 4.2 [2.9, 5.8] |
| Samsung | mobile_original_SamsungGN20U_run5 | mobile_original_SamsungGN20U_run4 | 790 | 3.7 [2.5, 5.2] | 3.8 [2.6, 5.4] |
| Samsung | mobile_original_SamsungGN20U_run5 | mobile_original_SamsungGN20U_run6 | 789 | 5.6 [4.1, 7.4] | 5.1 [3.6, 6.8] |
| Samsung | mobile_original_SamsungGN20U_run6 | mobile_original_SamsungGN20U_run1 | 790 | 6.3 [4.7, 8.3] | 7.0 [5.3, 9.0] |
| Samsung | mobile_original_SamsungGN20U_run6 | mobile_original_SamsungGN20U_run2 | 789 | 4.8 [3.4, 6.6] | 5.6 [4.1, 7.4] |
| Samsung | mobile_original_SamsungGN20U_run6 | mobile_original_SamsungGN20U_run3 | 790 | 3.3 [2.2, 4.8] | 3.7 [2.5, 5.2] |
| Samsung | mobile_original_SamsungGN20U_run6 | mobile_original_SamsungGN20U_run4 | 790 | 3.3 [2.2, 4.8] | 3.5 [2.4, 5.1] |
| Samsung | mobile_original_SamsungGN20U_run6 | mobile_original_SamsungGN20U_run5 | 790 | 3.5 [2.4, 5.1] | 3.8 [2.6, 5.4] |

### other print run

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print2_scan1 | 787 | 5.8 [4.3, 7.7] | 2.8 [1.8, 4.2] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print3_scan1 | 774 | 24.8 [21.8, 28.0] | 3.0 [1.9, 4.4] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print4_scan1 | 788 | 14.0 [11.6, 16.6] | 2.2 [1.3, 3.4] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print5_scan1 | 784 | 2.9 [1.9, 4.4] | 4.1 [2.8, 5.7] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print6_scan1 | 789 | 5.7 [4.2, 7.6] | 4.6 [3.2, 6.3] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print7_scan1 | 787 | 9.8 [7.8, 12.1] | 4.8 [3.4, 6.6] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print8_scan1 | 786 | 14.8 [12.4, 17.4] | 3.1 [2.0, 4.5] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print9_scan1 | 789 | 11.9 [9.7, 14.4] | 4.7 [3.3, 6.4] |
| HPI55_session1 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session1_print10_scan1 | 790 | 17.7 [15.1, 20.6] | 6.2 [4.6, 8.1] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print1_scan1 | 768 | 5.7 [4.2, 7.6] | 6.8 [5.1, 8.8] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print3_scan1 | 771 | 24.8 [21.8, 28.0] | 3.5 [2.3, 5.1] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print4_scan1 | 789 | 14.8 [12.4, 17.5] | 3.5 [2.4, 5.1] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print5_scan1 | 784 | 2.3 [1.4, 3.6] | 5.5 [4.0, 7.3] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print6_scan1 | 790 | 5.6 [4.1, 7.4] | 8.4 [6.5, 10.5] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print7_scan1 | 787 | 7.9 [6.1, 10.0] | 7.8 [6.0, 9.8] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print8_scan1 | 788 | 12.6 [10.3, 15.1] | 4.8 [3.4, 6.6] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print9_scan1 | 786 | 12.8 [10.6, 15.4] | 6.0 [4.4, 7.9] |
| HPI55_session1 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session1_print10_scan1 | 788 | 18.9 [16.2, 21.8] | 6.7 [5.1, 8.7] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print1_scan1 | 769 | 0.13 [0.00, 0.72] | 16.3 [13.7, 19.1] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print2_scan1 | 783 | 0.89 [0.36, 1.8] | 9.2 [7.3, 11.4] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print4_scan1 | 788 | 1.5 [0.79, 2.6] | 6.9 [5.2, 8.8] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print5_scan1 | 785 | 0.0 [0.0, 0.47] | 10.3 [8.3, 12.7] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print6_scan1 | 790 | 0.38 [0.08, 1.1] | 13.5 [11.2, 16.1] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print7_scan1 | 786 | 1.0 [0.44, 2.0] | 11.7 [9.5, 14.2] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print8_scan1 | 788 | 1.4 [0.70, 2.5] | 6.1 [4.5, 8.0] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print9_scan1 | 788 | 1.7 [0.88, 2.8] | 9.6 [7.7, 11.9] |
| HPI55_session1 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session1_print10_scan1 | 788 | 4.6 [3.2, 6.3] | 9.4 [7.4, 11.6] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print1_scan1 | 768 | 1.6 [0.81, 2.7] | 14.1 [11.7, 16.7] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print2_scan1 | 785 | 1.8 [0.98, 3.0] | 8.9 [7.0, 11.1] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print3_scan1 | 777 | 10.8 [8.7, 13.2] | 5.1 [3.7, 6.9] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print5_scan1 | 785 | 0.64 [0.21, 1.5] | 11.6 [9.4, 14.0] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print6_scan1 | 790 | 1.3 [0.61, 2.3] | 13.2 [10.9, 15.7] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print7_scan1 | 787 | 3.8 [2.6, 5.4] | 12.7 [10.5, 15.2] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print8_scan1 | 788 | 4.8 [3.4, 6.6] | 7.5 [5.7, 9.6] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print9_scan1 | 789 | 4.8 [3.4, 6.6] | 11.2 [9.0, 13.6] |
| HPI55_session1 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session1_print10_scan1 | 790 | 9.1 [7.2, 11.3] | 11.1 [9.0, 13.5] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print1_scan1 | 772 | 7.9 [6.1, 10.0] | 4.4 [3.1, 6.1] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print2_scan1 | 784 | 8.4 [6.6, 10.6] | 3.1 [2.0, 4.5] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print3_scan1 | 777 | 29.9 [26.7, 33.2] | 2.2 [1.3, 3.5] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print4_scan1 | 789 | 21.5 [18.7, 24.6] | 1.6 [0.88, 2.8] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print6_scan1 | 790 | 10.3 [8.2, 12.6] | 4.2 [2.9, 5.8] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print7_scan1 | 789 | 12.5 [10.3, 15.1] | 4.7 [3.3, 6.4] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print8_scan1 | 787 | 19.3 [16.6, 22.2] | 3.0 [2.0, 4.5] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print9_scan1 | 786 | 16.8 [14.2, 19.6] | 2.8 [1.8, 4.2] |
| HPI55_session1 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session1_print10_scan1 | 788 | 25.3 [22.3, 28.4] | 4.9 [3.5, 6.7] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print1_scan1 | 771 | 4.8 [3.4, 6.6] | 4.2 [2.9, 5.8] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print2_scan1 | 785 | 4.8 [3.4, 6.6] | 3.1 [2.0, 4.5] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print3_scan1 | 781 | 20.7 [17.9, 23.8] | 1.7 [0.89, 2.8] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print4_scan1 | 789 | 12.0 [9.9, 14.5] | 1.1 [0.52, 2.2] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print5_scan1 | 783 | 2.0 [1.2, 3.3] | 3.6 [2.4, 5.1] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print7_scan1 | 788 | 7.0 [5.3, 9.0] | 3.6 [2.4, 5.1] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print8_scan1 | 787 | 10.4 [8.4, 12.8] | 2.5 [1.6, 3.9] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print9_scan1 | 787 | 9.1 [7.2, 11.4] | 3.9 [2.7, 5.5] |
| HPI55_session1 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session1_print10_scan1 | 788 | 15.0 [12.6, 17.7] | 5.5 [4.0, 7.3] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print1_scan1 | 768 | 3.0 [1.9, 4.5] | 6.8 [5.1, 8.8] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print2_scan1 | 786 | 3.6 [2.4, 5.1] | 4.6 [3.2, 6.3] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print3_scan1 | 779 | 14.8 [12.3, 17.5] | 2.2 [1.3, 3.5] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print4_scan1 | 789 | 7.6 [5.9, 9.7] | 2.5 [1.6, 3.9] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print5_scan1 | 782 | 1.0 [0.44, 2.0] | 4.7 [3.4, 6.5] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print6_scan1 | 790 | 3.2 [2.1, 4.6] | 7.1 [5.4, 9.1] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print8_scan1 | 789 | 7.2 [5.5, 9.3] | 3.7 [2.5, 5.2] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print9_scan1 | 787 | 6.6 [5.0, 8.6] | 4.7 [3.3, 6.4] |
| HPI55_session1 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session1_print10_scan1 | 789 | 11.4 [9.3, 13.8] | 6.3 [4.7, 8.3] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print1_scan1 | 773 | 1.6 [0.80, 2.7] | 10.9 [8.8, 13.3] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print2_scan1 | 783 | 1.8 [0.98, 3.0] | 6.3 [4.7, 8.2] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print3_scan1 | 777 | 11.5 [9.3, 13.9] | 3.3 [2.2, 4.9] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print4_scan1 | 788 | 4.2 [2.9, 5.8] | 4.6 [3.2, 6.3] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print5_scan1 | 785 | 0.64 [0.21, 1.5] | 7.1 [5.4, 9.2] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print6_scan1 | 789 | 1.9 [1.1, 3.1] | 10.1 [8.1, 12.5] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print7_scan1 | 786 | 3.6 [2.4, 5.1] | 7.9 [6.1, 10.0] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print9_scan1 | 789 | 5.1 [3.6, 6.8] | 6.1 [4.5, 8.0] |
| HPI55_session1 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session1_print10_scan1 | 788 | 8.0 [6.2, 10.1] | 5.5 [4.0, 7.3] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print1_scan1 | 769 | 1.6 [0.81, 2.7] | 8.3 [6.5, 10.5] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print2_scan1 | 783 | 1.5 [0.79, 2.7] | 5.2 [3.8, 7.0] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print3_scan1 | 777 | 11.3 [9.2, 13.8] | 2.2 [1.3, 3.5] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print4_scan1 | 789 | 4.8 [3.4, 6.6] | 3.8 [2.6, 5.4] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print5_scan1 | 782 | 0.77 [0.28, 1.7] | 5.0 [3.6, 6.8] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print6_scan1 | 789 | 1.4 [0.70, 2.5] | 8.1 [6.3, 10.2] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print7_scan1 | 787 | 2.9 [1.9, 4.4] | 7.4 [5.6, 9.4] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print8_scan1 | 787 | 5.5 [4.0, 7.3] | 4.2 [2.9, 5.8] |
| HPI55_session1 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session1_print10_scan1 | 789 | 9.5 [7.6, 11.8] | 6.8 [5.2, 8.8] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print1_scan1 | 767 | 0.13 [0.00, 0.72] | 9.5 [7.5, 11.8] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print2_scan1 | 786 | 0.25 [0.03, 0.92] | 4.6 [3.2, 6.3] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print3_scan1 | 781 | 3.3 [2.2, 4.8] | 2.8 [1.8, 4.2] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print4_scan1 | 789 | 1.3 [0.61, 2.3] | 4.2 [2.9, 5.8] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print5_scan1 | 783 | 0.0 [0.0, 0.47] | 5.9 [4.3, 7.8] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print6_scan1 | 789 | 0.38 [0.08, 1.1] | 8.7 [6.9, 10.9] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print7_scan1 | 787 | 0.25 [0.03, 0.91] | 7.4 [5.6, 9.4] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print8_scan1 | 788 | 0.76 [0.28, 1.6] | 3.0 [2.0, 4.5] |
| HPI55_session1 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session1_print9_scan1 | 786 | 1.4 [0.70, 2.5] | 4.8 [3.4, 6.6] |
| HPI76_session1 | variability_HPI76_session1_print1_scan1 | variability_HPI76_session1_print2_scan1 | 790 | 4.8 [3.4, 6.5] | 4.7 [3.3, 6.4] |
| HPI76_session1 | variability_HPI76_session1_print1_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 3.5 [2.4, 5.1] | 4.4 [3.1, 6.1] |
| HPI76_session1 | variability_HPI76_session1_print2_scan1 | variability_HPI76_session1_print1_scan1 | 783 | 3.4 [2.3, 5.0] | 8.0 [6.2, 10.2] |
| HPI76_session1 | variability_HPI76_session1_print2_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 3.4 [2.3, 4.9] | 5.6 [4.1, 7.4] |
| HPI76_session1 | variability_HPI76_session1_print3_scan1 | variability_HPI76_session1_print1_scan1 | 788 | 5.7 [4.2, 7.6] | 4.9 [3.5, 6.7] |
| HPI76_session1 | variability_HPI76_session1_print3_scan1 | variability_HPI76_session1_print2_scan1 | 790 | 7.8 [6.1, 9.9] | 4.9 [3.5, 6.7] |

### other session

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| HPI55_1_to_0 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session0_print1_scan1 | 395 | 40.0 [35.1, 45.0] | 5.6 [3.5, 8.3] |
| HPI55_1_to_0 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session0_print1_scan1 | 390 | 43.1 [38.1, 48.2] | 9.7 [7.0, 13.1] |
| HPI55_1_to_0 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session0_print1_scan1 | 387 | 23.8 [19.6, 28.3] | 7.8 [5.3, 10.9] |
| HPI55_1_to_0 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session0_print1_scan1 | 393 | 31.6 [27.0, 36.4] | 9.9 [7.2, 13.3] |
| HPI55_1_to_0 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session0_print1_scan1 | 398 | 47.2 [42.2, 52.3] | 5.0 [3.1, 7.7] |
| HPI55_1_to_0 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session0_print1_scan1 | 396 | 41.9 [37.0, 47.0] | 3.8 [2.1, 6.2] |
| HPI55_1_to_0 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session0_print1_scan1 | 394 | 34.3 [29.6, 39.2] | 5.1 [3.1, 7.7] |
| HPI55_1_to_0 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session0_print1_scan1 | 393 | 29.3 [24.8, 34.0] | 8.4 [5.9, 11.6] |
| HPI55_1_to_0 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session0_print1_scan1 | 390 | 33.3 [28.7, 38.3] | 6.9 [4.6, 9.9] |
| HPI55_1_to_0 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session0_print1_scan1 | 395 | 20.8 [16.9, 25.1] | 5.8 [3.7, 8.6] |
| HPI55_1_to_2 | variability_HPI55_session1_print1_scan1 | variability_HPI55_session2_print1_scan1 | 631 | 88.7 [86.0, 91.1] | 11.4 [9.0, 14.2] |
| HPI55_1_to_2 | variability_HPI55_session1_print2_scan1 | variability_HPI55_session2_print1_scan1 | 638 | 91.2 [88.8, 93.3] | 15.5 [12.8, 18.6] |
| HPI55_1_to_2 | variability_HPI55_session1_print3_scan1 | variability_HPI55_session2_print1_scan1 | 637 | 55.3 [51.3, 59.2] | 17.4 [14.6, 20.6] |
| HPI55_1_to_2 | variability_HPI55_session1_print4_scan1 | variability_HPI55_session2_print1_scan1 | 645 | 75.2 [71.7, 78.5] | 17.1 [14.2, 20.2] |
| HPI55_1_to_2 | variability_HPI55_session1_print5_scan1 | variability_HPI55_session2_print1_scan1 | 636 | 94.5 [92.4, 96.1] | 9.7 [7.6, 12.3] |
| HPI55_1_to_2 | variability_HPI55_session1_print6_scan1 | variability_HPI55_session2_print1_scan1 | 638 | 88.9 [86.2, 91.2] | 8.8 [6.7, 11.2] |
| HPI55_1_to_2 | variability_HPI55_session1_print7_scan1 | variability_HPI55_session2_print1_scan1 | 654 | 82.1 [79.0, 85.0] | 8.4 [6.4, 10.8] |
| HPI55_1_to_2 | variability_HPI55_session1_print8_scan1 | variability_HPI55_session2_print1_scan1 | 652 | 75.9 [72.4, 79.2] | 12.4 [10.0, 15.2] |
| HPI55_1_to_2 | variability_HPI55_session1_print9_scan1 | variability_HPI55_session2_print1_scan1 | 641 | 75.7 [72.1, 78.9] | 11.5 [9.2, 14.3] |
| HPI55_1_to_2 | variability_HPI55_session1_print10_scan1 | variability_HPI55_session2_print1_scan1 | 642 | 45.6 [41.7, 49.6] | 8.7 [6.7, 11.2] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan1 | variability_HPI55_session1_print2_scan1 | 786 | 0.0 [0.0, 0.47] | 10.1 [8.0, 12.4] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan1 | variability_HPI55_session1_print5_scan1 | 789 | 0.0 [0.0, 0.47] | 10.6 [8.6, 13.0] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan1 | variability_HPI55_session1_print8_scan1 | 785 | 0.0 [0.0, 0.47] | 6.0 [4.4, 7.9] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan2 | variability_HPI55_session1_print2_scan1 | 790 | 0.63 [0.21, 1.5] | 10.3 [8.2, 12.6] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan2 | variability_HPI55_session1_print5_scan1 | 789 | 0.0 [0.0, 0.47] | 9.3 [7.3, 11.5] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan2 | variability_HPI55_session1_print8_scan1 | 785 | 0.64 [0.21, 1.5] | 6.6 [5.0, 8.6] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan3 | variability_HPI55_session1_print2_scan1 | 790 | 0.0 [0.0, 0.47] | 10.3 [8.2, 12.6] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan3 | variability_HPI55_session1_print5_scan1 | 787 | 0.0 [0.0, 0.47] | 10.5 [8.5, 12.9] |
| HPI55_0_to_1 | variability_HPI55_session0_print1_scan3 | variability_HPI55_session1_print8_scan1 | 785 | 0.13 [0.00, 0.71] | 5.0 [3.6, 6.7] |
| HPI55_0_to_2 | variability_HPI55_session0_print1_scan1 | variability_HPI55_session2_print1_scan1 | 699 | 3.9 [2.6, 5.6] | 11.9 [9.6, 14.5] |
| HPI55_0_to_2 | variability_HPI55_session0_print1_scan2 | variability_HPI55_session2_print1_scan1 | 702 | 58.4 [54.7, 62.1] | 17.1 [14.4, 20.1] |
| HPI55_0_to_2 | variability_HPI55_session0_print1_scan3 | variability_HPI55_session2_print1_scan1 | 708 | 40.4 [36.8, 44.1] | 10.6 [8.4, 13.1] |
| HPI76_1_to_0 | variability_HPI76_session1_print1_scan1 | variability_HPI76_session0_print1_scan1 | 391 | 31.5 [26.9, 36.3] | 4.9 [3.0, 7.5] |
| HPI76_1_to_0 | variability_HPI76_session1_print2_scan1 | variability_HPI76_session0_print1_scan1 | 404 | 33.7 [29.1, 38.5] | 6.2 [4.0, 9.0] |
| HPI76_1_to_0 | variability_HPI76_session1_print3_scan1 | variability_HPI76_session0_print1_scan1 | 401 | 33.2 [28.6, 38.0] | 8.2 [5.7, 11.4] |
| HPI76_1_to_2 | variability_HPI76_session1_print1_scan1 | variability_HPI76_session2_print1_scan1 | 789 | 51.1 [47.5, 54.6] | 18.9 [16.2, 21.8] |
| HPI76_1_to_2 | variability_HPI76_session1_print2_scan1 | variability_HPI76_session2_print1_scan1 | 787 | 48.3 [44.7, 51.8] | 21.2 [18.4, 24.2] |
| HPI76_1_to_2 | variability_HPI76_session1_print3_scan1 | variability_HPI76_session2_print1_scan1 | 789 | 58.8 [55.3, 62.3] | 24.5 [21.5, 27.6] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan1 | variability_HPI76_session1_print1_scan1 | 780 | 0.26 [0.03, 0.92] | 37.2 [33.8, 40.7] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan1 | variability_HPI76_session1_print2_scan1 | 789 | 0.13 [0.00, 0.70] | 27.3 [24.2, 30.5] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 0.25 [0.03, 0.91] | 25.4 [22.4, 28.6] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan2 | variability_HPI76_session1_print1_scan1 | 780 | 1.4 [0.71, 2.5] | 30.1 [26.9, 33.5] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan2 | variability_HPI76_session1_print2_scan1 | 789 | 1.5 [0.79, 2.6] | 25.3 [22.3, 28.5] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan2 | variability_HPI76_session1_print3_scan1 | 790 | 1.0 [0.44, 2.0] | 23.7 [20.7, 26.8] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan3 | variability_HPI76_session1_print1_scan1 | 780 | 0.90 [0.36, 1.8] | 27.1 [24.0, 30.3] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan3 | variability_HPI76_session1_print2_scan1 | 789 | 0.63 [0.21, 1.5] | 18.8 [16.1, 21.7] |
| HPI76_0_to_1 | variability_HPI76_session0_print1_scan3 | variability_HPI76_session1_print3_scan1 | 790 | 0.63 [0.21, 1.5] | 18.0 [15.4, 20.8] |
| HPI76_0_to_2 | variability_HPI76_session0_print1_scan1 | variability_HPI76_session2_print1_scan1 | 789 | 7.6 [5.9, 9.7] | 76.2 [73.0, 79.1] |
| HPI76_0_to_2 | variability_HPI76_session0_print1_scan2 | variability_HPI76_session2_print1_scan1 | 789 | 25.6 [22.6, 28.8] | 89.6 [87.3, 91.6] |
| HPI76_0_to_2 | variability_HPI76_session0_print1_scan3 | variability_HPI76_session2_print1_scan1 | 789 | 20.4 [17.6, 23.4] | 63.2 [59.8, 66.6] |

### other printer

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| HPI55_to_HPI76 | variability_HPI55_session1_print1_scan1 | variability_HPI76_session1_print1_scan1 | 786 | 1.4 [0.70, 2.5] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print1_scan1 | variability_HPI76_session1_print2_scan1 | 789 | 1.9 [1.1, 3.1] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print1_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 1.4 [0.70, 2.5] | 99.9 [99.3, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print4_scan1 | variability_HPI76_session1_print1_scan1 | 783 | 0.0 [0.0, 0.47] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print4_scan1 | variability_HPI76_session1_print2_scan1 | 789 | 0.51 [0.14, 1.3] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print4_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 0.38 [0.08, 1.1] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print7_scan1 | variability_HPI76_session1_print1_scan1 | 784 | 0.64 [0.21, 1.5] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print7_scan1 | variability_HPI76_session1_print2_scan1 | 790 | 1.0 [0.44, 2.0] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print7_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 0.76 [0.28, 1.6] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print10_scan1 | variability_HPI76_session1_print1_scan1 | 783 | 0.0 [0.0, 0.47] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print10_scan1 | variability_HPI76_session1_print2_scan1 | 789 | 0.25 [0.03, 0.91] | 100.0 [99.5, 100.0] |
| HPI55_to_HPI76 | variability_HPI55_session1_print10_scan1 | variability_HPI76_session1_print3_scan1 | 790 | 0.0 [0.0, 0.47] | 100.0 [99.5, 100.0] |
| HPI76_to_HPI55 | variability_HPI76_session1_print1_scan1 | variability_HPI55_session1_print1_scan1 | 768 | 14.3 [11.9, 17.0] | 9.0 [7.1, 11.2] |
| HPI76_to_HPI55 | variability_HPI76_session1_print1_scan1 | variability_HPI55_session1_print4_scan1 | 788 | 29.8 [26.6, 33.2] | 12.6 [10.3, 15.1] |
| HPI76_to_HPI55 | variability_HPI76_session1_print1_scan1 | variability_HPI55_session1_print7_scan1 | 789 | 19.5 [16.8, 22.5] | 11.9 [9.7, 14.4] |
| HPI76_to_HPI55 | variability_HPI76_session1_print1_scan1 | variability_HPI55_session1_print10_scan1 | 788 | 37.1 [33.7, 40.5] | 17.8 [15.2, 20.6] |
| HPI76_to_HPI55 | variability_HPI76_session1_print2_scan1 | variability_HPI55_session1_print1_scan1 | 770 | 12.7 [10.5, 15.3] | 9.9 [7.9, 12.2] |
| HPI76_to_HPI55 | variability_HPI76_session1_print2_scan1 | variability_HPI55_session1_print4_scan1 | 790 | 28.0 [24.9, 31.2] | 13.5 [11.2, 16.1] |
| HPI76_to_HPI55 | variability_HPI76_session1_print2_scan1 | variability_HPI55_session1_print7_scan1 | 789 | 19.3 [16.6, 22.2] | 13.4 [11.1, 16.0] |
| HPI76_to_HPI55 | variability_HPI76_session1_print2_scan1 | variability_HPI55_session1_print10_scan1 | 789 | 36.2 [32.9, 39.7] | 20.0 [17.3, 23.0] |
| HPI76_to_HPI55 | variability_HPI76_session1_print3_scan1 | variability_HPI55_session1_print1_scan1 | 773 | 18.8 [16.1, 21.7] | 10.9 [8.8, 13.3] |
| HPI76_to_HPI55 | variability_HPI76_session1_print3_scan1 | variability_HPI55_session1_print4_scan1 | 790 | 37.5 [34.1, 40.9] | 18.1 [15.5, 21.0] |
| HPI76_to_HPI55 | variability_HPI76_session1_print3_scan1 | variability_HPI55_session1_print7_scan1 | 789 | 25.3 [22.3, 28.5] | 17.1 [14.5, 19.9] |
| HPI76_to_HPI55 | variability_HPI76_session1_print3_scan1 | variability_HPI55_session1_print10_scan1 | 787 | 44.1 [40.6, 47.6] | 22.9 [20.0, 26.0] |

### other phone

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run1 | mobile_original_SamsungGN20U_run2 | 789 | 39.3 [35.9, 42.8] | 46.9 [43.4, 50.4] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run1 | mobile_original_SamsungGN20U_run4 | 790 | 38.0 [34.6, 41.5] | 46.6 [43.1, 50.1] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run1 | mobile_original_SamsungGN20U_run6 | 789 | 40.4 [37.0, 43.9] | 47.3 [43.7, 50.8] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run3 | mobile_original_SamsungGN20U_run2 | 790 | 50.9 [47.3, 54.4] | 50.9 [47.3, 54.4] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run3 | mobile_original_SamsungGN20U_run4 | 790 | 45.1 [41.6, 48.6] | 46.8 [43.3, 50.4] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run3 | mobile_original_SamsungGN20U_run6 | 788 | 47.8 [44.3, 51.4] | 50.0 [46.5, 53.5] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run5 | mobile_original_SamsungGN20U_run2 | 789 | 33.8 [30.5, 37.3] | 47.1 [43.6, 50.7] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run5 | mobile_original_SamsungGN20U_run4 | 790 | 27.3 [24.3, 30.6] | 46.3 [42.8, 49.9] |
| iPhone_to_Samsung | mobile_original_iPhone12Pro_run5 | mobile_original_SamsungGN20U_run6 | 789 | 32.4 [29.2, 35.8] | 48.2 [44.6, 51.7] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run1 | mobile_original_iPhone12Pro_run2 | 786 | 0.13 [0.00, 0.71] | 0.13 [0.00, 0.71] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run1 | mobile_original_iPhone12Pro_run4 | 787 | 0.51 [0.14, 1.3] | 0.51 [0.14, 1.3] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run1 | mobile_original_iPhone12Pro_run6 | 788 | 0.38 [0.08, 1.1] | 0.38 [0.08, 1.1] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run3 | mobile_original_iPhone12Pro_run2 | 785 | 0.26 [0.03, 0.92] | 0.26 [0.03, 0.92] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run3 | mobile_original_iPhone12Pro_run4 | 786 | 0.51 [0.14, 1.3] | 0.51 [0.14, 1.3] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run3 | mobile_original_iPhone12Pro_run6 | 787 | 0.25 [0.03, 0.91] | 0.25 [0.03, 0.91] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run5 | mobile_original_iPhone12Pro_run2 | 787 | 0.25 [0.03, 0.91] | 0.25 [0.03, 0.91] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run5 | mobile_original_iPhone12Pro_run4 | 786 | 0.89 [0.36, 1.8] | 0.89 [0.36, 1.8] |
| Samsung_to_iPhone | mobile_original_SamsungGN20U_run5 | mobile_original_iPhone12Pro_run6 | 787 | 0.51 [0.14, 1.3] | 0.51 [0.14, 1.3] |

### Scantrust, same session (unique_cdp)

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| unique | unique_seed0 | unique_T_orig | 1000 | 4.6 [3.4, 6.1] | 4.0 [2.9, 5.4] |
| unique | unique_seed1 | unique_T_orig | 1000 | 6.0 [4.6, 7.7] | 5.8 [4.4, 7.4] |
| unique | unique_seed2 | unique_T_orig | 1000 | 4.5 [3.3, 6.0] | 7.3 [5.8, 9.1] |
| unique | unique_seed3 | unique_T_orig | 1000 | 4.6 [3.4, 6.1] | 5.4 [4.1, 7.0] |
| unique | unique_seed4 | unique_T_orig | 1000 | 5.5 [4.2, 7.1] | 4.3 [3.1, 5.7] |
| unique | unique_seed5 | unique_T_orig | 1000 | 3.9 [2.8, 5.3] | 4.8 [3.6, 6.3] |
| unique | unique_seed6 | unique_T_orig | 1000 | 5.5 [4.2, 7.1] | 5.2 [3.9, 6.8] |
| unique | unique_seed7 | unique_T_orig | 1000 | 4.7 [3.5, 6.2] | 5.2 [3.9, 6.8] |
| unique | unique_seed8 | unique_T_orig | 1000 | 6.4 [5.0, 8.1] | 6.1 [4.7, 7.8] |
| unique | unique_seed9 | unique_T_orig | 1000 | 4.8 [3.6, 6.3] | 6.0 [4.6, 7.7] |

### Scantrust, other group of sheets (batch_cdp)

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| batch | batch_group0 | batch_group1 | 500 | 17.6, no CI (rate per template) | 5.6, no CI (rate per template) |
| batch | batch_group0 | batch_group2 | 500 | 18.4, no CI (rate per template) | 10.4, no CI (rate per template) |
| batch | batch_group0 | batch_group3 | 500 | 8.8, no CI (rate per template) | 2.4, no CI (rate per template) |
| batch | batch_group0 | batch_group4 | 500 | 2.0, no CI (rate per template) | 2.0, no CI (rate per template) |
| batch | batch_group1 | batch_group0 | 500 | 1.2, no CI (rate per template) | 1.6, no CI (rate per template) |
| batch | batch_group1 | batch_group2 | 500 | 4.4, no CI (rate per template) | 5.8, no CI (rate per template) |
| batch | batch_group1 | batch_group3 | 500 | 0.40, no CI (rate per template) | 1.0, no CI (rate per template) |
| batch | batch_group1 | batch_group4 | 500 | 0.0, no CI (rate per template) | 0.20, no CI (rate per template) |
| batch | batch_group2 | batch_group0 | 500 | 1.2, no CI (rate per template) | 2.0, no CI (rate per template) |
| batch | batch_group2 | batch_group1 | 500 | 5.0, no CI (rate per template) | 4.0, no CI (rate per template) |
| batch | batch_group2 | batch_group3 | 500 | 0.60, no CI (rate per template) | 1.4, no CI (rate per template) |
| batch | batch_group2 | batch_group4 | 500 | 0.0, no CI (rate per template) | 0.20, no CI (rate per template) |
| batch | batch_group3 | batch_group0 | 500 | 2.8, no CI (rate per template) | 7.2, no CI (rate per template) |
| batch | batch_group3 | batch_group1 | 500 | 10.0, no CI (rate per template) | 13.4, no CI (rate per template) |
| batch | batch_group3 | batch_group2 | 500 | 9.6, no CI (rate per template) | 10.8, no CI (rate per template) |
| batch | batch_group3 | batch_group4 | 500 | 0.60, no CI (rate per template) | 3.2, no CI (rate per template) |
| batch | batch_group4 | batch_group0 | 500 | 11.0, no CI (rate per template) | 8.2, no CI (rate per template) |
| batch | batch_group4 | batch_group1 | 500 | 25.0, no CI (rate per template) | 15.4, no CI (rate per template) |
| batch | batch_group4 | batch_group2 | 500 | 29.6, no CI (rate per template) | 25.6, no CI (rate per template) |
| batch | batch_group4 | batch_group3 | 500 | 15.2, no CI (rate per template) | 10.0, no CI (rate per template) |

### Scantrust, other session

| group | reference | target | n judged | `hamming` | `masked_hamming` |
|---|---|---|---|---|---|
| unique_to_batch | unique_seed0 | batch_all | 2500 | 54.4, no CI (rate per template) | 67.7, no CI (rate per template) |
| unique_to_batch | unique_seed1 | batch_all | 2500 | 55.6, no CI (rate per template) | 62.3, no CI (rate per template) |
| unique_to_batch | unique_seed2 | batch_all | 2500 | 54.4, no CI (rate per template) | 66.9, no CI (rate per template) |
| unique_to_batch | unique_seed3 | batch_all | 2500 | 52.6, no CI (rate per template) | 64.5, no CI (rate per template) |
| unique_to_batch | unique_seed4 | batch_all | 2500 | 54.4, no CI (rate per template) | 60.5, no CI (rate per template) |
| unique_to_batch | unique_seed5 | batch_all | 2500 | 51.0, no CI (rate per template) | 59.9, no CI (rate per template) |
| unique_to_batch | unique_seed6 | batch_all | 2500 | 54.4, no CI (rate per template) | 61.9, no CI (rate per template) |
| unique_to_batch | unique_seed7 | batch_all | 2500 | 52.6, no CI (rate per template) | 63.0, no CI (rate per template) |
| unique_to_batch | unique_seed8 | batch_all | 2500 | 54.4, no CI (rate per template) | 58.7, no CI (rate per template) |
| unique_to_batch | unique_seed9 | batch_all | 2500 | 54.4, no CI (rate per template) | 66.0, no CI (rate per template) |
| batch_to_unique | batch_group0 | unique_1_3500 | 3500 | 0.09 [0.02, 0.25] | 0.97 [0.67, 1.4] |
| batch_to_unique | batch_group1 | unique_1_3500 | 3500 | 0.0 [0.0, 0.11] | 0.51 [0.31, 0.81] |
| batch_to_unique | batch_group2 | unique_1_3500 | 3500 | 0.0 [0.0, 0.11] | 0.26 [0.12, 0.49] |
| batch_to_unique | batch_group3 | unique_1_3500 | 3500 | 0.03 [0.00, 0.16] | 0.77 [0.51, 1.1] |
| batch_to_unique | batch_group4 | unique_1_3500 | 3500 | 0.31 [0.16, 0.56] | 1.2 [0.87, 1.6] |

## Originals of another session judged by a detector of session 0

Share of target originals rejected (threshold on session-0 originals).
The logistic regression is an oracle reference: it is trained with the fakes of session 0. The rule below was added after the transfer results: read it as a check.

### HPI55_session0 (reference `base_original_HPI55`)

| change | target | n judged | `logistic` | `masked_hamming` | `hamming` |
|---|---|---|---|---|---|
| same_file | base_original_HPI55 | 116 | 7.8 [3.6, 14.2] | 8.6 [4.2, 15.3] | 1.7 [0.21, 6.1] |
| other_scan | variability_HPI55_session0_print1_scan2 | 116 | 5.2 [1.9, 10.9] | 6.0 [2.5, 12.0] | 0.0 [0.0, 3.1] |
| other_scan | variability_HPI55_session0_print1_scan3 | 116 | 3.4 [0.95, 8.6] | 5.2 [1.9, 10.9] | 0.0 [0.0, 3.1] |
| session_1 | variability_HPI55_session1_print1_scan1 | 802 | 33.2 [29.9, 36.5] | 24.7 [21.7, 27.8] | 0.0 [0.0, 0.46] |
| session_1 | variability_HPI55_session1_print2_scan1 | 832 | 29.9 [26.8, 33.2] | 18.4 [15.8, 21.2] | 0.0 [0.0, 0.44] |
| session_1 | variability_HPI55_session1_print3_scan1 | 821 | 5.1 [3.7, 6.9] | 9.3 [7.4, 11.4] | 0.0 [0.0, 0.45] |
| session_1 | variability_HPI55_session1_print4_scan1 | 834 | 16.8 [14.3, 19.5] | 15.8 [13.4, 18.5] | 0.0 [0.0, 0.44] |
| session_1 | variability_HPI55_session1_print5_scan1 | 836 | 34.3 [31.1, 37.7] | 17.6 [15.1, 20.3] | 0.0 [0.0, 0.44] |
| session_1 | variability_HPI55_session1_print6_scan1 | 835 | 27.7 [24.7, 30.8] | 20.4 [17.7, 23.3] | 0.0 [0.0, 0.44] |
| session_1 | variability_HPI55_session1_print7_scan1 | 831 | 20.6 [17.9, 23.5] | 20.6 [17.9, 23.5] | 0.12 [0.00, 0.67] |
| session_1 | variability_HPI55_session1_print8_scan1 | 831 | 8.5 [6.7, 10.7] | 10.6 [8.6, 12.9] | 0.0 [0.0, 0.44] |
| session_1 | variability_HPI55_session1_print9_scan1 | 832 | 15.0 [12.7, 17.6] | 14.8 [12.4, 17.4] | 0.0 [0.0, 0.44] |
| session_1 | variability_HPI55_session1_print10_scan1 | 834 | 10.1 [8.1, 12.3] | 11.9 [9.8, 14.3] | 0.60 [0.19, 1.4] |
| session_2 | variability_HPI55_session2_print1_scan1 | 729 | 1.8 [0.95, 3.0] | 15.9 [13.3, 18.8] | 1.2 [0.57, 2.3] |

### HPI76_session0 (reference `base_original_HPI76`)

| change | target | n judged | `logistic` | `masked_hamming` | `hamming` |
|---|---|---|---|---|---|
| same_file | base_original_HPI76 | 115 | 2.6 [0.54, 7.4] | 4.3 [1.4, 9.9] | 3.5 [0.96, 8.7] |
| other_scan | variability_HPI76_session0_print1_scan2 | 116 | 25.9 [18.2, 34.8] | 8.6 [4.2, 15.3] | 0.86 [0.02, 4.7] |
| other_scan | variability_HPI76_session0_print1_scan3 | 116 | 18.1 [11.6, 26.3] | 4.3 [1.4, 9.8] | 0.0 [0.0, 3.1] |
| session_1 | variability_HPI76_session1_print1_scan1 | 826 | 93.9 [92.1, 95.5] | 41.3 [37.9, 44.7] | 0.24 [0.03, 0.87] |
| session_1 | variability_HPI76_session1_print2_scan1 | 835 | 93.8 [91.9, 95.3] | 30.9 [27.8, 34.2] | 0.12 [0.00, 0.66] |
| session_1 | variability_HPI76_session1_print3_scan1 | 836 | 92.5 [90.5, 94.2] | 27.5 [24.5, 30.7] | 0.12 [0.00, 0.66] |
| session_2 | variability_HPI76_session2_print1_scan1 | 835 | 100.0 [99.6, 100.0] | 78.2 [75.2, 81.0] | 7.1 [5.4, 9.0] |

### iPhone_capture1 (reference `mobile_original_iPhone12Pro_run1`)

| change | target | n judged | `logistic` | `masked_hamming` | `hamming` |
|---|---|---|---|---|---|
| same_file | mobile_original_iPhone12Pro_run1 | 475 | 2.5 [1.3, 4.4] | 5.1 [3.3, 7.4] | 6.1 [4.1, 8.7] |
| other_capture | mobile_original_iPhone12Pro_run2 | 479 | 3.3 [1.9, 5.4] | 5.8 [3.9, 8.3] | 2.9 [1.6, 4.9] |
| other_capture | mobile_original_iPhone12Pro_run3 | 480 | 3.8 [2.2, 5.9] | 4.4 [2.7, 6.6] | 2.7 [1.5, 4.6] |
| other_capture | mobile_original_iPhone12Pro_run4 | 479 | 4.4 [2.7, 6.6] | 9.6 [7.1, 12.6] | 10.4 [7.8, 13.5] |
| other_capture | mobile_original_iPhone12Pro_run5 | 480 | 3.1 [1.8, 5.1] | 9.0 [6.6, 11.9] | 12.7 [9.9, 16.0] |
| other_capture | mobile_original_iPhone12Pro_run6 | 478 | 5.6 [3.8, 8.1] | 5.2 [3.4, 7.6] | 4.2 [2.6, 6.4] |

### Samsung_capture1 (reference `mobile_original_SamsungGN20U_run1`)

| change | target | n judged | `logistic` | `masked_hamming` | `hamming` |
|---|---|---|---|---|---|
| same_file | mobile_original_SamsungGN20U_run1 | 476 | 5.0 [3.3, 7.4] | 5.3 [3.4, 7.7] | 3.8 [2.3, 5.9] |
| other_capture | mobile_original_SamsungGN20U_run2 | 476 | 2.9 [1.6, 4.9] | 3.6 [2.1, 5.7] | 2.7 [1.5, 4.6] |
| other_capture | mobile_original_SamsungGN20U_run3 | 476 | 1.1 [0.34, 2.4] | 2.5 [1.3, 4.4] | 1.3 [0.46, 2.7] |
| other_capture | mobile_original_SamsungGN20U_run4 | 476 | 2.1 [1.0, 3.8] | 2.3 [1.2, 4.1] | 1.9 [0.87, 3.6] |
| other_capture | mobile_original_SamsungGN20U_run5 | 476 | 2.3 [1.2, 4.1] | 3.2 [1.8, 5.1] | 2.3 [1.2, 4.1] |
| other_capture | mobile_original_SamsungGN20U_run6 | 475 | 2.9 [1.6, 4.9] | 4.2 [2.6, 6.4] | 3.2 [1.8, 5.2] |

### scantrust (reference `batch_cdp`)

| change | target | n judged | `logistic` | `masked_hamming` | `hamming` |
|---|---|---|---|---|---|
| session | unique_1_3500 | 3500 | 2.2 [1.8, 2.8] | 2.7 [2.2, 3.3] | 0.06 [0.01, 0.21] |

Prediction: HPI76_session0, changes ['session_1', 'session_2']: the logistic regression rejects more than 50% of the originals at alpha = 0.05, every target Holds: True.

## Transfer with fakes (test stage)

Fixed threshold: realized P_miss and P_fa with their intervals. Recalibrated: mean and 10 % to 90 % quantiles over the draws.

### session: HPI55 (429 originals judged)

| fakes | score | target P_miss | P_miss fixed | P_fa fixed | AUC | K = 100: P_miss / P_fa, mean (q10 to q90) |
|---|---|---|---|---|---|---|
| f55/55 | `hamming` | 0.05 | 59.2 [54.4, 63.9] | 14.5 [11.3, 18.1] | 0.589 | 5.0 (3.7 to 6.3) / 98.8 (97.9 to 99.5) |
| f55/55 | `centered_z` | 0.05 | 60.8 [56.0, 65.5] | 12.8 [9.8, 16.4] | 0.589 | 5.1 (3.7 to 6.5) / 98.7 (97.0 to 99.5) |
| f55/55 | `pll` | 0.05 | 13.1 [10.0, 16.6] | 0.47 [0.06, 1.7] | 0.989 | 5.3 (3.0 to 7.9) / 3.5 (1.4 to 6.1) |
| f55/55 | `masked_hamming` | 0.05 | 6.8 [4.6, 9.6] | 0.0 [0.0, 0.86] | 0.993 | 5.6 (4.7 to 6.8) / 0.08 (0.0 to 0.23) |
| f55/55 | `binned_mahalanobis` | 0.05 | 55.9 [51.1, 60.7] | 0.0 [0.0, 0.86] | 0.973 | 4.6 (3.0 to 6.1) / 17.2 (14.9 to 20.1) |
| f55/76 | `hamming` | 0.05 | 59.2 [54.4, 63.9] | 20.0 [16.4, 24.2] | 0.530 | 5.0 (3.7 to 6.3) / 99.9 (99.7 to 100.0) |
| f55/76 | `centered_z` | 0.05 | 60.8 [56.0, 65.5] | 17.5 [14.0, 21.4] | 0.530 | 5.1 (3.7 to 6.5) / 99.9 (99.5 to 100.0) |
| f55/76 | `pll` | 0.05 | 13.1 [10.0, 16.6] | 0.0 [0.0, 0.86] | 0.986 | 5.3 (3.0 to 7.9) / 5.2 (2.3 to 7.7) |
| f55/76 | `masked_hamming` | 0.05 | 6.8 [4.6, 9.6] | 0.0 [0.0, 0.86] | 0.990 | 5.6 (4.7 to 6.8) / 0.78 (0.23 to 0.93) |
| f55/76 | `binned_mahalanobis` | 0.05 | 55.9 [51.1, 60.7] | 0.0 [0.0, 0.86] | 0.935 | 4.6 (3.0 to 6.1) / 37.2 (32.1 to 43.1) |
| f76/55 | `hamming` | 0.05 | 59.2 [54.4, 63.9] | 8.9 [6.3, 12.0] | 0.642 | 5.0 (3.7 to 6.3) / 97.4 (96.5 to 98.4) |
| f76/55 | `centered_z` | 0.05 | 60.8 [56.0, 65.5] | 7.9 [5.6, 10.9] | 0.643 | 5.1 (3.7 to 6.5) / 97.3 (96.3 to 98.2) |
| f76/55 | `pll` | 0.05 | 13.1 [10.0, 16.6] | 0.0 [0.0, 0.86] | 1.000 | 5.3 (3.0 to 7.9) / 0.0 (0.0 to 0.0) |
| f76/55 | `masked_hamming` | 0.05 | 6.8 [4.6, 9.6] | 0.0 [0.0, 0.86] | 1.000 | 5.6 (4.7 to 6.8) / 0.0 (0.0 to 0.0) |
| f76/55 | `binned_mahalanobis` | 0.05 | 55.9 [51.1, 60.7] | 0.0 [0.0, 0.86] | 1.000 | 4.6 (3.0 to 6.1) / 0.0 (0.0 to 0.0) |
| f76/76 | `hamming` | 0.05 | 59.2 [54.4, 63.9] | 45.5 [40.7, 50.3] | 0.458 | 5.0 (3.7 to 6.3) / 99.5 (99.0 to 100.0) |
| f76/76 | `centered_z` | 0.05 | 60.8 [56.0, 65.5] | 43.4 [38.6, 48.2] | 0.458 | 5.1 (3.7 to 6.5) / 99.5 (99.1 to 100.0) |
| f76/76 | `pll` | 0.05 | 13.1 [10.0, 16.6] | 0.0 [0.0, 0.86] | 1.000 | 5.3 (3.0 to 7.9) / 0.0 (0.0 to 0.0) |
| f76/76 | `masked_hamming` | 0.05 | 6.8 [4.6, 9.6] | 0.0 [0.0, 0.86] | 1.000 | 5.6 (4.7 to 6.8) / 0.0 (0.0 to 0.0) |
| f76/76 | `binned_mahalanobis` | 0.05 | 55.9 [51.1, 60.7] | 0.0 [0.0, 0.86] | 1.000 | 4.6 (3.0 to 6.1) / 0.0 (0.0 to 0.0) |

### session: HPI76 (431 originals judged)

| fakes | score | target P_miss | P_miss fixed | P_fa fixed | AUC | K = 100: P_miss / P_fa, mean (q10 to q90) |
|---|---|---|---|---|---|---|
| f55/55 | `hamming` | 0.05 | 29.2 [25.0, 33.8] | 2.3 [1.1, 4.2] | 0.933 | 5.2 (3.0 to 6.7) / 45.3 (41.0 to 50.6) |
| f55/55 | `centered_z` | 0.05 | 29.9 [25.6, 34.5] | 2.1 [0.96, 3.9] | 0.933 | 5.2 (3.7 to 7.0) / 45.7 (39.6 to 49.0) |
| f55/55 | `pll` | 0.05 | 3.0 [1.6, 5.1] | 18.3 [14.8, 22.3] | 0.981 | 4.5 (2.8 to 5.8) / 11.4 (8.0 to 16.2) |
| f55/55 | `masked_hamming` | 0.05 | 10.7 [7.9, 14.0] | 0.0 [0.0, 0.85] | 0.992 | 4.4 (3.7 to 5.1) / 0.74 (0.23 to 0.93) |
| f55/55 | `binned_mahalanobis` | 0.05 | 60.8 [56.0, 65.4] | 0.0 [0.0, 0.85] | 0.996 | 5.3 (3.9 to 7.0) / 0.0 (0.0 to 0.0) |
| f55/76 | `hamming` | 0.05 | 29.2 [25.0, 33.8] | 3.5 [2.0, 5.7] | 0.911 | 5.2 (3.0 to 6.7) / 58.9 (53.6 to 63.4) |
| f55/76 | `centered_z` | 0.05 | 29.9 [25.6, 34.5] | 3.7 [2.1, 6.0] | 0.912 | 5.2 (3.7 to 7.0) / 60.5 (54.5 to 65.5) |
| f55/76 | `pll` | 0.05 | 3.0 [1.6, 5.1] | 39.4 [34.8, 44.2] | 0.962 | 4.5 (2.8 to 5.8) / 27.1 (21.0 to 35.3) |
| f55/76 | `masked_hamming` | 0.05 | 10.7 [7.9, 14.0] | 0.93 [0.25, 2.4] | 0.981 | 4.4 (3.7 to 5.1) / 9.3 (6.0 to 12.4) |
| f55/76 | `binned_mahalanobis` | 0.05 | 60.8 [56.0, 65.4] | 0.0 [0.0, 0.85] | 0.994 | 5.3 (3.9 to 7.0) / 0.65 (0.46 to 1.2) |
| f76/55 | `hamming` | 0.05 | 29.2 [25.0, 33.8] | 0.23 [0.01, 1.3] | 0.953 | 5.2 (3.0 to 6.7) / 32.7 (28.5 to 36.2) |
| f76/55 | `centered_z` | 0.05 | 29.9 [25.6, 34.5] | 0.23 [0.01, 1.3] | 0.953 | 5.2 (3.7 to 7.0) / 33.7 (28.7 to 36.2) |
| f76/55 | `pll` | 0.05 | 3.0 [1.6, 5.1] | 0.0 [0.0, 0.85] | 0.997 | 4.5 (2.8 to 5.8) / 0.0 (0.0 to 0.0) |
| f76/55 | `masked_hamming` | 0.05 | 10.7 [7.9, 14.0] | 0.0 [0.0, 0.85] | 0.996 | 4.4 (3.7 to 5.1) / 0.0 (0.0 to 0.0) |
| f76/55 | `binned_mahalanobis` | 0.05 | 60.8 [56.0, 65.4] | 0.0 [0.0, 0.85] | 0.996 | 5.3 (3.9 to 7.0) / 0.0 (0.0 to 0.0) |
| f76/76 | `hamming` | 0.05 | 29.2 [25.0, 33.8] | 15.1 [11.8, 18.8] | 0.852 | 5.2 (3.0 to 6.7) / 67.2 (65.1 to 69.2) |
| f76/76 | `centered_z` | 0.05 | 29.9 [25.6, 34.5] | 14.6 [11.4, 18.3] | 0.853 | 5.2 (3.7 to 7.0) / 67.8 (65.3 to 69.5) |
| f76/76 | `pll` | 0.05 | 3.0 [1.6, 5.1] | 0.46 [0.06, 1.7] | 0.996 | 4.5 (2.8 to 5.8) / 0.10 (0.0 to 0.23) |
| f76/76 | `masked_hamming` | 0.05 | 10.7 [7.9, 14.0] | 0.0 [0.0, 0.85] | 0.992 | 4.4 (3.7 to 5.1) / 0.45 (0.21 to 0.93) |
| f76/76 | `binned_mahalanobis` | 0.05 | 60.8 [56.0, 65.4] | 1.9 [0.80, 3.6] | 0.938 | 5.3 (3.9 to 7.0) / 22.5 (20.4 to 23.7) |

### phone: iPhone12Pro_to_SamsungGN20U (1149 originals judged)

| fakes | score | target P_miss | P_miss fixed | P_fa fixed | AUC | K = 100: P_miss / P_fa, mean (q10 to q90) |
|---|---|---|---|---|---|---|
| EHPI55 | `hamming` | 0.01 | 27.4 [24.9, 30.1] | 37.0 [34.2, 39.9] | 0.727 | 1.4 (0.26 to 3.7) / 99.0 (97.7 to 99.6) |
| EHPI55 | `hamming` | 0.05 | 39.6 [36.8, 42.5] | 20.2 [17.9, 22.6] | 0.727 | 6.5 (4.8 to 8.2) / 94.7 (91.2 to 97.0) |
| EHPI55 | `centered_z` | 0.01 | 26.3 [23.8, 28.9] | 40.2 [37.4, 43.1] | 0.729 | 1.5 (0.35 to 3.5) / 99.0 (97.8 to 99.5) |
| EHPI55 | `centered_z` | 0.05 | 39.3 [36.4, 42.1] | 20.7 [18.4, 23.2] | 0.729 | 6.6 (5.0 to 8.0) / 94.5 (91.7 to 96.7) |
| EHPI55 | `pll` | 0.01 | 35.0 [32.2, 37.8] | 1.6 [0.93, 2.5] | 0.864 | 1.5 (0.61 to 3.9) / 98.8 (96.6 to 99.5) |
| EHPI55 | `pll` | 0.05 | 47.5 [44.6, 50.5] | 0.35 [0.10, 0.89] | 0.864 | 6.5 (5.0 to 8.4) / 89.2 (80.9 to 95.9) |
| EHPI55 | `masked_hamming` | 0.01 | 45.7 [42.8, 48.6] | 0.09 [0.00, 0.48] | 0.875 | 1.5 (0.61 to 3.6) / 98.8 (97.2 to 99.5) |
| EHPI55 | `masked_hamming` | 0.05 | 57.5 [54.6, 60.4] | 0.09 [0.00, 0.48] | 0.875 | 6.7 (4.9 to 8.7) / 87.5 (77.3 to 95.8) |
| EHPI55 | `binned_mahalanobis` | 0.01 | 20.2 [17.9, 22.6] | 53.7 [50.8, 56.6] | 0.718 | 1.5 (0.61 to 3.0) / 98.9 (97.7 to 99.5) |
| EHPI55 | `binned_mahalanobis` | 0.05 | 38.1 [35.3, 41.0] | 25.8 [23.3, 28.4] | 0.718 | 6.2 (4.8 to 7.6) / 92.4 (88.7 to 96.3) |

### phone: SamsungGN20U_to_iPhone12Pro (1149 originals judged)

| fakes | score | target P_miss | P_miss fixed | P_fa fixed | AUC | K = 100: P_miss / P_fa, mean (q10 to q90) |
|---|---|---|---|---|---|---|
| EHPI55 | `hamming` | 0.01 | 0.09 [0.00, 0.48] | 100.0 [99.7, 100.0] | 0.855 | 0.89 (0.17 to 1.9) / 79.8 (72.5 to 86.2) |
| EHPI55 | `hamming` | 0.05 | 0.09 [0.00, 0.48] | 99.2 [98.5, 99.6] | 0.855 | 5.5 (3.0 to 8.5) / 58.2 (50.8 to 68.2) |
| EHPI55 | `centered_z` | 0.01 | 0.09 [0.00, 0.48] | 100.0 [99.7, 100.0] | 0.855 | 0.98 (0.35 to 2.0) / 79.6 (72.3 to 85.5) |
| EHPI55 | `centered_z` | 0.05 | 0.09 [0.00, 0.48] | 99.0 [98.3, 99.5] | 0.855 | 5.5 (3.1 to 8.0) / 60.1 (52.4 to 67.5) |
| EHPI55 | `pll` | 0.01 | 0.09 [0.00, 0.48] | 100.0 [99.7, 100.0] | 0.996 | 0.94 (0.34 to 1.7) / 17.2 (7.4 to 36.0) |
| EHPI55 | `pll` | 0.05 | 0.09 [0.00, 0.48] | 91.3 [89.5, 92.9] | 0.996 | 5.3 (3.4 to 7.5) / 1.6 (0.61 to 3.1) |
| EHPI55 | `masked_hamming` | 0.01 | 0.09 [0.00, 0.48] | 99.7 [99.1, 99.9] | 0.998 | 0.99 (0.35 to 1.9) / 7.2 (1.2 to 10.6) |
| EHPI55 | `masked_hamming` | 0.05 | 0.09 [0.00, 0.48] | 71.9 [69.2, 74.5] | 0.998 | 5.1 (3.5 to 6.8) / 0.36 (0.26 to 0.52) |
| EHPI55 | `binned_mahalanobis` | 0.01 | 6.9 [5.5, 8.5] | 83.9 [81.6, 86.0] | 0.691 | 0.98 (0.17 to 1.7) / 96.2 (93.4 to 99.1) |
| EHPI55 | `binned_mahalanobis` | 0.05 | 37.3 [34.5, 40.2] | 35.6 [32.8, 38.4] | 0.691 | 4.9 (3.4 to 6.9) / 84.2 (80.0 to 87.9) |

## A threshold from the model alone

Realized P_miss (target 5 %) of the threshold the 3x3 model gives the centered score (its Gaussian quantile), with no calibration on originals, over the pairs of each change.

| change | pairs | min | median | max |
|---|---|---|---|---|
| none (same file, other templates) | 25 | 13.8 | 38.8 | 48.7 |
| other pages | 3 | 41.7 | 42.6 | 58.5 |
| other scan | 12 | 36.4 | 39.2 | 53.3 |
| other capture | 60 | 14.5 | 33.2 | 46.3 |
| other print run | 96 | 8.7 | 43.8 | 74.1 |
| other session | 50 | 0.76 | 74.8 | 100.0 |
| other printer | 24 | 6.8 | 35.6 | 92.6 |
| other phone | 18 | 1.3 | 36.9 | 77.3 |
| Scantrust, same session (unique_cdp) | 10 | 6.0 | 7.2 | 13.7 |
| Scantrust, other group of sheets (batch_cdp) | 20 | 0.80 | 7.3 | 21.8 |
| Scantrust, other session | 15 | 0.03 | 55.3 | 71.0 |

## Paired tests announced before the test stage

Exact McNemar test on the fakes of the phones (one image per template), paired Wilcoxon test on the P_fa per template of Scantrust batch. P-values without correction; the last column applies a Bonferroni correction over all of them. Rates are rounded from the stored values: a rate whose second decimal is 5 can round one unit away from Table 1 (17.35: 17.4 here, 17.3 there).

| comparison | test | target P_miss | P_fa first / second | units | p-value | p < 0.05 / 8 |
|---|---|---|---|---|---|---|
| `1_masked_hamming_vs_hamming_iPhone12Pro` | mcnemar_exact | 5.0 | 0.35 / 58.0 | 1149 fakes, 662 / 0 rejected by one score only | 1e-199 | yes |
| `1_masked_hamming_vs_hamming_SamsungGN20U` | mcnemar_exact | 5.0 | 69.4 / 95.5 | 1152 fakes, 301 / 0 rejected by one score only | 4.9e-91 | yes |
| `2_masked_hamming_vs_hamming_batch_otsu+unsharp` | wilcoxon_paired | 5.0 | 97.8 / 61.6 | 40 templates (P_fa per template) | 8.6e-08 | yes |
| `3_binned_mahalanobis_vs_hamming_batch_otsu+unsharp` | wilcoxon_paired | 5.0 | 45.1 / 61.6 | 40 templates (P_fa per template) | 0.031 | no |
| `3_binned_mahalanobis_vs_hamming_batch_deep+unsharp` | wilcoxon_paired | 5.0 | 17.4 / 54.0 | 40 templates (P_fa per template) | 6.2e-06 | yes |
| `4_lrt_vote_vs_hamming_batch_otsu+unsharp` | wilcoxon_paired | 5.0 | 4.5 / 61.6 | 40 templates (P_fa per template) | 9.8e-08 | yes |
| `5_min3_vs_single_SamsungGN20U` | mcnemar_exact | 1.0 | 3.6 / 98.7 | 1150 fakes, 1094 / 0 rejected by one score only | < 1e-300 | yes |
| `6_mask_5x5_vs_mask_3x3_SamsungGN20U` | mcnemar_exact | 5.0 | 55.8 / 69.7 | 1152 fakes, 160 / 0 rejected by one score only | 1.4e-48 | yes |

## Predictions judged on the test templates

| experiment | prediction | rule | holds |
|---|---|---|---|
| announced_tests | vote | batch otsu+unsharp, P_fa at equal P_miss 0.05 (threshold on the test originals): lrt_vote below 0.5 times hamming, and paired Wilcoxon on the P_fa per template with p < 0.05 | True |
| announced_tests | best_of_3 | SamsungGN20U, minimum of 3 captures, target P_miss 0.01: P_fa < 0.1 with a realized P_miss <= 0.04 | True |
| announced_tests | context_mask | P_fa at target P_miss 0.05, 5x5 mask against 3x3 mask on the same positions: lower on SamsungGN20U, not higher on iPhone12Pro, and not lower on batch_cdp (otsu+unsharp, deep+unsharp) | False |
| fake_free_detection | replication | iPhone12Pro, target P_miss 0.05: P_fa of masked_hamming < 0.02 and P_fa of hamming > 0.5 | True |
| fake_free_detection | operating_point | SamsungGN20U, target P_miss 0.01: P_fa > 0.5 for every score | True |
| fake_free_detection | averaging_breaks_mask | batch otsu+unsharp, target P_miss 0.05: P_fa of masked_hamming >= hamming | True |
| supervised_oracle | same_condition | the logistic regression accepts at most as many fakes as the better of hamming and masked_hamming in every cell of the same condition (38 cells; fails in 4) | False |
| supervised_oracle | other_condition | in each case, at least one cell where the logistic regression accepts more fakes than the better of hamming and masked_hamming (other_session: 2 of 3 cells worse, other_printer: 10 of 16 cells worse, other_phone: 1 of 2 cells worse) | True |
| two_pass_prediction | phone | iPhone12Pro: per-pattern correlation of the predicted and observed gaps above 0.5 for every reference (P_obs 0.729, P_b 0.629) | True |
| two_pass_prediction | batch_otsu+unsharp | predicted and observed gaps both positive in every class with lower edge >= 0.5 | True |
| two_pass_prediction | batch_deep+unsharp | predicted and observed gaps both positive in every class with lower edge >= 0.5 | True |

### Cells where the logistic regression accepts more fakes

| judged | trained on | fakes | logistic P_fa | better of the two P_fa |
|---|---|---|---|---|
| mobile iPhone12Pro | trained on iPhone12Pro | EHPI55 | 0.43 | 0.35 |
| batch | otsu+unsharp | otsu | 1.5 | 0.0 |
| batch | deep+unsharp | otsu | 0.80 | 0.0 |
| batch | all | otsu | 0.60 | 0.0 |

## Fig. 3: where a fake gives itself away

Per-pattern correlation of the predicted and observed flip-rate gaps (fakes minus originals), with bootstrap intervals over templates, for the two references of the prediction.

| fakes | gap from the originals of the judged templates (P_obs) | gap from the codebook (P_b) |
|---|---|---|
| iPhone12Pro | 0.73 [0.71, 0.74] | 0.63 [0.62, 0.64] |
| SamsungGN20U | 0.67 [0.63, 0.71] | 0.64 [0.61, 0.66] |
| batch otsu | 0.57 [0.54, 0.61] | 0.81 [0.79, 0.84] |
| batch otsu+unsharp | 0.40 [0.34, 0.44] | 0.74 [0.69, 0.77] |
| batch deep+unsharp | -0.11 [-0.16, -0.04] | 0.12 [0.08, 0.25] |

iPhone12Pro, patterns with P_b in [0.0, 0.01): P_b of the codebook 0.72 %, flip rate of the test originals 0.15 %; gap of fakes minus originals, in percentage points: predicted 1.1 [1.1, 1.2], observed 0.47 [0.40, 0.51].

## Phones: error at the best threshold (oracle, criterion of the thesis)

P_err^min: lowest (P_miss + P_fa) / 2 over all thresholds, chosen on the judged originals and fakes themselves. Not a deployable rate.

| phone | `hamming` | `centered_z` | `pcor` | `pll` | `masked_hamming` | `binned_mahalanobis` |
|---|---|---|---|---|---|---|
| iPhone12Pro | 22.6 | 21.8 | 18.8 | 2.0 | 0.78 | 15.3 |
| SamsungGN20U | 29.4 | 29.8 | 27.3 | 11.2 | 8.3 | 36.3 |

## Phones: three captures of each image

Masked Hamming distance, codebook and test templates of the three-capture run.

| phone | rule | target P_miss | P_fa | realized P_miss |
|---|---|---|---|---|
| iPhone12Pro | three captures, flips counted together (thesis) | 0.01 | 50.1 [47.2, 53.0] | 1.0 [0.54, 1.8] |
| iPhone12Pro | three captures, flips counted together (thesis) | 0.05 | 0.0 [0.0, 0.32] | 4.4 [3.2, 5.7] |
| iPhone12Pro | one capture | 0.01 | 0.96 [0.48, 1.7] | 0.96 [0.48, 1.7] |
| iPhone12Pro | one capture | 0.05 | 0.17 [0.02, 0.63] | 4.8 [3.6, 6.2] |
| iPhone12Pro | best of three (minimum score) | 0.01 | 0.0 [0.0, 0.32] | 2.3 [1.5, 3.3] |
| iPhone12Pro | best of three (minimum score) | 0.05 | 0.0 [0.0, 0.32] | 5.3 [4.1, 6.8] |
| SamsungGN20U | three captures, flips counted together (thesis) | 0.01 | 93.8 [92.3, 95.1] | 1.7 [1.00, 2.6] |
| SamsungGN20U | three captures, flips counted together (thesis) | 0.05 | 57.6 [54.6, 60.4] | 6.6 [5.2, 8.2] |
| SamsungGN20U | one capture | 0.01 | 98.7 [97.9, 99.3] | 0.96 [0.48, 1.7] |
| SamsungGN20U | one capture | 0.05 | 62.0 [59.1, 64.8] | 6.7 [5.3, 8.3] |
| SamsungGN20U | best of three (minimum score) | 0.01 | 3.6 [2.6, 4.8] | 0.96 [0.48, 1.7] |
| SamsungGN20U | best of three (minimum score) | 0.05 | 0.35 [0.10, 0.89] | 6.2 [4.8, 7.7] |

## Seeds of every result file

MISSING means the config has no seed: fine only for a script that draws nothing at random.

| file | experiment | stage | commit | seed |
|---|---|---|---|---|
| announced_tests_7296d483.json | announced_tests | test | d9b576a | MISSING |
| averaging_likelihood_ratio_3f59ea51_test.json | averaging_likelihood_ratio | test | d9b576a | 0 |
| best_of_three_9ab82b5b_test.json | best_of_three | test | d9b576a | 0 |
| cnn_oracle_eb06c1da_test.json | cnn_oracle | test | 67250dc | 0 |
| context_mask_1224833c_test.json | context_mask | test | d9b576a | 0 |
| fake_free_detection_9cf8e64f_test.json | fake_free_detection | test | d9b576a | 0 |
| flip_models_5d790c8a.json | flip_models | - | 46ab114 | 0 |
| noise_sources_46af6de4.json | noise_sources | - | 46ab114 | 0 |
| noise_sources_no_frame_c700a9ec.json | noise_sources_no_frame | - | de32123 | 0 |
| session_change_b31c53db.json | session_change | - | 46ab114 | 0 |
| supervised_oracle_22649601_test.json | supervised_oracle | test | d9b576a | 0 |
| threshold_transfer_0e700071.json | threshold_transfer | - | fede38d | 0 |
| threshold_transfer_fakes_6d73497b_test.json | threshold_transfer_fakes | test | d9b576a | 0 |
| two_pass_prediction_da8d244e_test.json | two_pass_prediction | test | d9b576a | 0 |
