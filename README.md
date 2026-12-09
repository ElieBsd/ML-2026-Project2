**English** | [Français](README.fr.md)

# CS-433 Project 2 - Copy Detection Pattern authentication (ML4Science, SIP lab UNIGE)

EPFL CS-433 Machine Learning, Fall 2026 - Project 2 (ML4Science).

- **Team:** Elie Bussod, Gabin Prunet, Antoine Mandly
- **Host lab:** Stochastic Information Processing (SIP) group, Université de Genève - Prof. Slava Voloshynovskiy, mentor Vitaliy Kinakh
- **Report:** [`report/report.pdf`](report/report.pdf)

## Contents
- [Topic](#topic)
- [Report](#report)
- [Setup](#setup)
- [Data](#data)
  - [Scantrust CDP dataset](#scantrust-cdp-dataset)
  - [SIP Indigo datasets](#sip-indigo-datasets)
  - [Compact Indigo pack](#compact-indigo-pack)
  - [Image manifests](#image-manifests)
  - [Splits and preprocessing](#splits-and-preprocessing)
- [Repository layout](#repository-layout)
- [Experiments](#experiments)
- [Library](#library)
- [Reproduce](#reproduce)
- [Glossary](#glossary)
- [Libraries](#libraries)
- [References](#references)

## Topic
Copy detection patterns (CDP) are small printed random binary codes used against counterfeiting: printing and scanning blur them in a way that a copy cannot reproduce exactly. To check a product, the code is captured, binarized and compared to its secret template. A symbol read with the wrong colour is called a flip.

Joakim Tutt's PhD thesis (UNIGE, 2025) models this with the **binary pattern-based channel (BPC)**: the probability that a symbol flips depends only on its 3x3 neighbourhood in the template (a table of 512 values, the codebook, learned on originals), and symbols flip independently. Its main result: counting flips only on the symbols that rarely flip (the reliability mask) detects fakes that plain error counting misses.

**Question: do the guarantees of the BPC model hold on real data?** We study three things, on two datasets.

1. **What the 3x3 model misses.** With repeated prints of the same template, we measure how much of the noise predicted by the model is in fact reproducible from print to print, and how much comes from printing or from the capture. We then learn flip-probability models with a larger context (a 5x5 table with back-off, logistic regression, gradient-boosted trees) and compare them to the 3x3 table by held-out log-likelihood. Originals only.
2. **How far a threshold holds.** A threshold is set on originals only (conformal calibration). We measure how many originals it rejects when the scan, the print run, the printing session, the printer or the phone changes, and how many originals of the new condition are needed to recalibrate.
3. **Which test against which attacker.** We re-evaluate the scores of the thesis at fixed operating points, with confidence intervals. We test a simple mechanism: a fake is the attacker's estimate of the template, printed a second time, so its error profile can be predicted from the codebook of originals. Supervised classifiers that see fakes are reported as oracle references.

Two datasets with two roles:
- the **SIP Indigo datasets** (the data of the thesis) for measurement: repeated prints and scans, three sessions, two printers, two phones, 1440 templates;
- the **Scantrust CDP dataset** as an independent dataset, and the only one with an averaging attack (the attacker combines 50 prints of the same code).

Rules we follow:
- nothing is chosen on test data: thresholds, hyperparameters and model choices come from calibration, validation or development subsets;
- all images of a template stay in the same block, and a codebook never scores a template it was fitted on;
- the defender has no fakes: thresholds use originals only, and methods trained with fakes are labelled oracle;
- every false acceptance rate is reported with the realized miss rate and a 95 % confidence interval;
- fakes of the test subsets are opened once, after the methods are frozen.

## Report
The report is [`report/report.pdf`](report/report.pdf) (IEEE format), written in [`report/report.tex`](report/report.tex). Its figures (`report/figures/`), Table 1 (`report/table1.tex`) and every number it quotes (`report/numbers.md`) are generated from the result files by the scripts of `experiments/` (see [Reproduce](#reproduce)).

## Setup
Python 3.11. Clone with the full history, then install:
<!--
Why the full history: not a ZIP, not `--depth 1`: the test-stage scripts check that the `freeze_commit` of their config is a commit of the repository.
-->
```bash
git clone https://github.com/ElieBsd/ML-2026-Project2
cd ML-2026-Project2
uv venv --python 3.11 .venv      # or: python3.11 -m venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"  # or: pip install -e ".[dev]"
pytest
```
Tested on macOS (Apple M2), CPU only. `pytest` runs 532 tests in about 3 minutes on the Apple M2, about 10 minutes on a 2-core machine; it needs no data, but a git clone (a few tests read the current commit).
<!--
Tested on macOS (Apple M2) and on Linux x86_64, CPU only. On Linux, the default `torch` wheel pulls about 3 GB of CUDA libraries that this project never uses; to skip them, install with `uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu` (it resolves to `torch==2.15.0+cpu`; the tests pass with it on Linux x86_64).
-->

## Data
Both datasets are licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) (non-commercial, no derivatives). They may not be redistributed and are **not included in this repository**. Everything goes under `dataset/`, which is listed in `.gitignore` together with `*.zip`.

One script downloads everything. No account, no token, standard library only:

```bash
python scripts/download_data.py --list      # what each group contains
python scripts/download_data.py scantrust   # one or several groups
python scripts/download_data.py all         # everything, about 44 GB
```

Downloads resume where they stopped, and files already present are skipped.

| Group | Source | Content | Size |
|---|---|---|---|
| `scantrust` | Kaggle | Scantrust CDP dataset: 5000 templates printed once with four kinds of fakes (`unique_cdp`), 50 templates printed 50 times with fakes (`batch_cdp`) | 0.5 GB |
| `mobile` | Yareta | 2023 Indigo 1x1 mobile: 1440 templates, originals and fakes, iPhone 12 Pro and Samsung Galaxy Note 20 Ultra, 6 captures each (the dataset of the thesis) | 9.4 GB |
| `scanner` | Yareta | 2021 Indigo 1x1 base at 2400 dpi: 720 templates, originals from two printers (HPI55, HPI76), four kinds of fakes, estimated templates | 4.6 GB |
| `variability` | Yareta | 2022 Indigo 1x1 variability, InvercoteG paper: the same templates printed again (10 print runs on HPI55, 3 on HPI76) and the other print sessions of both printers | 29.3 GB |

With the `scantrust` group alone, only the experiments marked **S** in [Experiments](#experiments) run. The others need the three Indigo groups.

### Scantrust CDP dataset
https://www.kaggle.com/datasets/scantrust/copy-detection-pattern-dataset

The script downloads the public zip and unpacks it into `dataset/unique_cdp/` and `dataset/batch_cdp/` (28550 PNG files).

Citation: E. Khermaza, I. Tkachenko, J. Picard, "Can Copy Detection Patterns be copied? Evaluating the performance of attacks and highlighting the role of the detector", IEEE WIFS 2021.

By hand, if the script fails: sign in to Kaggle, click **Download** > **Download dataset as zip**, move `archive.zip` to the root of this repository and unzip it there.

### SIP Indigo datasets
https://yareta.unige.ch/archives/2eab9a72-dd60-4a5f-ba95-0144cc2983aa (doi:[10.26037/yareta:hof52wzycncgvkkhm4nd7ta3ma](https://doi.org/10.26037/yareta:hof52wzycncgvkkhm4nd7ta3ma), R. Chaban and S. Voloshynovskiy, University of Geneva, 2023).

The SIP group publishes all its CDP data as one public 123 GB archive, and we only need part of it. The script reads the index of the remote zip with HTTP range requests and fetches the selected files into `dataset/sip_yareta/`. Each file is checked against its CRC. The files stay zipped and are read directly from the zips.

By hand, if the range requests ever stop working: download the archive from the page above and unzip the same folders into `dataset/sip_yareta/`.

### Compact Indigo pack
The experiments only use binarized images, so the Indigo zips are turned once into a compact pack of about 0.5 GB:

```bash
python scripts/make_compact.py              # reads dataset/sip_yareta/, writes dataset/indigo_compact/
```

One `.npz` file per print run and scan run, per phone and capture run, and per set of templates. Each holds the binarized 228x228 images (Otsu per image, then a 3x3 majority vote for scans), the `pcor` score, the mean grey level and the Otsu threshold. By default `pcor` is left as NaN for the fakes of the test templates, so that no score is computed on them before the methods are frozen. The pack falls under the same license as the data: it is not versioned and not redistributed.
<!--
`--test-pcor` fills it in (`python scripts/make_compact.py --test-pcor --overwrite --only "*fake*"` on a pack already built). The methods were frozen on 2026-11-24 and the test stage was run on 2026-11-25: use `--test-pcor` to reproduce the test stage. `cdpbpc.io.load_compact` reads a file; with `stage="dev"` it only returns the fakes of the development templates (1 to 288).
-->

### Image manifests
```bash
python scripts/make_manifest.py             # writes dataset/manifest.csv and dataset/manifest_indigo.csv
```

One row per image: template, original or fake, attack, session, print run, scan or capture run, and so on. Experiments select images by filtering these tables (`cdpbpc.io.read_manifest`). The first run of an experiment also writes, under `dataset/cache/`, the per-pattern counts of each data file (about 75 MB); each cached file is checked against the hash of its data file and rebuilt if it changed.

### Splits and preprocessing
Details and constants: `src/cdpbpc/io.py` (reading, binarization, development cut) and `src/cdpbpc/splits.py` (blocks).
- **Binarization.** Indigo: Otsu threshold per image, then a 3x3 majority vote for scans; phone captures are only thresholded. Scantrust: each 208x208 scan is thresholded with a global Otsu threshold, then each 52x52 symbol takes the majority of its 4x4 pixels. Symbols on the border of the template are left out of the counts.
- **Development and test.** The only fakes read before the methods froze are those of the development templates: Indigo 1-288 (the first two pages of 144), unique_cdp 3551-4000, and batch_cdp group 0 (its first 10 templates). Test fakes: Indigo 289-1440 (phones) and 289-720 (scanner), unique_cdp 4001-5000, batch_cdp groups 1-4. Originals may be read at any stage.
- **Blocks** (all images of a template in one block; see [Glossary](#glossary)). Indigo, test stage: E = 50 and M = 150 originals drawn among templates 1-288; the test range is cut in two halves, and the threshold of each half is set on the originals of the other half (cross-conformal). unique_cdp: E = 50, M = 500, S = 1000 and 1000 test originals drawn among templates 1-3500, 20 draws; fakes are judged on templates 4001-5000. batch_cdp: 5 groups of 10 templates; test group g takes its codebook from group 0 (one print per template and per sheet, 50 images), M from the next group and S from the two others.
- **Supervised oracles.** The regularization C of the logistic regression is chosen by 5-fold cross-validation grouped by template; the CNN variant was chosen on the development templates.

## Repository layout
```
configs/            one YAML config per experiment, named like its script
experiments/        one script per experiment, writes results/ and figures; scripts that draw figures and tables
src/cdpbpc/         library (see "Library" below)
scripts/            data download, compact data pack, data manifests, reproduction
tests/              pytest
published_results/  the result files behind every number, figure and table of the report
results/            output of the runs (not versioned)
dataset/            Scantrust and SIP data (not versioned)
report/             LaTeX report, generated figures, Table 1 and report/numbers.md
references/         project description and thesis
```

Names follow one rule: the config `configs/<name>.yaml`, the script `experiments/<name>.py`, the result file `results/<name>_<hash>.json` and the field `"experiment"` inside it share the same name. The hash is the first 8 characters of the SHA-1 of the config text, so a result file always says which config wrote it. A result on test fakes ends in `_test.json`.

## Experiments
Data: **S** = Scantrust (0.5 GB); **S+M+Sc** = Scantrust, Indigo mobile and scanner (about 14.5 GB); **all** = with the Indigo variability data too (about 44 GB). Time: duration of the run, on a MacBook with an Apple M2 chip (8 cores, 8 GB of memory), CPU only; several times longer on a small machine. Names of scores, blocks and attacks: see [Glossary](#glossary).

| Script and config | In the report | Question | Published file | Data | Time |
|---|---|---|---|---|---|
| `sanity_checks` | Data | Do the facts we rely on hold on the data (template identity, duplicates, flip rates, page structure)? | - | all | - |
| `noise_sources` | What the 3x3 model misses, Fig. 1a | How much of the flip noise is reproducible from print to print, and where does it come from? | `noise_sources_46af6de4.json` | all | 36 min |
| `noise_sources_no_frame` | same section, one value | Does the image effect on Scantrust come from the black frame of the templates? | `noise_sources_no_frame_c700a9ec.json` | S | 4 min |
| `flip_models` | same section, Fig. 1b | Does a larger context (5x5 table, logistic regression, boosted trees) predict flips better than the 3x3 table on held-out templates? | `flip_models_5d790c8a.json` | all | 21 min |
| `threshold_transfer` | A threshold holds only for the capture it was set on, Fig. 2 | Does a threshold set on originals still hold when the scan, print run, session, printer or phone changes, and how many originals redo it? | `threshold_transfer_0e700071.json` | all | 1 min |
| `threshold_transfer_fakes` | same section | Same transfers, with the fakes, in the only session that has them. | `threshold_transfer_fakes_6d73497b_test.json` | all | < 1 min |
| `session_change` | same section | Are originals of another session taken for fakes (with a logistic regression trained on development fakes as oracle reference)? | `session_change_b31c53db.json` | all | < 1 min |
| `fake_free_detection` | Which test against which attacker, Table 1 | How do the scores of the thesis do at fixed operating points, with a threshold set on originals only? | `fake_free_detection_9cf8e64f_test.json` | S+M+Sc | < 1 min |
| `two_pass_prediction` | same section, Fig. 3 | Can the error profile of a fake be predicted without any fake, as a template estimated by the attacker and printed a second time? | `two_pass_prediction_da8d244e_test.json` | S+M+Sc | < 1 min |
| `supervised_oracle` | same section, Table 1 (oracle) | How well does a classifier trained on real fakes do (logistic regression, reference only)? | `supervised_oracle_22649601_test.json` | S+M+Sc | < 1 min |
| `cnn_oracle` | same section, Table 1 (oracle) | Does a small CNN trained on real fakes do better (reference only)? | `cnn_oracle_eb06c1da_test.json` | S+M+Sc | about 10 h |
| `averaging_likelihood_ratio` | Table 1 (likelihood ratio, averaging attacker) | Does a likelihood-ratio test built without fakes catch the attacker who averages 50 prints? | `averaging_likelihood_ratio_3f59ea51_test.json` | S | 1 min |
| `best_of_three` | Table 1 (best of three captures) | Does keeping the best of three phone captures lower the false acceptances? | `best_of_three_9ab82b5b_test.json` | S+M+Sc | < 1 min |
| `context_mask` | Table 1 (mask, 5x5 context) | Does a reliability mask from a 5x5 context beat the 3x3 mask on the same positions? | `context_mask_1224833c_test.json` | S+M+Sc | 2 min |
| `announced_tests` | Which test against which attacker (paired tests) | The six paired tests and three predictions written down before the test stage. | `announced_tests_7296d483.json` | none | seconds |
| `mu_ablation` | - | How much do the results of the masked Hamming distance move with its threshold mu (development data only, nothing chosen from it)? | - | S+M+Sc | - |
| `fig1`, `fig2`, `fig3`, `table1`, `report_numbers` | Figures 1-3, Table 1, `report/numbers.md` | Draw the figures and tables from the result files. | - | none | seconds |

Run one experiment from the root of the repository:
```bash
python -m experiments.noise_sources --config configs/noise_sources.yaml
```
Scripts that read fakes also take `--stage dev` (development fakes only, safe to run at any time) or `--stage test` (runs once, see [Reproduce](#reproduce)). The comments of a config are frozen with its results: the name of the result file is the hash of the config text, so a config is never edited after its run. This table says which figure or table each config feeds.

## Library
| Module | Content |
|---|---|
| `cdpbpc.binarize` | Binarization of a captured image into an estimated binary template |
| `cdpbpc.patterns` | Vectorized 3x3 pattern index |
| `cdpbpc.codebook` | Codebook P_b(omega) of the BPC model: flip probability of each of the 512 patterns |
| `cdpbpc.counts` | Per-image counts of errors and occurrences of each pattern, the input of every codebook-based score |
| `cdpbpc.context` | Flip-probability models with a context larger than 3x3 |
| `cdpbpc.scores` | Authentication scores, oriented so that large = suspect |
| `cdpbpc.calibrate` | Thresholds set on originals only (conformal, recalibration) |
| `cdpbpc.metrics` | Error rates, confidence intervals and paired tests |
| `cdpbpc.splits` | Blocks of templates |
| `cdpbpc.diagnostics` | Diagnostics of the BPC model on originals |
| `cdpbpc.simulate` | Draws under the BPC model on given templates (null reference of the diagnostics) |
| `cdpbpc.two_pass` | Flip profile of a fake predicted without any fake |
| `cdpbpc.io` | Reading the SIP Indigo images, the compact pack and the image manifests |
| `cdpbpc.plotting` | Common colours and style of the report figures |
| `cdpbpc.baselines.supervised` | Supervised detectors trained on real fakes (oracle references only) |
| `cdpbpc.baselines.cnn` | Small convolutional network trained on real fakes (oracle reference only) |

## Reproduce
Both ways start from the clone with its environment installed (see [Setup](#setup)), commands run from the root of the repository.

**Without data: figures, Table 1 and the numbers of the report.** The published result files are enough:
```bash
bash scripts/reproduce.sh --without-data
```
It copies `published_results/*.json` into `results/` (it stops if a file of the same name there is different), redraws the three figures (and the two panels of Fig. 1 as files of their own), `report/table1.tex` and `report/numbers.md`, and checks with git that `report/table1.tex` and `report/numbers.md` are the versioned files, byte for byte. A few seconds. The figures are redrawn from the same numbers, with a fixed creation date<!-- (`SOURCE_DATE_EPOCH=0`) -->; their PDF bytes are the versioned ones on macOS (Apple M2), not on Linux, where the text layout moves by a few pixels. The script says so and does not fail on it; `git checkout -- report/figures` puts the versioned figures back.

**With data: every result file.** First download the data (about 44 GB, see [Data](#data)):
```bash
python scripts/download_data.py all
```
Then run everything:
```bash
bash scripts/reproduce.sh               # about 1 h 10 min on an Apple M2 laptop
bash scripts/reproduce.sh --with-cnn    # with the CNN oracle, about 10 h more
```
What the script does, in order, stopping at the first error:
1. builds the compact Indigo pack with the `pcor` of the test fakes (`scripts/make_compact.py --test-pcor`, a few minutes; files already built are kept, and a file of fakes built without the test `pcor` stops the script) and the image manifests (`scripts/make_manifest.py`);
2. runs the experiments on originals: `noise_sources`, `noise_sources_no_frame`, `flip_models`, `threshold_transfer`, and `session_change` (originals, and development fakes for its oracle reference);
3. runs the test stage, each with `--stage test`: `fake_free_detection`, `two_pass_prediction`, `supervised_oracle`, `averaging_likelihood_ratio`, `best_of_three`, `context_mask`, `threshold_transfer_fakes` (and `cnn_oracle` with `--with-cnn`);
4. runs `announced_tests`, which reads the test results;
5. compares each result file with its copy in `published_results/` (`scripts/compare_results.py`);
6. redraws the figures, Table 1 and `report/numbers.md` from the new result files (without `--with-cnn`, the CNN rows of Table 1 come from the published CNN result).

What to expect: every result file is the same as its published copy, except the fields `git` (commit of the run) and `seconds` (its duration), which only trace the run. A few published files record the file names of the run they read (`sources` of `announced_tests`, the logistic reference of `cnn_oracle`): the script leaves those out of the comparison. On another machine, the last digits of a few values may differ; the comparison accepts these and lists any larger difference.

Notes:
- The test stage was run once, after the methods were frozen on 2026-11-24 (commit `7ea1d7b`): on 2026-11-25, and on 2026-12-05 for the CNN. A `--stage test` run refuses to start if its `_test.json` already exists: start from an empty `results/`.
- Seeds are fixed in each config.

<!--
Full notes (freeze, predictions, renaming of 2026-12-08, files edited after the test, CNN), visible in the source of this file:

- The test stage was run once, after the methods were frozen (`freeze_commit` in each config): frozen on 2026-11-24 (commit `7ea1d7b`), run on 2026-11-25, and on 2026-12-05 for the CNN, at the commit given in the `git` field of each `_test.json`. A `--stage test` run refuses to start if its `_test.json` already exists: start from an empty `results/`.
- The scripts only check that `freeze_commit` is a commit of the repository. What changed between the freeze and the test run can be read with `git diff 7ea1d7b d9b576a`: configs only, namely the `freeze_commit` field of seven configs and the `union` field of `averaging_likelihood_ratio`, set from its rule on development data.
- The predictions of each config are judged as written. Those of `announced_tests` were committed in `7ea1d7b` (2026-11-24), before the test stage (`d9b576a`, 2026-11-25). Several configs say "written down on 2026-11-10": the document they refer to is not in this repository. What git shows: the predictions and decision rules of the other configs first appear with their script, from 2026-11-20 to 2026-11-24, before the freeze; the prediction of `session_change` appears on 2026-11-29, after the transfer results: read it as a check, not as a prediction.
- The experiments were renamed on 2026-12-08 (commit `3e5daac`), and the published result files with them, their `experiment` field rewritten; no number changed (in that commit, the diff of `report/table1.tex` and `report/numbers.md` changes file names and adds the rows of the frame-free check, but no existing value). At the commit of the `git` field of a result file, its script carries its former name. Two config texts changed in the renaming (`threshold_transfer_fakes`, `cnn_oracle`), so the hash in these two file names is that of the current config, not of the run.
- After the test stage, five files that were frozen with the methods were edited once more, in ways that cannot move a number. `src/cdpbpc/splits.py`: the docstring of `batch_fold` said that block E was not listed in `"blocks"`, and the code lists it; only the docstring changed. `scripts/download_data.py`: the script now refuses to run without a group (it used to download all 44 GB) and its last message gives the `make_compact.py --test-pcor` command that the test stage needs; it takes no part in any computation. `tests/test_calibrate.py`, `tests/test_scores.py`, `tests/test_two_pass_prediction.py`: two tests and one variable were renamed, because their names pointed to documents that are not in this repository; what they assert did not change. Checked after the edit: the 529 tests pass; `bash scripts/reproduce.sh --without-data` gives the versioned Table 1 and `report/numbers.md`; `threshold_transfer` and `session_change` give their published result files, and the development stage of `fake_free_detection`, `two_pass_prediction`, `supervised_oracle`, `averaging_likelihood_ratio`, `best_of_three`, `threshold_transfer_fakes` and `context_mask` gives the same result files as before the edit. `git diff 7ea1d7b HEAD -- src/cdpbpc/splits.py scripts/download_data.py` shows exactly these changes.
- The CNN is not in the quick path. Its test stage trains 48 networks from scratch (the chosen variant, 3 seeds, every training set), about 10 h on the CPU of an Apple M2 laptop (4 threads). Its development stage, which chose the variant written in `configs/cnn_oracle.yaml`, trained networks for about 21 h and is not needed to reproduce the test. Before it reloads a saved network, `cnn_oracle` checks the hash of its own code and of `cdpbpc.baselines.cnn`. The 48 networks are not published: `cnn_oracle.py` changed with the renaming of 2026-12-08, so the saved files no longer pass that check, and they only serve an oracle reference. The `seconds` field of its result file (11339) only counts the last resumed part of the run.
- Result files of the development stage are not published. Two choices were read there: the CNN variant (`chosen` in `configs/cnn_oracle.yaml`, about 21 h to redo) and the decision of the rule written in `context_mask`; both can be redone with `--stage dev`.
- The library is unit-tested; the two longest experiment scripts, `noise_sources` and `flip_models`, are covered through the library functions they call and by the comparison with `published_results/`.
- Seeds are fixed in each config and derived from names of conditions, never from file names: renaming a script does not change any number.
-->

## Glossary
- **Flip**: a symbol read with the wrong colour. **Pattern**: the 3x3 neighbourhood of a symbol in the template (512 patterns). **Codebook** P_b: the flip probability of each pattern, learned on originals (block E). **Reliable pattern**: P_b <= mu = 0.01.
- **Session**: one printing session of a printer (sessions were printed at different times). **Print run**: one print of the whole set of templates within a session. **Scan run**, **capture run**: one pass of the same prints through the scanner or a phone.
- **Blocks** of templates (`cdpbpc.splits`): **E** learns the codebook, **M** the mean and covariance of the binned Mahalanobis score, **S** sets the threshold (originals only), **V** is the development block (the only fakes read before the methods froze), **T** the test block. `T_a`, `T_b`: the two halves of the Indigo test range, each judged with the threshold set on the other. `T_orig`: test originals of unique_cdp. `V_U`, `T_U`: development and test templates of unique_cdp (3551-4000, 4001-5000). Sessions `U` and `B`: unique_cdp and batch_cdp.
- **Indigo fakes**: `EHPI55` (`EHPI76`) fakes are made from the attacker's estimate of a template, read from an original printed on HPI55 (HPI76). `base_fake_HPI76_EHPI55`, or `f76/55`, is that estimate reprinted on HPI76: printer of the fake first, printer of the estimated original second.
- **Scantrust attacks**, as we read Khermaza et al. (2021): the attacker estimates the binary template from the scan of an original, then prints the estimate. `otsu`: global Otsu threshold; `otsu+unsharp`: unsharp masking, then Otsu; `deep`: a bottleneck neural network; `deep+unsharp`: unsharp masking, then the network. In batch_cdp the attack is combined with averaging: each of the 50 prints of a template is scanned and binarized, then each symbol takes the majority vote. In batch_cdp the folder `deep` holds the same scans as `otsu` and is not used.
- **Scores** (oriented so that large means suspect): `hamming` (share of symbols read wrong), `centered_z` (flips minus their expectation under the codebook, over its standard deviation), `pcor` (minus the Pearson correlation between the template and the grey image), `pll` (minus the log-likelihood of the read under the codebook), `masked_hamming` (Hamming distance on reliable patterns only), `binned_mahalanobis` (two-sided test on four classes of P_b), `lrt_vote` (likelihood ratio against the averaging attacker). Three phone captures: `min3` (smallest score of the three), `pooled` (flips of the three captures counted together, the rule of the thesis), `single` (first capture only).
- **Oracle**: a method trained with fakes; a reference, not a test a defender without fakes could deploy.
- **H1a-H1e** (keys of `noise_sources` and `flip_models`): five predictions on originals. H1a: ρ between prints above 0.15 (lower bound of its interval above 0.10). H1b: a 5x5 context gains at least 5 % of log-loss and cuts ρ by a third. H1c: the share of the noise specific to one print exceeds 0.10. H1d: the image effect is above 3 times the binomial noise on Indigo, 1.1 times on Scantrust. H1e: the spread of the position map on reliable patterns stays below 1 point.
- `deff`: design effect, how many times the variance of a rate over the 50 fakes of a batch_cdp template exceeds that of 50 independent images.

## Libraries
Versions are pinned in `pyproject.toml`.

| Library | Version | Used for |
|---|---|---|
| NumPy | 2.4.6 | arrays, pattern counts, every score |
| SciPy | 1.17.1 | statistical tests (exact binomial, Wilcoxon), Clopper-Pearson intervals |
| scikit-learn | 1.9.1 | logistic regression and gradient-boosted trees (`HistGradientBoostingClassifier`) |
| scikit-image | 0.26.0 | Otsu threshold |
| pandas | 3.1.1 | image manifests |
| Matplotlib | 3.11.2 | figures |
| PyTorch | 2.15.0 | the small CNN oracle |
| Pillow | 13.0.0 | reading the PNG and TIFF images |
| PyYAML | 6.0.3 | configs |
| pytest, Ruff | 9.2.0, 0.17.4 | tests, lint and format |

## References
The full list of works cited is in the References section of the report ([`report/report.pdf`](report/report.pdf)). Below, the documents shipped in `references/` and the paper that describes the Indigo dataset.

- `references/project2_description.pdf` - official CS-433 Project 2 description (Fall 2026).
- `references/Tutt_2025_PhD_thesis_CDP.pdf` - J. Tutt, *Un modèle mathématique d'impression et d'imagerie pour l'authentification des codes de détection de copie*, PhD thesis, Université de Genève, 2025. doi:[10.13097/archive-ouverte/unige:192628](https://doi.org/10.13097/archive-ouverte/unige:192628). Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); redistributed unmodified.
- R. Chaban et al., "Printing variability of copy detection patterns", IEEE WIFS 2022 - describes the Indigo variability dataset.
