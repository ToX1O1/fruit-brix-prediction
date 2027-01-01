# Predicting Fruit Brix from Multispectral Readings

This project is about predicting the Brix value of guava, mango and apple from their multispectral readings. The first stage covered understanding the dataset, preparing the readings and checking the data quality. The second stage added grouped nested cross-validation of baseline and regression models, and diagnostic plots of where the models fail. The third stage removed files that are not normal fruit scans, added band ratios as features, and extended the comparison to 11 classic models and their average. I then built a separate model for apples in the same way, and tested how far one combined model can replace the separate ones, including on a fruit it has never seen. The best guava and mango models are a blend that uses all scanned sides of a fruit (see Two-side blend results).

## Dataset

The supplied guava and mango dataset has 442 subsample files with 213 different fruit IDs, which belong to 154 physical fruits (see Initial findings). Each file is one measured side of a fruit and usually contains 30 readings across 18 spectral channels. I average the readings in each file, so the analysis table has one row per subsample.

The variety counts below use the labels from the dataset filenames. I am keeping these original labels in the analysis table and using a separate cleaned label for analysis.

| Fruit type | Variety label | Fruit IDs | Subsamples |
|---|---|---:|---:|
| Guava | Red guava | 67 | 136 |
| Guava | White guava | 85 | 170 |
| Guava | Thai guava | 4 | 11 |
| Guava | White | 3 | 7 |
| Guava | Indian | 1 | 2 |
| Mango | Neelam | 27 | 54 |
| Mango | Totapuri | 26 | 62 |
| **Total** | | **213** | **442** |

`White` and `White guava` are treated as the same variety during analysis. The Thailand labels are grouped as `Thai guava`, and `Totapuri-3` is grouped as `Totapuri`. The original labels are still kept in the table.

The 18 channels cover wavelengths from 410 nm to 940 nm. Their order is not alphabetical, so the scripts use the order given in the project brief.

The apples come from a separate workbook, `apple_to_Class.xlsx`, with 1,750 single readings of the same 18 channels plus Brix and variety. Consecutive readings with the same Brix and variety are one scan, which gives 94 scans: 55 Red Delicious, 18 Gala, 12 Royal Gala and 9 Fiji. The workbook has no fruit IDs, devices, dates or white reference scans.

## What I have done so far

- Went through the project brief and explored all the sample and reference files.
- Created an analysis table with one row per subsample.
- Averaged the 18 spectral channels within each CSV and kept the Brix value at the subsample level.
- Matched each sample to the latest preceding white and dark reference scan with the same device and channel IDs.
- Added raw mean intensity, white-reference optical density, and dark-corrected optical density features.
- Kept the source filename, original and cleaned variety labels, fruit ID, device information, reference filenames, and reference time gaps.
- Checked the Brix values, repeated readings, missing values, reference coverage, and differences between the sides of the same fruit.
- Added a few plots to help explore Brix values and the raw and referenced spectra.
- Compared baselines, seven tuned models and TabPFN v2 with grouped nested cross-validation.
- Found 35 guava files that are not normal fruit scans and left them out.
- Added band ratios, four more classic models and the average of all tuned models, and compared them with the first results on the same files.
- Built and tested a model for apples only, with the same models and nested cross-validation.
- Built one combined model for guava and mango that needs only the spectrum, and compared it with the separate models.
- Tested the combined model on apples, which it had never seen, and ran three checks to find out why it fails there.
- Compared TabPFN v2 with the average of tuned models for the separate and the combined models, and switched the combined model to TabPFN.
- Built a blend for guava and mango that uses all scanned sides of a fruit, and checked that its gain comes from the extra sides.

## Initial findings

A few things stood out during the first checks:

- 441 files have 30 readings; one file has 10.
- There are no missing values in the raw spectral readings, and the Brix value is constant within each CSV.
- Two Indian-guava subsamples do not have a preceding matching white reference scan.
- 287 of the 440 matched samples use a white reference that is more than 24 hours old. The latest reference scans are dated 9 September, while some sample readings continue until 28 September.
- There are 1,366 negative white-reference optical-density values. I have kept them as they are, since the project brief says they should be investigated rather than clipped.
- Dark correction cannot be calculated for 665 sample-channel combinations because the positivity condition is not met.
- There are 661 repeated spectral rows across 46 files. Most of these are from 29 Guava files recorded on 25 September. In 23 files, at least 10 channels are constant across all readings.
- 206 fruits have different Brix values between their subsamples. The largest difference is 9.51 °Brix.
- Some numeric fruit IDs appear in both the Guava and Mango folders, so I use fruit type together with fruit ID to identify a physical fruit.
- Guava IDs 101–159 were recorded on device 2 a few minutes after IDs 1–59 on device 1, and 119 of the 120 matching sides have exactly the same Brix value. They are the same physical fruits scanned on both devices, so the dataset holds 154 physical fruits (101 guava, 53 mango), not 213. The analysis table keeps the original ID and adds `physical_fruit_id`, which maps IDs 101–159 to 1–59.
- 35 guava files are not normal fruit scans:
  - 26 files from device 2 (25 September) are about 40 times weaker than normal and read at or below the dark scan in every channel. They include the 23 files with constant channels. They still have the shape of a fruit spectrum, which suggests a changed device setting.
  - 9 files from device 1 (10 September) look like the white tile instead of a fruit.
- These files explain most of the poor agreement between the devices. Over the 120 guava sides scanned on both devices, the correlation of white-reference optical density is at most 0.31 in any channel. Over the 86 pairs of normal scans it is 0.53–0.88 from 410 to 860 nm, and lower at 900 and 940 nm.

These are data observations, not model results.

## Running the scripts

First, extract the supplied dataset into `data/raw/`. The folders should look like this:

```text
data/raw/organized_fruit_csvs/
├── Guava/
├── Mango/
├── reference/
└── apple_to_Class.xlsx
```

Then install the packages and run the scripts from the project folder:

```bash
pip install -r requirements.txt
python prepare_data.py
python analyze_data.py
python train_models.py
python plot_diagnostics.py
```

`prepare_data.py` creates `data/processed/analysis_table.csv`.

`analyze_data.py` creates an audit summary, a variety summary, a repeated-reading summary, and plots under `reports/`.

`train_models.py` runs the cross-validation described below. It writes these files under `reports/`:

- `model_predictions.csv`: every held-out prediction, with repeat, fold, fruit IDs and provenance.
- `model_tuning.csv`: the settings chosen by the inner folds for each outer fold.
- `model_metrics_by_repeat.csv`: the metrics for each repeat and group.
- `model_summary.csv`: the metrics averaged over repeats.

To include TabPFN, install it and pass `--tabpfn`:

```bash
pip install tabpfn
python train_models.py --tabpfn
```

The script uses TabPFN v2, whose weights download from Hugging Face without an account on first use. Newer TabPFN versions need a Prior Labs account, licence acceptance and an API key in the `TABPFN_TOKEN` environment variable.

Without other options, `train_models.py` reproduces the first model results. These options extend it:

- `--features`: one or more of `raw`, `white_od` and `band_ratio` (default: `raw white_od`).
- `--more-models`: adds elastic net, k-nearest neighbours, extra trees, AdaBoost and the average of all tuned models.
- `--normal-scans-only`: leaves out the 35 guava files that are not normal fruit scans.
- `--output-dir`: where to write the files (default: `reports/`).

The extended results below come from these commands. They need the first run (`python train_models.py --tabpfn`) to be finished already, because `compare_runs.py` compares the two runs:

```bash
python train_models.py --features white_od band_ratio --more-models --normal-scans-only --output-dir reports/extended
python compare_runs.py
```

`compare_runs.py` scores both runs on the same files. It writes `reports/extended/comparison.csv` and `reports/figures/model_comparison.png`.

`plot_diagnostics.py` reads the predictions in `reports/` and draws the failure-mode figures in `reports/figures/`. It also writes `reports/residuals_by_group.csv`, which holds the numbers behind the residual-by-group figure.

`apple_model.py` is the apple model. It reads the workbook directly and does not need the other scripts to be run first:

```bash
python apple_model.py evaluate
python apple_model.py train
python apple_model.py predict READINGS.csv
```

`evaluate` runs the cross-validation and `train` fits the final model on all apple scans. Both write to `reports/extended/apple/`. `predict` needs a CSV with one row per scan, the 18 channels (as letters or wavelengths in nm) and a `variety` column with one of the four apple varieties.

`universal_model.py` holds the combined model and the saved versions of the separate guava and mango models. The combined model is TabPFN v2 and needs `pip install tabpfn`. Its earlier version, the average of tuned models, is kept as `combined-average` and runs without TabPFN. `evaluate` tests that earlier version, and needs the extended run above to be finished, because it compares the two:

```bash
python universal_model.py evaluate
python universal_model.py train
python universal_model.py predict SCANS --white WHITE
python universal_model.py predict SCANS --white WHITE --model guava --variety "Red guava"
python apple_test.py
python apple_checks.py
```

- `train` fits both combined models and the guava and mango models on all normal scans and saves them. `--models` picks some of them, for example `--models combined-average guava mango` without TabPFN.
- `predict` takes one scan CSV or a folder of them, in the format of the dataset. `--white` is one white scan, or a folder of white scans to match by device and time. It uses the combined model unless `--model` is `combined-average`, `guava` or `mango`. The last two also need the variety, from `--variety` or from the dataset's file names. The output marks scans that look unlike the training fruits.
- `apple_test.py` runs the saved `combined-average` model on the apple workbook, and `apple_checks.py` runs the three checks described under Combined model results.

All of them write to `reports/extended/universal/`.

`tabpfn_test.py` compares TabPFN v2 with the average of tuned models for the separate and the combined models. It needs `pip install tabpfn`, the saved results of the extended run, and the `evaluate` results of `apple_model.py` and `universal_model.py` together with the output of `apple_test.py`:

```bash
python tabpfn_test.py run
python tabpfn_test.py summary
```

`run` writes one file per part and repeat to `reports/extended/tabpfn/`. The parts can be run separately with `--parts` and `--only-repeats`.

`two_side_blend.py` is the two-side blend for guava and mango. It needs `pip install tabpfn`, the saved results of the extended run and of `tabpfn_test.py`, and the guava and mango models from `python universal_model.py train`:

```bash
python two_side_blend.py run
python two_side_blend.py summary
python two_side_blend.py train
python two_side_blend.py predict SCANS --white WHITE --model guava
```

`run` writes one file per fruit and repeat to `reports/extended/two_sides/`, and `--fruits` and `--only-repeats` run parts of it separately. `summary` compares the blend with the earlier models, per scan and per whole fruit. `predict` needs scans named as in the dataset, because the fruit number in the file name tells which sides belong together.

## Validation design

- Guava and mango have separate models. Fruit type is always known when a fruit is scanned, and the two fruits have very different Brix ranges.
- The 2 Indian-guava subsamples are left out because no white reference precedes them. That leaves 440 subsamples from 153 physical fruits.
- Outer loop: 5 folds grouped by `physical_fruit_id` and stratified by variety, repeated 5 times with different shuffles. All sides and device scans of a fruit are always in the same fold.
- Inner loop: 5 grouped folds inside each outer training part choose SNV on or off and the model settings. Scaling and one-hot encoding are fitted inside the training part only.
- Baselines: the training mean for the fruit type, and the training mean for the variety (falling back to the fruit-type mean if a variety is missing from training).
- Models, each tuned in the inner folds:
  - PLS regression (1–10 components)
  - ridge regression
  - RBF support vector regression
  - principal component regression (PCR, 1–10 components)
  - a Gaussian process with an RBF kernel plus noise, whose kernel settings are fitted on the training part
  - a random forest
  - gradient boosting (scikit-learn's histogram-based version, with shallow trees)

  Each is fitted on raw intensity features, −log10(I), and on white-referenced optical density, −log10(I/W). Each is also run with spectra only and with spectra plus variety, and the two are reported separately.
- "Nested-selected" picks, in each outer fold, the model and feature source with the best inner score among these 7 tuned models, so its outer score is not inflated by choosing on outer results.
- TabPFN v2 (optional) runs with its default settings on the same outer folds, with and without variety and on both feature sources. It has nothing to tune, so each of its rows is a pre-specified model and an honest estimate on its own. It is not a nested-selection candidate, because that would need extra fits on the inner folds.
- The extended run keeps the same outer and inner design and differs in four ways:
  - It leaves out the 35 files that are not normal scans. The outer folds are assigned before the files are removed, so they match the first run. That leaves 405 subsamples from 153 physical fruits.
  - It uses white-referenced optical density and band ratios. A band ratio is the log ratio of two white-referenced channels, and all 153 pairs are used. SNV is off for band ratios, because a ratio already cancels a change that scales all channels equally.
  - It adds elastic net, k-nearest neighbours, extra trees and AdaBoost, which makes 11 tuned models.
  - It adds "Average of tuned models", the plain average of the 22 predictions (11 models × 2 feature sources). It is fixed in advance and needs no selection, so its outer score is not inflated.
- `compare_runs.py` gives a 95% range for each RMSE change by resampling physical fruits.
- Metrics: RMSE, MAE, R² and bias in °Brix, for each fruit type and each variety. R² is computed within each group. Skill is 1 − RMSE / RMSE of the variety-mean baseline, so a negative value means the model is worse than predicting the variety mean. Groups with fewer than 10 physical fruits (Thai guava and the `White` source label) are marked as uncertain.

## Project files

```text
fruit-brix-prediction/
├── README.md
├── requirements.txt
├── prepare_data.py
├── analyze_data.py
├── train_models.py
├── compare_runs.py
├── apple_model.py
├── universal_model.py
├── apple_test.py
├── apple_checks.py
├── tabpfn_test.py
├── two_side_blend.py
├── plot_diagnostics.py
├── data/
│   ├── raw/
│   └── processed/
└── reports/
    └── figures/
```

The original dataset and generated analysis files are not included in the GitHub repository. The folder structure is included so I can add the data locally.

## First model results

The values below are means over 5 repeats of the grouped 5-fold cross-validation, with RMSE in °Brix and R² computed within each fruit type. The nested-selected rows are the unbiased estimates. Picking the best single model from the full table would use outer test scores, so those rows are only in `reports/model_summary.csv` for comparison.

| Predictor | Guava RMSE | Guava R² | Mango RMSE | Mango R² |
|---|---:|---:|---:|---:|
| Fruit-type mean | 2.24 | −0.02 | 5.15 | −0.01 |
| Variety mean | 1.64 | 0.45 | 2.61 | 0.74 |
| Spectra only (nested-selected) | 1.83 | 0.32 | 3.10 | 0.63 |
| Spectra + variety (nested-selected) | 1.67 | 0.43 | 2.67 | 0.73 |
| TabPFN v2, spectra only | 1.76 | 0.37 | 2.95 | 0.67 |
| TabPFN v2, spectra + variety | 1.60 | 0.48 | 2.55 | 0.75 |

The TabPFN rows use the white-referenced features. On raw features the results are almost the same: 1.76 and 1.59 for guava, 2.88 and 2.56 for mango.

Each model family on the white-referenced features gives the RMSE values below. The last column counts the runs in which the spectra + variety version beats the variety mean: 5 repeats × 2 feature sources × 2 fruits = 20 runs. The table compares models on outer scores, so it describes the models but does not pick a winner without bias.

| Model | Guava, spectra | Guava, + variety | Mango, spectra | Mango, + variety | Beats variety mean |
|---|---:|---:|---:|---:|---:|
| Variety mean (baseline) | – | 1.64 | – | 2.61 | – |
| PLS | 2.04 | 1.65 | 2.99 | 2.63 | 3 / 20 |
| PCR | 2.10 | 1.67 | 3.03 | 2.64 | 4 / 20 |
| Ridge | 1.99 | 1.64 | 2.95 | 2.58 | 13 / 20 |
| SVR | 1.80 | 1.67 | 3.04 | 2.56 | 10 / 20 |
| Gaussian process | 1.83 | 1.64 | 2.94 | 2.65 | 8 / 20 |
| Random forest | 1.88 | 1.61 | 3.87 | 2.68 | 8 / 20 |
| Gradient boosting | 1.95 | 1.65 | 3.80 | 2.51 | 10 / 20 |
| TabPFN v2 | 1.76 | 1.60 | 2.95 | 2.55 | 19 / 20 |

- For both fruits, spectra alone predict Brix worse than knowing the variety, whichever model is used.
- For the nested-selected model, adding spectra to the variety makes RMSE 0.03 °Brix worse for guava and 0.06 °Brix worse for mango.
- TabPFN v2 is the strongest model. With variety, it beats the variety-mean baseline in 19 of the 20 runs (5 repeats × 2 feature sources × 2 fruits), but only by about 0.05 °Brix, or 3%. Most of the gain is within White guava and Totapuri. On spectra alone it is the best spectra-only model but still worse than the variety mean in every run. TabPFN was added after the other results were known. Each of its four configurations is pre-specified, but calling it the best model compares models on outer scores, so its 0.05 °Brix gain is best read as an upper bound.
- The four added model families (PCR, Gaussian process, random forest, gradient boosting) do not change the picture:
  - With variety, they land between 0.10 °Brix better and 0.15 °Brix worse than the variety mean.
  - On spectra alone, the tree ensembles do badly on mango (RMSE 3.4–3.9), where only 53 fruits are available for training.
  - Gradient boosting on white-referenced features plus variety gives the lowest mango RMSE (2.51). The same model on raw features gives 2.76, so that result is not robust.
  - Adding the four families to the nested-selection pool made the nested-selected estimates slightly worse (guava spectra only 1.80 → 1.83). Choosing among more candidates on small inner folds adds selection noise.
- Within each variety, no model reaches an R² above 0.05, so no model ranks the fruits of a variety by sweetness usefully. The fruit-type R² values come from the gap between varieties, as the brief warns.
- Raw and white-referenced features perform about the same. For guava this is expected, because every guava sample uses the 9 September white scan of its device, so white optical density is the raw feature plus a constant per device.
- The inner folds chose SNV in only 19 of 100 folds for PLS and ridge on guava, and 19 and 9 of 100 on mango.
- Mango spectra-only models other than the tree ensembles reach R² 0.61–0.68, mainly by telling Neelam from Totapuri. Most Neelam files were measured on device 2 and most Totapuri files on device 1, so this may partly be a device difference.
- Mango SVR often chose the largest C and smallest gamma in its search range. That makes it close to a linear model, which ridge already covers.

## Extended results

Both runs are scored here on the same 405 normal scans, with the errors pooled over the 5 repeats, so the values differ slightly from the tables above. All models have the variety as an input. The change is against the variety mean, so a negative value is better.

| Predictor | Guava RMSE | Guava R² | Guava change (95% range) | Mango RMSE | Mango R² | Mango change (95% range) |
|---|---:|---:|---:|---:|---:|---:|
| Variety mean (baseline) | 1.68 | 0.44 | – | 2.61 | 0.74 | – |
| First run, nested-selected | 1.68 | 0.43 | 0.00 (−0.08, 0.09) | 2.68 | 0.73 | 0.06 (−0.08, 0.22) |
| First run, TabPFN v2 | 1.62 | 0.47 | −0.06 (−0.13, 0.01) | 2.55 | 0.75 | −0.06 (−0.17, 0.06) |
| Extended run, nested-selected | 1.66 | 0.45 | −0.02 (−0.10, 0.07) | 2.64 | 0.73 | 0.03 (−0.11, 0.19) |
| **Extended run, average of tuned models** | **1.61** | **0.48** | **−0.07 (−0.15, 0.02)** | **2.51** | **0.76** | **−0.10 (−0.26, 0.06)** |

The TabPFN row uses the white-referenced features. TabPFN and the other first-run models were trained with the 35 files included.

- **Averaging works best.** The average of the tuned models beats the variety mean in all 5 repeats for both fruits. The gain is about 4% and the 95% ranges still include zero, so it could be chance.
- **Compared with the first run**, the average is clearly better than the nested-selected models: −0.07 °Brix (−0.12, −0.03) for guava and −0.16 (−0.28, −0.05) for mango. It is slightly better than TabPFN v2, but that difference could be chance.
- **Most of the gain comes from averaging.** A plain average of the 14 tuned models in the first run gives almost the same error (1.62 for guava and 2.51 for mango). The cleaner data, the band ratios and the new models add little on top.
- **Band ratios help only in some cases.** For guava they lower the error of the four tree-based models, SVR and the Gaussian process. They make the linear models and k-nearest neighbours worse. For mango they make every model worse, probably because 153 features are too many for 53 fruits.
- **Best single models:** a random forest on band ratios for guava (1.58) and gradient boosting on white-referenced channels for mango (2.51). They are picked after seeing the outer scores, so they are optimistic.
- **Removing the 35 files does not make the models more accurate.** On the same normal scans, the RMSE of the seven original models changes by −0.01 to +0.05 °Brix for guava.
- **Accuracy within a variety is still low.** The average reaches an R² of 0.06 for White guava and 0.03 for Totapuri, and stays below zero for Red guava and Neelam.

## Apple results

The apple model is the average of the same 11 tuned models, with the variety as an input. The outer and inner folds follow the guava and mango design, with two differences:

- There are no white scans, so the features are −log10(I) for the 18 channels and the log ratios of all 153 raw channel pairs.
- There are no fruit IDs, so I cannot be sure that the scans of one apple stay together. The main split keeps blocks of 4 neighbouring scans of a variety in the same fold. A second split treats every scan as its own group, to show how much this matters.

The errors are pooled over 5 repeats. The 95% ranges come from resampling the blocks.

| Split | Predictor | RMSE | R² | Change from variety mean (95% range) |
|---|---|---:|---:|---:|
| Neighbour blocks (main) | Variety mean (baseline) | 1.59 | −0.02 | – |
| Neighbour blocks (main) | Average, spectra only | 1.43 | 0.17 | −0.16 (−0.34, 0.05) |
| Neighbour blocks (main) | Nested-selected, spectra + variety | 1.42 | 0.19 | −0.17 (−0.35, 0.04) |
| Neighbour blocks (main) | **Average, spectra + variety** | **1.37** | **0.25** | **−0.22 (−0.39, −0.03)** |
| Single scans | Variety mean (baseline) | 1.52 | 0.06 | – |
| Single scans | Average, spectra + variety | 1.23 | 0.39 | −0.29 (−0.46, −0.08) |

- **The spectra help for apples.** The average has a 14% lower error than the variety mean and beats it in all 5 repeats. It still explains only about a quarter of the Brix variation.
- **The gain comes from two varieties.** The error falls from 1.30 to 0.87 for Gala and from 1.78 to 1.51 for Red Delicious. There is no clear gain for Fiji (1.79 to 1.70). For Royal Gala the model looks worse than the variety mean (0.47 to 0.92), but the 95% range includes zero. Fiji and Royal Gala have only 9 and 12 scans.
- **Single scans look better than blocks.** Neighbouring scans share information, so the single-scan result is probably too optimistic. The blocks reduce this problem but cannot rule it out.

## Combined model results

The separate models need to know the fruit and its variety. The combined model does not: it is trained on guava and mango together, and its only input is the spectrum. It can therefore give a prediction for any fruit. Apples are kept out of its training, so that they can serve as an unseen third fruit.

This section tests the first version, the same average of 11 tuned models as above. The final combined model uses TabPFN v2, which is better on guava and mango (see TabPFN results).

**On guava and mango.** The outer folds are the same as for the separate models, and the errors are pooled over the 5 repeats (RMSE in °Brix).

| Model | Input | Guava | Mango |
|---|---|---:|---:|
| Variety mean (baseline) | Variety | 1.68 | 2.61 |
| **Separate models** | Spectra + variety | **1.61** | **2.51** |
| Separate models | Spectra | 1.81 | 2.95 |
| **Combined model** | Spectra | **2.51** | **4.07** |
| Combined model with the variety added | Spectra + variety | 1.69 | 2.58 |

- **One model for both fruits costs accuracy.** Against the separate models with variety, the error rises by 0.91 °Brix (95% range 0.59 to 1.25) for guava and 1.56 (0.88 to 2.25) for mango.
- **The overall R² is misleading.** It is 0.70 over both fruits, mostly because mangoes are much sweeter than guavas. Within guava it is −0.26, and within mango 0.37.
- **Adding the variety repairs the error but not the purpose.** The combined model then does about as well as the variety mean, but it has no useful variety input for a new fruit.

**On fruits it has never seen.** For the first two rows, one fruit is left out of training and tuning and then predicted. The apples are predicted by the saved `combined-average` model.

| Trained on | Tested on | RMSE | Bias | Correlation |
|---|---|---:|---:|---:|
| Mango | Guava | 10.18 | +9.58 | −0.21 |
| Guava | Mango | 11.90 | −10.73 | 0.04 |
| Guava + mango | Apple | 5.75 | +4.85 | −0.01 |

- **The combined model does not work on an unseen fruit.** Its predictions stay near the Brix range of the fruits it was trained on and do not follow the Brix of the new fruit. For apples, always predicting the guava and mango mean gives a lower error (2.19).
- **The same happens for an unseen variety.** When one of the five varieties is left out, the correlation within it is between −0.23 and 0.12.
- **The model can tell that apples are new.** It marks 82 of the 94 apple scans as unlike its training fruits.
- **The apples have no white scan**, so I averaged the predictions over the 9 white scans of the dataset. The choice moves a prediction by 3.5 °Brix on average, and the RMSE lies between 4.17 and 6.86. The correlation stays within ±0.06 of zero for all of them.

**Why it fails on apples.** The three checks use raw readings, so no white scan is needed, and the spectrum only. The last two use one round of 5 folds, with runs of neighbouring apple scans kept in the same fold.

| Check | Apple RMSE | Correlation |
|---|---:|---:|
| Trained on guava and mango, apples unseen | 4.12 | −0.16 |
| One model trained on all three fruits | 2.08 | 0.02 |
| Trained on apples only | 1.40 | 0.46 |

- **The missing white scan is not the main reason.** Without it the error is lower, but the predictions still do not follow Brix.
- **Adding apples to the training is not enough.** The average level is then about right, but the model still cannot rank the apples, and its error is above that of the apple variety mean (1.59).
- **The apple spectra do carry a signal.** A model trained on apples only finds it, in line with the 1.43 of the spectra-only model under Apple results.

Together, this suggests that the link between the spectrum and Brix differs from fruit to fruit. I use the separate models when the fruit is known, and keep the combined model as the test of how far one model generalises.

## TabPFN results

Here TabPFN v2 is compared with the average of tuned models on the same scans and folds. It runs with its default settings on the 18 channels only, because the band ratios are differences of the same channels. The blend is the plain average of TabPFN and the average of tuned models. Both were fixed before any score was known. The separate models get the variety, and the combined model gets the spectrum only.

| Model | Tested on | Variety mean | Average of tuned models | TabPFN v2 | Blend | TabPFN against the average (95% range) |
|---|---|---:|---:|---:|---:|---:|
| Separate | Guava | 1.68 | 1.61 | 1.63 | 1.61 | +0.02 (−0.03, 0.07) |
| Separate | Mango | 2.61 | 2.51 | 2.55 | 2.51 | +0.04 (−0.08, 0.16) |
| Separate | Apple | 1.59 | 1.37 | 1.41 | 1.37 | +0.05 (−0.06, 0.17) |
| Combined | Guava | 1.68 | 2.51 | **2.25** | 2.27 | −0.27 (−0.61, 0.07) |
| Combined | Mango | 2.61 | 4.07 | **3.23** | 3.48 | −0.85 (−1.36, −0.37) |

- **No gain for the separate models.** TabPFN and the average are equally good within the margin of chance, and the blend gives the same errors as the average alone.
- **TabPFN is the better combined model, so I use it as the final one.** It beats the average in all 5 repeats for both fruits. The 95% range excludes zero for mango but not for guava. The R² within mango rises from 0.37 to 0.60, and within guava from −0.26 to −0.01.
- **The separate models are still clearly better.** Even with TabPFN, the combined model has a higher error than the variety mean for both fruits.

It does not solve the unseen fruits (RMSE, with the correlation in brackets):

| Trained on | Tested on | Average of tuned models | TabPFN v2 |
|---|---|---:|---:|
| Mango | Guava | 10.18 (−0.21) | 11.91 (−0.22) |
| Guava | Mango | 11.90 (0.04) | 10.87 (−0.06) |
| Guava + mango | Apple | 5.75 (−0.01) | 6.76 (0.22) |

- **Predictions for an unseen fruit are still far off.** TabPFN is worse for guava and apples and better for mango, and every error is several times larger than that of a separate model.
- **The apple correlation is weak.** At 0.22 (95% range 0.02 to 0.40) it is slightly above zero, but the predictions are 6.2 °Brix too high on average.

The apple folds are read from the saved results of `apple_model.py`, because running the same code and seed again gave a different shuffle. With another shuffle, the TabPFN error for apples was 1.49 instead of 1.41, so small differences between apple models should not be trusted.

## Two-side blend results

The models above see one side of a fruit at a time, although every guava and mango was scanned on two or three sides. In the two-side blend, each scan keeps its own 18 white-referenced channels and also gets the mean of these channels over all normal scans of the same fruit on the same device. This mean uses spectra only, never Brix, and all sides of a fruit are always in the same fold.

The blend is the plain average of three predictions, all with the variety as an input: the average of the 22 tuned models from the extended run, the average of five tuned models (PLS, ridge, SVR, random forest and extra trees) on the 36 features, and TabPFN v2 on the 36 features. The scans and folds are the same as in the extended run. The fruits are resampled again for the 95% ranges, so they can differ by 0.01 from the earlier tables.

| Predictor | Guava RMSE | Guava R² | Guava change (95% range) | Mango RMSE | Mango R² | Mango change (95% range) |
|---|---:|---:|---:|---:|---:|---:|
| Variety mean (baseline) | 1.68 | 0.44 | – | 2.61 | 0.74 | – |
| Average of tuned models | 1.61 | 0.48 | −0.07 (−0.15, 0.02) | 2.51 | 0.76 | −0.10 (−0.26, 0.07) |
| Same blend with one side only | 1.61 | 0.48 | −0.07 (−0.14, 0.01) | 2.51 | 0.76 | −0.10 (−0.23, 0.03) |
| **Two-side blend** | **1.57** | **0.50** | **−0.11 (−0.20, −0.00)** | **2.45** | **0.77** | **−0.16 (−0.33, 0.00)** |

- **The blend is the best separate model for both fruits.** Its error is about 6% below the variety mean, and it beats the average of tuned models in all 5 repeats. For guava the 95% range ends just below zero, and for mango it just includes zero.
- **The gain comes from the second side.** The same blend with one side only is no better than the average of tuned models.
- **The step from the average to the blend is small:** −0.03 °Brix (−0.08, 0.00) for guava and −0.07 (−0.16, 0.03) for mango, so it could be chance.
- **It helps most for Totapuri and Red guava.** R² within Totapuri rises from 0.03 to 0.13, and within Red guava from −0.10 to 0.03. White guava does not change, and Neelam stays below zero.
- **Per whole fruit**, with the predictions and the Brix values of a fruit averaged, the error is 1.50 for guava (variety mean 1.62) and 2.31 for mango (2.47).
- **The numbers may be slightly optimistic.** The blend was chosen after other ideas had been tried on the same fruits.
- **It is not possible for apples**, because the workbook does not say which scans belong to the same fruit.

## Failure modes

This section describes the first guava and mango run, which still includes the 35 files that are not normal scans. The figures are in `reports/figures/`. Scatter plots show repeat 1 of 5, and the group summaries pool all 5 repeats.

**Predictions stay near the variety average** (`actual_vs_predicted.png`, `residuals_vs_brix.png`). Within each variety, the spectra + variety model's residuals fall with measured Brix at a slope of −0.88 to −1.03. A slope of −1 means the prediction is the same whatever the fruit's Brix. TabPFN with variety behaves the same way (−0.92 to −1.00). Spectra-only predictions do move with Brix a little: their within-variety correlation with measured Brix is 0.15 (Red guava), 0.26 (White guava), 0.23 (Neelam) and 0.31 (Totapuri). That signal is too weak and noisy to beat the variety mean.

**The two sides of a fruit** (`consistency_checks.png`). The spectra-only predicted difference between side 2 and side 1 hardly follows the measured difference: r = 0.14 for guava and 0.22 for mango (0.23 without Mango_0002). The spectra do not pick up the within-fruit Brix variation.

**The same side on two devices** (`consistency_checks.png`). For the 120 guava sides scanned on both devices, the spectra-only predictions differ by 0.85 °Brix on average. Within a variety they correlate at only r = 0.60 (Red guava) and 0.48 (White guava). For comparison, the Brix SD within those varieties is 1.22 and 1.82 °Brix, so switching devices alone moves a prediction by a large share of the variation the model is trying to predict.

**Collection day** (`residuals_by_group.png`). Even the variety-mean baseline is off by up to +1.2 °Brix on some days (guava, 9 September) and −1.2 °Brix (mango, 5 August), because fruits from one collection day differ from the variety average. Spectra-only models shrink some of these offsets (for example to +0.6 on 9 September and −0.3 on 5 August), so the spectra may pick up some batch-level ripeness. On a new collection day, an average bias of about 1 °Brix should be expected.

**Old white references.** Guava residuals show no trend with reference age: bias stays within ±0.5 °Brix on the days when the reference was 15–19 days old. Because every guava sample shares one reference per device, though, this cannot separate drift from batch effects.

**Device, negative optical densities and stuck readings.** Guava residuals show no bias by device. The spectra-only model under-predicts the 30 guava files with no negative white-OD channel by about 0.4 °Brix. The 19 mango files with 3–4 negative channels are under-predicted by 0.8–1.2 °Brix, but by the baseline as well, so those fruits are simply sweeter than their variety average. The 23 stuck-sensor files have no larger errors than the rest.

**Possible label problem.** White-guava fruit 35, scanned on both devices as 35 and 135, has Brix 5.5–6.0 against a White-guava average of 12.5. It gives the largest guava residuals: the nested-selected models over-predict it by 4.3 to 8.1 °Brix. It may be a mislabelled variety or a data-entry error, and I keep it as recorded.

## Next steps

- Use the two-side blend as the main result for guava and mango, the average of tuned models for apples, and the combined TabPFN model as the test of generalisation.
- Correct for the difference between the two devices in the guava blend.
- Find out which band ratios the guava models rely on, and test a smaller set of them.
- Try the newer TabPFN versions (which need a Prior Labs API key).
- Discuss why the spectra add little: most channels are in the visible range, the white references are up to 19 days old, many fruits read brighter than the white reference in the 730–940 nm channels, and there are only 153 fruits to learn from.
