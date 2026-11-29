# Predicting Fruit Brix from Multispectral Readings

This project is about predicting the Brix value of guava and mango from their multispectral readings. For the first stage, I have focused on understanding the dataset, preparing the readings, and checking the data quality before moving on to machine learning models.

## Dataset

The supplied dataset has 442 subsample files from 213 physical fruits. Each file is one measured side of a fruit and usually contains 30 readings across 18 spectral channels. I average the readings in each file, so the analysis table has one row per subsample.

The variety counts below use the labels from the dataset filenames. I am keeping these original labels in the analysis table and using a separate cleaned label for analysis.

| Fruit type | Variety label | Fruits | Subsamples |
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

## What I have done so far

- Went through the project brief and explored all the sample and reference files.
- Created an analysis table with one row per subsample.
- Averaged the 18 spectral channels within each CSV and kept the Brix value at the subsample level.
- Matched each sample to the latest preceding white and dark reference scan with the same device and channel IDs.
- Added raw mean intensity, white-reference optical density, and dark-corrected optical density features.
- Kept the source filename, original and cleaned variety labels, fruit ID, device information, reference filenames, and reference time gaps.
- Checked the Brix values, repeated readings, missing values, reference coverage, and differences between the sides of the same fruit.
- Added a few plots to help explore Brix values and the raw and referenced spectra.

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

These are data observations, not model results. I have not trained or evaluated a prediction model yet.

## Running the scripts

First, extract the supplied dataset into `data/raw/`. The folders should look like this:

```text
data/raw/organized_fruit_csvs/
├── Guava/
├── Mango/
└── reference/
```

Then install the packages and run the two scripts from the project folder:

```bash
pip install -r requirements.txt
python prepare_data.py
python analyze_data.py
```

`prepare_data.py` creates `data/processed/analysis_table.csv`.

`analyze_data.py` creates an audit summary, a variety summary, a repeated-reading summary, and plots under `reports/`.

## Project files

```text
fruit-brix-prediction/
├── README.md
├── requirements.txt
├── prepare_data.py
├── analyze_data.py
├── data/
│   ├── raw/
│   └── processed/
└── reports/
    └── figures/
```

The original dataset and generated analysis files are not included in the GitHub repository. The folder structure is included so I can add the data locally.

## Next steps

The next stage is to look more closely at the older reference scans and repeated readings, then establish simple Brix baselines. After that, I plan to try PLS regression and compare it with Ridge regression. The validation needs to keep all subsamples from the same physical fruit together, so that the model is tested on fruits it has not seen during training.
