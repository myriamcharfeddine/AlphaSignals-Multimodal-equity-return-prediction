# AlphaSignals: Multi-Modal Equity Return Prediction

Machine learning project for predicting equity return signals from structured financial data and earnings-call text. The work combines CRSP monthly returns, Compustat firm characteristics, and textual embeddings from earnings-call transcripts, then trains neural models and factor-based extensions while taking care to avoid lookahead bias during dataset construction.

## Context

I completed this project as part of a Machine Learning in Finance course project at EPFL. It was developed collaboratively with my project teammates; the repository contains the implementation notebooks, preprocessing scripts, and final report (`ML_project.pdf`) produced for the project.

If you are preparing this repository for public submission, update this line with the exact teammate names:

`Team: Myriam Charfeddine, <teammate 1>, <teammate 2>, ...`

## Project Overview

The goal is to study whether combining firm fundamentals, historical returns, and earnings-call text improves stock return prediction. The pipeline is organized around four stages:

1. Preprocess CRSP monthly returns and create prediction targets such as current return direction, one-month trend, and forward cumulative return labels.
2. Preprocess Compustat firm characteristics from 2000 onward, including duplicate removal and missing-value handling.
3. Process earnings-call transcripts into company-date full-text records and generate textual embeddings.
4. Merge all sources by firm and date, then train baseline and extension models.

The extension notebooks explore additional financial factors, genetic-programming factors, dense neural networks, and a CNN-LSTM representation.

## Repository Structure

```text
.
├── README.md
├── ML_project.pdf
├── handle_compustat.py
├── handle_target.py
├── Final_Dataset.ipynb
├── Experiment.ipynb
├── CNN_ML_Project_Framework.ipynb
├── compustat_data.ipynb
├── compustat_data_updated.ipynb
├── handle_target_data.ipynb
├── data/
│   └── filtered_compustat_char.csv
├── textual_embedding/
│   ├── preprocessing_earning_calls.py
│   ├── data_utilities.py
│   └── Textual_Embedding_generation.ipynb
└── Extension/
    ├── factor_process.ipynb
    ├── combine_Dataset.ipynb
    ├── final_data.ipynb
    ├── DNN.ipynb
    ├── gplearn_ml_factor.ipynb
    ├── extra_DNN.ipynb
    └── CNN_LSTM.ipynb
```

## Data

The original raw datasets are not stored in this repository because they are large and may be subject to access restrictions. The code expects local access to:

- CRSP monthly returns: `Targets/monthly_crsp.csv/monthly_crsp.csv`
- Compustat firm characteristics: `Predictors/CompFirmCharac.csv/CompFirmCharac.csv`
- Earnings-call transcript parquet files used by the textual embedding pipeline

Processed and merged datasets used in the project were stored separately on Google Drive:

https://drive.google.com/drive/folders/1Q6B3UmaYNPtOmFOPgpPUoJfheKvJZmmj?usp=sharing

## How to Reproduce

Install the Python dependencies used by the scripts and notebooks:

```bash
pip install -r requirements.txt
```

Then run the pipeline in this order:

1. Compustat preprocessing

   ```bash
   python handle_compustat.py
   ```

   Alternatively, use `compustat_data.ipynb` for forward filling or `compustat_data_updated.ipynb` for interpolation-based filling.

2. Earnings-call preprocessing

   ```bash
   python textual_embedding/preprocessing_earning_calls.py --input Predictors/earnings_calls-001.parquet
   ```

   This creates `earning_calls_full_part_*.parquet` files. Upload the generated parquet parts to Google Drive if needed, then run `textual_embedding/Textual_Embedding_generation.ipynb` to regenerate the textual embeddings.

3. Target generation

   ```bash
   python handle_target.py
   ```

   The notebook equivalent is `handle_target_data.ipynb`.

4. Dataset merge

   Run `Final_Dataset.ipynb` to merge earnings calls, Compustat data, and return targets by date while avoiding lookahead bias.

5. Main experiments

   Run `Experiment.ipynb` for the main neural-network experiments.

6. Extensions

   In `Extension/`, run `factor_process.ipynb` and `combine_Dataset.ipynb`, then `final_data.ipynb`. Use `DNN.ipynb` for the original extension model, `gplearn_ml_factor.ipynb` for genetic-programming and machine-learning factors, `extra_DNN.ipynb` for the augmented feature model, and `CNN_LSTM.ipynb` for the CNN-LSTM experiment.

## Notes on Reproducibility

- Several notebooks were designed for Google Drive because textual embeddings and merged datasets can require significant memory.
- Paths in the preprocessing scripts assume the raw CRSP and Compustat folders shown above.
- The final report is included as `ML_project.pdf`.
- For a public GitHub repository, keep raw licensed data out of Git and document how users can obtain it through their own access.
