import argparse

from data_utilities import data_load, earning_calls_process


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess earnings-call transcript parquet files into full-text transcript parts."
    )
    parser.add_argument(
        "--input",
        default="Predictors/earnings_calls-001.parquet",
        help="Input earnings-call parquet file.",
    )
    args = parser.parse_args()

    earning_calls_process(data_load(args.input))


if __name__ == "__main__":
    main()
