from src.acquire import acquire_all
from src.audit import audit_all
from src.clean import clean_all
from src.eda import eda_all
from src.analysis import analysis_all


def main():
    print("Starting data acquisition\n")
    acquire_all()

    print("\nStarting data audit")
    audit_all()

    print("\nStarting data preparation")
    clean_all()

    print("\nStarting exploratory data analysis")
    eda_all()

    print("\nStarting statistical analysis")
    analysis_all()

    print("\nPipeline completed")


if __name__ == "__main__":
    main()