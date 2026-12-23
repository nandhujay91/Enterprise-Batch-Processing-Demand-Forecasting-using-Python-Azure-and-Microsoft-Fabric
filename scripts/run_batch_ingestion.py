"""Entry point for executing the batch ingestion pipeline."""

import logging

from enterprise_batch_processing.ingestion.batch_ingestion import BatchIngestion


def main() -> None:
    """Execute batch ingestion and display generated Bronze files."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    batch_ingestion = BatchIngestion()
    output_paths = batch_ingestion.run()

    print("\nBatch ingestion completed successfully.")

    for output_path in output_paths:
        print(f"Bronze file created: {output_path}")


if __name__ == "__main__":
    main()
