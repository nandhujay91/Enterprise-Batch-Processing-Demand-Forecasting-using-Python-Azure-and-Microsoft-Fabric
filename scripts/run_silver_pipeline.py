"""Entry point for executing the Bronze-to-Silver pipeline."""

import logging

from enterprise_batch_processing.transformation.silver_pipeline import SilverPipeline


def main() -> None:
    """Execute Silver transformation and display generated files."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    pipeline = SilverPipeline()
    output_paths = pipeline.run()

    print("\nSilver pipeline completed successfully.")

    for output_path in output_paths:
        print(f"Silver file created: {output_path}")


if __name__ == "__main__":
    main()
