import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Tuple, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GTZANDataLoader:
    def __init__(self, data_dir: str = "data/raw/gtzan_processed"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.audio_features = [
            'danceability', 'energy', 'key', 'loudness', 'mode',
            'speechiness', 'acousticness', 'instrumentalness',
            'liveness', 'valence', 'tempo', 'time_signature'
        ]

        self.expected_file = "gtzan_features.csv"

    def load_dataset(self, filepath: Optional[str] = None) -> pd.DataFrame:
        file_path: Optional[Path] = None

        if filepath is None:
            possible_files = [
                self.data_dir / "gtzan_features.csv",
                self.data_dir / "features.csv"
            ]

            for file in possible_files:
                if file.exists():
                    file_path = file
                    break

            if file_path is None:
                logger.error("GTZAN processed data not found!")
                logger.info(f"Please run the Audio Processor first:")
                logger.info(f"  python audio_processor.py")
                logger.info(f"Expected file at: {self.data_dir / self.expected_file}")
                return pd.DataFrame()
        else:
            file_path = Path(filepath)

        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return pd.DataFrame()

        logger.info(f"Loading dataset from: {file_path}")

        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loaded {len(df)} tracks")
            logger.info(f"Columns: {list(df.columns)}")

            return df
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return pd.DataFrame()

    def validate_dataset(self, df: pd.DataFrame) -> bool:
        if df.empty:
            logger.error("Dataset is empty")
            return False

        missing_features = [f for f in self.audio_features if f not in df.columns]

        if missing_features:
            logger.warning(f"Missing audio features: {missing_features}")
            logger.info(f"Available columns: {list(df.columns)}")

            available_features = [f for f in self.audio_features if f in df.columns]
            if len(available_features) < 8:
                logger.error("Insufficient audio features in dataset")
                return False
            else:
                logger.info(f"Found {len(available_features)} audio features")

        logger.info("✓ Dataset validation passed")
        return True

    def prepare_dataset(self, df: pd.DataFrame, sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        logger.info("Preparing dataset...")

        if sample_size and sample_size < len(df):
            logger.info(f"Sampling {sample_size} tracks from {len(df)}")
            df = df.sample(n=sample_size, random_state=42)

        metadata_columns = ['id', 'name', 'artist', 'genre', 'album', 'source']

        df_renamed = df.copy()

        available_metadata = [col for col in metadata_columns if col in df_renamed.columns]
        if available_metadata:
            df_metadata = pd.DataFrame(df_renamed[available_metadata].copy())
        else:
            df_metadata = pd.DataFrame()

        available_features = [f for f in self.audio_features if f in df_renamed.columns]
        df_features = pd.DataFrame(df_renamed[available_features].copy())

        logger.info(f"Prepared dataset:")
        logger.info(f"  - Features: {len(available_features)} columns")
        logger.info(f"  - Metadata: {len(available_metadata)} columns")
        logger.info(f"  - Samples: {len(df_features)} tracks")

        return df_features, df_metadata

    def get_genre_distribution(self, df: pd.DataFrame) -> pd.Series:
        if 'genre' not in df.columns:
            logger.warning("No genre column found")
            return pd.Series()

        genre_dist = df['genre'].value_counts()
        logger.info(f"\nGenre Distribution:")
        logger.info(f"{genre_dist}")

        return genre_dist

    def filter_by_genres(self, df: pd.DataFrame, genres: List[str], tracks_per_genre: int = 100) -> pd.DataFrame:
        if 'genre' not in df.columns:
            logger.warning("No genre column found, returning full dataset")
            return df

        logger.info(f"Filtering to {len(genres)} genres, {tracks_per_genre} tracks each")

        filtered_dfs = []
        for genre in genres:
            genre_df = df[df['genre'].str.contains(genre, case=False, na=False)]
            if len(genre_df) > 0:
                sample_size = min(tracks_per_genre, len(genre_df))
                sampled = genre_df.sample(n=sample_size, random_state=42)
                filtered_dfs.append(sampled)
                logger.info(f"  {genre}: {sample_size} tracks")

        if filtered_dfs:
            result = pd.concat(filtered_dfs, ignore_index=True)
            logger.info(f"Total filtered tracks: {len(result)}")
            return result
        else:
            logger.warning("No tracks found for specified genres")
            return df

    def save_prepared_data(self, df_features: pd.DataFrame, df_metadata: pd.DataFrame):
        output_dir = Path("data/raw/gtzan")
        output_dir.mkdir(parents=True, exist_ok=True)

        df_combined = pd.concat([df_metadata, df_features], axis=1)
        output_path = output_dir / "gtzan_tracks.csv"
        df_combined.to_csv(output_path, index=False)

        logger.info(f"✓ Data saved to: {output_path}")
        logger.info(f"  Shape: {df_combined.shape}")


def main():
    logger.info("=" * 70)
    logger.info("GTZAN Dataset Loader")
    logger.info("=" * 70)

    loader = GTZANDataLoader()

    df = loader.load_dataset()

    if df.empty:
        logger.error("\n" + "=" * 70)
        logger.error("DATA MISSING")
        logger.error("=" * 70)
        logger.info("\n1. Download the GTZAN dataset (http://marsyas.info/downloads/datasets.html)")
        logger.info("2. Extract to data/raw/gtzan/genres_original")
        logger.info("3. Run the audio processor:")
        logger.info("   python audio_processor.py")
        logger.info("4. Run this script again")
        logger.error("=" * 70)
        return

    if not loader.validate_dataset(df):
        return

    loader.get_genre_distribution(df)

    df_features, df_metadata = loader.prepare_dataset(df)

    loader.save_prepared_data(df_features, df_metadata)

    logger.info("\n" + "=" * 70)
    logger.info("✓ GTZAN preparation complete!")
    logger.info("=" * 70)
    logger.info("\nNext steps:")
    logger.info("1. Run dataset merger: python dataset_merger.py")
    logger.info("2. Run preprocessing: python main.py --preprocess")


if __name__ == "__main__":
    main()