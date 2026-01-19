import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import logging
from pathlib import Path
from typing import Tuple, Optional, List
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MusicDataPreprocessor:
    def __init__(self, scaler_type: str = 'standard'):
        self.scaler_type = scaler_type
        self.scaler = StandardScaler() if scaler_type == 'standard' else MinMaxScaler()
        self.imputer = SimpleImputer(strategy='mean')
        
        self.audio_features = [
            'danceability', 'energy', 'key', 'loudness', 'mode',
            'speechiness', 'acousticness', 'instrumentalness',
            'liveness', 'valence', 'tempo', 'time_signature'
        ]
        
        self.feature_columns = None
        self.is_fitted = False
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning data...")
        initial_size = len(df)
        
        if 'id' in df.columns:
            df = df.drop_duplicates(subset=['id'], keep='first')
            logger.info(f"Removed {initial_size - len(df)} duplicate tracks")
        
        essential_columns = ['id', 'name', 'artist']
        df = df.dropna(subset=[col for col in essential_columns if col in df.columns])
        
        missing_features = [f for f in self.audio_features if f not in df.columns]
        if missing_features:
            logger.warning(f"Missing audio features: {missing_features}")
        
        available_features = [f for f in self.audio_features if f in df.columns]
        
        if available_features:
            df = df.dropna(subset=available_features, how='all')
        
        logger.info(f"Cleaned dataset size: {len(df)} tracks")
        return df
    
    def select_features(self, df: pd.DataFrame, features: Optional[List[str]] = None) -> pd.DataFrame:
        if features is None:
            features = self.audio_features
        
        available_features = [f for f in features if f in df.columns]
        
        if not available_features:
            raise ValueError("No valid features found in DataFrame")
        
        self.feature_columns = available_features
        logger.info(f"Selected {len(available_features)} features: {available_features}")
        
        return df.loc[:, available_features]
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Handling missing values...")
        
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.info(f"Missing values per feature:\n{missing_counts[missing_counts > 0]}")
            
            df_imputed = pd.DataFrame(
                self.imputer.fit_transform(df),
                columns=df.columns,
                index=df.index
            )
            logger.info("Missing values imputed with mean")
            return df_imputed
        else:
            logger.info("No missing values found")
            return df
    
    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        logger.info(f"Normalizing features using {self.scaler_type} scaler...")
        
        if fit:
            normalized_data = self.scaler.fit_transform(df)
            self.is_fitted = True
            logger.info("Scaler fitted and data normalized")
        else:
            if not self.is_fitted:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            normalized_data = self.scaler.transform(df)
            logger.info("Data normalized using fitted scaler")
        
        df_normalized = pd.DataFrame(
            normalized_data,
            columns=df.columns,
            index=df.index
        )
        
        return df_normalized
    
    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        logger.info("=" * 60)
        logger.info("Starting preprocessing pipeline")
        logger.info("=" * 60)
        
        metadata_columns = ['id', 'name', 'artist', 'album', 'genre', 'popularity']
        metadata_columns = [col for col in metadata_columns if col in df.columns]
        df_metadata = df.loc[:, metadata_columns].copy() if metadata_columns else pd.DataFrame()
        print(df_metadata)
        df_clean = self.clean_data(df)
        
        df_features = self.select_features(df_clean)
        
        df_features = self.handle_missing_values(df_features)
        
        df_normalized = self.normalize_features(df_features, fit=fit)
        
        if not df_metadata.empty:
            df_metadata = df_metadata.loc[df_normalized.index, :]
        
        logger.info("=" * 60)
        logger.info("Preprocessing complete")
        logger.info(f"Final dataset shape: {df_normalized.shape}")
        logger.info(f"Features: {list(df_normalized.columns)}")
        logger.info("=" * 60)
        
        return df_normalized, df_metadata
    
    def save_scaler(self, filepath: str = "data/models/scaler.pkl"):
        if not self.is_fitted:
            logger.warning("Scaler not fitted. Nothing to save.")
            return
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'imputer': self.imputer,
                'feature_columns': self.feature_columns,
                'scaler_type': self.scaler_type
            }, f)
        
        logger.info(f"Scaler saved to: {filepath}")
    
    def load_scaler(self, filepath: str = "data/models/scaler.pkl"):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Scaler file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.scaler = data['scaler']
        self.imputer = data['imputer']
        self.feature_columns = data['feature_columns']
        self.scaler_type = data['scaler_type']
        self.is_fitted = True
        
        logger.info(f"Scaler loaded from: {filepath}")
    
    def get_feature_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.describe()
    
    def detect_outliers(self, df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
        z_scores = np.abs((df - df.mean()) / df.std())
        outliers = (z_scores > threshold).any(axis=1)
        
        logger.info(f"Detected {outliers.sum()} potential outliers (z-score > {threshold})")
        
        return outliers


def main():
    logger.info("=" * 60)
    logger.info("Data Preprocessing - Phase 1")
    logger.info("=" * 60)
    
    input_path = Path("data/raw/spotify/spotify_tracks.csv")
    
    if not input_path.exists():
        logger.error(f"Data file not found: {input_path}")
        logger.info("Please run data_collector.py first to collect data")
        return
    
    df = pd.read_csv(input_path)
    logger.info(f"Loaded data: {df.shape}")
    
    preprocessor = MusicDataPreprocessor(scaler_type='standard')
    
    df_normalized, df_metadata = preprocessor.preprocess(df)
    
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df_normalized.to_csv(output_dir / "normalized_features.csv", index=False)
    if not df_metadata.empty:
        df_metadata.to_csv(output_dir / "track_metadata.csv", index=False)
    
    logger.info(f"Processed data saved to: {output_dir}")
    
    preprocessor.save_scaler()
    
    logger.info("\nFeature Statistics (Normalized):")
    logger.info(preprocessor.get_feature_statistics(df_normalized))
    
    outliers = preprocessor.detect_outliers(df_normalized)
    if outliers.sum() > 0:
        logger.info(f"\nOutlier tracks:")
        if not df_metadata.empty:
            logger.info(df_metadata.loc[outliers, ['name', 'artist']].head(10))


if __name__ == "__main__":
    main()
