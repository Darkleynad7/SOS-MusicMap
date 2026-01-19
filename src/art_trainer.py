import numpy as np
import logging
import pickle
from pathlib import Path
import time
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FuzzyARTTrainer:
    def __init__(
            self,
            rho: float = 0.7,  # Vigilance
            alpha: float = 0.01,  # Choice
            beta: float = 1.0,  # Learning rate
            random_seed: int = 42
    ):
        self.rho = rho
        self.alpha = alpha
        self.beta = beta
        self.random_seed = random_seed

        self.categories = []
        self.input_dim = None
        self.is_trained = False
        self.training_history = {
            'categories_count': [],
            'epochs': [],
            'training_time': 0
        }

    def _complement_code(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([x, 1.0 - x])

    def train(
            self,
            data: np.ndarray,
            num_iterations: int = 5,
            verbose: bool = True
    ):
        if np.max(data) > 1.0 or np.min(data) < 0.0:
            logger.warning("Data not in [0,1]. Fuzzy ART requires normalized data.")

        self.input_dim = data.shape[1] * 2

        logger.info("=" * 60)
        logger.info("Starting Fuzzy ART Training")
        logger.info(f"Vigilance (rho): {self.rho}")
        logger.info(f"Learning Rate (beta): {self.beta}")
        logger.info("=" * 60)

        start_time = time.time()

        for epoch in range(num_iterations):
            indices = np.random.permutation(len(data))

            for idx in indices:
                x = data[idx]
                I = self._complement_code(x)

                if not self.categories:
                    self.categories.append(I.copy())
                    continue

                W = np.array(self.categories)
                min_vals = np.minimum(I, W)
                norm_min = np.sum(min_vals, axis=1)
                norm_W = np.sum(W, axis=1)

                T = norm_min / (self.alpha + norm_W)

                sorted_indices = np.argsort(T)[::-1]

                match_found = False
                for j in sorted_indices:
                    norm_I = np.sum(I)
                    match_score = norm_min[j] / norm_I

                    if match_score >= self.rho:
                        self.categories[j] = self.beta * np.minimum(I, self.categories[j]) + (1 - self.beta) * \
                                             self.categories[j]
                        match_found = True
                        break

                if not match_found:
                    self.categories.append(I.copy())

            count = len(self.categories)
            self.training_history['epochs'].append(epoch + 1)
            self.training_history['categories_count'].append(count)

            if verbose:
                logger.info(f"Epoch {epoch + 1}/{num_iterations} - Categories formed: {count}")

        training_time = time.time() - start_time
        self.training_history['training_time'] = training_time
        self.is_trained = True

        logger.info("=" * 60)
        logger.info(f"Training Complete. Total Categories: {len(self.categories)}")

    def load_model(self, filepath: str = "data/models/art_model.pkl"):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.categories = model_data['categories']
        self.rho = model_data.get('rho', self.rho)
        self.alpha = model_data.get('alpha', self.alpha)
        self.beta = model_data.get('beta', self.beta)
        self.training_history = model_data.get('history', {})

        if self.categories:
            self.input_dim = len(self.categories[0]) // 2
            self.is_trained = True

        logger.info(f"Fuzzy ART model loaded from: {filepath}")
        logger.info(f"Categories: {len(self.categories)}")

    def save_model(self, filepath: str = "data/models/art_model.pkl"):
        if not self.is_trained:
            logger.warning("Model not trained yet.")
            return

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        model_data = {
            'categories': self.categories,
            'rho': self.rho,
            'alpha': self.alpha,
            'beta': self.beta,
            'history': self.training_history
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to: {filepath}")

    def predict(self, data: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        winners = []

        for x in data:
            I = np.concatenate([x, 1.0 - x])

            T_values = []

            for w in self.categories:
                intersection = np.sum(np.minimum(I, w))
                T = intersection / (self.alpha + np.sum(w))
                T_values.append(T)
            if not T_values:
                winners.append(-1)
            else:
                winners.append(np.argmax(T_values))

        return np.array(winners)

    def plot_training_history(self, save_path: str = "visualizations/art_history.png"):
        if not self.training_history['epochs']:
            return

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_history['epochs'], self.training_history['categories_count'], 'b-o')
        plt.title("Category Formation over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Number of Categories")
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path)
        plt.close()