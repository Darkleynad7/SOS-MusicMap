import numpy as np
import logging
import pickle
from pathlib import Path
from typing import Optional
import time
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NeuralGasTrainer:
    def __init__(
            self,
            n_units: int = 100,
            initial_epsilon: float = 0.5,
            final_epsilon: float = 0.005,
            initial_lambda: float = 10.0,
            final_lambda: float = 0.01,
            random_seed: int = 42
    ):
        self.n_units = n_units
        self.initial_epsilon = initial_epsilon
        self.final_epsilon = final_epsilon
        self.initial_lambda = initial_lambda
        self.final_lambda = final_lambda
        self.random_seed = random_seed

        self.weights = None
        self.input_dim = None
        self.is_trained = False
        self.training_history = {
            'quantization_errors': [],
            'iterations': [],
            'epsilons': [],
            'lambdas': [],
            'training_time': 0
        }

    def initialize_network(self, input_dim: int, data: Optional[np.ndarray] = None):
        self.input_dim = input_dim
        np.random.seed(self.random_seed)

        if data is not None:
            indices = np.random.choice(len(data), self.n_units, replace=False)
            self.weights = data[indices].copy()
        else:
            self.weights = np.random.rand(self.n_units, input_dim)

        logger.info(f"Initialized Neural Gas with {self.n_units} units and {input_dim} features")

    def train(
            self,
            data: np.ndarray,
            num_iterations: int = 10000,
            verbose: bool = True,
            track_interval: int = 1000
    ):
        if self.weights is None:
            self.initialize_network(data.shape[1], data)

        logger.info("=" * 60)
        logger.info("Starting Neural Gas Training")
        logger.info("=" * 60)
        logger.info(f"Units: {self.n_units}")
        logger.info(f"Input dimension: {data.shape[1]}")
        logger.info(f"Iterations: {num_iterations}")

        start_time = time.time()

        for t in range(num_iterations):
            progress = t / num_iterations
            curr_epsilon = self.initial_epsilon * (self.final_epsilon / self.initial_epsilon) ** progress
            curr_lambda = self.initial_lambda * (self.final_lambda / self.initial_lambda) ** progress

            x = data[np.random.randint(len(data))]

            dists = np.linalg.norm(self.weights - x, axis=1)

            ranking = np.argsort(dists)
            ranks = np.zeros(self.n_units)
            ranks[ranking] = np.arange(self.n_units)

            influence = np.exp(-ranks / curr_lambda)[:, np.newaxis]
            self.weights += curr_epsilon * influence * (x - self.weights)

            if track_interval > 0 and (t + 1) % track_interval == 0:
                qe = np.mean([np.min(np.linalg.norm(self.weights - s, axis=1)) for s in data[:500]])  # Sampled QE

                self.training_history['iterations'].append(t + 1)
                self.training_history['quantization_errors'].append(qe)
                self.training_history['epsilons'].append(curr_epsilon)
                self.training_history['lambdas'].append(curr_lambda)

                if verbose:
                    logger.info(f"Iteration {t + 1}/{num_iterations} - QE: {qe:.4f}")

        training_time = time.time() - start_time
        self.training_history['training_time'] = training_time
        self.is_trained = True

        logger.info("=" * 60)
        logger.info("Training Complete")
        logger.info(f"Training time: {training_time:.2f} seconds")
        logger.info("=" * 60)

    def save_model(self, filepath: str = "data/models/ng_model.pkl"):
        if not self.is_trained:
            logger.warning("Model not trained yet.")
            return

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        model_data = {
            'weights': self.weights,
            'n_units': self.n_units,
            'history': self.training_history
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to: {filepath}")

    def load_model(self, filepath: str = "data/models/ng_model.pkl"):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.weights = model_data['weights']
        self.n_units = model_data['n_units']
        self.training_history = model_data.get('history', {})
        if self.weights is not None:
            self.input_dim = self.weights.shape[1]
            self.is_trained = True

        logger.info(f"Neural Gas model loaded from: {filepath}")
        logger.info(f"Units: {self.n_units}, Input Dim: {self.input_dim}")

    def predict(self, data: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        winners = []
        for x in data:
            dists = np.linalg.norm(self.weights - x, axis=1)
            winners.append(np.argmin(dists))

        return np.array(winners)

    def plot_training_history(self, save_path: str = "visualizations/ng_history.png"):
        """Plot training metrics"""
        if not self.training_history['iterations']:
            return

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))

        axes[0].plot(self.training_history['iterations'], self.training_history['quantization_errors'], 'b-')
        axes[0].set_title("Quantization Error")
        axes[0].set_ylabel("Error")

        axes[1].plot(self.training_history['iterations'], self.training_history['epsilons'], 'g-')
        axes[1].set_title("Learning Rate (Epsilon) Decay")
        axes[1].set_xlabel("Iterations")

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()