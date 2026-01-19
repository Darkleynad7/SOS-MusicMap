import numpy as np
import logging
import pickle
from pathlib import Path
import time
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GNGTrainer:
    def __init__(
            self,
            max_units: int = 100,
            epsilon_b: float = 0.2,  # Learning rate for winner
            epsilon_n: float = 0.006,  # Learning rate for neighbors
            max_edge_age: int = 50,
            insert_interval: int = 100,
            error_decay: float = 0.995,
            random_seed: int = 42
    ):
        self.max_units = max_units
        self.epsilon_b = epsilon_b
        self.epsilon_n = epsilon_n
        self.max_edge_age = max_edge_age
        self.insert_interval = insert_interval
        self.error_decay = error_decay
        self.random_seed = random_seed

        self.units = []
        self.errors = []
        self.edges = {}

        self.is_trained = False
        self.training_history = {
            'unit_counts': [],
            'quantization_errors': [],
            'iterations': [],
            'training_time': 0
        }

    def initialize_gng(self, input_dim: int, data: np.ndarray):
        np.random.seed(self.random_seed)
        idx = np.random.choice(len(data), 2, replace=False)
        self.units = [data[i].copy() for i in idx]
        self.errors = [0.0, 0.0]
        self.edges = {}
        logger.info(f"Initialized GNG with 2 units")

    def train(
            self,
            data: np.ndarray,
            num_iterations: int = 10000,
            verbose: bool = True,
            track_interval: int = 1000
    ):
        if not self.units:
            self.initialize_gng(data.shape[1], data)

        logger.info("=" * 60)
        logger.info("Starting GNG Training")
        logger.info(f"Max Units: {self.max_units}")
        logger.info(f"Insert Interval: {self.insert_interval}")
        logger.info("=" * 60)

        start_time = time.time()

        for t in range(num_iterations):
            x = data[np.random.randint(len(data))]

            dists = [np.linalg.norm(u - x) ** 2 for u in self.units]
            sorted_idx = np.argsort(dists)
            s1, s2 = sorted_idx[0], sorted_idx[1]

            self.errors[s1] += dists[s1]

            self.units[s1] += self.epsilon_b * (x - self.units[s1])

            neighbors = [n for pair in self.edges if s1 in pair for n in pair if n != s1]
            for n in neighbors:
                self.units[n] += self.epsilon_n * (x - self.units[n])
                edge_key = tuple(sorted((s1, n)))
                self.edges[edge_key] += 1

            edge_key = tuple(sorted((s1, s2)))
            self.edges[edge_key] = 0

            to_remove = [k for k, age in self.edges.items() if age > self.max_edge_age]
            for k in to_remove:
                del self.edges[k]

            if (t + 1) % self.insert_interval == 0 and len(self.units) < self.max_units:
                q = np.argmax(self.errors)
                neighbors_q = [n for pair in self.edges if q in pair for n in pair if n != q]
                if neighbors_q:
                    f = neighbors_q[np.argmax([self.errors[n] for n in neighbors_q])]

                    new_w = (self.units[q] + self.units[f]) / 2.0
                    self.units.append(new_w)
                    r = len(self.units) - 1

                    self.errors[q] *= 0.5
                    self.errors[f] *= 0.5
                    self.errors.append(self.errors[q])

                    del self.edges[tuple(sorted((q, f)))]
                    self.edges[tuple(sorted((q, r)))] = 0
                    self.edges[tuple(sorted((f, r)))] = 0

            self.errors = [e * self.error_decay for e in self.errors]

            if track_interval > 0 and (t + 1) % track_interval == 0:
                qe = np.mean(self.errors)

                self.training_history['iterations'].append(t + 1)
                self.training_history['quantization_errors'].append(qe)
                self.training_history['unit_counts'].append(len(self.units))

                if verbose:
                    logger.info(f"Iter {t + 1} - Units: {len(self.units)} - QE: {qe:.4f}")

        self.is_trained = True
        self.training_history['training_time'] = time.time() - start_time
        logger.info("Training Complete")

    def load_model(self, filepath: str = "data/models/gng_model.pkl"):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.units = model_data['units']
        self.edges = model_data['edges']
        self.max_units = model_data.get('max_units', self.max_units)
        self.training_history = model_data.get('history', {})

        if self.units:
            self.is_trained = True

        logger.info(f"GNG model loaded from: {filepath}")
        logger.info(f"Units: {len(self.units)}, Edges: {len(self.edges)}")

    def save_model(self, filepath: str = "data/models/gng_model.pkl"):
        if not self.is_trained:
            logger.warning("Model not trained yet.")
            return

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        model_data = {
            'units': self.units,
            'edges': self.edges,
            'max_units': self.max_units,
            'history': self.training_history
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        logger.info(f"Model saved to: {filepath}")

    def predict(self, data: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained yet")

        if not self.units:
            return np.array([])

        winners = []
        units_arr = np.array(self.units)

        for x in data:
            dists = np.linalg.norm(units_arr - x, axis=1)
            winners.append(np.argmin(dists))

        return np.array(winners)

    def plot_training_history(self, save_path: str = "visualizations/gng_history.png"):
        if not self.training_history['iterations']:
            return

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))

        axes[0].plot(self.training_history['iterations'], self.training_history['unit_counts'], 'b-')
        axes[0].set_title("Network Growth (Number of Units)")
        axes[0].set_ylabel("Count")

        axes[1].plot(self.training_history['iterations'], self.training_history['quantization_errors'], 'r-')
        axes[1].set_title("Quantization Error")
        axes[1].set_xlabel("Iterations")

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()