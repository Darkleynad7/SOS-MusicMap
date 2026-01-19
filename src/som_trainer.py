import numpy as np
from minisom import MiniSom
import pickle
import logging
from pathlib import Path
from typing import Tuple, Dict
import time
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SOMTrainer:
    def __init__(
        self,
        grid_size: Tuple[int, int] = (20, 20),
        sigma: float = 1.0,
        learning_rate: float = 0.5,
        neighborhood_function: str = 'gaussian',
        random_seed: int = 42
    ):
        self.grid_size = grid_size
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.neighborhood_function = neighborhood_function
        self.random_seed = random_seed
        
        self.som = None
        self.input_dim = None
        self.is_trained = False
        self.training_history = {
            'quantization_errors': [],
            'topographic_errors': [],
            'iterations': [],
            'learning_rates': [],
            'sigmas': [],
            'training_time': 0
        }
    
    def initialize_som(self, input_dim: int):
        self.input_dim = input_dim
        
        self.som = MiniSom(
            x=self.grid_size[0],
            y=self.grid_size[1],
            input_len=input_dim,
            sigma=self.sigma,
            learning_rate=self.learning_rate,
            neighborhood_function=self.neighborhood_function,
            random_seed=self.random_seed
        )
        
        logger.info(f"Initialized SOM with grid size {self.grid_size} and {input_dim} input features")
    
    def train(
        self,
        data: np.ndarray,
        num_iterations: int = 10000,
        verbose: bool = True,
        track_interval: int = 1000
    ):
        if self.som is None:
            self.initialize_som(data.shape[1])
        
        if self.som is None:
            raise RuntimeError("Failed to initialize SOM")
        
        logger.info("=" * 60)
        logger.info("Starting SOM Training")
        logger.info("=" * 60)
        logger.info(f"Grid size: {self.grid_size}")
        logger.info(f"Input dimension: {data.shape[1]}")
        logger.info(f"Training samples: {data.shape[0]}")
        logger.info(f"Iterations: {num_iterations}")
        logger.info(f"Initial learning rate: {self.learning_rate}")
        logger.info(f"Initial sigma: {self.sigma}")
        if track_interval > 0:
            logger.info(f"Tracking metrics every {track_interval} iterations")
        logger.info("=" * 60)
        
        self.som.random_weights_init(data)
        
        start_time = time.time()
        
        if track_interval > 0 and track_interval < num_iterations:
            logger.info("Training with periodic metric tracking...")
            
            for i in range(0, num_iterations, track_interval):
                chunk_iterations = min(track_interval, num_iterations - i)
                
                self.som.train_random(data, chunk_iterations, verbose=False)
                
                current_iter = i + chunk_iterations
                qe = self.som.quantization_error(data)
                te = self.som.topographic_error(data)
                
                decay_factor = 1 - (current_iter / num_iterations)
                current_lr = self.learning_rate * decay_factor
                current_sigma = self.sigma * decay_factor
                
                self.training_history['iterations'].append(current_iter)
                self.training_history['quantization_errors'].append(qe)
                self.training_history['topographic_errors'].append(te)
                self.training_history['learning_rates'].append(current_lr)
                self.training_history['sigmas'].append(current_sigma)
                
                if verbose:
                    logger.info(f"Iteration {current_iter}/{num_iterations} - QE: {qe:.4f}, TE: {te:.4f}")
        else:
            if verbose:
                logger.info("Training in progress...")
            
            self.som.train_random(data, num_iterations, verbose=verbose)
        
        training_time = time.time() - start_time
        self.training_history['training_time'] = training_time
        
        self.is_trained = True
        
        logger.info("=" * 60)
        logger.info("Training Complete")
        logger.info(f"Training time: {training_time:.2f} seconds")
        logger.info("=" * 60)
        
        if not self.training_history['quantization_errors']:
            self.calculate_metrics(data)
    
    def train_batch(
        self,
        data: np.ndarray,
        num_iterations: int = 10000,
        verbose: bool = True
    ):
        if self.som is None:
            self.initialize_som(data.shape[1])
        
        if self.som is None:
            raise RuntimeError("Failed to initialize SOM")
        
        logger.info("Training SOM using batch algorithm...")
        
        self.som.random_weights_init(data)
        
        start_time = time.time()
        self.som.train_batch(data, num_iterations, verbose=verbose)
        training_time = time.time() - start_time
        
        self.training_history['training_time'] = training_time
        self.is_trained = True
        
        logger.info(f"Batch training complete in {training_time:.2f} seconds")
        
        self.calculate_metrics(data)
    
    def calculate_metrics(self, data: np.ndarray):
        if not self.is_trained or self.som is None:
            logger.warning("SOM not trained yet")
            return
        
        logger.info("Calculating quality metrics...")
        
        qe = self.som.quantization_error(data)
        self.training_history['quantization_errors'].append(qe)
        
        te = self.som.topographic_error(data)
        self.training_history['topographic_errors'].append(te)
        
        logger.info(f"Quantization Error: {qe:.4f}")
        logger.info(f"Topographic Error: {te:.4f}")
        
        return {'quantization_error': qe, 'topographic_error': te}
    
    def get_winner_coordinates(self, data: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.som is None:
            raise ValueError("SOM not trained yet")
        
        winners = np.array([self.som.winner(x) for x in data])
        return winners
    
    def get_distance_map(self) -> np.ndarray:
        if not self.is_trained or self.som is None:
            raise ValueError("SOM not trained yet")
        
        return self.som.distance_map()
    
    def get_activation_response(self, data: np.ndarray) -> np.ndarray:
        if not self.is_trained or self.som is None:
            raise ValueError("SOM not trained yet")
        
        activation_map = np.zeros(self.grid_size)
        
        for x in data:
            winner = self.som.winner(x)
            activation_map[winner] += 1
        
        return activation_map
    
    def get_weights(self) -> np.ndarray:
        if not self.is_trained or self.som is None:
            raise ValueError("SOM not trained yet")
        
        return self.som.get_weights()
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        return self.get_winner_coordinates(data)
    
    def get_neuron_weights(self, x: int, y: int) -> np.ndarray:
        if not self.is_trained or self.som is None:
            raise ValueError("SOM not trained yet")
        
        weights = self.som.get_weights()
        return weights[x, y, :]
    
    def save_model(self, filepath: str = "data/models/som_model.pkl"):
        if not self.is_trained:
            logger.warning("SOM not trained yet. Nothing to save.")
            return
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'som': self.som,
            'grid_size': self.grid_size,
            'input_dim': self.input_dim,
            'sigma': self.sigma,
            'learning_rate': self.learning_rate,
            'neighborhood_function': self.neighborhood_function,
            'random_seed': self.random_seed,
            'training_history': self.training_history,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to: {filepath}")
    
    def load_model(self, filepath: str = "data/models/som_model.pkl"):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.som = model_data['som']
        self.grid_size = model_data['grid_size']
        self.input_dim = model_data['input_dim']
        self.sigma = model_data['sigma']
        self.learning_rate = model_data['learning_rate']
        self.neighborhood_function = model_data['neighborhood_function']
        self.random_seed = model_data['random_seed']
        self.training_history = model_data['training_history']
        self.is_trained = model_data['is_trained']
        
        logger.info(f"Model loaded from: {filepath}")
        logger.info(f"Grid size: {self.grid_size}")
        logger.info(f"Input dimension: {self.input_dim}")
    
    def get_training_summary(self) -> Dict:
        if not self.is_trained:
            return {'status': 'not_trained'}
        
        summary = {
            'status': 'trained',
            'grid_size': self.grid_size,
            'input_dim': self.input_dim,
            'training_time': self.training_history['training_time'],
            'final_quantization_error': self.training_history['quantization_errors'][-1] if self.training_history['quantization_errors'] else None,
            'final_topographic_error': self.training_history['topographic_errors'][-1] if self.training_history['topographic_errors'] else None,
        }
        
        return summary
    
    def plot_training_history(self, save_path: str = "visualizations/training_history.png"):
        if not self.training_history['iterations']:
            logger.warning("No training history to plot. Train with track_interval > 0.")
            return
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('SOM Training History', fontsize=16, fontweight='bold')
        
        iterations = self.training_history['iterations']
        
        ax1 = axes[0, 0]
        ax1.plot(iterations, self.training_history['quantization_errors'],
                 'b-', linewidth=2, label='Quantization Error')
        ax1.set_xlabel('Iterations', fontsize=11)
        ax1.set_ylabel('Quantization Error', fontsize=11)
        ax1.set_title('Quantization Error Over Time', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        ax2 = axes[0, 1]
        ax2.plot(iterations, self.training_history['topographic_errors'],
                 'r-', linewidth=2, label='Topographic Error')
        ax2.set_xlabel('Iterations', fontsize=11)
        ax2.set_ylabel('Topographic Error', fontsize=11)
        ax2.set_title('Topographic Error Over Time', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        ax3 = axes[1, 0]
        ax3.plot(iterations, self.training_history['learning_rates'],
                 'g-', linewidth=2, label='Learning Rate')
        ax3.set_xlabel('Iterations', fontsize=11)
        ax3.set_ylabel('Learning Rate', fontsize=11)
        ax3.set_title('Learning Rate Decay', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        ax4 = axes[1, 1]
        ax4.plot(iterations, self.training_history['sigmas'],
                 'm-', linewidth=2, label='Sigma (Neighborhood)')
        ax4.set_xlabel('Iterations', fontsize=11)
        ax4.set_ylabel('Sigma', fontsize=11)
        ax4.set_title('Neighborhood Radius Decay', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training history plot saved to: {save_path}")
        plt.close()
    
    def plot_convergence_analysis(self, save_path: str = "visualizations/convergence_analysis.png"):
        if not self.training_history['iterations']:
            logger.warning("No training history to plot. Train with track_interval > 0.")
            return
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        fig.suptitle('SOM Convergence Analysis', fontsize=16, fontweight='bold')
        
        iterations = self.training_history['iterations']
        qe = self.training_history['quantization_errors']
        te = self.training_history['topographic_errors']
        
        ax1 = axes[0]
        ax1_twin = ax1.twinx()
        
        line1 = ax1.plot(iterations, qe, 'b-', linewidth=2, label='Quantization Error')
        line2 = ax1_twin.plot(iterations, te, 'r-', linewidth=2, label='Topographic Error')
        
        ax1.set_xlabel('Iterations', fontsize=11)
        ax1.set_ylabel('Quantization Error', fontsize=11, color='b')
        ax1_twin.set_ylabel('Topographic Error', fontsize=11, color='r')
        ax1.set_title('Error Metrics Comparison', fontsize=12, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor='b')
        ax1_twin.tick_params(axis='y', labelcolor='r')
        ax1.grid(True, alpha=0.3)
        
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper right')
        
        ax2 = axes[1]
        if len(qe) > 1:
            qe_change = np.abs(np.diff(qe))
            te_change = np.abs(np.diff(te))
            iter_mid = [(iterations[i] + iterations[i+1]) / 2 for i in range(len(iterations)-1)]
            
            ax2.plot(iter_mid, qe_change, 'b-', linewidth=2, label='QE Change Rate', alpha=0.7)
            ax2.plot(iter_mid, te_change, 'r-', linewidth=2, label='TE Change Rate', alpha=0.7)
            ax2.set_xlabel('Iterations', fontsize=11)
            ax2.set_ylabel('Absolute Change', fontsize=11)
            ax2.set_title('Convergence Speed (Rate of Change)', fontsize=12, fontweight='bold')
            ax2.set_yscale('log')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Convergence analysis plot saved to: {save_path}")
        plt.close()