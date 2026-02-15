"""
Model evaluation and visualization for Player Market Value Predictor.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config


class ModelEvaluator:
    """Evaluate and visualize model performance."""
    
    def __init__(self, results: Dict, y_test: pd.Series, y_pred: np.ndarray, feature_cols: List[str]):
        self.results = results
        self.y_test = y_test
        self.y_pred = y_pred
        self.feature_cols = feature_cols
    
    def plot_predictions_vs_actual(self, save_path: str = None):
        """Plot predicted vs actual market values."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot
        ax1 = axes[0]
        ax1.scatter(self.y_test, self.y_pred, alpha=0.5, s=10)
        ax1.plot([0, self.y_test.max()], [0, self.y_test.max()], 'r--', lw=2)
        ax1.set_xlabel('Actual Market Value (M EUR)', fontsize=12)
        ax1.set_ylabel('Predicted Market Value (M EUR)', fontsize=12)
        ax1.set_title('Predicted vs Actual Market Values', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Residuals plot
        ax2 = axes[1]
        residuals = self.y_test - self.y_pred
        ax2.scatter(self.y_pred, residuals, alpha=0.5, s=10)
        ax2.axhline(y=0, color='r', linestyle='--', lw=2)
        ax2.set_xlabel('Predicted Market Value (M EUR)', fontsize=12)
        ax2.set_ylabel('Residuals (M EUR)', fontsize=12)
        ax2.set_title('Residuals Distribution', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_error_distribution(self, save_path: str = None):
        """Plot distribution of prediction errors."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        errors = self.y_test - self.y_pred
        abs_errors = np.abs(errors)
        pct_errors = (abs_errors / self.y_test) * 100
        
        # Absolute error distribution
        ax1 = axes[0]
        ax1.hist(abs_errors, bins=50, edgecolor='black', alpha=0.7)
        ax1.axvline(x=np.mean(abs_errors), color='r', linestyle='--', lw=2, label=f'Mean: {np.mean(abs_errors):.2f}M')
        ax1.axvline(x=np.median(abs_errors), color='g', linestyle='--', lw=2, label=f'Median: {np.median(abs_errors):.2f}M')
        ax1.set_xlabel('Absolute Error (M EUR)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Distribution of Absolute Errors', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Percentage error distribution
        ax2 = axes[1]
        ax2.hist(pct_errors, bins=50, edgecolor='black', alpha=0.7)
        ax2.axvline(x=np.mean(pct_errors), color='r', linestyle='--', lw=2, label=f'Mean: {np.mean(pct_errors):.1f}%')
        ax2.axvline(x=np.median(pct_errors), color='g', linestyle='--', lw=2, label=f'Median: {np.median(pct_errors):.1f}%')
        ax2.set_xlabel('Percentage Error (%)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Distribution of Percentage Errors', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_model_comparison(self, save_path: str = None):
        """Compare performance across all models."""
        model_names = list(self.results.keys())
        metrics = {
            'MAE': [self.results[m]['test_mae'] for m in model_names],
            'RMSE': [self.results[m]['test_rmse'] for m in model_names],
            'R²': [self.results[m]['test_r2'] for m in model_names]
        }
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        colors = plt.cm.viridis(np.linspace(0, 0.8, len(model_names)))
        
        # MAE
        ax1 = axes[0]
        bars1 = ax1.barh(model_names, metrics['MAE'], color=colors)
        ax1.set_xlabel('MAE (M EUR)', fontsize=12)
        ax1.set_title('Mean Absolute Error', fontsize=14)
        ax1.bar_label(bars1, fmt='%.2f', padding=3)
        ax1.grid(True, alpha=0.3, axis='x')
        
        # RMSE
        ax2 = axes[1]
        bars2 = ax2.barh(model_names, metrics['RMSE'], color=colors)
        ax2.set_xlabel('RMSE (M EUR)', fontsize=12)
        ax2.set_title('Root Mean Squared Error', fontsize=14)
        ax2.bar_label(bars2, fmt='%.2f', padding=3)
        ax2.grid(True, alpha=0.3, axis='x')
        
        # R²
        ax3 = axes[2]
        bars3 = ax3.barh(model_names, metrics['R²'], color=colors)
        ax3.set_xlabel('R² Score', fontsize=12)
        ax3.set_title('Coefficient of Determination', fontsize=14)
        ax3.bar_label(bars3, fmt='%.4f', padding=3)
        ax3.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, importance_df: pd.DataFrame, top_n: int = 20, save_path: str = None):
        """Plot feature importance."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        top_features = importance_df.head(top_n)
        
        colors = plt.cm.Blues(np.linspace(0.3, 1, len(top_features)))[::-1]
        
        bars = ax.barh(range(len(top_features)), top_features['importance'], color=colors)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'])
        ax.invert_yaxis()
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(f'Top {top_n} Most Important Features', fontsize=14)
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_value_distribution(self, y: pd.Series, save_path: str = None):
        """Plot distribution of market values."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Linear scale
        ax1 = axes[0]
        ax1.hist(y, bins=50, edgecolor='black', alpha=0.7)
        ax1.set_xlabel('Market Value (M EUR)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Distribution of Market Values (Linear Scale)', fontsize=14)
        ax1.axvline(x=y.mean(), color='r', linestyle='--', lw=2, label=f'Mean: {y.mean():.2f}M')
        ax1.axvline(x=y.median(), color='g', linestyle='--', lw=2, label=f'Median: {y.median():.2f}M')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Log scale
        ax2 = axes[1]
        y_positive = y[y > 0]
        ax2.hist(np.log10(y_positive + 0.01), bins=50, edgecolor='black', alpha=0.7)
        ax2.set_xlabel('Log10(Market Value + 0.01M EUR)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Distribution of Market Values (Log Scale)', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def generate_report(self) -> str:
        """Generate a text report of model performance."""
        report = []
        report.append("=" * 60)
        report.append("MODEL EVALUATION REPORT")
        report.append("=" * 60)
        
        for name, metrics in self.results.items():
            report.append(f"\n{name}:")
            report.append(f"  Train MAE:  {metrics['train_mae']:.2f}M EUR")
            report.append(f"  Test MAE:   {metrics['test_mae']:.2f}M EUR")
            report.append(f"  Train RMSE: {metrics['train_rmse']:.2f}M EUR")
            report.append(f"  Test RMSE:  {metrics['test_rmse']:.2f}M EUR")
            report.append(f"  Train R²:   {metrics['train_r2']:.4f}")
            report.append(f"  Test R²:    {metrics['test_r2']:.4f}")
            report.append(f"  Test MAPE:  {metrics['test_mape']:.1f}%")
        
        # Find best model
        best_name = min(self.results.keys(), key=lambda x: self.results[x]['test_mae'])
        report.append(f"\n{'=' * 60}")
        report.append(f"BEST MODEL: {best_name}")
        report.append(f"{'=' * 60}")
        
        return "\n".join(report)


def plot_shap_values(model, X_sample, save_path: str = None):
    """Plot SHAP values for model interpretation."""
    try:
        import shap
        
        print("Calculating SHAP values...")
        
        # Get the underlying model from pipeline if needed
        if hasattr(model, 'named_steps'):
            scaler = model.named_steps['scaler']
            underlying_model = model.named_steps['model']
            X_scaled = scaler.transform(X_sample)
        else:
            underlying_model = model
            X_scaled = X_sample
        
        # Create SHAP explainer
        if hasattr(underlying_model, 'predict'):
            explainer = shap.TreeExplainer(underlying_model) if hasattr(underlying_model, 'estimators_') else shap.LinearExplainer(underlying_model, X_scaled)
        
        shap_values = explainer.shap_values(X_scaled)
        
        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.title('SHAP Feature Importance', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"SHAP plot saved to {save_path}")
        
        plt.show()
        
        return shap_values
    
    except ImportError:
        print("SHAP not installed. Skipping SHAP analysis.")
        return None


if __name__ == "__main__":
    print("ModelEvaluator module loaded successfully.")
