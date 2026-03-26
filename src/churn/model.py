import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, 
    roc_auc_score, 
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from typing import Dict, Optional


class ChurnModel:
    def __init__(self, config: Dict = None):
        self.config = config or {
            'test_size': 0.2,
            'random_state': 42,
            'n_estimators': 100,
        }
        self.model = None
        self.feature_names = None

    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        feature_names: list = None
    ) -> GradientBoostingClassifier:
        self.model = GradientBoostingClassifier(
            n_estimators=self.config.get('n_estimators', 100),
            random_state=self.config.get('random_state', 42)
        )
        
        self.model.fit(X_train, y_train)
        self.feature_names = feature_names
        
        return self.model

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict_proba(X)

    def evaluate(
        self, 
        X_test: np.ndarray, 
        y_test: np.ndarray,
        print_report: bool = True
    ) -> Dict:
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)[:, 1]
        
        if print_report:
            print("\nChurn Prediction Model Performance:")
            print(classification_report(y_test, y_pred))
            print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.3f}")
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1': f1_score(y_test, y_pred, average='weighted'),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
        }
        
        return metrics

    def get_feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        if self.feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(self.model.feature_importances_))]
        else:
            feature_names = self.feature_names
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df

    def save_model(self, filepath: str) -> None:
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'config': self.config
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str) -> GradientBoostingClassifier:
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.feature_names = model_data.get('feature_names')
        self.config = model_data.get('config', {})
        
        print(f"Model loaded from {filepath}")
        return self.model

    def get_top_predictors(self, n: int = 5) -> pd.DataFrame:
        importance_df = self.get_feature_importance()
        return importance_df.head(n)
