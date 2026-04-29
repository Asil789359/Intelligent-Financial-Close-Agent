"""
Isolation Forest implementation for anomaly detection in financial transactions
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class IsolationForestAnomalyDetector:
    """Isolation Forest based anomaly detector for financial transactions"""
    
    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        """
        Initialize the Isolation Forest detector
        
        Args:
            contamination: Expected proportion of anomalies in the dataset
            random_state: Random seed for reproducibility
        """
        self.contamination = contamination
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_fitted = False
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for anomaly detection
        
        Args:
            df: DataFrame containing financial transaction data
            
        Returns:
            DataFrame with engineered features
        """
        features = pd.DataFrame()
        
        # Amount-based features
        if 'amount' in df.columns:
            features['amount'] = df['amount']
            features['amount_log'] = np.log1p(np.abs(df['amount']))
            features['amount_zscore'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
        
        # Account-based features
        if 'account_id' in df.columns:
            account_counts = df['account_id'].value_counts()
            features['account_frequency'] = df['account_id'].map(account_counts)
            features['account_rarity'] = 1 / features['account_frequency']
        
        # Time-based features
        if 'posting_date' in df.columns:
            df['posting_date'] = pd.to_datetime(df['posting_date'])
            features['day_of_week'] = df['posting_date'].dt.dayofweek
            features['day_of_month'] = df['posting_date'].dt.day
            features['month'] = df['posting_date'].dt.month
            features['quarter'] = df['posting_date'].dt.quarter
        
        # Transaction pattern features
        if 'cost_center' in df.columns:
            cost_center_counts = df['cost_center'].value_counts()
            features['cost_center_frequency'] = df['cost_center'].map(cost_center_counts)
        
        if 'profit_center' in df.columns:
            profit_center_counts = df['profit_center'].value_counts()
            features['profit_center_frequency'] = df['profit_center'].map(profit_center_counts)
        
        # Text-based features if available
        text_columns = ['description', 'text', 'memo']
        for col in text_columns:
            if col in df.columns:
                features[f'{col}_length'] = df[col].astype(str).str.len()
                features[f'{col}_word_count'] = df[col].astype(str).str.split().str.len()
        
        # Fill missing values
        features = features.fillna(0)
        
        self.feature_names = features.columns.tolist()
        logger.info(f"Prepared {len(self.feature_names)} features for anomaly detection")
        
        return features
    
    def fit(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Train the Isolation Forest model
        
        Args:
            df: Training data
            
        Returns:
            Training metrics
        """
        # Prepare features
        features = self.prepare_features(df)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(features)
        
        # Split data for evaluation
        X_train, X_val = train_test_split(
            X_scaled, test_size=0.2, random_state=self.random_state
        )
        
        # Initialize and train model
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,
            max_samples='auto'
        )
        
        self.model.fit(X_train)
        self.is_fitted = True
        
        # Evaluate on validation set
        val_predictions = self.model.predict(X_val)
        val_scores = self.model.decision_function(X_val)
        
        # Calculate metrics
        anomaly_rate = np.mean(val_predictions == -1)
        avg_score = np.mean(val_scores)
        
        metrics = {
            'anomaly_rate': anomaly_rate,
            'average_anomaly_score': avg_score,
            'training_samples': len(X_train),
            'validation_samples': len(X_val),
            'feature_count': len(self.feature_names)
        }
        
        logger.info(f"Model trained successfully. Metrics: {metrics}")
        return metrics
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict anomalies in new data
        
        Args:
            df: New transaction data
            
        Returns:
            DataFrame with anomaly predictions and scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Prepare features
        features = self.prepare_features(df)
        
        # Ensure feature consistency
        for feature in self.feature_names:
            if feature not in features.columns:
                features[feature] = 0
        
        # Scale features
        X_scaled = self.scaler.transform(features[self.feature_names])
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        scores = self.model.decision_function(X_scaled)
        
        # Create results DataFrame
        results = df.copy()
        results['is_anomaly'] = predictions == -1
        results['anomaly_score'] = scores
        results['anomaly_confidence'] = np.abs(scores)
        
        return results
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance based on path lengths in isolation forest
        
        Returns:
            Dictionary of feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        # Calculate average path lengths for each feature
        # Note: This is a simplified approach as sklearn's IsolationForest
        # doesn't provide direct feature importance
        feature_importance = {}
        
        for i, feature in enumerate(self.feature_names):
            # Create synthetic data to isolate feature impact
            synthetic_data = np.zeros((100, len(self.feature_names)))
            synthetic_data[:, i] = np.random.normal(0, 1, 100)
            
            scores = self.model.decision_function(synthetic_data)
            feature_importance[feature] = np.mean(np.abs(scores))
        
        # Normalize importance scores
        total_importance = sum(feature_importance.values())
        if total_importance > 0:
            feature_importance = {
                k: v / total_importance 
                for k, v in feature_importance.items()
            }
        
        return feature_importance
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'contamination': self.contamination,
            'random_state': self.random_state
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.contamination = model_data['contamination']
        self.random_state = model_data['random_state']
        self.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
    
    def explain_anomaly(self, transaction_data: Dict[str, any]) -> Dict[str, any]:
        """
        Explain why a specific transaction is flagged as anomalous
        
        Args:
            transaction_data: Dictionary containing transaction details
            
        Returns:
            Explanation of anomaly detection results
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        # Convert to DataFrame
        df = pd.DataFrame([transaction_data])
        
        # Get prediction
        results = self.predict(df)
        
        if not results.iloc[0]['is_anomaly']:
            return {
                'is_anomaly': False,
                'explanation': 'Transaction appears normal'
            }
        
        # Prepare features for analysis
        features = self.prepare_features(df)
        X_scaled = self.scaler.transform(features[self.feature_names])
        
        # Find contributing features
        feature_contributions = {}
        for i, feature in enumerate(self.feature_names):
            # Check if feature value is unusual
            feature_value = features.iloc[0][feature]
            
            # Create baseline with feature set to mean
            baseline = X_scaled.copy()
            baseline[0, i] = 0  # Set to standardized mean
            
            # Compare scores
            original_score = self.model.decision_function(X_scaled)[0]
            baseline_score = self.model.decision_function(baseline)[0]
            
            contribution = abs(original_score - baseline_score)
            feature_contributions[feature] = contribution
        
        # Sort by contribution
        sorted_contributions = sorted(
            feature_contributions.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return {
            'is_anomaly': True,
            'anomaly_score': results.iloc[0]['anomaly_score'],
            'confidence': results.iloc[0]['anomaly_confidence'],
            'top_contributing_features': sorted_contributions[:5],
            'explanation': self._generate_explanation(sorted_contributions[:3])
        }
    
    def _generate_explanation(self, top_features: List[Tuple[str, float]]) -> str:
        """Generate human-readable explanation"""
        explanations = []
        
        for feature, contribution in top_features:
            if 'amount' in feature.lower():
                explanations.append("unusual transaction amount")
            elif 'account' in feature.lower():
                explanations.append("rarely used account")
            elif 'time' in feature.lower() or 'day' in feature.lower():
                explanations.append("unusual timing pattern")
            elif 'frequency' in feature.lower():
                explanations.append("unusual transaction frequency")
            else:
                explanations.append(f"unusual {feature}")
        
        if explanations:
            return f"Flagged due to: {', '.join(explanations)}"
        else:
            return "Anomalous pattern detected in transaction data"
