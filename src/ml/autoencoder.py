"""
Autoencoder implementation for anomaly detection in financial transactions
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import logging
from typing import Dict, List, Tuple, Optional
import joblib

logger = logging.getLogger(__name__)


class FinancialAutoencoder:
    """Autoencoder for anomaly detection in financial transactions"""
    
    def __init__(
        self, 
        encoding_dim: int = 32,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 100,
        threshold_percentile: float = 95.0
    ):
        """
        Initialize the Autoencoder
        
        Args:
            encoding_dim: Dimension of the encoded representation
            learning_rate: Learning rate for training
            batch_size: Batch size for training
            epochs: Number of training epochs
            threshold_percentile: Percentile for anomaly threshold
        """
        self.encoding_dim = encoding_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.threshold_percentile = threshold_percentile
        
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.reconstruction_threshold = None
        self.is_fitted = False
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for autoencoder training
        
        Args:
            df: DataFrame containing financial transaction data
            
        Returns:
            DataFrame with engineered features
        """
        features = pd.DataFrame(index=df.index)
        
        # Numerical features
        numerical_features = ['amount', 'debit_amount', 'credit_amount', 'quantity']
        for feature in numerical_features:
            if feature in df.columns:
                features[feature] = pd.to_numeric(df[feature], errors='coerce').fillna(0)
                # Add log-transformed versions for skewed distributions
                if feature != 'quantity':
                    features[f'{feature}_log'] = np.log1p(np.abs(features[feature]))
        
        # Categorical features (one-hot encoded)
        categorical_features = ['account_category', 'cost_center', 'profit_center', 'company_code']
        for feature in categorical_features:
            if feature in df.columns:
                dummies = pd.get_dummies(df[feature], prefix=feature)
                features = pd.concat([features, dummies], axis=1)
        
        # Date/time features
        if 'posting_date' in df.columns:
            dates = pd.to_datetime(df['posting_date'])
            features['day_of_week'] = dates.dt.dayofweek
            features['day_of_month'] = dates.dt.day
            features['month'] = dates.dt.month
            features['quarter'] = dates.dt.quarter
            features['is_weekend'] = (dates.dt.dayofweek >= 5).astype(int)
            features['is_month_end'] = (dates.dt.day >= 28).astype(int)
        
        # Text features
        text_features = ['description', 'text']
        for feature in text_features:
            if feature in df.columns:
                text_data = df[feature].astype(str)
                features[f'{feature}_length'] = text_data.str.len()
                features[f'{feature}_word_count'] = text_data.str.split().str.len()
                features[f'{feature}_upper_ratio'] = (text_data.str.upper() == text_data).mean()
        
        # Financial ratio features
        if 'debit_amount' in df.columns and 'credit_amount' in df.columns:
            features['debit_credit_ratio'] = np.where(
                features['credit_amount'] != 0,
                features['debit_amount'] / features['credit_amount'],
                0
            )
        
        # Account frequency features
        if 'account_id' in df.columns:
            account_freq = df['account_id'].value_counts()
            features['account_frequency'] = df['account_id'].map(account_freq)
            features['account_rarity'] = 1 / features['account_frequency']
        
        # Fill missing values
        features = features.fillna(0)
        
        self.feature_names = features.columns.tolist()
        logger.info(f"Prepared {len(self.feature_names)} features for autoencoder")
        
        return features
    
    def build_model(self, input_dim: int) -> tf.keras.Model:
        """
        Build the autoencoder architecture
        
        Args:
            input_dim: Number of input features
            
        Returns:
            Compiled autoencoder model
        """
        # Encoder
        input_layer = layers.Input(shape=(input_dim,))
        
        # Progressive compression
        encoded = layers.Dense(128, activation='relu')(input_layer)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        # Decoder
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.Dropout(0.2)(decoded)
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.Dropout(0.2)(decoded)
        decoded = layers.Dense(input_dim, activation='linear')(decoded)
        
        # Autoencoder model
        autoencoder = models.Model(input_layer, decoded)
        
        # Compile model
        autoencoder.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return autoencoder
    
    def fit(self, df: pd.DataFrame, validation_split: float = 0.2) -> Dict[str, any]:
        """
        Train the autoencoder model
        
        Args:
            df: Training data
            validation_split: Fraction of data to use for validation
            
        Returns:
            Training metrics
        """
        # Prepare features
        features = self.prepare_features(df)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(features)
        
        # Split data
        X_train, X_val = train_test_split(
            X_scaled, test_size=validation_split, random_state=42
        )
        
        # Build model
        input_dim = X_train.shape[1]
        self.model = self.build_model(input_dim)
        
        # Train model
        history = self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                )
            ]
        )
        
        # Calculate reconstruction threshold
        train_reconstructions = self.model.predict(X_train, verbose=0)
        train_mse = np.mean(np.square(X_train - train_reconstructions), axis=1)
        self.reconstruction_threshold = np.percentile(
            train_mse, self.threshold_percentile
        )
        
        # Validate on validation set
        val_reconstructions = self.model.predict(X_val, verbose=0)
        val_mse = np.mean(np.square(X_val - val_reconstructions), axis=1)
        val_anomalies = val_mse > self.reconstruction_threshold
        anomaly_rate = np.mean(val_anomalies)
        
        self.is_fitted = True
        
        metrics = {
            'final_train_loss': history.history['loss'][-1],
            'final_val_loss': history.history['val_loss'][-1],
            'reconstruction_threshold': self.reconstruction_threshold,
            'validation_anomaly_rate': anomaly_rate,
            'training_samples': len(X_train),
            'validation_samples': len(X_val),
            'feature_count': len(self.feature_names)
        }
        
        logger.info(f"Autoencoder trained successfully. Metrics: {metrics}")
        return metrics
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict anomalies in new data
        
        Args:
            df: New transaction data
            
        Returns:
            DataFrame with anomaly predictions and reconstruction errors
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
        
        # Get reconstructions
        reconstructions = self.model.predict(X_scaled, verbose=0)
        
        # Calculate reconstruction error
        mse = np.mean(np.square(X_scaled - reconstructions), axis=1)
        
        # Make predictions
        is_anomaly = mse > self.reconstruction_threshold
        
        # Create results DataFrame
        results = df.copy()
        results['is_anomaly'] = is_anomaly
        results['reconstruction_error'] = mse
        results['anomaly_score'] = mse / self.reconstruction_threshold
        
        return results
    
    def get_reconstruction_details(self, df: pd.DataFrame, n_anomalies: int = 5) -> Dict[str, any]:
        """
        Get detailed reconstruction information for anomalies
        
        Args:
            df: Transaction data
            n_anomalies: Number of anomalies to analyze in detail
            
        Returns:
            Detailed reconstruction analysis
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        # Get predictions
        results = self.predict(df)
        anomalies = results[results['is_anomaly']].head(n_anomalies)
        
        if len(anomalies) == 0:
            return {'message': 'No anomalies found'}
        
        # Prepare features
        features = self.prepare_features(df)
        X_scaled = self.scaler.transform(features[self.feature_names])
        
        # Get reconstructions for all data
        reconstructions = self.model.predict(X_scaled, verbose=0)
        
        analysis = []
        for idx, anomaly_row in anomalies.iterrows():
            original_idx = df.index.get_loc(idx)
            original = X_scaled[original_idx]
            reconstructed = reconstructions[original_idx]
            
            # Calculate feature-wise errors
            feature_errors = {}
            for i, feature in enumerate(self.feature_names):
                error = abs(original[i] - reconstructed[i])
                feature_errors[feature] = error
            
            # Sort features by error
            sorted_errors = sorted(
                feature_errors.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            analysis.append({
                'transaction_index': idx,
                'reconstruction_error': anomaly_row['reconstruction_error'],
                'top_error_features': sorted_errors[:5],
                'anomaly_score': anomaly_row['anomaly_score']
            })
        
        return {
            'total_anomalies': len(results[results['is_anomaly']]),
            'analyzed_anomalies': len(analysis),
            'reconstruction_threshold': self.reconstruction_threshold,
            'detailed_analysis': analysis
        }
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        # Save Keras model
        model_filepath = filepath.replace('.pkl', '.h5')
        self.model.save(model_filepath)
        
        # Save other components
        other_data = {
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'reconstruction_threshold': self.reconstruction_threshold,
            'encoding_dim': self.encoding_dim,
            'threshold_percentile': self.threshold_percentile
        }
        
        joblib.dump(other_data, filepath)
        logger.info(f"Model saved to {filepath} and {model_filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        # Load other components
        other_data = joblib.load(filepath)
        
        self.scaler = other_data['scaler']
        self.feature_names = other_data['feature_names']
        self.reconstruction_threshold = other_data['reconstruction_threshold']
        self.encoding_dim = other_data['encoding_dim']
        self.threshold_percentile = other_data['threshold_percentile']
        
        # Load Keras model
        model_filepath = filepath.replace('.pkl', '.h5')
        self.model = tf.keras.models.load_model(model_filepath)
        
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
        
        # Prepare features
        features = self.prepare_features(df)
        X_scaled = self.scaler.transform(features[self.feature_names])
        
        # Get reconstruction
        reconstruction = self.model.predict(X_scaled, verbose=0)[0]
        
        # Calculate feature-wise errors
        feature_errors = {}
        for i, feature in enumerate(self.feature_names):
            error = abs(X_scaled[0][i] - reconstruction[i])
            feature_errors[feature] = error
        
        # Sort by error
        sorted_errors = sorted(
            feature_errors.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return {
            'is_anomaly': True,
            'reconstruction_error': results.iloc[0]['reconstruction_error'],
            'anomaly_score': results.iloc[0]['anomaly_score'],
            'threshold': self.reconstruction_threshold,
            'top_error_features': sorted_errors[:5],
            'explanation': self._generate_explanation(sorted_errors[:3])
        }
    
    def _generate_explanation(self, top_errors: List[Tuple[str, float]]) -> str:
        """Generate human-readable explanation"""
        explanations = []
        
        for feature, error in top_errors:
            if 'amount' in feature.lower():
                explanations.append("unusual transaction amount pattern")
            elif 'account' in feature.lower():
                explanations.append("unusual account usage pattern")
            elif 'time' in feature.lower() or 'day' in feature.lower():
                explanations.append("unusual timing pattern")
            elif 'ratio' in feature.lower():
                explanations.append("unusual financial ratio")
            else:
                explanations.append(f"unusual {feature} pattern")
        
        if explanations:
            return f"Flagged due to: {', '.join(explanations)}"
        else:
            return "Anomalous pattern detected in transaction reconstruction"
