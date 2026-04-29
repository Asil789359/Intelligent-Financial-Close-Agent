"""
Feature engineering utilities for financial transaction analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class FinancialFeatureEngineer:
    """Feature engineering for financial transaction data"""
    
    def __init__(self):
        self.feature_stats = {}
        self.categorical_encoders = {}
    
    def extract_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract amount-based features"""
        features = pd.DataFrame(index=df.index)
        
        if 'amount' in df.columns:
            amounts = pd.to_numeric(df['amount'], errors='coerce').fillna(0)
            
            # Basic amount features
            features['amount'] = amounts
            features['amount_abs'] = np.abs(amounts)
            features['amount_log'] = np.log1p(np.abs(amounts))
            features['amount_sqrt'] = np.sqrt(np.abs(amounts))
            
            # Statistical features
            features['amount_zscore'] = (amounts - amounts.mean()) / amounts.std()
            features['amount_percentile'] = amounts.rank(pct=True)
            
            # Sign features
            features['is_debit'] = (amounts > 0).astype(int)
            features['is_credit'] = (amounts < 0).astype(int)
            features['is_zero'] = (amounts == 0).astype(int)
            
            # Round amount features
            features['is_round_amount'] = (amounts % 1 == 0).astype(int)
            features['is_large_round'] = ((amounts % 100 == 0) & (amounts != 0)).astype(int)
        
        # Debit/Credit specific features
        if 'debit_amount' in df.columns:
            debit = pd.to_numeric(df['debit_amount'], errors='coerce').fillna(0)
            features['debit_amount'] = debit
            features['debit_amount_log'] = np.log1p(debit)
        
        if 'credit_amount' in df.columns:
            credit = pd.to_numeric(df['credit_amount'], errors='coerce').fillna(0)
            features['credit_amount'] = credit
            features['credit_amount_log'] = np.log1p(credit)
        
        # Ratio features
        if 'debit_amount' in features.columns and 'credit_amount' in features.columns:
            features['debit_credit_ratio'] = np.where(
                features['credit_amount'] != 0,
                features['debit_amount'] / features['credit_amount'],
                0
            )
            features['credit_debit_ratio'] = np.where(
                features['debit_amount'] != 0,
                features['credit_amount'] / features['debit_amount'],
                0
            )
        
        return features
    
    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based features"""
        features = pd.DataFrame(index=df.index)
        
        date_columns = ['posting_date', 'document_date', 'entry_date']
        
        for date_col in date_columns:
            if date_col in df.columns:
                dates = pd.to_datetime(df[date_col], errors='coerce')
                
                # Basic temporal features
                features[f'{date_col}_year'] = dates.dt.year
                features[f'{date_col}_month'] = dates.dt.month
                features[f'{date_col}_day'] = dates.dt.day
                features[f'{date_col}_dayofweek'] = dates.dt.dayofweek
                features[f'{date_col}_quarter'] = dates.dt.quarter
                
                # Cyclical encoding
                features[f'{date_col}_month_sin'] = np.sin(2 * np.pi * dates.dt.month / 12)
                features[f'{date_col}_month_cos'] = np.cos(2 * np.pi * dates.dt.month / 12)
                features[f'{date_col}_day_sin'] = np.sin(2 * np.pi * dates.dt.day / 31)
                features[f'{date_col}_day_cos'] = np.cos(2 * np.pi * dates.dt.day / 31)
                features[f'{date_col}_dow_sin'] = np.sin(2 * np.pi * dates.dt.dayofweek / 7)
                features[f'{date_col}_dow_cos'] = np.cos(2 * np.pi * dates.dt.dayofweek / 7)
                
                # Special date indicators
                features[f'{date_col}_is_weekend'] = (dates.dt.dayofweek >= 5).astype(int)
                features[f'{date_col}_is_month_end'] = (dates.dt.day >= 28).astype(int)
                features[f'{date_col}_is_month_start'] = (dates.dt.day <= 3).astype(int)
                features[f'{date_col}_is_quarter_end'] = (
                    dates.dt.month.isin([3, 6, 9, 12]) & 
                    (dates.dt.day >= 28)
                ).astype(int)
                
                # Break features only for posting_date
                if date_col == 'posting_date' and len(dates) > 1:
                    dates_sorted = dates.sort_values()
                    time_diffs = dates_sorted.diff().dt.days
                    features[f'{date_col}_days_since_prev'] = time_diffs.reindex(dates.index).fillna(0)
        
        return features
    
    def extract_account_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract account-based features"""
        features = pd.DataFrame(index=df.index)
        
        # Account frequency features
        account_columns = ['account_id', 'gl_account', 'cost_center', 'profit_center']
        
        for col in account_columns:
            if col in df.columns:
                # Frequency encoding
                value_counts = df[col].value_counts()
                features[f'{col}_frequency'] = df[col].map(value_counts)
                features[f'{col}_rarity'] = 1 / features[f'{col}_frequency']
                
                # Binary encoding for high-frequency accounts
                high_freq_threshold = value_counts.quantile(0.9)
                features[f'{col}_is_high_freq'] = (df[col].map(value_counts) >= high_freq_threshold).astype(int)
                
                # Binary encoding for low-frequency accounts
                low_freq_threshold = value_counts.quantile(0.1)
                features[f'{col}_is_low_freq'] = (df[col].map(value_counts) <= low_freq_threshold).astype(int)
        
        # Account category features
        if 'account_category' in df.columns:
            dummies = pd.get_dummies(df['account_category'], prefix='acc_cat')
            features = pd.concat([features, dummies], axis=1)
        
        return features
    
    def extract_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract text-based features"""
        features = pd.DataFrame(index=df.index)
        
        text_columns = ['description', 'text', 'memo', 'reference']
        
        for col in text_columns:
            if col in df.columns:
                text_data = df[col].astype(str)
                
                # Basic text features
                features[f'{col}_length'] = text_data.str.len()
                features[f'{col}_word_count'] = text_data.str.split().str.len()
                features[f'{col}_char_count'] = text_data.str.len()
                
                # Case features
                features[f'{col}_upper_ratio'] = (text_data.str.upper() == text_data).mean()
                features[f'{col}_lower_ratio'] = (text_data.str.lower() == text_data).mean()
                features[f'{col}_title_ratio'] = (text_data.str.title() == text_data).mean()
                
                # Punctuation features
                features[f'{col}_punct_count'] = text_data.str.count(r'[^\w\s]')
                features[f'{col}_digit_count'] = text_data.str.count(r'\d')
                features[f'{col}_space_count'] = text_data.str.count(r'\s')
                
                # Special character features
                features[f'{col}_has_numbers'] = (text_data.str.contains(r'\d')).astype(int)
                features[f'{col}_has_special_chars'] = (text_data.str.contains(r'[^\w\s]')).astype(int)
        
        return features
    
    def extract_business_rules_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract business rule-based features"""
        features = pd.DataFrame(index=df.index)
        
        # Amount and account combinations
        if 'amount' in df.columns and 'account_id' in df.columns:
            amounts = pd.to_numeric(df['amount'], errors='coerce').fillna(0)
            
            # Unusual amount for account type
            account_amount_stats = df.groupby('account_id')['amount'].agg(['mean', 'std'])
            features['account_amount_deviation'] = df.apply(
                lambda row: abs(row['amount'] - account_amount_stats.loc[row['account_id'], 'mean']) /
                           (account_amount_stats.loc[row['account_id'], 'std'] + 1e-8),
                axis=1
            )
        
        # Cross-field validation features
        if 'debit_amount' in df.columns and 'credit_amount' in df.columns:
            debit = pd.to_numeric(df['debit_amount'], errors='coerce').fillna(0)
            credit = pd.to_numeric(df['credit_amount'], errors='coerce').fillna(0)
            
            features['debit_credit_balance'] = (debit == credit).astype(int)
            features['debit_credit_diff'] = np.abs(debit - credit)
            features['has_both_debit_credit'] = ((debit > 0) & (credit > 0)).astype(int)
        
        # Document number patterns
        if 'document_number' in df.columns:
            doc_nums = df['document_number'].astype(str)
            features['doc_num_length'] = doc_nums.str.len()
            features['doc_num_has_alpha'] = doc_nums.str.contains('[A-Za-z]').astype(int)
            features['doc_num_has_special'] = doc_nums.str.contains('[^\w]').astype(int)
        
        return features
    
    def extract_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract statistical features for rolling windows"""
        features = pd.DataFrame(index=df.index)
        
        if 'posting_date' in df.columns and 'amount' in df.columns:
            df_sorted = df.copy()
            df_sorted['posting_date'] = pd.to_datetime(df_sorted['posting_date'])
            df_sorted = df_sorted.sort_values('posting_date')
            
            amounts = pd.to_numeric(df_sorted['amount'], errors='coerce').fillna(0)
            
            # Rolling statistics
            windows = [7, 14, 30]  # days
            
            for window in windows:
                rolling_mean = amounts.rolling(window=window, min_periods=1).mean()
                rolling_std = amounts.rolling(window=window, min_periods=1).std()
                
                features[f'amount_rolling_mean_{window}d'] = rolling_mean.reindex(df.index)
                features[f'amount_rolling_std_{window}d'] = rolling_std.reindex(df.index).fillna(0)
                features[f'amount_zscore_rolling_{window}d'] = (
                    (amounts - rolling_mean) / (rolling_std + 1e-8)
                ).reindex(df.index)
        
        return features
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit encoders and transform data
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        all_features = []
        
        # Extract all feature types
        amount_features = self.extract_amount_features(df)
        temporal_features = self.extract_temporal_features(df)
        account_features = self.extract_account_features(df)
        text_features = self.extract_text_features(df)
        business_features = self.extract_business_rules_features(df)
        statistical_features = self.extract_statistical_features(df)
        
        # Combine all features
        all_features = [
            amount_features, temporal_features, account_features,
            text_features, business_features, statistical_features
        ]
        
        # Concatenate all features
        result = pd.concat(all_features, axis=1)
        
        # Store feature statistics for later use
        self.feature_stats = {
            'feature_names': result.columns.tolist(),
            'feature_counts': len(result.columns)
        }
        
        logger.info(f"Engineered {len(result.columns)} features from {len(df)} records")
        
        return result
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted encoders
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        if not self.feature_stats:
            raise ValueError("Must call fit_transform first")
        
        # Extract features (same as fit_transform but without storing stats)
        all_features = []
        
        amount_features = self.extract_amount_features(df)
        temporal_features = self.extract_temporal_features(df)
        account_features = self.extract_account_features(df)
        text_features = self.extract_text_features(df)
        business_features = self.extract_business_rules_features(df)
        statistical_features = self.extract_statistical_features(df)
        
        all_features = [
            amount_features, temporal_features, account_features,
            text_features, business_features, statistical_features
        ]
        
        result = pd.concat(all_features, axis=1)
        
        # Ensure consistent feature ordering
        expected_features = self.feature_stats['feature_names']
        for feature in expected_features:
            if feature not in result.columns:
                result[feature] = 0
        
        # Reorder columns to match training data
        result = result[expected_features]
        
        return result
    
    def get_feature_importance_groups(self) -> Dict[str, List[str]]:
        """Get feature groups for importance analysis"""
        if not self.feature_stats:
            return {}
        
        feature_names = self.feature_stats['feature_names']
        groups = {
            'amount_features': [f for f in feature_names if 'amount' in f.lower()],
            'temporal_features': [f for f in feature_names if any(x in f.lower() for x in ['date', 'day', 'month', 'quarter'])],
            'account_features': [f for f in feature_names if any(x in f.lower() for x in ['account', 'center'])],
            'text_features': [f for f in feature_names if any(x in f.lower() for x in ['length', 'word', 'char', 'punct'])],
            'business_features': [f for f in feature_names if any(x in f.lower() for x in ['balance', 'deviation', 'doc_num'])],
            'statistical_features': [f for f in feature_names if 'rolling' in f.lower()]
        }
        
        return groups
