"""
Compliance risk flagging system for financial transactions
"""

import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from typing import Dict, List, Tuple, Optional, Any
import logging
import re
from src.integration.data_models import ComplianceRisk, RiskLevel, AnomalyType

logger = logging.getLogger(__name__)


class ComplianceRiskEngine:
    """Compliance risk assessment and flagging system"""
    
    def __init__(self):
        """Initialize the compliance risk engine"""
        self.compliance_rules = self._initialize_compliance_rules()
        self.risk_thresholds = self._initialize_risk_thresholds()
        self.sanctioned_lists = self._load_sanctioned_lists()
        self.high_risk_countries = self._load_high_risk_countries()
    
    def _initialize_compliance_rules(self) -> Dict[str, Any]:
        """Initialize compliance rules"""
        return {
            'amount_limits': {
                'cash_transaction_limit': 10000.0,
                'wire_transfer_limit': 25000.0,
                'suspicious_amount_threshold': 50000.0,
                'round_amount_threshold': 1000.0
            },
            'time_patterns': {
                'business_hours_start': 9,
                'business_hours_end': 17,
                'weekend_restriction': True,
                'holiday_restriction': True,
                'after_hours_threshold': 10000.0
            },
            'account_patterns': {
                'dormant_account_days': 365,
                'new_account_days': 30,
                'high_frequency_threshold': 100,
                'unusual_account_types': ['SUSP', 'TEMP', 'HOLD']
            },
            'transaction_patterns': {
                'rapid_succession_minutes': 5,
                'same_amount_frequency': 3,
                'round_amount_frequency': 5,
                'description_length_min': 5,
                'description_length_max': 200
            },
            'geographic_restrictions': {
                'prohibited_countries': ['XX', 'YY'],  # Placeholder country codes
                'high_risk_threshold': 25000.0
            },
            'segregation_of_duties': {
                'same_user_post_approve': True,
                'same_day_post_approve_hours': 8,
                'critical_amount_threshold': 50000.0
            }
        }
    
    def _initialize_risk_thresholds(self) -> Dict[str, Dict[str, float]]:
        """Initialize risk level thresholds"""
        return {
            'LOW': {'min_score': 0.0, 'max_score': 0.3},
            'MEDIUM': {'min_score': 0.3, 'max_score': 0.6},
            'HIGH': {'min_score': 0.6, 'max_score': 0.8},
            'CRITICAL': {'min_score': 0.8, 'max_score': 1.0}
        }
    
    def _load_sanctioned_lists(self) -> Dict[str, List[str]]:
        """Load sanctioned entity lists (placeholder)"""
        # In production, this would load from official sources
        return {
            'individuals': ['SANCTIONED_PERSON_1', 'SANCTIONED_PERSON_2'],
            'entities': ['SANCTIONED_COMPANY_1', 'SANCTIONED_COMPANY_2'],
            'countries': ['SANCTIONED_COUNTRY_1', 'SANCTIONED_COUNTRY_2']
        }
    
    def _load_high_risk_countries(self) -> List[str]:
        """Load high-risk country list"""
        # In production, this would load from regulatory sources
        return ['HIGH_RISK_1', 'HIGH_RISK_2', 'HIGH_RISK_3']
    
    def assess_transaction_compliance(
        self, 
        transaction: Dict[str, Any],
        historical_context: Optional[pd.DataFrame] = None
    ) -> List[ComplianceRisk]:
        """
        Assess compliance risks for a single transaction
        
        Args:
            transaction: Transaction data
            historical_context: Historical transaction data for context
            
        Returns:
            List of compliance risks
        """
        risks = []
        
        # Amount-related compliance checks
        amount_risks = self._check_amount_compliance(transaction)
        risks.extend(amount_risks)
        
        # Time-related compliance checks
        time_risks = self._check_time_compliance(transaction)
        risks.extend(time_risks)
        
        # Account-related compliance checks
        account_risks = self._check_account_compliance(transaction, historical_context)
        risks.extend(account_risks)
        
        # Transaction pattern checks
        pattern_risks = self._check_transaction_patterns(transaction, historical_context)
        risks.extend(pattern_risks)
        
        # Geographic compliance checks
        geo_risks = self._check_geographic_compliance(transaction)
        risks.extend(geo_risks)
        
        # Segregation of duties checks
        sod_risks = self._check_segregation_of_duties(transaction)
        risks.extend(sod_risks)
        
        # Sanctions screening
        sanctions_risks = self._check_sanctions(transaction)
        risks.extend(sanctions_risks)
        
        # Documentation checks
        doc_risks = self._check_documentation_compliance(transaction)
        risks.extend(doc_risks)
        
        return risks
    
    def assess_batch_compliance(
        self, 
        transactions: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Assess compliance risks for a batch of transactions
        
        Args:
            transactions: DataFrame of transactions
            
        Returns:
            Compliance assessment summary
        """
        all_risks = []
        transaction_risks = {}
        
        for idx, transaction in transactions.iterrows():
            risks = self.assess_transaction_compliance(transaction.to_dict(), transactions)
            all_risks.extend(risks)
            transaction_risks[idx] = risks
        
        # Calculate batch-level metrics
        total_transactions = len(transactions)
        flagged_transactions = len([k for k, v in transaction_risks.items() if v])
        
        risk_summary = {
            'total_transactions': total_transactions,
            'flagged_transactions': flagged_transactions,
            'flagging_rate': flagged_transactions / total_transactions if total_transactions > 0 else 0,
            'total_risks': len(all_risks),
            'risks_by_level': self._categorize_risks_by_level(all_risks),
            'risks_by_type': self._categorize_risks_by_type(all_risks),
            'high_priority_risks': [r for r in all_risks if r.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]],
            'transaction_risks': transaction_risks
        }
        
        return risk_summary
    
    def _check_amount_compliance(self, transaction: Dict[str, Any]) -> List[ComplianceRisk]:
        """Check amount-related compliance rules"""
        risks = []
        amount = abs(float(transaction.get('amount', 0)))
        
        # Cash transaction limit
        if transaction.get('payment_method') == 'CASH' and amount > self.compliance_rules['amount_limits']['cash_transaction_limit']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='CASH_TRANSACTION_LIMIT',
                risk_level=RiskLevel.HIGH if amount > 50000 else RiskLevel.MEDIUM,
                risk_score=min(amount / 100000, 1.0),
                rule_violated='Cash transaction limit exceeded',
                description=f'Cash transaction of ${amount:,.2f} exceeds limit of ${self.compliance_rules["amount_limits"]["cash_transaction_limit"]:,.2f}',
                recommendation='Verify cash transaction legitimacy and obtain proper documentation'
            ))
        
        # Wire transfer limit
        if transaction.get('payment_method') == 'WIRE' and amount > self.compliance_rules['amount_limits']['wire_transfer_limit']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='WIRE_TRANSFER_LIMIT',
                risk_level=RiskLevel.MEDIUM,
                risk_score=min(amount / 100000, 1.0),
                rule_violated='Wire transfer limit exceeded',
                description=f'Wire transfer of ${amount:,.2f} exceeds limit of ${self.compliance_rules["amount_limits"]["wire_transfer_limit"]:,.2f}',
                recommendation='Verify wire transfer recipient and purpose'
            ))
        
        # Suspicious amount threshold
        if amount > self.compliance_rules['amount_limits']['suspicious_amount_threshold']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='SUSPICIOUS_AMOUNT',
                risk_level=RiskLevel.HIGH,
                risk_score=min(amount / 200000, 1.0),
                rule_violated='Suspicious amount threshold exceeded',
                description=f'Transaction amount of ${amount:,.2f} exceeds suspicious threshold',
                recommendation='Enhanced due diligence required for this transaction'
            ))
        
        # Round amount patterns
        if amount % self.compliance_rules['amount_limits']['round_amount_threshold'] == 0 and amount > 0:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='ROUND_AMOUNT_PATTERN',
                risk_level=RiskLevel.LOW,
                risk_score=0.3,
                rule_violated='Round amount pattern detected',
                description=f'Transaction amount ${amount:,.2f} is a round amount',
                recommendation='Review if round amount is appropriate for transaction type'
            ))
        
        return risks
    
    def _check_time_compliance(self, transaction: Dict[str, Any]) -> List[ComplianceRisk]:
        """Check time-related compliance rules"""
        risks = []
        
        if 'posting_date' not in transaction:
            return risks
        
        posting_date = pd.to_datetime(transaction['posting_date'])
        posting_hour = posting_date.hour
        posting_day = posting_date.dayofweek
        amount = abs(float(transaction.get('amount', 0)))
        
        # After-hours transactions
        if posting_hour < self.compliance_rules['time_patterns']['business_hours_start'] or \
           posting_hour > self.compliance_rules['time_patterns']['business_hours_end']:
            
            if amount > self.compliance_rules['time_patterns']['after_hours_threshold']:
                risk_level = RiskLevel.HIGH if amount > 50000 else RiskLevel.MEDIUM
                risks.append(ComplianceRisk(
                    transaction_id=str(transaction.get('document_number', '')),
                    risk_type='AFTER_HOURS_TRANSACTION',
                    risk_level=risk_level,
                    risk_score=min(amount / 100000, 1.0),
                    rule_violated='After-hours transaction with significant amount',
                    description=f'Transaction of ${amount:,.2f} posted at {posting_hour}:00 outside business hours',
                    recommendation='Verify business justification for after-hours posting'
                ))
        
        # Weekend transactions
        if self.compliance_rules['time_patterns']['weekend_restriction'] and posting_day >= 5:
            if amount > 10000:
                risks.append(ComplianceRisk(
                    transaction_id=str(transaction.get('document_number', '')),
                    risk_type='WEEKEND_TRANSACTION',
                    risk_level=RiskLevel.MEDIUM,
                    risk_score=min(amount / 50000, 1.0),
                    rule_violated='Weekend transaction detected',
                    description=f'Transaction of ${amount:,.2f} posted on weekend',
                    recommendation='Verify weekend posting authorization'
                ))
        
        return risks
    
    def _check_account_compliance(
        self, 
        transaction: Dict[str, Any], 
        historical_context: Optional[pd.DataFrame] = None
    ) -> List[ComplianceRisk]:
        """Check account-related compliance rules"""
        risks = []
        account_id = transaction.get('gl_account', '')
        
        # Unusual account types
        if account_id in self.compliance_rules['account_patterns']['unusual_account_types']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='UNUSUAL_ACCOUNT_TYPE',
                risk_level=RiskLevel.HIGH,
                risk_score=0.8,
                rule_violated='Transaction to unusual account type',
                description=f'Transaction to account {account_id} which is an unusual account type',
                recommendation='Verify business purpose for using this account type'
            ))
        
        if historical_context is not None:
            account_history = historical_context[historical_context['gl_account'] == account_id]
            
            if len(account_history) > 0:
                # Check for dormant account
                last_transaction_date = account_history['posting_date'].max()
                days_since_last = (pd.to_datetime(transaction['posting_date']) - last_transaction_date).days
                
                if days_since_last > self.compliance_rules['account_patterns']['dormant_account_days']:
                    risks.append(ComplianceRisk(
                        transaction_id=str(transaction.get('document_number', '')),
                        risk_type='DORMANT_ACCOUNT_ACTIVITY',
                        risk_level=RiskLevel.MEDIUM,
                        risk_score=min(days_since_last / 1000, 1.0),
                        rule_violated='Activity in dormant account',
                        description=f'Transaction to account dormant for {days_since_last} days',
                        recommendation='Verify account reactivation authorization'
                    ))
                
                # Check for high frequency
                recent_transactions = account_history[
                    account_history['posting_date'] >= (pd.to_datetime(transaction['posting_date']) - timedelta(days=30))
                ]
                
                if len(recent_transactions) > self.compliance_rules['account_patterns']['high_frequency_threshold']:
                    risks.append(ComplianceRisk(
                        transaction_id=str(transaction.get('document_number', '')),
                        risk_type='HIGH_FREQUENCY_ACCOUNT',
                        risk_level=RiskLevel.MEDIUM,
                        risk_score=min(len(recent_transactions) / 200, 1.0),
                        rule_violated='High transaction frequency for account',
                        description=f'Account has {len(recent_transactions)} transactions in last 30 days',
                        recommendation='Review account activity patterns'
                    ))
        
        return risks
    
    def _check_transaction_patterns(
        self, 
        transaction: Dict[str, Any], 
        historical_context: Optional[pd.DataFrame] = None
    ) -> List[ComplianceRisk]:
        """Check transaction pattern compliance"""
        risks = []
        
        if historical_context is None:
            return risks
        
        posting_date = pd.to_datetime(transaction['posting_date'])
        amount = abs(float(transaction.get('amount', 0)))
        
        # Check for rapid succession transactions
        recent_transactions = historical_context[
            (historical_context['posting_date'] >= (posting_date - timedelta(minutes=self.compliance_rules['transaction_patterns']['rapid_succession_minutes']))) &
            (historical_context['posting_date'] < posting_date)
        ]
        
        if len(recent_transactions) >= 3:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='RAPID_SUCCESSION',
                risk_level=RiskLevel.MEDIUM,
                risk_score=min(len(recent_transactions) / 10, 1.0),
                rule_violated='Multiple transactions in rapid succession',
                description=f'{len(recent_transactions)} transactions in last {self.compliance_rules["transaction_patterns"]["rapid_succession_minutes"]} minutes',
                recommendation='Review for potential automated processing errors'
            ))
        
        # Check for same amount patterns
        same_amount_transactions = historical_context[
            (historical_context['amount'].abs() == amount) &
            (historical_context['posting_date'] >= (posting_date - timedelta(days=7)))
        ]
        
        if len(same_amount_transactions) >= self.compliance_rules['transaction_patterns']['same_amount_frequency']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='REPEATED_AMOUNT',
                risk_level=RiskLevel.LOW,
                risk_score=min(len(same_amount_transactions) / 10, 1.0),
                rule_violated='Repeated transaction amount pattern',
                description=f'Amount ${amount:,.2f} appears {len(same_amount_transactions)} times in last 7 days',
                recommendation='Verify if pattern is legitimate or indicates automated processing'
            ))
        
        return risks
    
    def _check_geographic_compliance(self, transaction: Dict[str, Any]) -> List[ComplianceRisk]:
        """Check geographic compliance rules"""
        risks = []
        amount = abs(float(transaction.get('amount', 0)))
        
        # Check for prohibited countries
        country = transaction.get('country_code', '')
        if country in self.compliance_rules['geographic_restrictions']['prohibited_countries']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='PROHIBITED_COUNTRY',
                risk_level=RiskLevel.CRITICAL,
                risk_score=1.0,
                rule_violated='Transaction to/from prohibited country',
                description=f'Transaction involves prohibited country {country}',
                recommendation='Block transaction and report to compliance officer'
            ))
        
        # Check for high-risk countries
        if country in self.high_risk_countries and amount > self.compliance_rules['geographic_restrictions']['high_risk_threshold']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='HIGH_RISK_COUNTRY',
                risk_level=RiskLevel.HIGH,
                risk_score=min(amount / 100000, 1.0),
                rule_violated='High-value transaction to high-risk country',
                description=f'Transaction of ${amount:,.2f} to high-risk country {country}',
                recommendation='Enhanced due diligence and documentation required'
            ))
        
        return risks
    
    def _check_segregation_of_duties(self, transaction: Dict[str, Any]) -> List[ComplianceRisk]:
        """Check segregation of duties compliance"""
        risks = []
        amount = abs(float(transaction.get('amount', 0)))
        posted_by = transaction.get('username', '')
        approved_by = transaction.get('approved_by', '')
        posting_date = pd.to_datetime(transaction.get('posting_date', datetime.now()))
        approval_date = pd.to_datetime(transaction.get('approval_date', datetime.now()))
        
        # Same user posting and approving
        if posted_by == approved_by and amount > self.compliance_rules['segregation_of_duties']['critical_amount_threshold']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='SEGREGATION_OF_DUTIES',
                risk_level=RiskLevel.HIGH,
                risk_score=0.9,
                rule_violated='Same user posted and approved transaction',
                description=f'User {posted_by} both posted and approved transaction of ${amount:,.2f}',
                recommendation='Require separate approval authority'
            ))
        
        # Same day posting and approval
        time_diff = (approval_date - posting_date).total_seconds() / 3600  # hours
        if time_diff < self.compliance_rules['segregation_of_duties']['same_day_post_approve_hours'] and amount > 25000:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='RAPID_APPROVAL',
                risk_level=RiskLevel.MEDIUM,
                risk_score=max(0, 1 - time_diff / 24),
                rule_violated='Transaction approved too quickly after posting',
                description=f'Transaction approved {time_diff:.1f} hours after posting',
                recommendation='Verify proper review process was followed'
            ))
        
        return risks
    
    def _check_sanctions(self, transaction: Dict[str, Any]) -> List[ComplianceRisk]:
        """Check against sanctions lists"""
        risks = []
        
        # Check vendor/customer names against sanctions list
        vendor_name = str(transaction.get('vendor_name', '')).upper()
        customer_name = str(transaction.get('customer_name', '')).upper()
        
        for sanctioned_entity in self.sanctioned_lists['entities']:
            if sanctioned_entity in vendor_name or sanctioned_entity in customer_name:
                risks.append(ComplianceRisk(
                    transaction_id=str(transaction.get('document_number', '')),
                    risk_type='SANCTIONS_HIT',
                    risk_level=RiskLevel.CRITICAL,
                    risk_score=1.0,
                    rule_violated='Transaction with sanctioned entity',
                    description=f'Transaction involves sanctioned entity: {sanctioned_entity}',
                    recommendation='Block transaction and report to compliance officer immediately'
                ))
        
        return risks
    
    def _check_documentation_compliance(self, transaction: Dict[str, Any]) -> List[ComplianceRisk]:
        """Check documentation compliance"""
        risks = []
        
        # Check description length
        description = str(transaction.get('item_text', '')).strip()
        desc_length = len(description)
        
        if desc_length < self.compliance_rules['transaction_patterns']['description_length_min']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='INSUFFICIENT_DOCUMENTATION',
                risk_level=RiskLevel.LOW,
                risk_score=0.4,
                rule_violated='Insufficient transaction description',
                description=f'Transaction description too short: {desc_length} characters',
                recommendation='Require more detailed transaction description'
            ))
        
        elif desc_length > self.compliance_rules['transaction_patterns']['description_length_max']:
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='EXCESSIVE_DOCUMENTATION',
                risk_level=RiskLevel.LOW,
                risk_score=0.3,
                rule_violated='Excessively long transaction description',
                description=f'Transaction description too long: {desc_length} characters',
                recommendation='Review if excessive description indicates potential issues'
            ))
        
        # Check for missing reference
        if not transaction.get('reference', '').strip():
            risks.append(ComplianceRisk(
                transaction_id=str(transaction.get('document_number', '')),
                risk_type='MISSING_REFERENCE',
                risk_level=RiskLevel.LOW,
                risk_score=0.3,
                rule_violated='Missing transaction reference',
                description='Transaction lacks reference document',
                recommendation='Require reference document for all transactions'
            ))
        
        return risks
    
    def _categorize_risks_by_level(self, risks: List[ComplianceRisk]) -> Dict[str, int]:
        """Categorize risks by risk level"""
        counts = {level.value: 0 for level in RiskLevel}
        for risk in risks:
            counts[risk.risk_level.value] += 1
        return counts
    
    def _categorize_risks_by_type(self, risks: List[ComplianceRisk]) -> Dict[str, int]:
        """Categorize risks by risk type"""
        counts = {}
        for risk in risks:
            counts[risk.risk_type] = counts.get(risk.risk_type, 0) + 1
        return counts
    
    def generate_compliance_report(
        self, 
        risk_assessment: Dict[str, Any],
        report_date: date = date.today()
    ) -> Dict[str, Any]:
        """Generate comprehensive compliance report"""
        
        report = {
            'report_date': report_date.isoformat(),
            'summary': {
                'total_transactions': risk_assessment['total_transactions'],
                'flagged_transactions': risk_assessment['flagged_transactions'],
                'flagging_rate': risk_assessment['flagging_rate'],
                'total_risks': risk_assessment['total_risks']
            },
            'risk_breakdown': {
                'by_level': risk_assessment['risks_by_level'],
                'by_type': risk_assessment['risks_by_type']
            },
            'high_priority_alerts': [],
            'recommendations': [],
            'trend_analysis': self._analyze_trends(risk_assessment)
        }
        
        # Add high priority alerts
        for risk in risk_assessment['high_priority_risks']:
            alert = {
                'transaction_id': risk.transaction_id,
                'risk_type': risk.risk_type,
                'risk_level': risk.risk_level.value,
                'description': risk.description,
                'recommendation': risk.recommendation
            }
            report['high_priority_alerts'].append(alert)
        
        # Generate recommendations
        report['recommendations'] = self._generate_recommendations(risk_assessment)
        
        return report
    
    def _analyze_trends(self, risk_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze risk trends (placeholder for historical trend analysis)"""
        # In production, this would compare with historical data
        return {
            'trend_direction': 'STABLE',  # INCREASING, DECREASING, STABLE
            'trend_percentage': 0.0,
            'top_emerging_risks': []
        }
    
    def _generate_recommendations(self, risk_assessment: Dict[str, Any]) -> List[str]:
        """Generate compliance recommendations based on assessment"""
        recommendations = []
        
        flagging_rate = risk_assessment['flagging_rate']
        risks_by_level = risk_assessment['risks_by_level']
        
        if flagging_rate > 0.2:
            recommendations.append("High flagging rate detected. Review transaction patterns and consider additional controls.")
        
        if risks_by_level['CRITICAL'] > 0:
            recommendations.append("Critical risks identified. Immediate review and remediation required.")
        
        if risks_by_level['HIGH'] > 5:
            recommendations.append("Multiple high-risk transactions detected. Enhanced monitoring recommended.")
        
        # Add specific recommendations based on risk types
        risk_types = risk_assessment['risks_by_type']
        
        if 'SANCTIONS_HIT' in risk_types:
            recommendations.append("Sanctions hits detected. Review sanctions screening process immediately.")
        
        if 'SEGREGATION_OF_DUTIES' in risk_types:
            recommendations.append("Segregation of duties issues found. Review user permissions and approval workflows.")
        
        if 'AFTER_HOURS_TRANSACTION' in risk_types:
            recommendations.append("After-hours transactions detected. Review after-hours authorization policies.")
        
        return recommendations
