"""
Auto-reconciliation engine for financial accounts
"""

import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from typing import Dict, List, Tuple, Optional, Any
import logging
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.integration.data_models import ReconciliationResult, OpenItem
from src.integration.sap_connector import SAPFinanceConnector

logger = logging.getLogger(__name__)


class AutoReconciliationEngine:
    """Intelligent auto-reconciliation engine for financial accounts"""
    
    def __init__(self, sap_connector: SAPFinanceConnector):
        """
        Initialize the reconciliation engine
        
        Args:
            sap_connector: SAP S/4HANA connector
        """
        self.sap_connector = sap_connector
        self.reconciliation_rules = self._initialize_rules()
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
    
    def _initialize_rules(self) -> Dict[str, Any]:
        """Initialize reconciliation rules and thresholds"""
        return {
            'amount_tolerance': 0.01,  # 1% tolerance for amount matching
            'date_tolerance_days': 3,  # 3 days tolerance for date matching
            'text_similarity_threshold': 0.7,  # 70% similarity for text matching
            'min_confidence_score': 0.8,  # Minimum confidence for auto-match
            'max_age_days': 365,  # Maximum age for items to consider
            'batch_size': 1000  # Batch size for processing
        }
    
    def reconcile_bank_account(
        self, 
        company_code: str,
        bank_account: str,
        reconciliation_date: date,
        book_balance: float,
        bank_balance: float
    ) -> ReconciliationResult:
        """
        Reconcile bank account with bank statement
        
        Args:
            company_code: Company code
            bank_account: Bank account number
            reconciliation_date: Reconciliation date
            book_balance: Book balance from SAP
            bank_balance: Bank balance from bank statement
            
        Returns:
            Reconciliation result
        """
        try:
            logger.info(f"Starting bank reconciliation for account {bank_account}")
            
            # Get bank transactions from SAP
            bank_transactions = self._get_bank_transactions(
                company_code, bank_account, reconciliation_date
            )
            
            # Get bank statement data (would integrate with bank API)
            bank_statement = self._get_bank_statement_data(
                bank_account, reconciliation_date
            )
            
            # Perform matching
            matches, unmatched_book, unmatched_bank = self._match_transactions(
                bank_transactions, bank_statement
            )
            
            # Calculate reconciliation difference
            matched_amount = sum(match['amount'] for match in matches)
            difference = book_balance - bank_balance
            
            # Determine reconciliation status
            is_reconciled = (
                abs(difference) < self.reconciliation_rules['amount_tolerance'] and
                len(unmatched_book) == 0 and
                len(unmatched_bank) == 0
            )
            
            # Generate reconciliation result
            result = ReconciliationResult(
                account_number=bank_account,
                reconciliation_date=reconciliation_date,
                book_balance=book_balance,
                bank_balance=bank_balance,
                difference=difference,
                is_reconciled=is_reconciled,
                unmatched_items=[item['id'] for item in unmatched_book + unmatched_bank],
                reconciliation_status='RECONCILED' if is_reconciled else 'PARTIAL',
                notes=self._generate_reconciliation_notes(matches, unmatched_book, unmatched_bank)
            )
            
            logger.info(f"Bank reconciliation completed. Status: {result.reconciliation_status}")
            return result
            
        except Exception as e:
            logger.error(f"Error in bank reconciliation: {str(e)}")
            raise
    
    def reconcile_customer_accounts(
        self, 
        company_code: str,
        customer_accounts: List[str],
        reconciliation_date: date
    ) -> List[ReconciliationResult]:
        """
        Reconcile customer accounts
        
        Args:
            company_code: Company code
            customer_accounts: List of customer account numbers
            reconciliation_date: Reconciliation date
            
        Returns:
            List of reconciliation results
        """
        results = []
        
        for customer_account in customer_accounts:
            try:
                logger.info(f"Reconciling customer account {customer_account}")
                
                # Get customer open items
                open_items = self.sap_connector.get_customer_open_items(
                    company_code, customer_account, reconciliation_date
                )
                
                # Get customer payments and credits
                payments = self._get_customer_payments(
                    company_code, customer_account, reconciliation_date
                )
                
                # Perform matching
                matches, unmatched_items = self._match_customer_items(open_items, payments)
                
                # Calculate balances
                book_balance = sum(item['amount'] for item in open_items)
                applied_balance = sum(payment['amount'] for payment in payments)
                
                result = ReconciliationResult(
                    account_number=customer_account,
                    reconciliation_date=reconciliation_date,
                    book_balance=book_balance,
                    bank_balance=applied_balance,
                    difference=book_balance - applied_balance,
                    is_reconciled=len(unmatched_items) == 0,
                    unmatched_items=[item['document_number'] for item in unmatched_items],
                    reconciliation_status='RECONCILED' if len(unmatched_items) == 0 else 'PARTIAL',
                    notes=f"Matched {len(matches)} items, {len(unmatched_items)} unmatched"
                )
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error reconciling customer account {customer_account}: {str(e)}")
                continue
        
        return results
    
    def reconcile_vendor_accounts(
        self, 
        company_code: str,
        vendor_accounts: List[str],
        reconciliation_date: date
    ) -> List[ReconciliationResult]:
        """
        Reconcile vendor accounts
        
        Args:
            company_code: Company code
            vendor_accounts: List of vendor account numbers
            reconciliation_date: Reconciliation date
            
        Returns:
            List of reconciliation results
        """
        results = []
        
        for vendor_account in vendor_accounts:
            try:
                logger.info(f"Reconciling vendor account {vendor_account}")
                
                # Get vendor open items
                open_items = self.sap_connector.get_vendor_open_items(
                    company_code, vendor_account, reconciliation_date
                )
                
                # Get vendor payments
                payments = self._get_vendor_payments(
                    company_code, vendor_account, reconciliation_date
                )
                
                # Perform matching
                matches, unmatched_items = self._match_vendor_items(open_items, payments)
                
                # Calculate balances
                book_balance = sum(item['amount'] for item in open_items)
                applied_balance = sum(payment['amount'] for payment in payments)
                
                result = ReconciliationResult(
                    account_number=vendor_account,
                    reconciliation_date=reconciliation_date,
                    book_balance=book_balance,
                    bank_balance=applied_balance,
                    difference=book_balance - applied_balance,
                    is_reconciled=len(unmatched_items) == 0,
                    unmatched_items=[item['document_number'] for item in unmatched_items],
                    reconciliation_status='RECONCILED' if len(unmatched_items) == 0 else 'PARTIAL',
                    notes=f"Matched {len(matches)} items, {len(unmatched_items)} unmatched"
                )
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error reconciling vendor account {vendor_account}: {str(e)}")
                continue
        
        return results
    
    def reconcile_intercompany_accounts(
        self, 
        company_codes: List[str],
        reconciliation_date: date
    ) -> List[ReconciliationResult]:
        """
        Reconcile intercompany accounts
        
        Args:
            company_codes: List of company codes for intercompany reconciliation
            reconciliation_date: Reconciliation date
            
        Returns:
            List of reconciliation results
        """
        results = []
        
        # Get intercompany transactions for all companies
        intercompany_data = {}
        for company_code in company_codes:
            try:
                transactions = self._get_intercompany_transactions(company_code, reconciliation_date)
                intercompany_data[company_code] = transactions
            except Exception as e:
                logger.error(f"Error getting intercompany data for {company_code}: {str(e)}")
                continue
        
        # Match intercompany transactions
        for i, company_a in enumerate(company_codes):
            for company_b in company_codes[i+1:]:
                try:
                    matches = self._match_intercompany_transactions(
                        intercompany_data.get(company_a, []),
                        intercompany_data.get(company_b, [])
                    )
                    
                    # Calculate reconciliation result
                    balance_a = sum(t['amount'] for t in intercompany_data.get(company_a, []))
                    balance_b = sum(t['amount'] for t in intercompany_data.get(company_b, []))
                    
                    result = ReconciliationResult(
                        account_number=f"IC_{company_a}_{company_b}",
                        reconciliation_date=reconciliation_date,
                        book_balance=balance_a,
                        bank_balance=balance_b,
                        difference=balance_a - balance_b,
                        is_reconciled=len(matches) > 0,
                        unmatched_items=[],
                        reconciliation_status='RECONCILED' if balance_a == balance_b else 'PARTIAL',
                        notes=f"Intercompany reconciliation between {company_a} and {company_b}"
                    )
                    
                    results.append(result)
                    
                except Exception as e:
                    logger.error(f"Error in intercompany reconciliation {company_a}-{company_b}: {str(e)}")
                    continue
        
        return results
    
    def _get_bank_transactions(
        self, 
        company_code: str, 
        bank_account: str, 
        reconciliation_date: date
    ) -> List[Dict[str, Any]]:
        """Get bank transactions from SAP"""
        try:
            # Get journal entries for bank account
            from_date = reconciliation_date - timedelta(days=30)
            to_date = reconciliation_date
            
            journal_entries = self.sap_connector.get_journal_entries(
                company_code, from_date, to_date
            )
            
            # Filter for bank account transactions
            bank_transactions = journal_entries[
                journal_entries['gl_account'] == bank_account
            ].to_dict('records')
            
            return bank_transactions
            
        except Exception as e:
            logger.error(f"Error getting bank transactions: {str(e)}")
            return []
    
    def _get_bank_statement_data(
        self, 
        bank_account: str, 
        reconciliation_date: date
    ) -> List[Dict[str, Any]]:
        """Get bank statement data (placeholder for bank API integration)"""
        # This would integrate with bank APIs or file imports
        # For now, return empty list as placeholder
        logger.warning("Bank statement integration not implemented - using placeholder data")
        return []
    
    def _match_transactions(
        self, 
        book_transactions: List[Dict[str, Any]], 
        bank_transactions: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Match book transactions with bank transactions"""
        matches = []
        unmatched_book = book_transactions.copy()
        unmatched_bank = bank_transactions.copy()
        
        for book_tx in book_transactions:
            best_match = None
            best_score = 0
            
            for bank_tx in bank_transactions:
                score = self._calculate_match_score(book_tx, bank_tx)
                
                if score > best_score and score >= self.reconciliation_rules['min_confidence_score']:
                    best_score = score
                    best_match = bank_tx
            
            if best_match:
                matches.append({
                    'book_transaction': book_tx,
                    'bank_transaction': best_match,
                    'match_score': best_score
                })
                unmatched_book.remove(book_tx)
                if best_match in unmatched_bank:
                    unmatched_bank.remove(best_match)
        
        return matches, unmatched_book, unmatched_bank
    
    def _calculate_match_score(self, tx1: Dict[str, Any], tx2: Dict[str, Any]) -> float:
        """Calculate match score between two transactions"""
        score = 0.0
        
        # Amount matching (40% weight)
        amount1 = abs(tx1.get('amount', 0))
        amount2 = abs(tx2.get('amount', 0))
        if amount1 > 0 and amount2 > 0:
            amount_diff = abs(amount1 - amount2) / max(amount1, amount2)
            if amount_diff <= self.reconciliation_rules['amount_tolerance']:
                score += 0.4 * (1 - amount_diff)
        
        # Date matching (20% weight)
        if 'posting_date' in tx1 and 'posting_date' in tx2:
            date1 = pd.to_datetime(tx1['posting_date']).date()
            date2 = pd.to_datetime(tx2['posting_date']).date()
            date_diff = abs((date1 - date2).days)
            if date_diff <= self.reconciliation_rules['date_tolerance_days']:
                score += 0.2 * (1 - date_diff / self.reconciliation_rules['date_tolerance_days'])
        
        # Text similarity (40% weight)
        text1 = str(tx1.get('item_text', '') + ' ' + tx1.get('header_text', '')).strip()
        text2 = str(tx2.get('description', '') + ' ' + tx2.get('reference', '')).strip()
        
        if text1 and text2:
            similarity = SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
            if similarity >= self.reconciliation_rules['text_similarity_threshold']:
                score += 0.4 * similarity
        
        return score
    
    def _match_customer_items(
        self, 
        open_items: pd.DataFrame, 
        payments: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Match customer open items with payments"""
        matches = []
        unmatched_items = open_items.to_dict('records')
        unmatched_payments = payments.copy()
        
        for item in open_items.to_dict('records'):
            best_payment = None
            best_score = 0
            
            for payment in payments:
                score = self._calculate_customer_match_score(item, payment)
                
                if score > best_score and score >= self.reconciliation_rules['min_confidence_score']:
                    best_score = score
                    best_payment = payment
            
            if best_payment:
                matches.append({
                    'open_item': item,
                    'payment': best_payment,
                    'match_score': best_score
                })
                if item in unmatched_items:
                    unmatched_items.remove(item)
                if best_payment in unmatched_payments:
                    unmatched_payments.remove(best_payment)
        
        return matches, unmatched_items
    
    def _calculate_customer_match_score(self, item: Dict[str, Any], payment: Dict[str, Any]) -> float:
        """Calculate match score for customer items"""
        score = 0.0
        
        # Amount matching
        item_amount = abs(item.get('amount', 0))
        payment_amount = abs(payment.get('amount', 0))
        if item_amount > 0 and payment_amount > 0:
            amount_ratio = min(item_amount, payment_amount) / max(item_amount, payment_amount)
            score += 0.5 * amount_ratio
        
        # Reference matching
        item_ref = str(item.get('document_number', '')).lower()
        payment_ref = str(payment.get('reference', '')).lower()
        
        if item_ref and payment_ref:
            if item_ref in payment_ref or payment_ref in item_ref:
                score += 0.3
            else:
                similarity = SequenceMatcher(None, item_ref, payment_ref).ratio()
                score += 0.3 * similarity
        
        # Date matching
        if 'posting_date' in item and 'date' in payment:
            item_date = pd.to_datetime(item['posting_date']).date()
            payment_date = pd.to_datetime(payment['date']).date()
            date_diff = abs((item_date - payment_date).days)
            if date_diff <= 30:  # 30 days tolerance
                score += 0.2 * (1 - date_diff / 30)
        
        return score
    
    def _match_vendor_items(
        self, 
        open_items: pd.DataFrame, 
        payments: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Match vendor open items with payments"""
        # Similar to customer matching but with vendor-specific logic
        return self._match_customer_items(open_items, payments)
    
    def _match_intercompany_transactions(
        self, 
        company_a_transactions: List[Dict[str, Any]], 
        company_b_transactions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Match intercompany transactions"""
        matches = []
        
        for tx_a in company_a_transactions:
            for tx_b in company_b_transactions:
                # Check for reciprocal transactions (opposite signs, same amount)
                amount_a = tx_a.get('amount', 0)
                amount_b = tx_b.get('amount', 0)
                
                if abs(amount_a + amount_b) < self.reconciliation_rules['amount_tolerance']:
                    matches.append({
                        'company_a_transaction': tx_a,
                        'company_b_transaction': tx_b,
                        'match_score': 1.0
                    })
        
        return matches
    
    def _get_customer_payments(
        self, 
        company_code: str, 
        customer_account: str, 
        reconciliation_date: date
    ) -> List[Dict[str, Any]]:
        """Get customer payments from SAP"""
        try:
            # Get journal entries for customer payments
            from_date = reconciliation_date - timedelta(days=90)
            to_date = reconciliation_date
            
            journal_entries = self.sap_connector.get_journal_entries(
                company_code, from_date, to_date
            )
            
            # Filter for customer payments
            customer_payments = journal_entries[
                (journal_entries['account_type'] == 'D') &  # Customer accounts
                (journal_entries['debit_credit_indicator'] == 'H')  # Credit (payment)
            ].to_dict('records')
            
            return customer_payments
            
        except Exception as e:
            logger.error(f"Error getting customer payments: {str(e)}")
            return []
    
    def _get_vendor_payments(
        self, 
        company_code: str, 
        vendor_account: str, 
        reconciliation_date: date
    ) -> List[Dict[str, Any]]:
        """Get vendor payments from SAP"""
        try:
            # Get journal entries for vendor payments
            from_date = reconciliation_date - timedelta(days=90)
            to_date = reconciliation_date
            
            journal_entries = self.sap_connector.get_journal_entries(
                company_code, from_date, to_date
            )
            
            # Filter for vendor payments
            vendor_payments = journal_entries[
                (journal_entries['account_type'] == 'K') &  # Vendor accounts
                (journal_entries['debit_credit_indicator'] == 'S')  # Debit (payment)
            ].to_dict('records')
            
            return vendor_payments
            
        except Exception as e:
            logger.error(f"Error getting vendor payments: {str(e)}")
            return []
    
    def _get_intercompany_transactions(
        self, 
        company_code: str, 
        reconciliation_date: date
    ) -> List[Dict[str, Any]]:
        """Get intercompany transactions"""
        try:
            from_date = reconciliation_date - timedelta(days=30)
            to_date = reconciliation_date
            
            journal_entries = self.sap_connector.get_journal_entries(
                company_code, from_date, to_date
            )
            
            # Filter for intercompany accounts (would need specific account ranges)
            intercompany_transactions = journal_entries[
                journal_entries['gl_account'].str.startswith('IC', na=False)
            ].to_dict('records')
            
            return intercompany_transactions
            
        except Exception as e:
            logger.error(f"Error getting intercompany transactions: {str(e)}")
            return []
    
    def _generate_reconciliation_notes(
        self, 
        matches: List[Dict[str, Any]], 
        unmatched_book: List[Dict[str, Any]], 
        unmatched_bank: List[Dict[str, Any]]
    ) -> str:
        """Generate reconciliation notes"""
        notes = []
        
        notes.append(f"Successfully matched {len(matches)} transactions")
        
        if unmatched_book:
            notes.append(f"{len(unmatched_book)} book items unmatched")
        
        if unmatched_bank:
            notes.append(f"{len(unmatched_bank)} bank items unmatched")
        
        if matches:
            avg_score = sum(match['match_score'] for match in matches) / len(matches)
            notes.append(f"Average match confidence: {avg_score:.2%}")
        
        return "; ".join(notes)
    
    def suggest_manual_matches(
        self, 
        unmatched_book: List[Dict[str, Any]], 
        unmatched_bank: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Suggest potential manual matches for unmatched items"""
        suggestions = []
        
        for book_item in unmatched_book:
            potential_matches = []
            
            for bank_item in unmatched_bank:
                score = self._calculate_match_score(book_item, bank_item)
                if score > 0.5:  # Lower threshold for suggestions
                    potential_matches.append({
                        'bank_item': bank_item,
                        'score': score
                    })
            
            # Sort by score and take top 3
            potential_matches.sort(key=lambda x: x['score'], reverse=True)
            
            if potential_matches:
                suggestions.append({
                    'book_item': book_item,
                    'suggested_matches': potential_matches[:3]
                })
        
        return suggestions
