"""
SAP S/4HANA Finance connector for the Financial Close Agent
"""

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, date
import pandas as pd
from pyrfc import ABAPApplicationError, ABAPRuntimeError, LogonError, CommunicationError
from pyrfc import Connection
from src.utils.config import get_settings

logger = logging.getLogger(__name__)


class SAPFinanceConnector:
    """SAP S/4HANA Finance integration connector"""
    
    def __init__(self):
        """Initialize SAP connector"""
        self.settings = get_settings()
        self.connection = None
        self.is_connected = False
    
    def connect(self) -> bool:
        """
        Establish connection to SAP S/4HANA system
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            connection_params = {
                'ashost': self.settings.SAP_ASHOST,
                'sysnr': self.settings.SAP_SYSNR,
                'client': self.settings.SAP_CLIENT,
                'user': self.settings.SAP_USER,
                'passwd': self.settings.SAP_PASSWORD,
                'lang': 'EN'
            }
            
            self.connection = Connection(**connection_params)
            self.is_connected = True
            
            # Test connection
            result = self.connection.call('RFC_PING')
            logger.info("Successfully connected to SAP S/4HANA system")
            return True
            
        except (LogonError, CommunicationError, ABAPRuntimeError) as e:
            logger.error(f"Failed to connect to SAP: {str(e)}")
            self.is_connected = False
            return False
    
    def disconnect(self):
        """Close SAP connection"""
        if self.connection:
            self.connection.close()
            self.is_connected = False
            logger.info("SAP connection closed")
    
    def test_connection(self) -> Dict[str, Any]:
        """
        Test SAP connection and return system info
        
        Returns:
            Dictionary with connection test results
        """
        if not self.is_connected:
            return {'status': 'Not connected', 'error': 'No active connection'}
        
        try:
            # Get system info
            result = self.connection.call('RFC_SYSTEM_INFO')
            
            return {
                'status': 'Connected',
                'system_info': {
                    'rfc_host': result.get('RFCHOST'),
                    'rfc_ip': result.get('RFCIP'),
                    'kernel_release': result.get('RFCKERNREL'),
                    'platform': result.get('RFCPLATFORM')
                }
            }
        except Exception as e:
            return {'status': 'Error', 'error': str(e)}
    
    def get_journal_entries(
        self, 
        company_code: str,
        from_date: date,
        to_date: date,
        document_type: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Retrieve journal entries from SAP
        
        Args:
            company_code: Company code
            from_date: Start date
            to_date: End date
            document_type: Optional document type filter
            
        Returns:
            DataFrame with journal entry data
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to SAP")
        
        try:
            # Prepare import parameters
            import_params = {
                'I_BUKRS': company_code,
                'I_BUDAT_FROM': from_date.strftime('%Y%m%d'),
                'I_BUDAT_TO': to_date.strftime('%Y%m%d')
            }
            
            if document_type:
                import_params['I_BLART'] = document_type
            
            # Call BAPI to get journal entries
            result = self.connection.call('BAPI_ACC_DOCUMENT_GET_LIST', **import_params)
            
            # Process results
            if result.get('RETURN', {}).get('TYPE') == 'E':
                raise RuntimeError(f"SAP Error: {result['RETURN']['MESSAGE']}")
            
            # Convert to DataFrame
            documents = result.get('DOCUMENT_HEADERS', [])
            line_items = result.get('DOCUMENT_ITEMS', [])
            
            if not documents:
                return pd.DataFrame()
            
            # Process headers
            headers_df = pd.DataFrame(documents)
            
            # Process line items
            if line_items:
                items_df = pd.DataFrame(line_items)
                # Merge headers and items
                result_df = pd.merge(
                    headers_df, 
                    items_df, 
                    on='DOCUMENT_NO', 
                    how='inner'
                )
            else:
                result_df = headers_df
            
            # Standardize column names
            column_mapping = {
                'DOCUMENT_NO': 'document_number',
                'COMPANY_CODE': 'company_code',
                'FISCAL_YEAR': 'fiscal_year',
                'POSTING_DATE': 'posting_date',
                'DOCUMENT_DATE': 'document_date',
                'DOCUMENT_TYPE': 'document_type',
                'REFERENCE': 'reference',
                'DOCUMENT_HDR_TXT': 'header_text',
                'GL_ACCOUNT': 'gl_account',
                'ACCOUNT_TYPE': 'account_type',
                'PROFIT_CTR': 'profit_center',
                'COST_CTR': 'cost_center',
                'AMOUNT_DOCCUR': 'amount',
                'CURRENCY': 'currency',
                'DEB_CRED': 'debit_credit_indicator',
                'ITEM_TEXT': 'item_text',
                'TAX_CODE': 'tax_code'
            }
            
            result_df = result_df.rename(columns=column_mapping)
            
            # Convert data types
            if 'posting_date' in result_df.columns:
                result_df['posting_date'] = pd.to_datetime(result_df['posting_date'])
            if 'document_date' in result_df.columns:
                result_df['document_date'] = pd.to_datetime(result_df['document_date'])
            if 'amount' in result_df.columns:
                result_df['amount'] = pd.to_numeric(result_df['amount'], errors='coerce')
            
            logger.info(f"Retrieved {len(result_df)} journal entries from SAP")
            return result_df
            
        except Exception as e:
            logger.error(f"Error retrieving journal entries: {str(e)}")
            raise
    
    def get_account_balances(
        self, 
        company_code: str,
        gl_accounts: List[str],
        fiscal_year: str,
        fiscal_period: str
    ) -> pd.DataFrame:
        """
        Get account balances from SAP
        
        Args:
            company_code: Company code
            gl_accounts: List of GL account numbers
            fiscal_year: Fiscal year
            fiscal_period: Fiscal period
            
        Returns:
            DataFrame with account balances
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to SAP")
        
        try:
            balances = []
            
            for gl_account in gl_accounts:
                # Prepare import parameters
                import_params = {
                    'COMPANYCODE': company_code,
                    'GLACCT': gl_account,
                    'FISCALYEAR': fiscal_year,
                    'FISCPER': fiscal_period
                }
                
                # Call BAPI to get account balance
                result = self.connection.call('BAPI_GL_GETGLACCBALANCE', **import_params)
                
                if result.get('RETURN', {}).get('TYPE') == 'E':
                    logger.warning(f"Error getting balance for account {gl_account}: {result['RETURN']['MESSAGE']}")
                    continue
                
                balance_data = result.get('BALANCE', {})
                if balance_data:
                    balance_data['gl_account'] = gl_account
                    balance_data['company_code'] = company_code
                    balance_data['fiscal_year'] = fiscal_year
                    balance_data['fiscal_period'] = fiscal_period
                    balances.append(balance_data)
            
            if not balances:
                return pd.DataFrame()
            
            # Convert to DataFrame
            balances_df = pd.DataFrame(balances)
            
            # Standardize column names
            column_mapping = {
                'BALANCE': 'balance',
                'CURRENCY': 'currency',
                'DEBIT_BALANCE': 'debit_balance',
                'CREDIT_BALANCE': 'credit_balance'
            }
            
            balances_df = balances_df.rename(columns=column_mapping)
            
            # Convert data types
            numeric_columns = ['balance', 'debit_balance', 'credit_balance']
            for col in numeric_columns:
                if col in balances_df.columns:
                    balances_df[col] = pd.to_numeric(balances_df[col], errors='coerce')
            
            logger.info(f"Retrieved balances for {len(balances_df)} accounts")
            return balances_df
            
        except Exception as e:
            logger.error(f"Error retrieving account balances: {str(e)}")
            raise
    
    def get_vendor_open_items(
        self, 
        company_code: str,
        vendor_account: str,
        key_date: date
    ) -> pd.DataFrame:
        """
        Get vendor open items from SAP
        
        Args:
            company_code: Company code
            vendor_account: Vendor account number
            key_date: Key date for open items
            
        Returns:
            DataFrame with vendor open items
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to SAP")
        
        try:
            # Prepare import parameters
            import_params = {
                'COMPANYCODE': company_code,
                'VENDOR_NO': vendor_account,
                'KEY_DATE': key_date.strftime('%Y%m%d')
            }
            
            # Call BAPI to get vendor open items
            result = self.connection.call('BAPI_AP_ACC_GETOPENITEMS', **import_params)
            
            if result.get('RETURN', {}).get('TYPE') == 'E':
                raise RuntimeError(f"SAP Error: {result['RETURN']['MESSAGE']}")
            
            open_items = result.get('OPEN_ITEMS', [])
            
            if not open_items:
                return pd.DataFrame()
            
            # Convert to DataFrame
            items_df = pd.DataFrame(open_items)
            
            # Standardize column names
            column_mapping = {
                'COMP_CODE': 'company_code',
                'VENDOR_NO': 'vendor_account',
                'DOC_NO': 'document_number',
                'ITEM_NO': 'item_number',
                'FISCAL_YEAR': 'fiscal_year',
                'POSTING_DATE': 'posting_date',
                'DOC_DATE': 'document_date',
                'NET_DUE_DATE': 'due_date',
                'AMT_DOCCUR': 'amount',
                'CURRENCY': 'currency',
                'DB_CR_IND': 'debit_credit_indicator',
                'ITEM_TEXT': 'item_text'
            }
            
            items_df = items_df.rename(columns=column_mapping)
            
            # Convert data types
            date_columns = ['posting_date', 'document_date', 'due_date']
            for col in date_columns:
                if col in items_df.columns:
                    items_df[col] = pd.to_datetime(items_df[col], errors='coerce')
            
            if 'amount' in items_df.columns:
                items_df['amount'] = pd.to_numeric(items_df['amount'], errors='coerce')
            
            logger.info(f"Retrieved {len(items_df)} open items for vendor {vendor_account}")
            return items_df
            
        except Exception as e:
            logger.error(f"Error retrieving vendor open items: {str(e)}")
            raise
    
    def get_customer_open_items(
        self, 
        company_code: str,
        customer_account: str,
        key_date: date
    ) -> pd.DataFrame:
        """
        Get customer open items from SAP
        
        Args:
            company_code: Company code
            customer_account: Customer account number
            key_date: Key date for open items
            
        Returns:
            DataFrame with customer open items
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to SAP")
        
        try:
            # Prepare import parameters
            import_params = {
                'COMPANYCODE': company_code,
                'CUSTOMER_NO': customer_account,
                'KEY_DATE': key_date.strftime('%Y%m%d')
            }
            
            # Call BAPI to get customer open items
            result = self.connection.call('BAPI_AR_ACC_GETOPENITEMS', **import_params)
            
            if result.get('RETURN', {}).get('TYPE') == 'E':
                raise RuntimeError(f"SAP Error: {result['RETURN']['MESSAGE']}")
            
            open_items = result.get('OPEN_ITEMS', [])
            
            if not open_items:
                return pd.DataFrame()
            
            # Convert to DataFrame
            items_df = pd.DataFrame(open_items)
            
            # Standardize column names
            column_mapping = {
                'COMP_CODE': 'company_code',
                'CUSTOMER_NO': 'customer_account',
                'DOC_NO': 'document_number',
                'ITEM_NO': 'item_number',
                'FISCAL_YEAR': 'fiscal_year',
                'POSTING_DATE': 'posting_date',
                'DOC_DATE': 'document_date',
                'NET_DUE_DATE': 'due_date',
                'AMT_DOCCUR': 'amount',
                'CURRENCY': 'currency',
                'DB_CR_IND': 'debit_credit_indicator',
                'ITEM_TEXT': 'item_text'
            }
            
            items_df = items_df.rename(columns=column_mapping)
            
            # Convert data types
            date_columns = ['posting_date', 'document_date', 'due_date']
            for col in date_columns:
                if col in items_df.columns:
                    items_df[col] = pd.to_datetime(items_df[col], errors='coerce')
            
            if 'amount' in items_df.columns:
                items_df['amount'] = pd.to_numeric(items_df['amount'], errors='coerce')
            
            logger.info(f"Retrieved {len(items_df)} open items for customer {customer_account}")
            return items_df
            
        except Exception as e:
            logger.error(f"Error retrieving customer open items: {str(e)}")
            raise
    
    def post_journal_entry(self, journal_entry_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Post a journal entry to SAP
        
        Args:
            journal_entry_data: Dictionary containing journal entry details
            
        Returns:
            Dictionary with posting results
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to SAP")
        
        try:
            # Prepare document header
            document_header = {
                'OBJ_TYPE': journal_entry_data.get('document_type', 'BKPFF'),
                'OBJ_KEY': journal_entry_data.get('reference', ''),
                'OBJ_SYS': journal_entry_data.get('system', ''),
                'USERNAME': journal_entry_data.get('username', ''),
                'COMP_CODE': journal_entry_data.get('company_code', ''),
                'DOC_DATE': journal_entry_data.get('document_date', datetime.now().strftime('%Y%m%d')),
                'PSTNG_DATE': journal_entry_data.get('posting_date', datetime.now().strftime('%Y%m%d')),
                'FIS_PERIOD': journal_entry_data.get('fiscal_period', ''),
                'DOC_TYPE': journal_entry_data.get('document_type', ''),
                'REF_DOC_NO': journal_entry_data.get('reference', ''),
                'HEADER_TXT': journal_entry_data.get('header_text', '')
            }
            
            # Prepare line items
            account_gl = []
            for item in journal_entry_data.get('line_items', []):
                line_item = {
                    'ITEMNO_ACC': item.get('item_number', ''),
                    'GL_ACCOUNT': item.get('gl_account', ''),
                    'COMP_CODE': item.get('company_code', journal_entry_data.get('company_code', '')),
                    'PSTNG_DATE': journal_entry_data.get('posting_date', datetime.now().strftime('%Y%m%d')),
                    'DOC_TYPE': journal_entry_data.get('document_type', ''),
                    'FIS_PERIOD': item.get('fiscal_period', ''),
                    'PROFIT_CTR': item.get('profit_center', ''),
                    'COST_CTR': item.get('cost_center', ''),
                    'ITEM_TEXT': item.get('item_text', ''),
                    'TAX_CODE': item.get('tax_code', ''),
                    'CURRENCY': item.get('currency', journal_entry_data.get('currency', 'USD')),
                    'AMT_DOCCUR': str(item.get('amount', 0)),
                    'DB_CR_IND': item.get('debit_credit_indicator', 'S')  # S=Debit, H=Credit
                }
                account_gl.append(line_item)
            
            # Prepare currency amounts
            currency_amount = []
            for item in journal_entry_data.get('line_items', []):
                currency_item = {
                    'ITEMNO_ACC': item.get('item_number', ''),
                    'CURRENCY': item.get('currency', journal_entry_data.get('currency', 'USD')),
                    'AMT_DOCCUR': str(item.get('amount', 0)),
                    'AMT_BASE': str(item.get('amount', 0))
                }
                currency_amount.append(currency_item)
            
            # Call BAPI to post document
            result = self.connection.call(
                'BAPI_ACC_DOCUMENT_POST',
                DOCUMENTHEADER=document_header,
                ACCOUNTGL=account_gl,
                CURRENCYAMOUNT=currency_amount
            )
            
            # Check for errors
            return_messages = result.get('RETURN', [])
            error_messages = [msg for msg in return_messages if msg.get('TYPE') == 'E']
            
            if error_messages:
                return {
                    'success': False,
                    'errors': [msg.get('MESSAGE', '') for msg in error_messages],
                    'document_number': None
                }
            
            # Commit the transaction
            commit_result = self.connection.call('BAPI_TRANSACTION_COMMIT', WAIT='X')
            
            document_number = result.get('DOCUMENT_NUMBER', '')
            
            logger.info(f"Successfully posted journal entry {document_number}")
            return {
                'success': True,
                'document_number': document_number,
                'messages': [msg.get('MESSAGE', '') for msg in return_messages]
            }
            
        except Exception as e:
            logger.error(f"Error posting journal entry: {str(e)}")
            return {
                'success': False,
                'errors': [str(e)],
                'document_number': None
            }
    
    def get_company_code_details(self, company_code: str) -> Dict[str, Any]:
        """
        Get company code details from SAP
        
        Args:
            company_code: Company code
            
        Returns:
            Dictionary with company code information
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to SAP")
        
        try:
            # Prepare import parameters
            import_params = {
                'COMPANYCODEID': company_code
            }
            
            # Call BAPI to get company code details
            result = self.connection.call('BAPI_COMPANYCODE_GETDETAIL', **import_params)
            
            if result.get('RETURN', {}).get('TYPE') == 'E':
                raise RuntimeError(f"SAP Error: {result['RETURN']['MESSAGE']}")
            
            company_details = result.get('COMPANYCODE_ADDRESS', {})
            
            # Standardize field names
            details = {
                'company_code': company_code,
                'name': company_details.get('NAME1', ''),
                'city': company_details.get('CITY', ''),
                'country': company_details.get('COUNTRY', ''),
                'currency': company_details.get('CURRENCY', ''),
                'language': company_details.get('LANGU', ''),
                'fiscal_year_variant': company_details.get('FISC_YEAR_VAR', '')
            }
            
            logger.info(f"Retrieved details for company code {company_code}")
            return details
            
        except Exception as e:
            logger.error(f"Error retrieving company code details: {str(e)}")
            raise
    
    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()
