"""
Data models and schemas for financial transactions and SAP integration
"""

from datetime import datetime, date
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator
from enum import Enum


class DocumentType(str, Enum):
    """Document types for financial transactions"""
    INVOICE = "KR"
    CREDIT_NOTE = "KG"
    PAYMENT = "KZ"
    JOURNAL = "SA"
    GENERAL_LEDGER = "AA"


class AccountType(str, Enum):
    """Account types"""
    CUSTOMER = "D"
    VENDOR = "K"
    GL_ACCOUNT = "S"
    ASSET = "A"


class DebitCreditIndicator(str, Enum):
    """Debit/Credit indicators"""
    DEBIT = "S"
    CREDIT = "H"


class TransactionStatus(str, Enum):
    """Transaction processing status"""
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    POSTED = "POSTED"
    ERROR = "ERROR"


class AnomalyType(str, Enum):
    """Types of anomalies that can be detected"""
    AMOUNT_ANOMALY = "AMOUNT_ANOMALY"
    ACCOUNT_ANOMALY = "ACCOUNT_ANOMALY"
    TIMING_ANOMALY = "TIMING_ANOMALY"
    PATTERN_ANOMALY = "PATTERN_ANOMALY"
    COMPLIANCE_ANOMALY = "COMPLIANCE_ANOMALY"


class RiskLevel(str, Enum):
    """Risk levels for anomalies and compliance issues"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class BaseFinancialModel(BaseModel):
    """Base model for financial data"""
    class Config:
        use_enum_values = True
        validate_assignment = True


class JournalEntryHeader(BaseFinancialModel):
    """Journal entry header model"""
    document_number: Optional[str] = Field(None, description="Document number")
    company_code: str = Field(..., description="Company code")
    fiscal_year: Optional[str] = Field(None, description="Fiscal year")
    posting_date: date = Field(..., description="Posting date")
    document_date: date = Field(..., description="Document date")
    document_type: DocumentType = Field(..., description="Document type")
    reference: Optional[str] = Field(None, description="Reference document")
    header_text: Optional[str] = Field(None, description="Header text")
    username: Optional[str] = Field(None, description="User who created document")
    transaction_currency: str = Field("USD", description="Transaction currency")
    
    @validator('posting_date', 'document_date')
    def validate_dates(cls, v):
        if v > date.today():
            raise ValueError("Date cannot be in the future")
        return v


class JournalEntryItem(BaseFinancialModel):
    """Journal entry line item model"""
    item_number: int = Field(..., description="Item number")
    gl_account: str = Field(..., description="GL account number")
    account_type: AccountType = Field(..., description="Account type")
    amount: float = Field(..., description="Amount in transaction currency")
    debit_credit_indicator: DebitCreditIndicator = Field(..., description="Debit/Credit indicator")
    cost_center: Optional[str] = Field(None, description="Cost center")
    profit_center: Optional[str] = Field(None, description="Profit center")
    item_text: Optional[str] = Field(None, description="Item text")
    tax_code: Optional[str] = Field(None, description="Tax code")
    business_area: Optional[str] = Field(None, description="Business area")
    
    @validator('amount')
    def validate_amount(cls, v):
        if v == 0:
            raise ValueError("Amount cannot be zero")
        return v


class JournalEntry(BaseFinancialModel):
    """Complete journal entry model"""
    header: JournalEntryHeader
    items: List[JournalEntryItem]
    
    @validator('items')
    def validate_balanced_entry(cls, v, values):
        """Validate that debits equal credits"""
        debit_total = sum(item.amount for item in v if item.debit_credit_indicator == DebitCreditIndicator.DEBIT)
        credit_total = sum(item.amount for item in v if item.debit_credit_indicator == DebitCreditIndicator.CREDIT)
        
        if abs(debit_total - credit_total) > 0.01:  # Allow for rounding differences
            raise ValueError(f"Journal entry not balanced: Debits {debit_total} != Credits {credit_total}")
        
        return v


class AccountBalance(BaseFinancialModel):
    """Account balance model"""
    gl_account: str = Field(..., description="GL account number")
    company_code: str = Field(..., description="Company code")
    fiscal_year: str = Field(..., description="Fiscal year")
    fiscal_period: str = Field(..., description="Fiscal period")
    balance: float = Field(..., description="Account balance")
    currency: str = Field(..., description="Currency")
    debit_balance: Optional[float] = Field(None, description="Debit balance")
    credit_balance: Optional[float] = Field(None, description="Credit balance")


class OpenItem(BaseFinancialModel):
    """Open item model for customer/vendor accounts"""
    company_code: str = Field(..., description="Company code")
    account_number: str = Field(..., description="Account number")
    document_number: str = Field(..., description="Document number")
    item_number: str = Field(..., description="Item number")
    fiscal_year: str = Field(..., description="Fiscal year")
    posting_date: date = Field(..., description="Posting date")
    document_date: date = Field(..., description="Document date")
    due_date: Optional[date] = Field(None, description="Due date")
    amount: float = Field(..., description="Amount")
    currency: str = Field(..., description="Currency")
    debit_credit_indicator: DebitCreditIndicator = Field(..., description="Debit/Credit indicator")
    item_text: Optional[str] = Field(None, description="Item text")
    is_clearing_item: bool = Field(False, description="Is this a clearing item")


class AnomalyDetection(BaseFinancialModel):
    """Anomaly detection result model"""
    transaction_id: str = Field(..., description="Transaction identifier")
    is_anomaly: bool = Field(..., description="Whether anomaly was detected")
    anomaly_score: float = Field(..., description="Anomaly confidence score")
    anomaly_type: AnomalyType = Field(..., description="Type of anomaly")
    risk_level: RiskLevel = Field(..., description="Risk level")
    detection_method: str = Field(..., description="Detection method used")
    detected_at: datetime = Field(default_factory=datetime.now, description="Detection timestamp")
    explanation: Optional[str] = Field(None, description="Human-readable explanation")
    feature_contributions: Optional[Dict[str, float]] = Field(None, description="Feature contributions to anomaly")
    
    @validator('anomaly_score')
    def validate_score(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Anomaly score must be between 0 and 1")
        return v


class ComplianceRisk(BaseFinancialModel):
    """Compliance risk assessment model"""
    transaction_id: str = Field(..., description="Transaction identifier")
    risk_type: str = Field(..., description="Type of compliance risk")
    risk_level: RiskLevel = Field(..., description="Risk level")
    risk_score: float = Field(..., description="Risk score (0-1)")
    rule_violated: Optional[str] = Field(None, description="Compliance rule violated")
    description: str = Field(..., description="Risk description")
    recommendation: Optional[str] = Field(None, description="Recommended action")
    detected_at: datetime = Field(default_factory=datetime.now, description="Detection timestamp")
    
    @validator('risk_score')
    def validate_risk_score(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Risk score must be between 0 and 1")
        return v


class CorrectionSuggestion(BaseFinancialModel):
    """Correction suggestion model"""
    transaction_id: str = Field(..., description="Transaction identifier")
    correction_type: str = Field(..., description="Type of correction needed")
    suggested_action: str = Field(..., description="Suggested correction action")
    field_to_correct: Optional[str] = Field(None, description="Field that needs correction")
    current_value: Optional[Any] = Field(None, description="Current value")
    suggested_value: Optional[Any] = Field(None, description="Suggested value")
    confidence: float = Field(..., description="Confidence in suggestion (0-1)")
    reasoning: str = Field(..., description="Reasoning behind suggestion")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    
    @validator('confidence')
    def validate_confidence(cls, v):
        if not 0 <= v <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        return v


class ReconciliationResult(BaseFinancialModel):
    """Reconciliation result model"""
    account_number: str = Field(..., description="Account number")
    reconciliation_date: date = Field(..., description="Reconciliation date")
    book_balance: float = Field(..., description="Book balance")
    bank_balance: float = Field(..., description="Bank balance")
    difference: float = Field(..., description="Reconciliation difference")
    is_reconciled: bool = Field(..., description="Whether account is reconciled")
    unmatched_items: List[str] = Field(default_factory=list, description="Unmatched item identifiers")
    reconciliation_status: str = Field(..., description="Reconciliation status")
    notes: Optional[str] = Field(None, description="Reconciliation notes")


class CompanyCode(BaseFinancialModel):
    """Company code model"""
    company_code: str = Field(..., description="Company code")
    name: str = Field(..., description="Company name")
    city: Optional[str] = Field(None, description="City")
    country: Optional[str] = Field(None, description="Country")
    currency: str = Field(..., description="Company currency")
    language: Optional[str] = Field(None, description="Language")
    fiscal_year_variant: Optional[str] = Field(None, description="Fiscal year variant")


class MLModelMetrics(BaseFinancialModel):
    """ML model performance metrics"""
    model_name: str = Field(..., description="Model name")
    model_type: str = Field(..., description="Model type")
    accuracy: Optional[float] = Field(None, description="Model accuracy")
    precision: Optional[float] = Field(None, description="Model precision")
    recall: Optional[float] = Field(None, description="Model recall")
    f1_score: Optional[float] = Field(None, description="F1 score")
    auc_roc: Optional[float] = Field(None, description="AUC-ROC score")
    training_samples: int = Field(..., description="Number of training samples")
    validation_samples: int = Field(..., description="Number of validation samples")
    last_trained: datetime = Field(..., description="Last training timestamp")
    model_version: str = Field(..., description="Model version")


class ProcessingResult(BaseFinancialModel):
    """Generic processing result model"""
    success: bool = Field(..., description="Whether processing was successful")
    message: str = Field(..., description="Result message")
    data: Optional[Any] = Field(None, description="Processed data")
    errors: Optional[List[str]] = Field(None, description="Error messages")
    warnings: Optional[List[str]] = Field(None, description="Warning messages")
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")
    timestamp: datetime = Field(default_factory=datetime.now, description="Processing timestamp")


class FinancialCloseRequest(BaseFinancialModel):
    """Financial close process request"""
    company_code: str = Field(..., description="Company code")
    fiscal_year: str = Field(..., description="Fiscal year")
    fiscal_period: str = Field(..., description="Fiscal period")
    close_type: str = Field(..., description="Type of close (month/quarter/year)")
    include_anomaly_detection: bool = Field(True, description="Run anomaly detection")
    include_reconciliation: bool = Field(True, description="Run auto-reconciliation")
    include_compliance_check: bool = Field(True, description="Run compliance checks")
    auto_post_corrections: bool = Field(False, description="Automatically post corrections")
    requested_by: str = Field(..., description="User requesting the close")
    requested_at: datetime = Field(default_factory=datetime.now, description="Request timestamp")


class FinancialCloseResult(BaseFinancialModel):
    """Financial close process result"""
    request_id: str = Field(..., description="Request identifier")
    company_code: str = Field(..., description="Company code")
    fiscal_year: str = Field(..., description="Fiscal year")
    fiscal_period: str = Field(..., description="Fiscal period")
    status: str = Field(..., description="Close status")
    started_at: datetime = Field(..., description="Process start time")
    completed_at: Optional[datetime] = Field(None, description="Process completion time")
    total_transactions_processed: int = Field(..., description="Total transactions processed")
    anomalies_detected: int = Field(..., description="Number of anomalies detected")
    corrections_suggested: int = Field(..., description="Number of corrections suggested")
    accounts_reconciled: int = Field(..., description("Number of accounts reconciled"))
    compliance_issues: int = Field(..., description="Number of compliance issues found")
    errors: Optional[List[str]] = Field(None, description="Processing errors")
    summary: Optional[str] = Field(None, description="Process summary")
