"""Maps the dataset's product names, which changed over the years, to departments."""

PRODUCT_TO_DEPARTMENT = {
    "Credit reporting": "credit_reporting",
    "Credit reporting, credit repair services, or other personal consumer reports": "credit_reporting",
    "Credit reporting or other personal consumer reports": "credit_reporting",
    "Debt collection": "debt_collection",
    "Mortgage": "mortgage",
    "Credit card": "cards",
    "Prepaid card": "cards",
    "Credit card or prepaid card": "cards",
    "Bank account or service": "bank_account",
    "Checking or savings account": "bank_account",
    "Money transfers": "money_transfer",
    "Virtual currency": "money_transfer",
    "Money transfer, virtual currency, or money service": "money_transfer",
    "Student loan": "student_loan",
    "Consumer Loan": "personal_loan",
    "Vehicle loan or lease": "personal_loan",
    "Payday loan": "personal_loan",
    "Payday loan, title loan, or personal loan": "personal_loan",
    "Payday loan, title loan, personal loan, or advance loan": "personal_loan",
}

DEPARTMENTS = sorted(set(PRODUCT_TO_DEPARTMENT.values()))
