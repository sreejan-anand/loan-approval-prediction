# Data and method notes

Source: requested FFIEC/CFPB HMDA Data Browser API query for VT, year 2024, home-purchase purpose 1, action codes 1, 2 and 3. Official API documentation: https://ffiec.cfpb.gov/documentation/api/data-browser/

The saved CSV has 6,735 rows and 99 public fields. Codes 1 (loan originated) and 2 (approved but not accepted) map to Approved (0); code 3 (application denied) maps to Denied (1). Inputs are income, loan amount, and debt-to-income ratio. Loan amount is converted to thousands of dollars. Published DTI bands are represented approximately: under 20=10; 20 to under 30=25; 30 to under 36=33; 50 to 60=55; above 60=65. Numeric values remain numeric. Rows with missing inputs or non-positive income/loan values are excluded.

Evaluation uses an 80/20 stratified split with seed 42. Scaling and logistic regression fit on training rows only. A most-frequent classifier is the baseline. Denied is the positive class. The 50% cutoff is the main result; 25% illustrates the tradeoff.

Limits: one state/year, incomplete-row selection, approximate DTI bands, class imbalance, no fairness audit or external validation. The model estimates reported historical lender action, not creditworthiness, repayment, or default. Classroom use only.

Source links:
https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=VT&years=2024&loan_purposes=1&actions_taken=1,2,3
https://ffiec.cfpb.gov/documentation/api/data-browser/
