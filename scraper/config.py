import os

# Root HDB URLs
PARENT_URL: str = "https://www.hdb.gov.sg/buying-a-flat/flat-grant-and-loan-eligibility"
BASE_DOMAIN: str = "https://www.hdb.gov.sg"

# Data output folder
DATA_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUT_FILENAME: str = os.path.join(DATA_DIR, "hdb_grant_loan_eligibility.txt")

# Playwright Browser Core Setup Parameters
VIEWPORT_WIDTH: int = 1280
VIEWPORT_HEIGHT: int = 800
USER_AGENT: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"