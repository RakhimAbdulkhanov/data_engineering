from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SOURCE_CSV = BASE_DIR.parent / "lab7" / "task" / "data_student_rfm1.csv"
SCHEMA_SQL = BASE_DIR / "schema.sql"

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
STAGING_DIR = DATA_DIR / "staging"
PROCESSED_DIR = DATA_DIR / "processed"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
DB_PATH = WAREHOUSE_DIR / "retail_dwh.db"

# три послідовні часові періоди без перетину дат
PERIOD_RANGES = {
    1: ("2010-12-01", "2011-04-01"),
    2: ("2011-04-01", "2011-08-01"),
    3: ("2011-08-01", "2011-12-10"),
}

# період 2 спеціально приходить вже очищеним шоб в airflow спрацювали обидві гілки
BATCH_FILES = {
    1: "period_1_raw.csv",
    2: "period_2_clean.csv",
    3: "period_3_raw.csv",
}

NBU_API_URL = "https://bank.gov.ua/NBUStatService/v1/statdirectory/exchange?json"
CURRENCIES = ("GBP", "USD", "EUR")
