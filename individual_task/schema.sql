PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS Dim_Date (
    date TEXT PRIMARY KEY NOT NULL,
    month INTEGER NOT NULL CHECK(month BETWEEN 1 AND 12),
    year INTEGER NOT NULL,
    period_id INTEGER NOT NULL CHECK(period_id BETWEEN 1 AND 3)
);

CREATE TABLE IF NOT EXISTS Dim_Product (
    product_id TEXT PRIMARY KEY NOT NULL,
    description TEXT NOT NULL CHECK(length(trim(description)) > 0)
);

CREATE TABLE IF NOT EXISTS Dim_Country (
    country TEXT PRIMARY KEY NOT NULL CHECK(length(trim(country)) > 0)
);

CREATE TABLE IF NOT EXISTS Dim_Currency (
    currency_code TEXT PRIMARY KEY NOT NULL,
    rate_to_uah REAL NOT NULL CHECK(rate_to_uah > 0),
    rate_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS Fact_Sales (
    source_row_id INTEGER PRIMARY KEY NOT NULL CHECK(typeof(source_row_id) = 'integer'),
    transaction_id TEXT NOT NULL CHECK(length(transaction_id) > 0),
    customer_id INTEGER NOT NULL CHECK(typeof(customer_id) = 'integer' AND customer_id > 0),
    purchase_date TEXT NOT NULL,
    date TEXT NOT NULL REFERENCES Dim_Date(date),
    product_id TEXT NOT NULL REFERENCES Dim_Product(product_id),
    country TEXT NOT NULL REFERENCES Dim_Country(country),
    period_id INTEGER NOT NULL CHECK(period_id BETWEEN 1 AND 3),
    quantity INTEGER NOT NULL CHECK(typeof(quantity) = 'integer' AND quantity > 0),
    price_pence INTEGER NOT NULL CHECK(typeof(price_pence) = 'integer' AND price_pence > 0),
    amount_pence INTEGER NOT NULL CHECK(typeof(amount_pence) = 'integer'
                                       AND amount_pence = quantity * price_pence)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS Loaded_Files (
    filename TEXT PRIMARY KEY NOT NULL,
    period_id INTEGER NOT NULL CHECK(period_id BETWEEN 1 AND 3),
    branch_taken TEXT NOT NULL,
    rows_loaded INTEGER NOT NULL CHECK(rows_loaded >= 0),
    loaded_at TEXT NOT NULL
);
