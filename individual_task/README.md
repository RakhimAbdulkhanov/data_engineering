# Індивідуальне завдання: Мультивалютний роздрібний конвеєр даних

Комплексний Python-проєкт, що об'єднує 5 лабораторних робіт курсу «Методи та технології інженерії даних» у єдиний наскрізний data-driven конвеєр:

1. **ЛР 9 - Apache Airflow (оркестрація та умовне розгалуження)**: DAG `retail_multicurrency_pipeline` перевіряє якість кожного періоду і маршрутизує його у `clean_data` (Періоди 1 і 3) або `skip_cleaning` (Період 2).
2. **ЛР 6 - API НБУ та Parquet**: отримання офіційних курсів валют (`GBP`, `USD`, `EUR`) через REST API НБУ (`bank.gov.ua`), мультивалютний перерахунок із roundtrip-перевіркою, порівняння розміру та швидкості читання CSV проти Parquet (Snappy).
3. **ЛР 7 - Інкрементальна обробка та трекінг змін**: послідовна обробка 3 хронологічних періодів продажів у цілих пенсах (`amount_pence`), облік `new / updated / unchanged` клієнтів та доказ еквівалентності `incremental == full` (`0` пенсів розбіжності).
4. **ЛР 8 - Сховище даних DWH (SQLite, схема "Зірка")**: таблиці вимірів `Dim_Date`, `Dim_Product`, `Dim_Country`, `Dim_Currency`, таблиця фактів `Fact_Sales` та журнал ідемпотентності `Loaded_Files` із SQL-аналітикою (`JOIN`, `GROUP BY`, `SUM`).
5. **ЛР 2 - Інтерактивний BI-дашборд (Dash + Plotly)**: веб-інтерфейс поверх SQLite DWH та Parquet із живим перемиканням валюти (`GBP / UAH / USD / EUR`), накопичувального періоду (`1 / 1-2 / 1-3`) та країни.

## Швидкий запуск (Windows)

```powershell
# 1. Запустити повний 3-періодний конвеєр і побудувати DWH + Parquet + аудит
python run_pipeline.py

# 2. Запустити інтерактивний BI-дашборд на http://127.0.0.1:8050
python dashboard.py

# 3. Запустити автоматичні тести
pytest tests/test_pipeline.py -v
```

## Запуск реального Apache Airflow 3.3.2 (WSL Ubuntu)

```powershell
# Термінал 1: запуск Airflow Web UI + Scheduler на http://127.0.0.1:8080
wsl -d Ubuntu -- bash /mnt/f/university/3yr-1/data_engineering/individual_task/start_airflow.sh

# Термінал 2: автоматичний запуск та верифікація 3 періодів через REST API Airflow
python run_airflow_demo.py
```
