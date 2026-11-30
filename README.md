# Запуск
Требования: Python 3.9+, `pip install pandas numpy`.

    python3 code/detect.py /путь/к/students.csv

Скрипт создаёт `anomalies.csv` в текущей папке (заголовки `ProcessInstanceId,AnomalyType,Explanation`, UTF-8, запятая) и выводит сводку по типам.
Файлы: `anomalies.csv` — результат, `report.md` — отчёт, `code/detect.py` — анализ.
