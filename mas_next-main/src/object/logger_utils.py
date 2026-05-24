import time
import tracemalloc
import logging
from contextlib import contextmanager
import re
import pandas as pd

# Запускаем трассировку выделения памяти (если ещё не запущена)
tracemalloc.start()

# Настройка логгера: файл, формат и уровень логирования
logging.basicConfig(
    filename='detailed_logs.txt',
    level=logging.DEBUG,
    format='%(asctime)s - EVENT: %(message)s'
)

def log_event(event, obj, elapsed_time=None, extra_params=None):
    """
    Функция логирования для единичного события.
    Записывает:
      - Название события
      - Имя класса и его текущее состояние
      - Если передан elapsed_time, то затраченное время операции (в секундах)
      - Текущее использование памяти
      - Дополнительные параметры
    """
    if extra_params is None:
        extra_params = {}
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    time_info = f"Elapsed: {elapsed_time:.6f} sec - " if elapsed_time is not None else ""
    log_message = (f"{event} - Class: {obj.__class__.__name__} - "
                   f"Params: {obj.__dict__} - "
                   f"{time_info}"
                   f"Memory: {current_mem//1024} KB - "
                   f"Extra: {extra_params}")
    logging.debug(log_message)

@contextmanager
def log_operation(event, obj, extra_params=None):
    """
    Контекстный менеджер, который:
      - Засекает время выполнения блока кода,
      - После завершения блока записывает в лог затраченное время,
      - Также логирует текущие параметры объекта и использование памяти.
    """
    start_time = time.perf_counter()
    try:
        yield
    finally:
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        log_event(event, obj, elapsed_time=elapsed_time, extra_params=extra_params)


def analyze_logs(log_file):
    """
    Функция анализирует лог-файл, группирует события по типу и классу,
    вычисляет максимальное время выполнения и максимальное использование памяти,
    и сортирует группы по этим метрикам.
    """
    # Предполагается, что каждая строка лога имеет формат:
    # "2025-03-21 12:00:00.123456 - EVENT: <сообщение лога>"
    # где <сообщение лога> содержит: "Название события - Class: <class> - Params: <dict> - Elapsed: <time> sec - Memory: <mem> KB - Extra: <dict>"
    pattern = re.compile(
        r'^(?P<timestamp>[\d\-\s:.]+) - EVENT: (?P<event>.+?) - Class: (?P<class>\w+) - '
        r'Params: (?P<params>\{.+?\}) - Elapsed: (?P<elapsed>[\d.]+) sec - Memory: (?P<memory>\d+) KB - Extra: (?P<extra>\{.*\})$'
    )
    
    records = []
    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            match = pattern.match(line)
            if match:
                d = match.groupdict()
                d['elapsed'] = float(d['elapsed'])
                d['memory'] = int(d['memory'])
                records.append(d)
    
    df = pd.DataFrame(records)
    # Группировка по событию и классу
    grouped = df.groupby(['event', 'class']).agg({'elapsed': 'max', 'memory': 'max'}).reset_index()
    sorted_grouped = grouped.sort_values(by=['elapsed', 'memory'], ascending=False)
    return sorted_grouped

if __name__ == '__main__':
    log_file = 'detailed_logs.txt'
    analysis_df = analyze_logs(log_file)
    print("Анализ логов (сортировка по наибольшему времени и памяти):")
    print(analysis_df)