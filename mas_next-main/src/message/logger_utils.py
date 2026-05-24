import time
import tracemalloc
import logging
from contextlib import contextmanager
import re
import pandas as pd

tracemalloc.start()
logging.basicConfig(
    filename='detailed_logs.txt',
    level=logging.DEBUG,
    format='%(asctime)s - EVENT: %(message)s'
)

def log_event(event, obj, elapsed_time=None, extra_params=None):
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
    start_time = time.perf_counter()
    try:
        yield
    finally:
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        log_event(event, obj, elapsed_time=elapsed_time, extra_params=extra_params)

def decode_field(text):

    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return text.encode('utf-8').decode('unicode_escape')
        
def analyze_logs(log_file):
    # Регулярное выражение для парсинга строки лога
    pattern = re.compile(
        r'^(?P<timestamp>[\d\-\s:,.]+) - EVENT: (?P<event>.*?) - Class: (?P<class>\w+) - '
        r'Params: (?P<params>\{.*?\}) - Elapsed: (?P<elapsed>[\d.]+) sec - '
        r'Memory: (?P<memory>\d+) KB - Extra: (?P<extra>\{.*\})$'
    )
    
    records = []
    with open(log_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            match = pattern.match(line)
            if match:
                d = match.groupdict()
                # Преобразуем escape-последовательности для event
                d['event'] = d['event'].encode('utf-8').decode('unicode_escape')
                # Обработка полей, представляющих словари (params, extra)
                d['params'] = decode_field(d['params'])
                d['extra'] = decode_field(d['extra'])
                try:
                    d['elapsed'] = float(d['elapsed'])
                except Exception as e:
                    print("Ошибка преобразования elapsed:", e)
                    d['elapsed'] = None
                try:
                    d['memory'] = int(d['memory'])
                except Exception as e:
                    print("Ошибка преобразования memory:", e)
                    d['memory'] = None
                records.append(d)
            else:
                print("Не удалось распарсить строку:", line)
    
    if not records:
        print("Лог не содержит парсируемых записей.")
        return pd.DataFrame()
    
    df = pd.DataFrame(records)
    # Группировка по event и cl
    grouped = df.groupby(['event', 'class']).agg({'elapsed': 'max', 'memory': 'max'}).reset_index()
    sorted_grouped = grouped.sort_values(by=['elapsed', 'memory'], ascending=False)
    return sorted_grouped

if __name__ == '__main__':
    log_file = 'detailed_logs.txt'
    analysis_df = analyze_logs(log_file)
    print(analysis_df)