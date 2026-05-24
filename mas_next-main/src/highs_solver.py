import time
import os
from datetime import datetime, timedelta

os.environ["XDG_CACHE_HOME"] = "/tmp"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib.pyplot as plt
import numpy as np
from src.config import Config
from src.additional_func import fit

try:
    import highspy
    from highspy import Highs, HighsLp
    HIGHS_AVAILABLE = True
except Exception:
    HIGHS_AVAILABLE = False


def highs_solver(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config: Config = None,
        time_limit_seconds: int = 60,
        use_neighbor_restrictions: bool = True):

    if not HIGHS_AVAILABLE:
        raise ImportError("Модуль highspy не установлен. Установите: pip install highspy")

    if config is None:
        config = Config(data_path="data/")

    timing = {}
    
    # Время создания модели
    model_start = time.time()
    
    # Создание модели HiGHS
    h = Highs()
    h.setOptionValue("time_limit", float(time_limit_seconds))
    h.setOptionValue("log_to_console", True)
    h.setOptionValue("output_flag", True)
    
    timing['model_creation'] = time.time() - model_start

    num_flights = len(flights)
    num_parking_spots = len(stands)
    max_tugs = config.max_tugs
    time_horizon = timedelta(days=config.time_horizon)
    time_step = timedelta(minutes=config.time_step)
    num_time_steps = int(time_horizon / time_step)
    start_time = datetime.strptime(config.start_date, "%Y-%m-%d %H:%M:%S")
    time_grid = [start_time + i * time_step for i in range(num_time_steps)]

    # Удовлетворенность
    satisfaction = [[fit(f, s, priorities) for s in stands] for f in flights]

    # Штрафы по группам
    group_type_penalties = []
    for f_idx in range(num_flights):
        row = []
        g = next((g for g in airline_groups if g.airline_group_name == flights[f_idx].airline), None)
        for s_idx in range(num_parking_spots):
            p = 0
            if g:
                if g.airline_group_name == "lowcosters" and stands[s_idx].AC_type_name != "МС с телетрапом":
                    p = -5
                elif g.airline_group_name == "cargo" and stands[s_idx].AC_type_name != "Технические МС":
                    p = -5
            row.append(p)
        group_type_penalties.append(row)

    # Время создания переменных
    vars_start = time.time()
    

    x_indices = {} 
    y_indices = {}
    col_cost = []
    col_lower = []
    col_upper = []
    integrality = []

    var_id = 0
    for f in range(num_flights):
        flight_start = flights[f].start_time
        flight_end = flights[f].end_time
        for t, t_val in enumerate(time_grid):
            if flight_start <= t_val <= flight_end:
                for s in range(num_parking_spots):

                    x_indices[(f, s, t)] = var_id
                    cost_x = float(satisfaction[f][s]) + float(group_type_penalties[f][s])
                    col_cost.append(cost_x)
                    col_lower.append(0.0)
                    col_upper.append(1.0)
                    integrality.append(highspy.HighsVarType.kInteger)
                    var_id += 1
                    
                    y_indices[(f, s, t)] = var_id
                    col_cost.append(-0.1)
                    col_lower.append(0.0)
                    col_upper.append(1.0)
                    integrality.append(highspy.HighsVarType.kInteger)
                    var_id += 1
    
    num_cols = len(col_cost)
    timing['variables_creation'] = time.time() - vars_start

    # Время добавления ограничений
    constraints_start = time.time()
    
    # Создание ограничений
    row_lower = []
    row_upper = []
    col_row_indices = [[] for _ in range(num_cols)]
    col_row_values = [[] for _ in range(num_cols)]

    def add_constraint(cols, vals, lower, upper):
        row_id = len(row_lower)
        row_lower.append(float(lower))
        row_upper.append(float(upper))
        for cj, vj in zip(cols, vals):
            col_row_indices[cj].append(row_id)
            col_row_values[cj].append(float(vj))
        return row_id

    # 1. Рейс на одной стоянке в каждый момент
    for f in range(num_flights):
        for t, t_val in enumerate(time_grid):
            relevant_stands = [s for s in range(num_parking_spots) if (f, s, t) in x_indices]
            if relevant_stands:
                cols = [x_indices[(f, s, t)] for s in relevant_stands]
                vals = [1.0] * len(cols)
                add_constraint(cols, vals, 1.0, 1.0)

    # 2. Каждая стоянка максимум один рейс
    for s in range(num_parking_spots):
        for t, t_val in enumerate(time_grid):
            relevant_flights = [f for f in range(num_flights) if (f, s, t) in x_indices]
            if relevant_flights:
                cols = [x_indices[(f, s, t)] for f in relevant_flights]
                vals = [1.0] * len(cols)
                add_constraint(cols, vals, -highspy.kHighsInf, 1.0)

    # 3. Запрещенные назначения
    for (f_idx, s_idx) in [(i, j) for i, fl in enumerate(flights) for j, st in enumerate(stands)
                           if (st.AC_stand_code, fl.AC_Synchron_code) in prohibited_assignments_data]:
        for t in range(num_time_steps):
            if (f_idx, s_idx, t) in x_indices:
                add_constraint([x_indices[(f_idx, s_idx, t)]], [1.0], 0.0, 0.0)

    # 4. Соседние ограничения
    if use_neighbor_restrictions and neighbor_restrictions_data:
        for (f1, s1, f2, s2) in [(i, j, k, l) for i, fl1 in enumerate(flights)
                                 for k, fl2 in enumerate(flights) if i != k
                                 for j, st1 in enumerate(stands) for l, st2 in enumerate(stands)
                                 if (st1.AC_stand_code, st2.AC_stand_code) in neighbor_restrictions_data]:
            for t in range(num_time_steps):
                if (f1, s1, t) in x_indices and (f2, s2, t) in x_indices:
                    cols = [x_indices[(f1, s1, t)], x_indices[(f2, s2, t)]]
                    vals = [1.0, 1.0]
                    add_constraint(cols, vals, -highspy.kHighsInf, 1.0)

    # 5. Ограничение буксиров
    for t in range(num_time_steps):
        tug_vars = [y_indices[(f, s, t)] for f in range(num_flights) 
                   for s in range(num_parking_spots) if (f, s, t) in y_indices]
        if tug_vars:
            add_constraint(tug_vars, [1.0] * len(tug_vars), -highspy.kHighsInf, float(max_tugs))

    # 6. Связь буксиров с перемещением
    for f in range(num_flights):
        for s in range(num_parking_spots):
            for t in range(1, num_time_steps):
                if (f, s, t) in y_indices:
                    prev_exists = (f, s, t - 1) in x_indices
                    cur_exists = (f, s, t) in x_indices
                    
                    if prev_exists and cur_exists:
                        cols = [y_indices[(f, s, t)], x_indices[(f, s, t - 1)], x_indices[(f, s, t)]]
                        vals = [1.0, -1.0, 1.0]
                        add_constraint(cols, vals, 0.0, highspy.kHighsInf)
                        
                        cols = [y_indices[(f, s, t)], x_indices[(f, s, t)], x_indices[(f, s, t - 1)]]
                        vals = [1.0, -1.0, 1.0]
                        add_constraint(cols, vals, 0.0, highspy.kHighsInf)
                        
                    elif prev_exists and not cur_exists:
                        cols = [y_indices[(f, s, t)], x_indices[(f, s, t - 1)]]
                        vals = [1.0, -1.0]
                        add_constraint(cols, vals, 0.0, highspy.kHighsInf)
                        
                    elif cur_exists and not prev_exists:
                        cols = [y_indices[(f, s, t)], x_indices[(f, s, t)]]
                        vals = [1.0, -1.0]
                        add_constraint(cols, vals, 0.0, highspy.kHighsInf)
    
    timing['constraints_creation'] = time.time() - constraints_start

    start = np.zeros(num_cols + 1, dtype=np.int32)
    cumulative = 0
    all_indices = []
    all_values = []
    
    for j in range(num_cols):
        start[j] = cumulative
        inds = col_row_indices[j]
        vals = col_row_values[j]
        if inds:
            all_indices.extend(inds)
            all_values.extend(vals)
            cumulative += len(inds)
    
    start[num_cols] = cumulative
    
    if cumulative > 0:
        index_ = np.array(all_indices, dtype=np.int32)
        value_ = np.array(all_values, dtype=np.double)
    else:
        index_ = np.array([], dtype=np.int32)
        value_ = np.array([], dtype=np.double)

    lp = HighsLp()
    lp.num_col_ = int(num_cols)
    lp.num_row_ = int(len(row_lower))
    lp.col_cost_ = np.array(col_cost, dtype=np.double)
    lp.col_lower_ = np.array(col_lower, dtype=np.double)
    lp.col_upper_ = np.array(col_upper, dtype=np.double)
    lp.row_lower_ = np.array(row_lower, dtype=np.double)
    lp.row_upper_ = np.array(row_upper, dtype=np.double)

    lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = index_
    lp.a_matrix_.value_ = value_
    lp.integrality_ = integrality

    # Время решения
    solve_start = time.time()
    
    # Передача модели и решение
    h.passModel(lp)
    h.run()
    
    timing['solving'] = time.time() - solve_start
    timing['total'] = time.time() - model_start

    print("\nСтатистика по времени:")
    print(f"Создание модели: {timing['model_creation']:.2f} сек")
    print(f"Создание переменных: {timing['variables_creation']:.2f} сек")
    print(f"Создание ограничений: {timing['constraints_creation']:.2f} сек")
    print(f"Решение: {timing['solving']:.2f} сек")
    print(f"Общее время: {timing['total']:.2f} сек")

    # Визуализация результатов
    visualize_highs_results(flights, stands, x_indices, time_grid, config, kk, h)

    # Получение статуса и целевой функции
    info = h.getInfo()
    model_status = h.getModelStatus()
    objective_value = info.objective_function_value if info is not None else None

    return {
        'status': str(h.modelStatusToString(model_status)),
        'objective_value': objective_value, 
        'timing': timing
    }


def visualize_highs_results(flights, stands, x_indices, time_grid, config, kk, highs_model):
    model_status = highs_model.getModelStatus()
    if model_status not in (highspy.HighsModelStatus.kOptimal, 
                          highspy.HighsModelStatus.kTimeLimit,
                          highspy.HighsModelStatus.kSolutionLimit):
        print("Решение ещё не найдено, визуализация невозможна")
        return

    solution = highs_model.getSolution()
    if not solution or not hasattr(solution, 'col_value'):
        print("Нет решения для визуализации")
        return

    num_parking_spots = len(stands)
    schedule = {spot: [] for spot in range(num_parking_spots)}

    for (f, s, t), idx in x_indices.items():
        if solution.col_value[idx] > 0.5:
            schedule[s].append((time_grid[t], f))

    colormap = plt.cm.get_cmap(config.plot.colormap, kk)
    fig, ax = plt.subplots(
        figsize=(config.plot.figure_size.width, config.plot.figure_size.height)
    )

    for spot, flights_list in schedule.items():
        flights_list = sorted(flights_list, key=lambda x: x[0])
        for start_time, flight_id in flights_list:
            end_time = start_time + timedelta(minutes=config.time_step)
            color = colormap(flight_id % kk)
            ax.barh(
                spot,
                (end_time - start_time).total_seconds() / 3600,
                left=(start_time - time_grid[0]).total_seconds() / 3600,
                color=color,
                edgecolor="black",
            )

    ax.set_xlabel("Time (Hours from Start)")
    ax.set_ylabel("Parking Spots")
    ax.set_title("HiGHS Flight Schedule")
    ax.grid(True, axis="x", linestyle="--", alpha=config.plot.grid_alpha)
    plt.show()
