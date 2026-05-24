from datetime import datetime, timedelta
import time
import os

os.environ["XDG_CACHE_HOME"] = "/tmp"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib.pyplot as plt
from ortools.sat.python import cp_model

from src.cp_sat_solver.additional_func import fit
from src.config import Config

def cp_sat_solver_intervals(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config: Config = None):

    if config is None:
        config = Config(data_path="data/")

    timing = {}
    model_start = time.time()
    model = cp_model.CpModel()
    num_flights = len(flights)
    num_stands = len(stands)
    timing['model_creation'] = time.time() - model_start
    print(f"Создание модели: {timing['model_creation']:.2f} сек")

    start_time = datetime.strptime(config.start_date, "%Y-%m-%d %H:%M:%S")
    tug_duration = timedelta(minutes=config.tug_duration)

    flight_intervals = {} 
    tug_intervals = [] 
    vars_start = time.time()
    for f_idx, flight in enumerate(flights):
        start_min = int((flight.start_time - start_time).total_seconds() / 60)
        end_min = int((flight.end_time - start_time).total_seconds() / 60)
        duration = end_min - start_min
        if duration <= 0:
            continue

        num_subintervals = max(1, int(duration / 60))
        sub_duration = duration // num_subintervals
        flight_intervals[f_idx] = []

        for k in range(num_subintervals):
            sub_start = start_min + k * sub_duration
            sub_end = sub_start + sub_duration if k < num_subintervals - 1 else end_min

            for s_idx, stand in enumerate(stands):
                is_present = model.NewBoolVar(f'present_f{f_idx}_s{s_idx}_k{k}')
                interval = model.NewOptionalIntervalVar(
                    start=sub_start,
                    size=sub_end - sub_start,
                    end=sub_end,
                    is_present=is_present,
                    name=f'interval_f{f_idx}_s{s_idx}_k{k}'
                )
                flight_intervals[f_idx].append((s_idx, interval, is_present))
    timing['variables_creation'] = time.time() - vars_start
    print(f"Создание переменных: {timing['variables_creation']:.2f} сек")

    constraints_start = time.time()
    # 1. Каждый подинтервал занимает ровно одну стоянку
    for f_idx, intervals in flight_intervals.items():
        num_subintervals = max(1, len(intervals) // num_stands)
        for k in range(num_subintervals):
            model.AddExactlyOne([is_present for s_idx, interval, is_present
                                 in intervals[k*num_stands:(k+1)*num_stands]])

    # 2. No-overlap на стоянках
    for s_idx in range(num_stands):
        intervals_on_stand = [interval for f_idx, intervals in flight_intervals.items()
                              for st_idx, interval, is_present in intervals if st_idx == s_idx]
        if intervals_on_stand:
            model.AddNoOverlap(intervals_on_stand)

    # 3. Запрещённые назначения
    for f_idx, intervals in flight_intervals.items():
        for s_idx, interval, is_present in intervals:
            if (stands[s_idx].AC_stand_code, flights[f_idx].AC_Synchron_code) in prohibited_assignments_data:
                model.Add(is_present == 0)

    # 4. Ограничения соседства
    def _to_f_idx(x):
        if x is None: return None
        if isinstance(x, int): return x if 0 <= x < num_flights else None
        for i, fl in enumerate(flights):
            if getattr(fl, 'AC_Synchron_code', None) == x or getattr(fl, 'flight_id', None) == x:
                return i
        return None

    def _to_s_idx(x):
        if x is None: return None
        if isinstance(x, int): return x if 0 <= x < num_stands else None
        for i, st in enumerate(stands):
            if getattr(st, 'AC_stand_code', None) == x or getattr(st, 'stand_id', None) == x:
                return i
        return None

    for item in neighbor_restrictions_data:
        try:
            length = len(item)
        except TypeError:
            continue

        if length == 4:
            f1, s1, f2, s2 = item
            f1_idx = _to_f_idx(f1)
            s1_idx = _to_s_idx(s1)
            f2_idx = _to_f_idx(f2)
            s2_idx = _to_s_idx(s2)
            if None in (f1_idx, s1_idx, f2_idx, s2_idx):
                continue
            for s_idx1, interval1, _ in flight_intervals[f1_idx]:
                if s_idx1 != s1_idx: continue
                for s_idx2, interval2, _ in flight_intervals[f2_idx]:
                    if s_idx2 != s2_idx: continue
                    model.AddNoOverlap([interval1, interval2])
        elif length == 2:
            s1, s2 = item
            s1_idx = _to_s_idx(s1)
            s2_idx = _to_s_idx(s2)
            if s1_idx is None or s2_idx is None: continue
            for f1_idx in range(num_flights):
                for f2_idx in range(f1_idx + 1, num_flights):
                    for s_idx1, interval1, _ in flight_intervals[f1_idx]:
                        if s_idx1 != s1_idx: continue
                        for s_idx2, interval2, _ in flight_intervals[f2_idx]:
                            if s_idx2 != s2_idx: continue
                            model.AddNoOverlap([interval1, interval2])

    # 5. Интервалы буксировки между подинтервалами
    for f_idx, intervals in flight_intervals.items():
        num_subintervals = max(1, len(intervals) // num_stands)
        for k in range(num_subintervals - 1):
            for s_idx1, interval1, is_present1 in intervals[k*num_stands:(k+1)*num_stands]:
                for s_idx2, interval2, is_present2 in intervals[(k+1)*num_stands:(k+2)*num_stands]:
                    if s_idx1 == s_idx2:
                        continue
                    tug_needed = model.NewBoolVar(f'tug_needed_f{f_idx}_k{k}_s{s_idx1}_s{s_idx2}')
                    model.AddBoolOr([is_present1.Not(), is_present2.Not(), tug_needed])
                    tug_start = interval1.EndExpr()
                    tug_var = model.NewOptionalIntervalVar(
                        start=tug_start,
                        size=max(1, int(tug_duration.total_seconds()/60)),
                        end=tug_start + max(1, int(tug_duration.total_seconds()/60)),
                        is_present=tug_needed,
                        name=f'tug_f{f_idx}_k{k}_s{s_idx1}_s{s_idx2}'
                    )
                    tug_intervals.append((tug_var, tug_needed))

    if tug_intervals:
        demands = [1 for _ in tug_intervals]
        model.AddCumulative([t[0] for t in tug_intervals], demands, config.max_tugs)

    timing['constraints_creation'] = time.time() - constraints_start
    print(f"Создание ограничений: {timing['constraints_creation']:.2f} сек")

    # Целевая функция
    obj_terms = []
    for f_idx, intervals in flight_intervals.items():
        for s_idx, interval, is_present in intervals:
            sat = fit(flights[f_idx], stands[s_idx], priorities)
            penalty = 0
            airline_group = next((g for g in airline_groups 
                                if g.airline_group_name == flights[f_idx].airline), None)
            if airline_group:
                if airline_group.airline_group_name == "lowcosters" and stands[s_idx].AC_type_name != "МС с телетрапом":
                    penalty = -5
                elif airline_group.airline_group_name == "cargo" and stands[s_idx].AC_type_name != "Технические МС":
                    penalty = -5
            obj_terms.append(sat * is_present + penalty * is_present)

    tug_penalty = getattr(config, 'tug_penalty', 0.1)
    for tug_var, tug_bool in tug_intervals:
        obj_terms.append(-tug_penalty * tug_bool)

    model.Maximize(sum(obj_terms))

    # Решение
    solve_start = time.time()
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60
    solver.parameters.num_search_workers = 12
    status = solver.Solve(model)
    timing['solving'] = time.time() - solve_start
    timing['total'] = time.time() - model_start
    print(f"Решение модели: {timing['solving']:.2f} сек")
    print(f"Общее время: {timing['total']:.2f} сек")

    print(f"Статус решения: {solver.StatusName(status)}, "
          f"Целевая функция: {solver.ObjectiveValue() if status in [cp_model.OPTIMAL, cp_model.FEASIBLE] else 'N/A'}")

    # Формирование расписания для визуализации
    schedule = {s_idx: [] for s_idx in range(num_stands)}
    for f_idx, intervals in flight_intervals.items():
        for s_idx, interval, is_present in intervals:
            if solver.BooleanValue(is_present):
                start_min = solver.Value(interval.StartExpr())
                end_min = solver.Value(interval.EndExpr())
                schedule[s_idx].append((start_time + timedelta(minutes=start_min),
                                        start_time + timedelta(minutes=end_min),
                                        f_idx))

    colormap = plt.cm.get_cmap(config.plot.colormap, kk)
    fig, ax = plt.subplots(figsize=(config.plot.figure_size.width, config.plot.figure_size.height))
    for s_idx, intervals in schedule.items():
        for start, end, f_idx in intervals:
            ax.barh(s_idx, (end - start).total_seconds() / 3600,
                    left=(start - start_time).total_seconds() / 3600,
                    color=colormap(f_idx % kk),
                    edgecolor="black")
    ax.set_xlabel("Time (hours from start)")
    ax.set_ylabel("Parking spots")
    ax.grid(True, axis="x", linestyle="--", alpha=config.plot.grid_alpha)
    plt.show()

    assignment = {}
    for f_idx, intervals in flight_intervals.items():
        assignment[f_idx] = []
        num_subintervals = max(1, len(intervals) // num_stands)
        for k in range(num_subintervals):
            for s_idx, interval, is_present in intervals[k*num_stands:(k+1)*num_stands]:
                if solver.BooleanValue(is_present):
                    assignment[f_idx].append((s_idx,
                                              solver.Value(interval.StartExpr()),
                                              solver.Value(interval.EndExpr())))

    return {
        'status': solver.StatusName(status),
        'objective_value': solver.ObjectiveValue() if status in [cp_model.OPTIMAL, cp_model.FEASIBLE] else None,
        'assignment': assignment,
        'timing': timing
    }
