import time
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Проверка доступности Arhiplex
try:
    import arhiplexpy
    ARHIPLEX_AVAILABLE = True
except ImportError as e:
    ARHIPLEX_AVAILABLE = False
    print(f"\nОШИБКА: arhiplexpy не установлен: {e}")
    print("Установите arhiplexpy перед использованием")
    raise


def fit(flight, stand, priorities):
    """
    Функция для расчета удовлетворенности
    """
    try:
        from src.additional_func import fit as original_fit
        return original_fit(flight, stand, priorities)
    except ImportError:
        base_score = 10.0
        if flight.AC_type != stand.AC_type:
            base_score *= 0.7
        if stand.is_priority:
            base_score *= 1.2
        return base_score


def arhiplex_solver(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=None,
        time_limit_seconds: int = 60,
        mip_rel_gap: float = 0.01,
        mip_abs_gap: float = 0.000001,
        threads: int = 0,
        presolve: str = "on",
        verbose: bool = True):
    """
    Решение задачи через Arhiplex решатель
    """
    
    if not ARHIPLEX_AVAILABLE:
        raise RuntimeError("Arhiplexpy не доступен")
    
    if config is None:
        try:
            from src.config import Config
            config = Config(data_path="data/")
        except ImportError:
            class DefaultConfig:
                def __init__(self):
                    self.max_tugs = 3
                    self.time_horizon = 1
                    self.time_step = 15
                    self.tug_duration = 15
                    self.start_date = "2024-01-01 00:00:00"
                    self.plot = type('Plot', (), {
                        'colormap': 'tab20',
                        'grid_alpha': 0.3,
                        'figure_size': type('Size', (), {'width': 15, 'height': 10})
                    })()
            config = DefaultConfig()

    timing = {}
    model_start = time.time()
    
    # Базовые параметры
    num_flights = len(flights)
    num_parking_spots = len(stands)
    max_tugs = config.max_tugs
    tug_duration = timedelta(minutes=config.tug_duration)
    time_horizon = timedelta(days=config.time_horizon)
    time_step = timedelta(minutes=config.time_step)
    
    num_time_steps = int(time_horizon / time_step)
    start_time = datetime.strptime(config.start_date, "%Y-%m-%d %H:%M:%S")
    time_grid = [start_time + i * time_step for i in range(num_time_steps)]

    print("\nARHIPLEX SOLVER")
    print(f"Рейсов: {num_flights}, Стоянок: {num_parking_spots}")
    print(f"Временных шагов: {num_time_steps}, Макс. буксиров: {max_tugs}")

    # Времена прибытия и отправления
    arrival_times = [flight.start_time for flight in flights]
    departure_times = [flight.end_time for flight in flights]
    
    # Матрица удовлетворенности
    satisfaction = [[fit(flight, stand, priorities)
                     for stand in stands] for flight in flights]
    
    # Запрещенные назначения
    prohibited_assignments = [
        (i, j) for i, flight in enumerate(flights) 
        for j, stand in enumerate(stands) 
        if (stand.AC_stand_code, flight.AC_Synchron_code) in prohibited_assignments_data
    ]
    prohibited_set = set(prohibited_assignments)
    
    # Ограничения по соседству
    neighbor_restrictions = [(i, j, k, l) 
        for i, flight1 in enumerate(flights)
        for k, flight2 in enumerate(flights) if i != k
        for j, stand1 in enumerate(stands)
        for l, stand2 in enumerate(stands)
        if (stand1.AC_stand_code, stand2.AC_stand_code) in neighbor_restrictions_data
    ]

    # Штрафы для групп
    group_type_penalties = []
    for flight_idx in range(num_flights):
        penalties_row = []
        for spot_idx in range(num_parking_spots):
            penalty = 0
            airline_group = next(
                (g for g in airline_groups if g.airline_group_name == flights[flight_idx].airline),
                None
            )
            if airline_group:
                if airline_group.airline_group_name == "lowcosters" and stands[spot_idx].AC_type_name != "МС с телетрапом":
                    penalty = -5
                elif airline_group.airline_group_name == "cargo" and stands[spot_idx].AC_type_name != "Технические МС":
                    penalty = -5
            penalties_row.append(penalty)
        group_type_penalties.append(penalties_row)

    # Вспомогательные функции
    def is_active(flight_idx, t):
        return arrival_times[flight_idx] <= time_grid[t] <= departure_times[flight_idx]

    def in_tug_window(flight_idx, t):
        return arrival_times[flight_idx] <= time_grid[t] < arrival_times[flight_idx] + tug_duration

    vars_start = time.time()
    
    try:
        # Создаем модель
        model = arhiplexpy.Model()
        
        # Настраиваем параметры
        if time_limit_seconds > 0:
            try:
                model.set_dbl_param("time_limit", float(time_limit_seconds))
            except:
                pass
        
        try:
            model.set_dbl_param("mip_rel_gap", mip_rel_gap)
        except:
            pass
        
        # Абсолютный зазор
        for param_name in ["abs_gap", "mip_abs_gap", "absolute_gap", "mip_absolute_gap"]:
            try:
                model.set_dbl_param(param_name, mip_abs_gap)
                break
            except:
                continue
        
        try:
            model.set_str_param("presolve", presolve)
        except:
            pass
        
        if threads > 0:
            try:
                model.set_int_param("threads", threads)
            except:
                pass
        
        model.set_objective_sense(arhiplexpy.objective_sense.maximize)
        
        # Создание переменных
        x_vars = {}  # (flight, spot, time)
        
        for flight in range(num_flights):
            for spot in range(num_parking_spots):
                if (flight, spot) in prohibited_set:
                    continue
                for t in range(num_time_steps):
                    coef = satisfaction[flight][spot] + group_type_penalties[flight][spot]
                    var_name = f"x_f{flight}_s{spot}_t{t}"
                    var = model.add_variable(0, 1, float(coef), arhiplexpy.variable_type.binary, var_name)
                    x_vars[(flight, spot, t)] = var
        
        u_vars = {}  # (flight, spot, time)
        for flight in range(num_flights):
            for spot in range(num_parking_spots):
                if (flight, spot) in prohibited_set:
                    continue
                for t in range(num_time_steps):
                    var_name = f"u_f{flight}_s{spot}_t{t}"
                    var = model.add_variable(0, 1, -0.1, arhiplexpy.variable_type.binary, var_name)
                    u_vars[(flight, spot, t)] = var
        
        timing['variables_creation'] = time.time() - vars_start
        
        constraints_start = time.time()
        
        # Ограничения
        
        # 1. Назначение рейсов
        for flight in range(num_flights):
            for t in range(num_time_steps):
                if is_active(flight, t):
                    active_vars = []
                    for spot in range(num_parking_spots):
                        if (flight, spot, t) in x_vars:
                            active_vars.append(x_vars[(flight, spot, t)])
                    
                    if active_vars:
                        if len(active_vars) == 1:
                            model.add_constraint(active_vars[0] == 1, f"assign_f{flight}_t{t}")
                        else:
                            model.add_constraint(sum(active_vars) == 1, f"assign_f{flight}_t{t}")
                else:
                    for spot in range(num_parking_spots):
                        if (flight, spot, t) in x_vars:
                            model.add_constraint(x_vars[(flight, spot, t)] == 0, 
                                                f"inactive_f{flight}_s{spot}_t{t}")

        # 2. Вместимость стоянок
        for spot in range(num_parking_spots):
            for t in range(num_time_steps):
                users = []
                for flight in range(num_flights):
                    if (flight, spot, t) in x_vars:
                        users.append(x_vars[(flight, spot, t)])
                
                if len(users) > 1:
                    model.add_constraint(sum(users) <= 1, f"capacity_s{spot}_t{t}")

        # 3. Запрещенные назначения
        for flight, spot in prohibited_set:
            for t in range(num_time_steps):
                if (flight, spot, t) in x_vars:
                    model.add_constraint(x_vars[(flight, spot, t)] == 0, 
                                        f"prohibited_f{flight}_s{spot}_t{t}")

        # 4. Ограничения по соседству
        for flight1, spot1, flight2, spot2 in neighbor_restrictions:
            for t in range(num_time_steps):
                if is_active(flight1, t) and is_active(flight2, t):
                    if (flight1, spot1, t) in x_vars and (flight2, spot2, t) in x_vars:
                        model.add_constraint(
                            x_vars[(flight1, spot1, t)] + x_vars[(flight2, spot2, t)] <= 1,
                            f"neighbor_f{flight1}_s{spot1}_f{flight2}_s{spot2}_t{t}"
                        )

        # 5. Ограничения на буксиры
        for t in range(num_time_steps):
            active_tugs = []
            for flight in range(num_flights):
                if in_tug_window(flight, t):
                    for spot in range(num_parking_spots):
                        if (flight, spot, t) in u_vars:
                            active_tugs.append(u_vars[(flight, spot, t)])
            
            if active_tugs:
                model.add_constraint(sum(active_tugs) <= max_tugs, f"tug_limit_t{t}")

        # 6. Связь буксиров с назначениями
        for flight in range(num_flights):
            for spot in range(num_parking_spots):
                if (flight, spot) in prohibited_set:
                    continue
                    
                for t in range(1, num_time_steps):
                    cond1 = (stands[spot].arr_tow == 'N' and 
                            time_grid[t-1] <= arrival_times[flight] and 
                            time_grid[t] >= arrival_times[flight])
                    
                    cond2 = (stands[spot].dep_tow == 'N' and 
                            time_grid[t-1] <= departure_times[flight] and 
                            time_grid[t] >= departure_times[flight])
                    
                    cond3 = (time_grid[t-1] >= arrival_times[flight] and 
                            time_grid[t] >= arrival_times[flight] and 
                            time_grid[t-1] <= departure_times[flight] and 
                            time_grid[t] <= departure_times[flight])
                    
                    if (cond1 or cond2 or cond3):
                        if ((flight, spot, t) in x_vars and 
                            (flight, spot, t-1) in x_vars and 
                            (flight, spot, t-1) in u_vars):
                            
                            model.add_constraint(
                                u_vars[(flight, spot, t-1)] >= 
                                x_vars[(flight, spot, t)] - x_vars[(flight, spot, t-1)],
                                f"tug_rel1_f{flight}_s{spot}_t{t}"
                            )
                            model.add_constraint(
                                u_vars[(flight, spot, t-1)] >= 
                                x_vars[(flight, spot, t-1)] - x_vars[(flight, spot, t)],
                                f"tug_rel2_f{flight}_s{spot}_t{t}"
                            )
        
        timing['constraints_creation'] = time.time() - constraints_start
        timing['model_creation'] = time.time() - model_start
        
        # Решение
        solve_start = time.time()
        result = model.solve()
        timing['solving'] = time.time() - solve_start
        timing['total'] = time.time() - model_start
        
        # Обработка результатов
        try:
            solution_status = result.get_solution_status()
            solve_result = result.get_solve_result()
            
            status_str = str(solution_status).lower()
            result_str = str(solve_result).lower()
            
            solution_found = ("optimal" in status_str or 
                             "feasible" in status_str or 
                             "success" in result_str or 
                             "optimal" in result_str)
            
            if solution_found:
                try:
                    objective_value = result.get_objective_value()
                except:
                    objective_value = None
                
                # Сбор решения
                schedule = {spot: [] for spot in range(num_parking_spots)}
                tugs = []
                tugs_t = []
                
                for t in range(num_time_steps):
                    cur_tg = 0
                    for flight in range(num_flights):
                        for spot in range(num_parking_spots):
                            if (flight, spot, t) in x_vars:
                                try:
                                    if result.get_variable_value(x_vars[(flight, spot, t)]) > 0.5:
                                        schedule[spot].append((time_grid[t], flight))
                                except:
                                    pass
                            
                            if (flight, spot, t) in u_vars:
                                try:
                                    if result.get_variable_value(u_vars[(flight, spot, t)]) > 0.5:
                                        cur_tg += 1
                                except:
                                    pass
                    
                    if (time_grid[t] >= arrival_times[0]) and (time_grid[t] <= max(departure_times)):
                        tugs.append(cur_tg)
                        tugs_t.append(
                            (start_time - arrival_times[0] + t * time_step).total_seconds() / 3600)
                
                # Статистика
                assigned_flights = set()
                used_stands = set()
                
                for (flight, spot, t) in x_vars:
                    try:
                        if result.get_variable_value(x_vars[(flight, spot, t)]) > 0.5:
                            assigned_flights.add(flight)
                            used_stands.add(spot)
                    except:
                        pass
                
                print(f"\nРешение найдено. ЦФ: {objective_value}")
                print(f"Назначено рейсов: {len(assigned_flights)} из {num_flights}")
                print(f"Использовано стоянок: {len(used_stands)} из {num_parking_spots}")
                
                # Визуализация
                if schedule and any(schedule.values()):
                    try:
                        colormap = plt.cm.get_cmap(config.plot.colormap, kk)
                    except:
                        colormap = plt.cm.get_cmap('tab20', kk)
                    
                    fig, ax = plt.subplots(figsize=(config.plot.figure_size.width, 
                                                    config.plot.figure_size.height))
                    
                    for spot, flights_list in schedule.items():
                        if flights_list:
                            flights_list = sorted(flights_list, key=lambda x: x[0])
                            for start_time, flight_id in flights_list:
                                end_time = start_time + time_step
                                color = colormap(flight_id % kk)
                                
                                ax.barh(spot,
                                       (end_time - start_time).total_seconds() / 3600,
                                       left=(start_time - arrival_times[0]).total_seconds() / 3600,
                                       color=color, edgecolor="black", linewidth=0.5)
                    
                    ax.set_xlabel("Time (Hours from Start)")
                    ax.set_ylabel("Parking Spots")
                    ax.set_title(f"Flight Schedule (Arhiplex)\nObjective: {objective_value:.4f}")
                    ax.grid(True, axis="x", linestyle="--", alpha=config.plot.grid_alpha)
                    
                    if tugs and tugs_t:
                        ax2 = ax.twinx()
                        ax2.plot(tugs_t, tugs, color='black', linewidth=2)
                        ax2.set_ylabel('Tug Usage Count')
                    
                    plt.tight_layout()
                    plt.show()
                
                return {
                    'status': 'optimal' if 'optimal' in status_str else 'feasible',
                    'objective_value': float(objective_value) if objective_value is not None else None,
                    'timing': timing,
                    'num_assigned_flights': len(assigned_flights),
                    'num_used_stands': len(used_stands)
                }
            else:
                print(f"\nРешение не найдено. Статус: {solution_status}")
                return {
                    'status': str(solution_status),
                    'objective_value': None,
                    'timing': timing
                }
                
        except Exception as e:
            print(f"\nОшибка при обработке результата: {e}")
            return {
                'status': 'error',
                'objective_value': None,
                'timing': timing,
                'error': str(e)
            }
    
    except Exception as e:
        print(f"\nКритическая ошибка: {e}")
        timing['total'] = time.time() - model_start
        return {
            'status': 'error',
            'objective_value': None,
            'timing': timing,
            'error': str(e)
        }


def cp_sat_solver_compatible(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=None,
        time_limit_seconds: int = 60,
        **kwargs):
    """Обертка для совместимости"""
    return arhiplex_solver(kk, flights, stands, priorities, prohibited_assignments_data,
                          neighbor_restrictions_data, airline_groups, config,
                          time_limit_seconds, **kwargs)


if __name__ == "__main__":
    print("Arhiplex solver module loaded")