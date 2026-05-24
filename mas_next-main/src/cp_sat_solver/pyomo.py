# Relaxed Pyomo model for aircraft scheduling wrapped in a function
import pyomo.environ as pyo
from datetime import datetime, timedelta
from .additional_func import fit


def pyomo_solver(
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config,
        solver_name='glpk'
    ):
    # 1) Time grid
    start = datetime.strptime(config.start_date, "%Y-%m-%d %H:%M:%S")
    step = timedelta(minutes=config.time_step)
    num_steps = int(timedelta(days=config.time_horizon) / step)
    time_grid = [start + i * step for i in range(num_steps)]

    F = list(range(len(flights)))
    S = list(range(len(stands)))
    T = list(range(len(time_grid)))

    # 2) Precompute parameters
    arrival = {f: flights[f].start_time for f in F}
    departure = {f: flights[f].end_time for f in F}
    sat = {(f, s): fit(flights[f], stands[s], priorities) for f in F for s in S}
    prov = {(f, s)
            for f in F for s in S
            if (stands[s].AC_stand_code, flights[f].AC_Synchron_code) in prohibited_assignments_data}
    max_tugs = config.max_tugs
    tug_steps = int(config.tug_duration / config.time_step)

    # Group mismatch penalties
    gp = {}
    for f in F:
        grp = next((g.airline_group_name for g in airline_groups if g.airline_group_name == flights[f].airline), None)
        for s in S:
            penalty = 0
            if grp == 'lowcosters' and stands[s].AC_type_name != 'МС с телетрапом': penalty = -5
            if grp == 'cargo' and stands[s].AC_type_name != 'Технические МС': penalty = -5
            gp[(f, s)] = penalty

    # 3) Build Pyomo model
    m = pyo.ConcreteModel()
    m.F = pyo.Set(initialize=F)
    m.S = pyo.Set(initialize=S)
    m.T = pyo.Set(initialize=T)
    m.x = pyo.Var(m.F, m.S, m.T, bounds=(0, 1))  # fractional assignment
    m.u = pyo.Var(m.F, m.S, m.T, bounds=(0, 1))  # fractional tug usage

    # 4) Constraints
    # Flight in window
    def flight_time_rule(mdl, f, t):
        if time_grid[t] < arrival[f] or time_grid[t] > departure[f]:
            return sum(mdl.x[f, s, t] for s in mdl.S) == 0
        return sum(mdl.x[f, s, t] for s in mdl.S) == 1
    m.FlightTime = pyo.Constraint(m.F, m.T, rule=flight_time_rule)

    # Stand capacity
    m.StandCap = pyo.Constraint(m.S, m.T, rule=lambda mdl, s, t: sum(mdl.x[f, s, t] for f in mdl.F) <= 1)

    # Prohibited assignments
    def prohibit_rule(mdl, f, s, t):
        if (f, s) in prov:
            return mdl.x[f, s, t] == 0
        return pyo.Constraint.Skip
    m.Prohibit = pyo.Constraint(m.F, m.S, m.T, rule=prohibit_rule)

    # Neighbor conflicts (безопасная обработка входных форматов)
    m.Neighbor = pyo.ConstraintList()

    def _to_f_idx(x):
        if x is None:
            return None
        if isinstance(x, int):
            return x if 0 <= x < len(flights) else None
        for i, fl in enumerate(flights):
            if getattr(fl, 'AC_Synchron_code', None) == x or getattr(fl, 'flight_id', None) == x:
                return i
        return None

    def _to_s_idx(x):
        if x is None:
            return None
        if isinstance(x, int):
            return x if 0 <= x < len(stands) else None
        for i, st in enumerate(stands):
            if getattr(st, 'AC_stand_code', None) == x or getattr(st, 'stand_id', None) == x:
                return i
        return None

    # Обрабатывать neighbor_restrictions_data, поддерживаем элементы длины 4 (f1,s1,f2,s2) и длины 2 (s1,s2)
    for item in neighbor_restrictions_data:
        try:
            length = len(item)
        except TypeError:
            continue

        if length == 4:
            f1_in, s1_in, f2_in, s2_in = item
            f1 = _to_f_idx(f1_in)
            s1 = _to_s_idx(s1_in)
            f2 = _to_f_idx(f2_in)
            s2 = _to_s_idx(s2_in)
            if None in (f1, s1, f2, s2):
                continue
            for t in m.T:
                m.Neighbor.add(m.x[f1, s1, t] + m.x[f2, s2, t] <= 1)
        elif length == 2:
            s1_in, s2_in = item
            s1 = _to_s_idx(s1_in)
            s2 = _to_s_idx(s2_in)
            if s1 is None or s2 is None:
                continue
            for f1 in F:
                for f2 in F:
                    if f1 == f2:
                        continue
                    for t in m.T:
                        m.Neighbor.add(m.x[f1, s1, t] + m.x[f2, s2, t] <= 1)
        else:
            # неизвестный формат — пропустить
            continue

    # Tug link
    def tug_inc_rule(mdl, f, s, t):
        if t < max(mdl.T):
            return mdl.x[f, s, t+1] - mdl.x[f, s, t] <= mdl.u[f, s, t]
        return pyo.Constraint.Skip
    def tug_dec_rule(mdl, f, s, t):
        if t < max(mdl.T):
            return mdl.x[f, s, t] - mdl.x[f, s, t+1] <= mdl.u[f, s, t]
        return pyo.Constraint.Skip
    m.TugInc = pyo.Constraint(m.F, m.S, m.T, rule=tug_inc_rule)
    m.TugDec = pyo.Constraint(m.F, m.S, m.T, rule=tug_dec_rule)

    # Tug availability (only if tug_steps >= 1) with debug logging
    m.TugAvail = pyo.ConstraintList()
    if tug_steps > 0:
        for t in m.T:
            # Debug: compute tau range and print for logging
            taus = list(range(max(0, t-tug_steps+1), t+1))
            print(f"DEBUG: building TugAvail for t={t}, tau_range={taus}")
            # Use quicksum for Pyomo expression
            expr = pyo.quicksum(
                m.u[f, s, tau]
                for tau in taus
                for f in m.F for s in m.S
            )
            print(f"DEBUG: expr type: {type(expr)}, expr: {expr}")
            m.TugAvail.add(expr <= max_tugs)

    # 5) Objective: maximize satisfaction + penalties - tug cost
    m.Obj = pyo.Objective(
        expr=sum((sat[f, s] + gp[(f, s)]) * m.x[f, s, t]
                 for f in m.F for s in m.S for t in m.T)
             - 0.1 * sum(m.u[f, s, t] for f in m.F for s in m.S for t in m.T),
        sense=pyo.maximize
    )

    # 6) Solve LP
    solver = pyo.SolverFactory(solver_name)
    solver.solve(m, tee=True)

    # 7) Extract fractional solution
    x_frac = {(f, s, t): pyo.value(m.x[f, s, t]) for f in m.F for s in m.S for t in m.T}
    u_frac = {(f, s, t): pyo.value(m.u[f, s, t]) for f in m.F for s in m.S for t in m.T}

    # 8) Simple rounding
    x_int = {}
    for f in m.F:
        for t in m.T:
            best_s = max(m.S, key=lambda s: x_frac[(f, s, t)])
            for s in m.S:
                x_int[(f, s, t)] = 1 if s == best_s else 0

    return m, time_grid, x_frac, x_int, u_frac