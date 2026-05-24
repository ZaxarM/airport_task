from .loading import *
from .additional_func import *
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from ortools.sat.python import cp_model


def cp_sat_solver(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data):
    model = cp_model.CpModel()

    num_flights = len(flights)
    num_parking_spots = len(stands)
    max_tugs = 30
    tug_duration = timedelta(minutes=10)  # 20

    time_horizon = timedelta(days=3)  # 3
    time_step = timedelta(minutes=15)  # 15
    num_time_steps = int(time_horizon / time_step)
    start_time = datetime.strptime("08/21/2023 00:00:00", "%m/%d/%Y %H:%M:%S")

    time_grid = [start_time + i * time_step for i in range(num_time_steps)]
    arrival_times = [flight.start_time for flight in flights]
    departure_times = [flight.end_time for flight in flights]

    satisfaction = [[fit(flight, stand, priorities)
                     for stand in stands] for flight in flights]

    prohibited_assignments = [
        (i,
         j) for i,
        flight in enumerate(flights) for j,
        stand in enumerate(stands) if (
            stand.AC_stand_code,
            flight.AC_Synchron_code) in prohibited_assignments_data]

    neighbor_restrictions = [(i, j, k, l) for i, flight1 in enumerate(flights)
                             for k, flight2 in enumerate(flights) if i != k
                             for j, stand1 in enumerate(stands)
                             for l, stand2 in enumerate(stands)
                             if (stand1.AC_stand_code, stand2.AC_stand_code) in neighbor_restrictions_data]

    assignment = [[[model.NewBoolVar(f'flight_{flight}_spot_{spot}_time_{t}') for t in range(
        num_time_steps)] for spot in range(num_parking_spots)] for flight in range(num_flights)]

    tug_usage = [[[model.NewBoolVar(f'tug_flight_{flight}_spot_{spot}_time_{t}') for t in range(
        num_time_steps)] for spot in range(num_parking_spots)] for flight in range(num_flights)]

    for flight in range(num_flights):
        for t in range(num_time_steps):
            if time_grid[t] < arrival_times[flight] or time_grid[t] > departure_times[flight]:
                for spot in range(num_parking_spots):
                    model.Add(assignment[flight][spot][t] == 0)
            else:
                model.Add(sum(assignment[flight][spot][t]
                          for spot in range(num_parking_spots)) == 1)

    for spot in range(num_parking_spots):
        for t in range(num_time_steps):
            model.Add(sum(assignment[flight][spot][t]
                      for flight in range(num_flights)) <= 1)

    for flight, spot in prohibited_assignments:
        # print(flight, spot )
        for t in range(num_time_steps):
            model.Add(assignment[flight][spot][t] == 0)

    for flight1, spot1, flight2, spot2 in neighbor_restrictions:
        for t in range(num_time_steps):
            model.AddBoolOr([assignment[flight1][spot1][t].Not(),
                            assignment[flight2][spot2][t].Not()])

    # for flight in range(num_flights):
    #    for spot in range(num_parking_spots):
    #        for t in range(num_time_steps):
    #            model.AddImplication(assignment[flight][spot][t], tug_usage[flight][spot][t])

    for t in range(num_time_steps):
        active_tug_count = []
        for flight in range(num_flights):
            for spot in range(num_parking_spots):
                if arrival_times[flight] <= time_grid[t] < arrival_times[flight] + tug_duration:
                    active_tug_count.append(tug_usage[flight][spot][t])
        if active_tug_count:
            model.Add(sum(active_tug_count) <= max_tugs)

    for flight in range(num_flights):
        for spot in range(num_parking_spots):
            for t in range(1, num_time_steps):
                # if time_grid[t] >arrival_times[flight] and
                # time_grid[t]<departure_times[flight]:
                if (stands[spot].arr_tow == 'N') and (
                        time_grid[t - 1] <= arrival_times[flight]) and (time_grid[t] >= arrival_times[flight]):
                    model.AddBoolXOr([assignment[flight][spot][t - 1],
                                      assignment[flight][spot][t],
                                      tug_usage[flight][spot][t - 1],
                                      True])
                elif (stands[spot].dep_tow == 'N') and (time_grid[t - 1] <= departure_times[flight]) and (time_grid[t] >= departure_times[flight]):
                    model.AddBoolXOr([assignment[flight][spot][t - 1],
                                      assignment[flight][spot][t],
                                      tug_usage[flight][spot][t - 1],
                                      True])
                else:
                    model.AddBoolXOr([assignment[flight][spot][t - 1],
                                      assignment[flight][spot][t],
                                      tug_usage[flight][spot][t - 1],
                                      True])

    model.Maximize(sum(
        satisfaction[flight][spot] * assignment[flight][spot][t] - 0.1 * tug_usage[flight][spot][t]
        for flight in range(num_flights)
        for spot in range(num_parking_spots)
        for t in range(num_time_steps)
    ))

    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print(f'Total satisfaction: {solver.ObjectiveValue()}')
        schedule = {spot: [] for spot in range(num_parking_spots)}
        tugs = []
        tugs_t = []
        for t in range(num_time_steps):
            cur_tg = 0
            for flight in range(num_flights):
                for spot in range(num_parking_spots):
                    if solver.BooleanValue(assignment[flight][spot][t]):
                        schedule[spot].append((time_grid[t], flight))
                    if solver.BooleanValue(tug_usage[flight][spot][t]):
                        cur_tg = cur_tg + 1
            if (time_grid[t] >= arrival_times[0]) and (
                    time_grid[t] <= max(departure_times)):
                tugs.append(cur_tg)
                tugs_t.append(
                    (start_time -
                     arrival_times[0] +
                        t *
                        time_step).total_seconds() /
                    3600)
        # print(schedule[15])
        colormap = plt.cm.get_cmap('tab20', kk)

        fig, ax = plt.subplots(figsize=(12, 6))
        color_map = {}
        handles = []
        # print(tugs_t, tugs)
        for spot, flights in schedule.items():
            flights = sorted(flights, key=lambda x: x[0])

            for i in range(1, len(flights) + 1):
                start_time, flight_id = flights[i - 1]
                end_time = start_time + time_step

                color = colormap(flight_id % kk)

                if color not in color_map:
                    color_map[color] = f"Flight {flight_id}"
                    handle = plt.Line2D(
                        [0],
                        [0],
                        marker='o',
                        color='w',
                        markerfacecolor=color,
                        markersize=10,
                        label=color_map[color])
                    handles.append(handle)

                ax.barh(
                    spot,
                    (end_time - start_time).total_seconds() / 3600,
                    left=(
                        start_time - arrival_times[0]).total_seconds() / 3600,
                    color=color,
                    edgecolor="black",
                )

        ax.set_xlabel("Time (Hours from Start)", fontsize=12)
        ax.set_ylabel("Parking Spots", fontsize=12)
        ax.set_title("Flight Schedule Visualization", fontsize=14)

        ax.grid(True, axis="x", linestyle="--", alpha=0.7)

        ax.legend(
            handles,
            [handle.get_label() for handle in handles],
            loc="upper right",
            title="Flights"
        )

        # fig, ax = plt.subplots(figsize=(12, 6))
        ax2 = ax.twinx()
        ax2.set_ylabel('Tug usage cnt')
        ax2.plot(tugs_t, tugs, color='black')
        plt.show()
    else:
        print('No solution found.')
