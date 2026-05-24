def find_overlapping_periods(time, schedule):
    start_time, end_time = time

    overlapping_periods = []

    for period, value in schedule.items():
        period_start, period_end = period

        if (
            (start_time < period_start < end_time <= period_end) or

            (period_start <= start_time < period_end < end_time) or

            (start_time <= period_start and end_time >= period_end) or

            (period_start <= start_time and period_end >= end_time)
        ):
            overlapping_periods.append((period, value))

    return overlapping_periods


def create_params(row):
    params = {
        "flight_AD": row["flight_AD"],
        "flight_ID": row["flight_ID"],
        "flight_terminal": row["flight_terminal"],
        "flight_datetime": row["flight_datetime"],
        "flight_AP_last": row["flight_AP_last"],
        "AC_Synchron_code": row["AC_Synchron_code"],
        "AC_PAX_capacity_total": row["AC_PAX_capacity_total"],
        "flight_service_category": row["flight_service_category"],
        "PAX_total": row["PAX_total"],
        "apron_flights_pair_index": row["apron_flights_pair_index"],
        "apron_flights_pair_turnaround_minutes": row["apron_flights_pair_turnaround_minutes"],
        "has_link": row["has_link"],
        "AC_body": row["AC_body"],
        "start_time": row["handling_start_time"],
        "end_time": row["handling_stop_time_end"],
        'last_index': row['last_index'],
        'airline': row['airline']}
    return params


def match_or_null(table_value, param_value):
    return param_value is None or table_value == param_value


def find_grade(params, stand_gr, priorities):
    for priority in priorities:
        if (
            match_or_null(priority.terminal, params['flight_terminal']) and
            match_or_null(priority.stand_group_name, stand_gr) and
            match_or_null(priority.airline, params['airline'])
        ):
            return priority.grade
    return 0
