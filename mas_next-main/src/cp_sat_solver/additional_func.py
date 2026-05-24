def match_or_null(table_value, param_value):
    return param_value is None or table_value == param_value


def find_grade(params, stand_gr, priorities):
    for priority in priorities:
        if (
            match_or_null(priority.terminal, params.flight_terminal) and
            match_or_null(priority.stand_group_name, stand_gr) and
            match_or_null(priority.airline, params.airline)
        ):
            return priority.grade
    return 0


def fit(flight, stand, priorities):
    x = find_grade(flight, stand.stand_group, priorities) - int(
        stand.arr_tow == 'Y') - int(stand.dep_tow == 'Y')
    return x
