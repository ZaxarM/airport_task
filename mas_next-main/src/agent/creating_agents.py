from .stand import *


def create_agents(data: InputData, kk: int, priorities):

    flights = data.flights[10:(10 + kk)]

    # _lot_to_quadrant = (
    #    pd.read_excel('data/dynamic_rules.xlsx', sheet_name="AC_stands")[["AC_stand_name", "RMS_traffic_network_point_code"]]
    #    .set_index("AC_stand_name")["RMS_traffic_network_point_code"]
    #    .to_dict()
    # )
    # print(_lot_to_quadrant)

    # _taxi_time =  pd.read_excel('data/static_rules.xlsx', sheet_name="AC_stands_distance_matrix").set_index("RMS_traffic_network_point_code")
    # print(_taxi_time)

    agents_ac = []

    # def find_airline(flight_code):
    #    for group in data.airline_groups:
    #        if flight_code in group.airlines:
    #            return group.airline_group_name
    #    return "Unknown"

    for flight in flights:
        # airline = find_airline(flight.flight_AL_code)
        params = {
            "flight_code": flight.flight_AL_code,
            "airline": flight.airline,
            "start_time": flight.start_time,
            "end_time": flight.end_time,
            'flight_terminal': flight.flight_terminal,
        }
        agents_ac.append(
            Aircraft(
                params, [
                    (params["start_time"], params["end_time"])], priorities=priorities))
        agents_ac[-1].satisfied = False

    for i in range(len(flights)):
        for j in range(len(flights)):
            if i != j:
                agents_ac[i].agent_ac.append(agents_ac[j])

    # stands = []
    # for stand in data.stands:
    #    matching_tow = next(
    #        (tow for tow in data.stand_tows if tow.AC_stand == stand.stand_name), None)
    #    if matching_tow:
    #        stands.append(
    #            (stand.stand_name,
    #             stand.stand_group,
    #             matching_tow.arr_tow,
    #             matching_tow.dep_tow))

    stand_sam = sample(data.stands, min(kk, len(data.stands)))
    # print(stand_sam[0].stand_group)
    agents_stand = [
        Stand(
            params={
                "name": s.stand_name,
                "group": s.stand_group,
                "tow_arr": s.arr_tow,
                "tow_dep": s.dep_tow}) for s in stand_sam]

    for ac in agents_ac:
        ac.agent_stand = agents_stand.copy()

    return agents_ac, agents_stand
