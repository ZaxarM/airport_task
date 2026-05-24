from enum import Enum


class Event(Enum):
    PLACE = 1
    BARGAIN = 2
    CONFIRM = 3
    NOCONFIRM = 4
    NEWAGENT = 5
    ALREADY_PLACED = 6
    UNLOCK = 7
    RELEASE = 8


class Message:
    def __init__(self, event, from_agent, to_agent, info):
        self.event = event
        self.from_agent = from_agent
        self.to_agent = to_agent
        self.info = info
