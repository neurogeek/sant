from time import time
from collections import defaultdict
from enum import Enum
from santlib import events

class Weekday(Enum):
    MONDAY = 0
    TUESDAY = 1
    WEDNESDAY = 2
    THURSDAY = 3
    FRIDAY = 4
    SATURDAY = 5
    SUNDAY = 6

class WeekdayHourlyStats:
    def __init__(self, inner_type_fn):
        self.stats = {}
        for i in range(7):
            e = []
            for x in range(24):
                e.append(inner_type_fn())
            self.stats[Weekday(i)] = e

    def update_value(self, weekday, hour, value_update_fn):
        weekday = Weekday(weekday)
        current_value = self.stats[weekday][hour]
        # Update with value_update_fn
        self.stats[weekday][hour] = value_update_fn(current_value)


class LoginTracker:
    def __init__(self):
        self.agreggated_events = {}

    def __init_stat_entry(self):
        stat_entry = {}
        return {}
    
    def aggregate_event(self, event):
        login = event.login

        if login not in self.agreggated_events:
            self.agreggated_events[login] = WeekdayHourlyStats(
                lambda: {'SUCCESSFUL': 0, 'UNSUCCESSFUL': 0})

        def update_value(prev_value):
            if event.was_successful:
                prev_value['SUCCESSFUL'] += 1
            else:
                prev_value['UNSUCCESSFUL'] += 1
            return prev_value

        self.agreggated_events[login].update_value(
            event.event_datetime.weekday(), event.event_datetime.hour, update_value)
        
if __name__ == '__main__':
    t = LoginTracker()
    l = events.LoginEvent('jrivero', time(), True)
    t.aggregate_event(l)
    for k, v in t.agreggated_events.items():
        print(k, " ", v.stats)

