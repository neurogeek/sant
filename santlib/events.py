import json
from time import time
from datetime import datetime
from collections import defaultdict
from enum import Enum

"""
Events:
   * Logins.
   * RunningProcesse - Local processes.
   * NetworkProcesses - Processes that use the network.
   * Network - Number TCP Connections.
   * Spikes on bandwidth usage.
   * Out of order packets.
   * Signature of network packets.
   * Packet loss.
   * Uncommon protocols ports.
"""

class Serializable:
    def __init__(self):
        self.__stats = {}

    def set_stats(self, new_value):
        self.__stats = new_value

    def get_stats(self):
        return self.__stats

    def serialize(self):
        return json.dumps(self.__stats)

    def unserialize(self):
        return json.loads(self.__stats)

# Login info:
#   should be an existing account (read from OS files, libraries)
#   should aggregate per hour, day and week, loging attempts, both successful and unsuccessful.
class LoginEvent(Serializable):
    
    def __init__(self, login, event_time, was_successful):
        self.login = login
        self.event_time = event_time
        self.was_successful = was_successful
        self.event_datetime = datetime.fromtimestamp(event_time)
        self.set_stats({
            'event_time': self.event_time,
            'event_weekday': self.event_datetime.weekday(),
            'event_hour_of_day': self.event_datetime.hour,
            'event_success': was_successful
        })


