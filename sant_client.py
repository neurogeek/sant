import json
from time import time
import requests
from santlib import entity as ste

t = ste.LoginTracker()
l = ste.LoginEvent('jrivero', time(), True)
t.aggregate_event(l)

for k, v in t.agreggated_events.items():
    print(k, " ", v.stats)

url = f'http://127.0.0.1:8456'
requests.post(url, json.dumps(t.agreggated_events))