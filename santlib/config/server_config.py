SERVER_ADDRESS = "127.0.0.1"
SERVER_PORT = 8456
KNOWLEDGE_BASE_DIR_PATH = 'config/KB'

from santlib.plugins import compute
from santlib.plugins import process_allowlist
from santlib.plugins import os_allowlist

SANT_PLUGINS = [
    compute,
    process_allowlist,
    os_allowlist
]