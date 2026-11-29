from santlib.plugins import plugin_base
import os
import sys

import asyncio
import json

from santlib import exceptions
from santlib.config import server_config

DEFAULT_KB_PATH='config/KB'

LOG_ERROR = lambda x: sys.stderr.write(str(x) + '\n')

class SANT_Server:
    def __init__(self):
        self.config = server_config
        self.plugins_version = {}
        self.initialized = False

    def initialize(self):
        self.prepare_plugins()
        self.prepare_server_kb()
        self.initialized = True

    def prepare_plugins(self):
        plugins = getattr(self.config, 'SANT_PLUGINS', getattr(server_config, 'SANT_PLUGINS', []))
        if plugins:
            for plugin in plugins:
                if not all([getattr(plugin, 'SANT_MODULE_NAME', None),
                            getattr(plugin, 'SANT_MODULE_VERSION', None),
                            getattr(plugin, 'SANT_MODULE_RESPONSES', None) is not None,
                            getattr(plugin, 'SANT_CLIENT_FIELDS', None),
                            getattr(plugin, 'SANT_PLUGIN_TYPE', None) is not None]):
                    raise exceptions.InvalidPluginError(f'Plugin {getattr(plugin, "__name__", plugin)} is invalid.')
                self.plugins_version[plugin.SANT_MODULE_NAME] = plugin.SANT_MODULE_VERSION
                print(f'Loaded plugin {plugin.SANT_MODULE_NAME}: {plugin.SANT_MODULE_VERSION}')
            

    def prepare_server_kb(self):
        # Prepare KB dir path, if it doesn't exist.
        if isinstance(self.config, dict):
            has_kb = 'knowledge_base_dir_path' in self.config or 'KNOWLEDGE_BASE_DIR_PATH' in self.config
            kb_path = self.config.get('knowledge_base_dir_path', self.config.get('KNOWLEDGE_BASE_DIR_PATH', DEFAULT_KB_PATH))
        else:
            has_kb = hasattr(self.config, 'knowledge_base_dir_path') or hasattr(self.config, 'KNOWLEDGE_BASE_DIR_PATH')
            kb_path = getattr(self.config, 'knowledge_base_dir_path', getattr(self.config, 'KNOWLEDGE_BASE_DIR_PATH', DEFAULT_KB_PATH))

        if not has_kb:
            LOG_ERROR('knowledge_base_dir_path not found in server.cfg,'
                    ' using default path: ./config/KB')
        if not os.path.exists(kb_path):
            try:
                os.makedirs(kb_path, exist_ok=True)
            except Exception as e:
                raise exceptions.InvalidArgumentError(f'Cannot create KB dir {kb_path}, Exception {e}')
    
    def ingest_batch(self, batch):
        pass
        
async def handle_client(reader, writer):
    # Read incoming request bytes
    data = await reader.read(8192)
    request_text = data.decode('utf-8')
    
    if not request_text:
        writer.close()
        return

    # Basic HTTP Parsing
    try:
        lines = request_text.split("\r\n")
        request_line = lines[0]
        method, path, _ = request_line.split(" ")
        
        if method == "POST":
            parts = request_text.split("\r\n\r\n", 1)
            if len(parts) > 1:
                json_body = parts[1]
                payload = json.loads(json_body)
                print(f"Raw Async Server received: {payload}")
                
                response_content = json.dumps({"message": "Data received!", "valid": True})
                response = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(response_content)}\r\n"
                    "Connection: close\r\n\r\n"
                    f"{response_content}"
                )
                writer.write(response.encode('utf-8'))
                await writer.drain()
    except Exception as e:
        print(f"Error handling request: {e}")
        error_resp = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n"
        writer.write(error_resp.encode())
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()

async def main():
    server = SANT_Server()
    try:
        server.initialize()
    except exceptions.InvalidArgumentError as e:
        LOG_ERROR(e)

    print('Starting server with the following settings:')
    print(server_config)
    # Spin up low level TCP server
    server = await asyncio.start_server(handle_client, server_config['server_address'],
        int(server_config['server_port']))
    print('Serving low-level asyncio stream on '
      f'http://{server_config['server_address']}:{server_config['server_port']}')
    
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())

