import os
import asyncio
import json

from santlib import exceptions

SERVER_CONFIG='config/server.cfg'

def load_server_config():
    server_config = {}
    if not os.path.exists(SERVER_CONFIG):
        raise exceptions.FileNotFoundError(
            f'The file {SERVER_CONFIG} does not exist. '
            f'Please create it by following {SERVER_CONFIG}.sample')

    with open(SERVER_CONFIG) as fd:
        for config_option in fd.readlines():
            config_entry = config_option
            key, value = config_entry.split("=")
            key, value = key.strip(), value.strip()
            if ('"' not in value) and ("'" not in value):
                # Parse as int.
                try:
                    value = int(value)
                except:
                    raise exceptions.InvalidArgumentError(f'Cannot parse {key} as an Integer.')
            else:
                value = value.replace('"', '').replace("'", '')
            server_config[key] = value
    return server_config


async def handle_client(reader, writer):
    # Read incoming request bytes
    data = await reader.read(4096)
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
    server_config = {}
    try:
        server_config = load_server_config()
    except exceptions.FileNotFoundError as e:
        print('Error starting the server up: ', str(e))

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

