"""SANT Anomaly Detection Server.

This module provides the central server component (SANT_Server) responsible for
managing plugin lifecycles, knowledge base checkpoint persistence, telemetry
batch ingestion, and client request handling.
"""

import asyncio
import json
import os
import sys
from typing import Any, Dict, List, Optional, Union

from santlib import exceptions
from santlib.config import server_config
from santlib.plugins import plugin_base
from santlib.utils import LOG_ERROR


class SANT_Server:
    """SANT anomaly detection server managing plugins, storage, and telemetry.

    Attributes:
        config: Server configuration module or dictionary.
        plugins_version: Mapping of plugin names to module versions.
        plugin_modules: List of loaded plugin modules.
        plugins: List of instantiated SANT_Plugin detector instances.
        initialized: Boolean indicating whether initialize() has been executed.
        kb_path: Filesystem path to the Knowledge Base root directory.
    """

    def __init__(self, config: Any = None) -> None:
        """Initializes server configuration and plugin registry.

        Args:
            config: Optional configuration module or dictionary. Defaults to server_config.
        """
        self.config: Any = config if config is not None else server_config
        self.plugins_version: Dict[str, Union[float, str]] = {}
        self.plugin_modules: List[Any] = []
        self.plugins: List[plugin_base.SANT_Plugin] = []
        self.initialized: bool = False
        try:
            self.kb_path: str = self.config.KNOWLEDGE_BASE_DIR_PATH
        except AttributeError:
            raise exceptions.InvalidArgumentError(f'Server configuration MUST have KNOWLEDGE_BASE_DIR_PATH defined.')

    def initialize(self) -> None:
        """Prepares server knowledge base storage, loads plugins, and loads existing models."""
        self.prepare_server_kb()
        self.prepare_plugins()
        self.load_existing_plugin_models()
        self.initialized = True

    def prepare_plugins(self) -> None:
        """Loads and validates configured plugins from server_config.

        Raises:
            exceptions.InvalidPluginError: If any configured plugin lacks required metadata.
        """
        # Retrieve plugin list from server configuration.
        plugins = getattr(self.config, 'SANT_PLUGINS', getattr(server_config, 'SANT_PLUGINS', []))
        if isinstance(self.config, dict):
            plugins = self.config.get('SANT_PLUGINS', plugins)

        self.plugin_modules = []
        if plugins:
            for plugin in plugins:
                name = getattr(plugin, 'SANT_MODULE_NAME', getattr(plugin, 'name', None))
                version = getattr(plugin, 'SANT_MODULE_VERSION', getattr(plugin, 'version', None))
                responses = getattr(plugin, 'SANT_MODULE_RESPONSES', getattr(plugin, 'responses', None))
                fields = getattr(plugin, 'SANT_CLIENT_FIELDS', getattr(plugin, 'fields', None))
                plugin_type = getattr(plugin, 'SANT_PLUGIN_TYPE', getattr(plugin, 'plugin_type', None))

                if not all([
                    name,
                    version is not None,
                    responses is not None,
                    fields,
                    plugin_type is not None,
                ]):
                    raise exceptions.InvalidPluginError(
                        f"Plugin {getattr(plugin, '__name__', plugin)} is invalid."
                    )

                self.plugins_version[name] = version
                self.plugin_modules.append(plugin)

                # Register instantiated plugin instance if not already tracked.
                if isinstance(plugin, plugin_base.SANT_Plugin) and plugin not in self.plugins:
                    self.plugins.append(plugin)

                print(f"Loaded plugin {name}: {version}")

    def prepare_server_kb(self) -> None:
        """Creates the server knowledge base directory path if it does not already exist."""
        # Prepare KB dir path, if it doesn't exist.
        if not self.kb_path:
            LOG_ERROR('knowledge_base_dir_path not found in server.cfg,'
                    f' using default path: {server_config.KNOWLEDGE_BASE_DIR_PATH}')
        if not os.path.exists(self.kb_path):
            try:
                os.makedirs(self.kb_path, exist_ok=True)
            except Exception as e:
                raise exceptions.InvalidArgumentError(f'Cannot create KB dir {self.kb_path}, Exception {e}')

    def register_plugin(self, plugin: plugin_base.SANT_Plugin) -> None:
        """Registers an instantiated plugin instance with the server.

        Args:
            plugin: An instantiated SANT_Plugin instance.
        """
        if plugin not in self.plugins:
            self.plugins.append(plugin)

    def load_existing_plugin_models(
        self, plugins: Optional[List[plugin_base.SANT_Plugin]] = None
    ) -> List[plugin_base.SANT_Plugin]:
        """Loads serialized checkpoint models for instantiated plugins from KB storage.

        For each plugin, if a checkpoint exists in its KB directory, it is loaded.
        If the current plugin version differs from the checkpoint version, the
        checkpoint version is overridden with the current version and the plugin's
        operating mode is reset to LEARNING.

        Args:
            plugins: Optional list of plugins to load models for. Defaults to self.plugins.

        Returns:
            List of plugins that had existing models loaded.
        """
        target_plugins = self.plugins if plugins is None else plugins
        loaded_plugins = []
        for plugin in target_plugins:
            # Sync plugin version with server config version before checking checkpoint.
            if plugin.name in self.plugins_version:
                plugin.version = self.plugins_version[plugin.name]

            # Check if a checkpoint exists for this plugin matching its current version.
            if plugin.has_checkpoint():
                plugin.load_checkpoint()
                loaded_plugins.append(plugin)
        return loaded_plugins

    def reload_plugins(self) -> None:
        """Reloads all plugins and triggers reloading of all plugin checkpoints.

        Re-validates and reloads plugin configuration modules from server_config.
        Then iterates through all instantiated plugins, reloading their checkpoints
        from disk. If the version in a checkpoint does not match the current
        plugin version, the checkpoint version is overridden and the plugin
        operating mode is reset to LEARNING.
        """
        # Reload plugin configuration.
        self.prepare_plugins()

        # Sync instantiated plugin versions with reloaded module versions.
        for plugin in self.plugins:
            if plugin.name in self.plugins_version:
                plugin.version = self.plugins_version[plugin.name]

        # Trigger reloading of all checkpoints.
        self.load_existing_plugin_models()

    def ingest_batch(self, batch: Any) -> Any:
        """Processes an incoming batch of client telemetry through registered plugins."""
        pass


async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Handles an incoming HTTP client TCP connection and parses request payloads."""
    # Read incoming request bytes.
    data = await reader.read(8192)
    request_text = data.decode('utf-8')

    if not request_text:
        writer.close()
        return

    # Basic HTTP Parsing.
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


async def main() -> None:
    """Starts the SANT TCP server and begins serving requests."""
    server = SANT_Server()
    try:
        server.initialize()
    except exceptions.InvalidArgumentError as e:
        LOG_ERROR(e)

    print('Starting server with the following settings:')
    print(server_config)

    # Determine server host address and listening port from configuration.
    if isinstance(server_config, dict):
        host = server_config.get('server_address', server_config.get('SERVER_ADDRESS', '127.0.0.1'))
        port = int(server_config.get('server_port', server_config.get('SERVER_PORT', 8456)))
    else:
        host = getattr(server_config, 'SERVER_ADDRESS', getattr(server_config, 'server_address', '127.0.0.1'))
        port = int(getattr(server_config, 'SERVER_PORT', getattr(server_config, 'server_port', 8456)))

    # Spin up low level TCP server.
    tcp_server = await asyncio.start_server(handle_client, host, port)
    print(f'Serving low-level asyncio stream on http://{host}:{port}')

    async with tcp_server:
        await tcp_server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
