"""SANT Anomaly Detection Server.

This module provides the central server component (SANT_Server) responsible for
managing plugin lifecycles, knowledge base checkpoint persistence, telemetry
batch ingestion, and client request handling.
"""

import asyncio
import importlib
import json
import os
import pickle
import sys
import types
from typing import Any, Dict, List, Optional, Union

from santlib import exceptions
from santlib.config import server_config
from santlib.plugins import plugin_base
from santlib.utils import LOG_ERROR

DEFAULT_KB_PATH = 'config/KB'


class SANT_Server:
    """SANT anomaly detection server managing plugins, storage, and telemetry.

    Attributes:
        config: Server configuration module or dictionary.
        plugins_version: Mapping of plugin names to module versions.
        plugin_modules: List of loaded plugin modules.
        global_plugins: List of loaded global plugin detector instances.
        host_plugins: Mapping of host names to lists of loaded host-specific plugin instances.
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
        self.global_plugins: List[plugin_base.SANT_Plugin] = []
        self.host_plugins: Dict[str, List[plugin_base.SANT_Plugin]] = {}
        self.initialized: bool = False
        self._kb_path: Optional[str] = None

    @property
    def kb_path(self) -> str:
        """Resolves the current knowledge base directory path from configuration."""
        if self._kb_path is not None:
            return self._kb_path
        if isinstance(self.config, dict):
            return self.config.get(
                'knowledge_base_dir_path',
                self.config.get('KNOWLEDGE_BASE_DIR_PATH', getattr(server_config, 'KNOWLEDGE_BASE_DIR_PATH', DEFAULT_KB_PATH)),
            )
        return getattr(
            self.config,
            'knowledge_base_dir_path',
            getattr(self.config, 'KNOWLEDGE_BASE_DIR_PATH', getattr(server_config, 'KNOWLEDGE_BASE_DIR_PATH', DEFAULT_KB_PATH)),
        )

    @kb_path.setter
    def kb_path(self, value: str) -> None:
        self._kb_path = value

    @property
    def plugins(self) -> List[plugin_base.SANT_Plugin]:
        """Returns all loaded plugin instances across global and host scopes."""
        all_plugins = list(self.global_plugins)
        for host_plugins_list in self.host_plugins.values():
            all_plugins.extend(host_plugins_list)
        return all_plugins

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
                if isinstance(plugin, plugin_base.SANT_Plugin):
                    self.register_plugin(plugin)

                print(f"Loaded plugin {name}: {version}")

    def prepare_server_kb(self) -> None:
        """Creates the server knowledge base directory path if it does not already exist."""
        # Prepare KB dir path, if it doesn't exist.
        target_kb = self.kb_path
        if not target_kb:
            LOG_ERROR('knowledge_base_dir_path not found in server.cfg,'
                    f' using default path: {server_config.KNOWLEDGE_BASE_DIR_PATH}')
        if not os.path.exists(target_kb):
            try:
                os.makedirs(target_kb, exist_ok=True)
            except Exception as e:
                raise exceptions.InvalidArgumentError(f'Cannot create KB dir {target_kb}, Exception {e}')

    def register_plugin(self, plugin: plugin_base.SANT_Plugin) -> None:
        """Registers an instantiated plugin instance with the server.

        Args:
            plugin: An instantiated SANT_Plugin instance.
        """
        if plugin.plugin_type == plugin_base.GLOBAL:
            if plugin not in self.global_plugins:
                self.global_plugins.append(plugin)
        else:
            host = plugin.host_name
            if host:
                if host not in self.host_plugins:
                    self.host_plugins[host] = []
                if plugin not in self.host_plugins[host]:
                    self.host_plugins[host].append(plugin)

    def get_plugins_for_host(self, host: str) -> List[plugin_base.SANT_Plugin]:
        """Returns all loaded plugins applicable to the specified host.

        Combines global plugins with host-specific plugins.

        Args:
            host: Hostname string.

        Returns:
            List of SANT_Plugin instances.
        """
        return self.global_plugins + self.host_plugins.get(host, [])

    def load_existing_plugin_models(self) -> None:
        """Loads existing plugin checkpoints from the server knowledge base directory.

        Iterates through all configured plugins in server_config:
        1. Base folder for the plugin: <self.kb_path>/<plugin_name>.
        2. If the plugin is GLOBAL:
           - Verifies that model_<version>.ckpt exists under global/ matching live version.
           - Loads the pickled plugin class and registers it in self.global_plugins.
           - If other checkpoint versions exist, prints a warning.
        3. If the plugin is HOST:
           - Goes through all <self.kb_path>/<plugin_name>/<host> directories.
           - For each host, loads model_<version>.ckpt matching live version.
           - Stores the loaded instances in self.host_plugins[host].
           - If other checkpoint versions exist, prints a warning.
        """
        self.global_plugins = []
        self.host_plugins = {}

        if not os.path.exists(self.kb_path):
            return

        for plugin_mod in self.plugin_modules:
            name = getattr(plugin_mod, 'SANT_MODULE_NAME', getattr(plugin_mod, 'name', None))
            live_version = getattr(plugin_mod, 'SANT_MODULE_VERSION', getattr(plugin_mod, 'version', None))
            plugin_type = getattr(plugin_mod, 'SANT_PLUGIN_TYPE', getattr(plugin_mod, 'plugin_type', None))

            if not name or live_version is None or plugin_type is None:
                continue

            plug_dir_name = name.lower().replace(" ", "_")
            plugin_base_dir = os.path.join(self.kb_path, plug_dir_name)

            if not os.path.exists(plugin_base_dir):
                continue

            # GLOBAL plugin: applies to all hosts.
            if plugin_type == plugin_base.GLOBAL:
                global_dir = os.path.join(plugin_base_dir, "global")
                if os.path.exists(global_dir):
                    ckpt_path = os.path.join(global_dir, f"model_{live_version}.ckpt")
                    if os.path.exists(ckpt_path):
                        with open(ckpt_path, "rb") as f:
                            plugin_instance = pickle.load(f)
                        self.global_plugins.append(plugin_instance)
                    else:
                        other_ckpts = [f for f in os.listdir(global_dir) if f.endswith(".ckpt")]
                        if other_ckpts:
                            print(
                                f"Warning: Checkpoint for global plugin '{name}' version '{live_version}' "
                                f"not found in '{global_dir}'. Existing checkpoints {other_ckpts} "
                                f"will not be loaded (no fallback)."
                            )

            # HOST plugin: per-host instances.
            elif plugin_type == plugin_base.HOST:
                for entry in sorted(os.listdir(plugin_base_dir)):
                    host_dir = os.path.join(plugin_base_dir, entry)
                    if not os.path.isdir(host_dir) or entry == "global":
                        continue
                    host = entry
                    ckpt_path = os.path.join(host_dir, f"model_{live_version}.ckpt")
                    if os.path.exists(ckpt_path):
                        with open(ckpt_path, "rb") as f:
                            plugin_instance = pickle.load(f)
                        if host not in self.host_plugins:
                            self.host_plugins[host] = []
                        self.host_plugins[host].append(plugin_instance)
                    else:
                        other_ckpts = [f for f in os.listdir(host_dir) if f.endswith(".ckpt")]
                        if other_ckpts:
                            print(
                                f"Warning: Checkpoint for host '{host}' plugin '{name}' version '{live_version}' "
                                f"not found in '{host_dir}'. Existing checkpoints {other_ckpts} "
                                f"will not be loaded (no fallback)."
                            )

    def reload_plugins(self) -> None:
        """Reloads all plugins and triggers reloading of all plugin checkpoints.

        Re-validates plugin configuration modules from server_config.
        Then re-scans the knowledge base directory to reload all global and host-specific checkpoints.
        """
        # Reload plugin configuration.
        self.prepare_plugins()

        # Reload all checkpoints for global and host plugins.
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
