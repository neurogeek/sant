"""SANT Anomaly Detection Server.

This module provides the central server component (SANT_Server) responsible for
managing plugin lifecycles, knowledge base checkpoint persistence, telemetry
batch ingestion, and client request handling.
"""

import asyncio
import json
import os
import pickle
from typing import Any, Dict, List, Optional, Union

from santlib import exceptions
from santlib.config import server_config
from santlib.notification_manager import NotificationManager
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
        notification_manager: Alert notification manager owning pending alerts and dispatch.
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
        self.notification_manager: NotificationManager = NotificationManager(self.config)
        self.initialized: bool = False
        self.__kb_path: Optional[str] = None

    @property
    def kb_path(self) -> str:
        """Resolves the current knowledge base directory path from configuration."""
        if self.__kb_path is not None:
            return self.__kb_path
        if self.config and hasattr(self.config, 'SERVER'):
            self.__kb_path = self.config.SERVER.knowledge_base_dir_path
        if self.__kb_path is None:
            raise exceptions.InvalidArgumentError(
                'santlib/config/server_config.py MUST define SERVER.knowledge_base_dir_path.'
                ' With current configuration, knowledge_base_dir_path cannot be resolved.')
        return self.__kb_path

    @kb_path.setter
    def kb_path(self, value: str) -> None:
        self.__kb_path = value

    @property
    def plugins(self) -> List[plugin_base.SANT_Plugin]:
        """Returns all loaded plugin instances across global and host scopes."""
        all_plugins = list(self.global_plugins)
        for host_plugins_list in self.host_plugins.values():
            all_plugins.extend(host_plugins_list)
        return all_plugins

    def initialize(self) -> None:
        """Prepares server knowledge base storage, loads plugins, and loads existing models."""
        # Prepare the KnowledgeBase path, in case it doesn't exist.
        self.prepare_server_kb()

        # Reload plugins that might already exist.
        self.reload_plugins()

        # Reload configuration and start the alert notification manager.
        self.notification_manager.reload(self.config)
        self.notification_manager.start()

        print('=' * 80)
        print('Loaded Global Plugins: ', self.global_plugins)
        print('Loaded Host Plugins: ', self.host_plugins)
        print('=' * 80)

        # Mark server as initialized.
        self.initialized = True

    def stop(self) -> None:
        """Stops server background components such as the notification manager."""
        self.notification_manager.stop()

    def prepare_plugins(self) -> None:
        """Loads and validates configured plugins from self.config.

        Raises:
            exceptions.InvalidPluginError: If any configured plugin lacks required metadata.
        """
        # Retrieve plugin list from server configuration.
        plugins = getattr(self.config, 'SANT_PLUGINS', [])

        self.plugin_modules = []
        if plugins:
            for plugin in plugins:
                # Check that the plugin fulfills the SANT Plugin requirements.
                name = getattr(plugin, 'SANT_MODULE_NAME', None)
                version = getattr(plugin, 'SANT_MODULE_VERSION', None)
                responses = getattr(plugin, 'SANT_MODULE_RESPONSES', None)
                fields = getattr(plugin, 'SANT_CLIENT_FIELDS', None)
                plugin_type = getattr(plugin, 'SANT_PLUGIN_TYPE', None)

                if not all([
                    name,
                    version is not None,
                    responses is not None,
                    fields,
                    plugin_type is not None,
                ]):
                    if self.config.SERVER.fail_on_invalid_plugins:
                        raise exceptions.InvalidPluginError(
                            f"Plugin {getattr(plugin, '__name__', plugin)} is invalid."
                        )
                    LOG_ERROR("Skipping loading plugin because it is missing required variables: "
                        "[SANT_MODULE_NAME, SANT_MODULE_VERSION, SANT_MODULE_RESPONSES, SANT_CLIENT_FIELDS, SANT_PLUGIN_TYPE]")
                    continue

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
            LOG_ERROR('knowledge_base_dir_path not found in server_config,'
                    f' using default path: {self.config.SERVER.knowledge_base_dir_path}')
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

        Iterates through all configured plugins in self.config:
        1. Base folder for the plugin: <self.kb_path>/<plugin_name>.
        2. If the plugin is GLOBAL:
           * Verifies that model_<version>.ckpt exists under global/ matching live version.
           * Loads the pickled plugin class and registers it in self.global_plugins.
           * If other checkpoint versions exist, prints a warning.
           * If no matching checkpoint exists, instantiates a fresh global plugin instance.
        3. If the plugin is HOST:
           * Goes through all <self.kb_path>/<plugin_name>/<host> directories.
           * For each host, loads model_<version>.ckpt matching live version.
           * Stores the loaded instances in self.host_plugins[host].
           * If other checkpoint versions exist, prints a warning.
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
                LOG_ERROR(f"Skipping loading plugin {name} because SANT_MODULE_VERSION ({live_version})"
                    f" or SANT_PLUGIN_TYPE {plugin_type} is not defined.")
                continue

            plug_dir_name = name.lower().replace(" ", "_")
            plugin_base_dir = os.path.join(self.kb_path, plug_dir_name)

            # GLOBAL plugin: applies to all hosts.
            if plugin_type == plugin_base.GLOBAL:
                global_dir = os.path.join(plugin_base_dir, "global")
                ckpt_path = os.path.join(global_dir, f"model_{live_version}.ckpt")
                if os.path.exists(ckpt_path):
                    with open(ckpt_path, "rb") as f:
                        plugin_instance = pickle.load(f)
                    self.global_plugins.append(plugin_instance)
                else:
                    if os.path.exists(global_dir):
                        other_ckpts = [f for f in os.listdir(global_dir) if f.endswith(".ckpt")]
                        if other_ckpts:
                            print(
                                f"Warning: Checkpoint for global plugin '{name}' version '{live_version}' "
                                f"not found in '{global_dir}'. Existing checkpoints {other_ckpts} "
                                f"will not be loaded (no fallback)."
                            )
                    # Instantiate a fresh global plugin when no matching checkpoint exists.
                    plugin_instance = self._create_global_plugin(plugin_mod)
                    if plugin_instance is not None:
                        self.global_plugins.append(plugin_instance)

            # HOST plugin: per-host instances.
            elif plugin_type == plugin_base.HOST:
                # Check if the plugin folder exists, otherwise, skip the plugin.
                if not os.path.exists(plugin_base_dir):
                    continue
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
                        mode_str = plugin_base.operating_mode_to_string(
                            plugin_instance.get_operating_mode()
                        )
                        print(
                            f"Loaded checkpoint for host '{host}' plugin '{name}' "
                            f"(v{live_version}, mode={mode_str}) from '{ckpt_path}'."
                        )
                    else:
                        other_ckpts = [f for f in os.listdir(host_dir) if f.endswith(".ckpt")]
                        if other_ckpts:
                            LOG_ERROR(
                                f"Warning: Checkpoint for host '{host}' plugin '{name}' version '{live_version}' "
                                f"not found in '{host_dir}'. Existing checkpoints {other_ckpts} "
                                f"will not be loaded (no fallback)."
                            )

    def get_status(self) -> Dict[str, Any]:
        """Returns a summary of loaded global plugins, host plugins, and pending alerts.

        Returns:
            Dictionary with global plugins, per-host plugins and modes, and pending alert count.
        """
        def _describe(plugin: plugin_base.SANT_Plugin) -> Dict[str, Any]:
            return {
                "name": plugin.get_name(),
                "version": plugin.get_version(),
                "mode": plugin_base.operating_mode_to_string(plugin.get_operating_mode()),
            }

        return {
            "status": "ok",
            "kb_path": self.kb_path,
            "global_plugins": [_describe(p) for p in self.global_plugins],
            "host_plugins": {
                host: [_describe(p) for p in plugins]
                for host, plugins in self.host_plugins.items()
            },
            "pending_alerts": len(self.notification_manager.pending_alerts),
        }

    def reload_plugins(self) -> None:
        """Reloads all plugins and triggers reloading of all plugin checkpoints.

        Re-validates plugin configuration modules from self.config.
        Then re-scans the knowledge base directory to reload all global and host-specific checkpoints.
        """
        # Reload plugin configuration.
        self.prepare_plugins()

        # Reload all checkpoints for global and host plugins.
        self.load_existing_plugin_models()

    def validate_batch(self, batch: Any) -> bool:
        """Validates that an incoming batch is a non-empty list of at least 60 telemetry events.

        Args:
            batch: Telemetry batch payload to validate.

        Returns:
            True if batch is valid.

        Raises:
            exceptions.InvalidArgumentError: If batch is not a list, contains fewer than 60
                elements, or contains non-dictionary event items.
        """
        # Validate that the batch is a list.
        if not isinstance(batch, list):
            raise exceptions.InvalidArgumentError("Batch must be a list of telemetry events.")

        # Validate that the batch contains at least 60 elements.
        if len(batch) < 60:
            raise exceptions.InvalidArgumentError(
                f"Batch must contain at least 60 telemetry events, but received {len(batch)}."
            )

        # Validate that each event in the batch is a dictionary.
        if any(not isinstance(event, dict) for event in batch):
            raise exceptions.InvalidArgumentError(
                "All items in the batch must be valid telemetry event dictionaries."
            )

        return True

    def _extract_host_from_batch(self, batch: List[Dict[str, Any]]) -> Optional[str]:
        """Extracts the host identifier from the first telemetry event in a batch.

        Args:
            batch: List of telemetry event dictionaries.

        Returns:
            Host string if found, otherwise None.
        """
        if not batch:
            return None
        event = batch[0]
        if isinstance(event, dict):
            # Check standard host identifier keys.
            return (
                event.get("host")
                or event.get("hostname")
                or event.get("host_id")
            )
        return None

    def _find_plugin_class(self, plugin_mod: Any) -> Optional[type]:
        """Finds the SANT_Plugin detector class defined in a plugin module.

        Args:
            plugin_mod: Loaded plugin module or class.

        Returns:
            Subclass of SANT_Plugin if found, otherwise None.
        """
        # Return directly if plugin_mod is already a plugin class.
        if isinstance(plugin_mod, type) and issubclass(plugin_mod, plugin_base.SANT_Plugin):
            return plugin_mod

        # Search module attributes for a SANT_Plugin subclass.
        for attr_name in dir(plugin_mod):
            attr = getattr(plugin_mod, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, plugin_base.SANT_Plugin)
                and attr is not plugin_base.SANT_Plugin
            ):
                return attr

        return None

    def _create_host_plugin(self, plugin_mod: Any, host: str) -> Optional[plugin_base.SANT_Plugin]:
        """Instantiates a host-specific plugin detector in LEARNING mode.

        Args:
            plugin_mod: Loaded plugin module or class.
            host: Hostname string for the new plugin instance.

        Returns:
            Instantiated SANT_Plugin detector instance, or None if class cannot be determined.
        """
        # Resolve detector class from module.
        cls = self._find_plugin_class(plugin_mod)
        if cls is None:
            return None

        # Instantiate plugin for the specified host.
        instance = cls(host_name=host)
        instance.kb_path = self.kb_path
        instance.set_operating_mode(plugin_base.LEARNING)
        return instance

    def _create_global_plugin(self, plugin_mod: Any) -> Optional[plugin_base.SANT_Plugin]:
        """Instantiates a global plugin detector.

        Args:
            plugin_mod: Loaded plugin module or class.

        Returns:
            Instantiated SANT_Plugin detector instance, or None if class cannot be determined.
        """
        # Resolve detector class from module.
        cls = self._find_plugin_class(plugin_mod)
        if cls is None:
            return None

        # Instantiate global plugin.
        instance = cls()
        instance.kb_path = self.kb_path
        return instance

    def ingest_batch(
        self, batch: Any, host: Optional[str] = None
    ) -> List[plugin_base.SANT_Plugin_Resp]:
        """Processes an incoming batch of telemetry events from a host through registered plugins.

        Validates the batch length (at least 60 events), resolves the host, creates new plugin
        instances in LEARNING mode if none exist for that host, cycles through every global plugin
        and matching host plugin, and enqueues responses in self.notification_manager.

        Args:
            batch: List of at least 60 telemetry event dictionaries.
            host: Optional hostname override. If None, resolves from the first event in the batch.

        Returns:
            List of all SANT_Plugin_Resp instances emitted by the plugins for this batch.

        Raises:
            exceptions.InvalidArgumentError: If batch validation fails or host cannot be determined.
        """
        responses: List[plugin_base.SANT_Plugin_Resp] = []
        # Validate that the telemetry batch is well-formed and contains at least 60 events.
        try:
            self.validate_batch(batch)
        except Exception as e:
            if self.config.SERVER.fail_on_invalid_batch:
                raise e
            LOG_ERROR(f"Invalid batch {e}")
            return responses

        # Resolve host identifier from argument or event metadata.
        target_host = host or self._extract_host_from_batch(batch)
        if not target_host:
            error_message = "Host identifier could not be determined from the telemetry batch."
            if self.config.SERVER.fail_on_invalid_batch:
                raise exceptions.InvalidArgumentError(error_message)
            LOG_ERROR(error_message)
            return responses

        # Create any missing host plugin instances on the fly for this host.
        existing_names = {p.name for p in self.host_plugins.get(target_host, [])}
        for plugin_mod in self.plugin_modules:
            if getattr(plugin_mod, "SANT_PLUGIN_TYPE", None) == plugin_base.HOST:
                plugin_name = getattr(plugin_mod, "SANT_MODULE_NAME", None)
                if plugin_name not in existing_names:
                    instance = self._create_host_plugin(plugin_mod, target_host)
                    if instance is not None:
                        self.host_plugins.setdefault(target_host, []).append(instance)
                        print(
                            f"Initialized new host plugin '{instance.get_name()}' for host "
                            f"'{target_host}' in LEARNING mode."
                        )

        # Retrieve all applicable global and host-specific plugins.
        target_plugins = self.get_plugins_for_host(target_host)

        # Pass the telemetry batch to each plugin and collect responses.
        for plugin in target_plugins:
            resp = plugin.ingest_batch(batch)
            if isinstance(resp, list):
                for r in resp:
                    self.notification_manager.enqueue_alert(r)
                    responses.append(r)
            elif resp is not None:
                self.notification_manager.enqueue_alert(resp)
                responses.append(resp)

        return responses

    async def handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handles an incoming HTTP client TCP connection, parses request payloads, and runs plugins."""
        try:
            # Read until the HTTP header delimiter is reached.
            header_data = b""
            while b"\r\n\r\n" not in header_data:
                chunk = await reader.read(4096)
                if not chunk:
                    break
                header_data += chunk

            if not header_data:
                writer.close()
                await writer.wait_closed()
                return

            header_bytes, _, initial_body = header_data.partition(b"\r\n\r\n")
            header_text = header_bytes.decode("utf-8", errors="replace")
            lines = header_text.split("\r\n")
            request_line = lines[0]
            parts = request_line.split(" ")
            if len(parts) < 2:
                writer.close()
                await writer.wait_closed()
                return
            method, path = parts[0], parts[1]

            # Parse request headers.
            headers: Dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    h_key, h_val = line.split(":", 1)
                    headers[h_key.strip().lower()] = h_val.strip()

            content_length = int(headers.get("content-length", 0))

            # Read remaining body bytes if needed.
            body_data = bytearray(initial_body)
            remaining = content_length - len(body_data)
            while remaining > 0:
                chunk = await reader.read(min(remaining, 65536))
                if not chunk:
                    break
                body_data.extend(chunk)
                remaining = content_length - len(body_data)

            if method == "GET" and path == "/status":
                # Return current plugin inventory, operating modes, and alert queue size.
                response_content = json.dumps(self.get_status())
                response = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(response_content)}\r\n"
                    "Connection: close\r\n\r\n"
                    f"{response_content}"
                )
                writer.write(response.encode("utf-8"))
                await writer.drain()
            elif method == "POST" and path == "/reload":
                # Reload plugin configuration and checkpoints from the knowledge base.
                self.reload_plugins()
                status_payload = self.get_status()
                status_payload["message"] = "Plugins reloaded successfully"
                response_content = json.dumps(status_payload)
                response = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(response_content)}\r\n"
                    "Connection: close\r\n\r\n"
                    f"{response_content}"
                )
                writer.write(response.encode("utf-8"))
                await writer.drain()
            elif method == "POST":
                json_text = body_data.decode("utf-8")
                payload = json.loads(json_text) if json_text else {}

                # Extract batch list from payload.
                if isinstance(payload, list):
                    batch = payload
                elif isinstance(payload, dict) and "batch" in payload and isinstance(payload["batch"], list):
                    batch = payload["batch"]
                elif isinstance(payload, dict) and "events" in payload and isinstance(payload["events"], list):
                    batch = payload["events"]
                else:
                    batch = [payload]

                # Ingest batch through the server plugins.
                responses = self.ingest_batch(batch)
                print(
                    f"Server successfully ingested batch of {len(batch)} events. "
                    f"Generated {len(responses)} plugin responses. "
                    f"Pending alerts: {len(self.notification_manager.pending_alerts)}."
                )

                response_content = json.dumps({
                    "status": "ok",
                    "message": "Batch ingested successfully",
                    "batch_size": len(batch),
                    "responses": [r.to_dict() for r in responses],
                    "pending_alerts": len(self.notification_manager.pending_alerts),
                })
                response = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(response_content)}\r\n"
                    "Connection: close\r\n\r\n"
                    f"{response_content}"
                )
                writer.write(response.encode("utf-8"))
                await writer.drain()
            else:
                # Handle non-POST HTTP methods.
                error_content = json.dumps({"status": "error", "message": "Method not allowed."})
                response = (
                    "HTTP/1.1 405 Method Not Allowed\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(error_content)}\r\n"
                    "Connection: close\r\n\r\n"
                    f"{error_content}"
                )
                writer.write(response.encode("utf-8"))
                await writer.drain()

        except exceptions.InvalidArgumentError as e:
            print(f"Validation error handling request: {e}.")
            error_content = json.dumps({"status": "error", "message": str(e)})
            response = (
                "HTTP/1.1 400 Bad Request\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(error_content)}\r\n"
                "Connection: close\r\n\r\n"
                f"{error_content}"
            )
            writer.write(response.encode("utf-8"))
            await writer.drain()
        except Exception as e:
            print(f"Error handling request: {e}.")
            error_content = json.dumps({"status": "error", "message": str(e)})
            response = (
                "HTTP/1.1 500 Internal Server Error\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(error_content)}\r\n"
                "Connection: close\r\n\r\n"
                f"{error_content}"
            )
            writer.write(response.encode("utf-8"))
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
    print(server.config.SERVER)

    # Determine server host address and listening port from configuration.
    host = server.config.SERVER.address
    port = int(server.config.SERVER.port)

    # Spin up low level TCP server.
    tcp_server = await asyncio.start_server(server.handle_client, host, port)
    print(f'Serving low-level asyncio stream on http://{host}:{port}')

    try:
        async with tcp_server:
            await tcp_server.serve_forever()
    finally:
        server.stop()


if __name__ == "__main__":
    asyncio.run(main())
