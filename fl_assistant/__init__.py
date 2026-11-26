"""FL Studio AI Assistant — Windows-native bridge, diagnostics, mix analyzer, and MCP server."""

from .safety import install_fl_audit_hook as _install_fl_audit_hook

__version__ = "0.4.0"

# Enforce the read-only FL Studio policy for every process that imports this package
# (FastAPI server, MCP server, CLI, tests). The hook only blocks protected FL locations.
_install_fl_audit_hook()
