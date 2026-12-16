"""Registers your tool in brainscore.tool_registry so load_tool('your-tool') works.

``python -m brainscore.new tool <identifier>`` makes this folder in ``brainscore/tools/``;
it registers by its presence there (no other file changes).
"""
from brainscore import tool_registry
from .tool import YourTool

tool_registry['your-tool'] = YourTool
