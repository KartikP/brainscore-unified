"""Registers your tool in brainscore.tool_registry so load_tool('your-tool') works.

To install: copy this folder to ``brainscore/tools/your_name/``; it registers by
its presence (no other file changes).
"""
from brainscore import tool_registry
from .tool import YourTool

tool_registry['your-tool'] = YourTool
