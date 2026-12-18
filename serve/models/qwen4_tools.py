"""Stable, capability-specific guidance for desktop tools. No parsing of conversation text."""
import re

_PLAN = (
    'For routine tool steps, plan briefly. Write code once in the call. Verify results. '
    'Respect permission limits and policy denials. Never bypass them.')
_EXEC = (
    'codex_exec expects a complete JavaScript module. No bare patch, fences, Node imports, console or top-level return. '
    'Example for adding a file with tools.apply_patch, including the blank line:\n'
    'const patch = ["*** Begin Patch","*** Add File: note.txt","+first","+","+last","*** End Patch"].join("\\n");\n'
    'text(await tools.apply_patch(patch));\n'
    'Use quoted lines so JS backticks and ${...} stay literal. Escape quotes and backslashes as needed. '
    'For updates read the target first. Use a bare @@ on its own line, no guessed headings or line numbers. '
    'Prefix each line with space, + or -. Copy nearby context exactly. After a mismatch re-read and use a smaller hunk.')
_IMAGE = (
    'Tool images can be sent again on every step. Reuse unchanged views. For local visual checks, '
    'prefer a preview or a focused crop when sufficient. Inspect the full image when needed. '
    'Keep original files and requested deliverables at the requested quality.')
_CUA = (
    'In cua_repl use let for persistent variables and only documented cua and nodeRepl APIs. '
    'Make the initial call alone. Never use text() or console in cua_repl. Reuse valid handles. '
    'If a tab is stale, inspect current tabs with await cua.getState() and verify the target. '
    'Use let tab = await cua.getTab({url}, {browser: browserId}) with the actual ID. '
    'Use only documented capabilities. playwright.evaluate is read-only, including style. '
    'When required, keep browser-complete alone in commentary.')


def _matches(tool, prefix, field, markers):
    if not isinstance(tool, dict) or not isinstance(tool.get('name'), str):
        return False
    if not re.fullmatch(prefix + '[a-f0-9]{24}', tool['name']):
        return False
    description = tool.get('description') or ''
    params = tool.get('parameters') or {}
    if not isinstance(description, str) or not isinstance(params, dict):
        return False
    props = params.get('properties')
    param = props.get(field) if isinstance(props, dict) else None
    return (isinstance(param, dict) and param.get('type') == 'string'
            and params.get('required') == [field] and all(x in description for x in markers))


def guidance(tools):
    if not tools:
        return ''
    hints = []
    executors = [t for t in tools if _matches(t, 'codex_exec_', 'input', ('JavaScript', 'tools.exec_command', 'apply_patch'))]
    if executors:
        hints.append(_EXEC)
        if any(re.search(r'\bview_image\b', t['description']) for t in executors):
            hints.append(_IMAGE)
    if any(_matches(t, 'codex_js_', 'code', ('cua.getTab', 'cua.getState', 'nodeRepl')) for t in tools):
        hints.append(_CUA)
    return '\n'.join([_PLAN, *hints]) if hints else ''
