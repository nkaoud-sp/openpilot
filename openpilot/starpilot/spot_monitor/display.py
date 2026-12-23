"""Display sub-toggles for V-ASM. Hide flags default to unset, which means shown. Never changes warning logic."""

HIDE_INDICATORS_KEY = "VASMHideIndicators"
HIDE_DEBUG_KEY = "VASMHideDebugStatus"


def indicators_shown(params) -> bool:
  return not params.get_bool(HIDE_INDICATORS_KEY)


def debug_shown(params) -> bool:
  return not params.get_bool(HIDE_DEBUG_KEY)


def set_indicators_shown(params, shown: bool) -> None:
  params.put_bool(HIDE_INDICATORS_KEY, not shown)


def set_debug_shown(params, shown: bool) -> None:
  params.put_bool(HIDE_DEBUG_KEY, not shown)
