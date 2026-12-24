"""Display sub-toggles for V-ASM. Hide flags default to unset, which means shown. Never changes warning logic."""

HIDE_INDICATORS_KEY = "VASMHideIndicators"
HIDE_CONFIDENCE_KEY = "VASMHideConfidence"
HIDE_DEBUG_KEY = "VASMHideDebugStatus"
FEEDS_KEY = "VASMShowFeeds"  # Opt-in: unset means the detection feeds stay hidden.


def indicators_shown(params) -> bool:
  return not params.get_bool(HIDE_INDICATORS_KEY)


def debug_shown(params) -> bool:
  return not params.get_bool(HIDE_DEBUG_KEY)


def set_indicators_shown(params, shown: bool) -> None:
  params.put_bool(HIDE_INDICATORS_KEY, not shown)


def confidence_shown(params) -> bool:
  return not params.get_bool(HIDE_CONFIDENCE_KEY)


def set_confidence_shown(params, shown: bool) -> None:
  params.put_bool(HIDE_CONFIDENCE_KEY, not shown)


def set_debug_shown(params, shown: bool) -> None:
  params.put_bool(HIDE_DEBUG_KEY, not shown)


def feeds_shown(params) -> bool:
  return params.get_bool(FEEDS_KEY)


def set_feeds_shown(params, shown: bool) -> None:
  params.put_bool(FEEDS_KEY, shown)
