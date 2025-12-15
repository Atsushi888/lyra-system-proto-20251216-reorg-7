# actors/init_ai.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, MutableMapping, Optional


def _default_dokipower_state() -> Dict[str, Any]:
    return {
        "mode": "normal",
        "affection": 0.5,
        "arousal": 0.3,

        # ★追加
        "tension": 0.2,
        "anger": 0.0,
        "sadness": 0.0,
        "excitement": 0.2,

        "doki_power": 0.0,
        "doki_level": 0,
        "relationship_level": 20,
        "masking_level": 30,
        "environment": "alone",
        "interaction_mode_hint": "auto",

        # ★追加：gpt52
        "verbosity": "medium",
        "reasoning_effort": "medium",
    }


def _default_emotion_manual_controls() -> Dict[str, Any]:
    return {
        "relationship_level": 20,
        "doki_power": 0.0,
        "masking_level": 30,

        # ★追加
        "tension": 0.2,
        "anger": 0.0,
        "sadness": 0.0,
        "excitement": 0.2,

        "environment": "alone",
        "others_present": False,
        "interaction_mode_hint": "auto",

        # ★追加：gpt52
        "verbosity": "medium",
        "reasoning_effort": "medium",
    }


def _default_world_state_manual_controls() -> Dict[str, Any]:
    return {
        "others_present": False,
        "interaction_mode_hint": "auto",
    }


def _ctx_get(ctx: Any, key: str, default: Any = None) -> Any:
    if ctx is None:
        return default
    if isinstance(ctx, dict):
        return ctx.get(key, default)
    return getattr(ctx, key, default)


@dataclass
class InitSnapshot:
    player_name: str = "アツシ"
    partner_name: Optional[str] = None

    player_location: Optional[str] = None
    partner_location: Optional[str] = None

    time_slot: str = "morning"
    time_str: str = "07:30"
    others_present: bool = False
    weather: str = "clear"
    interaction_mode_hint: str = "auto"

    relationship_level: int = 20
    doki_power: float = 0.0
    masking_level: int = 30
    environment: str = "alone"

    # ★追加：感情軸（UIが無い状態でも最低限は持つ）
    tension: float = 0.2
    anger: float = 0.0
    sadness: float = 0.0
    excitement: float = 0.2

    # ★追加：gpt52
    verbosity: str = "medium"
    reasoning_effort: str = "medium"


class InitAI:
    DOKIPOWER_SESSION_KEY = "dokipower_state"
    AI_MANAGER_SESSION_KEY = "ai_manager"

    # ----------------------------------------------------------
    # ★追加：SceneAI が呼んでいた入口（これが無くて AttributeError になってた）
    # ----------------------------------------------------------
    @classmethod
    def apply(cls, ctx: Any, *, state: MutableMapping[str, Any]) -> None:
        """
        ctx（WorldContext / dict / 何でも）から snapshot を生成して ensure_all に流す。
        SceneAI の初期化時に必ず存在していてほしい入口。
        """
        snap = InitSnapshot(
            player_name=str(_ctx_get(ctx, "player_name", "アツシ") or "アツシ"),
            partner_name=_ctx_get(ctx, "partner_name", None),

            player_location=_ctx_get(ctx, "player_location", None),
            partner_location=_ctx_get(ctx, "partner_location", None),

            time_slot=str(_ctx_get(ctx, "time_slot", "morning") or "morning"),
            time_str=str(_ctx_get(ctx, "time_str", "07:30") or "07:30"),
            others_present=bool(_ctx_get(ctx, "others_present", False)),
            weather=str(_ctx_get(ctx, "weather", "clear") or "clear"),
            interaction_mode_hint=str(_ctx_get(ctx, "interaction_mode_hint", "auto") or "auto"),
        )
        cls.ensure_all(state=state, persona=None, snapshot=snap)

    @classmethod
    def ensure_all(
        cls,
        *,
        state: Mapping[str, Any],
        persona: Any = None,
        snapshot: Optional[InitSnapshot] = None,
    ) -> None:
        cls._ensure_player_name(state=state, persona=persona, snapshot=snapshot)
        cls._ensure_ai_manager_defaults(state=state)
        cls._ensure_manual_controls(state=state, snapshot=snapshot)
        cls._ensure_world_state(state=state, snapshot=snapshot)

    @classmethod
    def ensure_minimum(
        cls,
        *,
        state: Mapping[str, Any],
        persona: Any = None,
        snapshot: Optional[InitSnapshot] = None,
    ) -> None:
        cls.ensure_all(state=state, persona=persona, snapshot=snapshot)

    # ------------------------
    # AI Manager defaults
    # ------------------------
    @classmethod
    def _ensure_ai_manager_defaults(cls, *, state: Mapping[str, Any]) -> None:
        s = state
        get_ = getattr(s, "get", lambda k, d=None: d)

        cur = None
        try:
            cur = get_(cls.AI_MANAGER_SESSION_KEY, None)
        except Exception:
            cur = None

        if not isinstance(cur, dict):
            cur = {}
            try:
                s[cls.AI_MANAGER_SESSION_KEY] = cur  # type: ignore[index]
            except Exception:
                return

        if not isinstance(cur.get("select_mode"), str) or not cur.get("select_mode"):
            cur["select_mode"] = "Manual"

        if not isinstance(cur.get("enabled_models"), dict) or not cur.get("enabled_models"):
            cur["enabled_models"] = {
                "gpt52": True,
                "gpt51": False,
                "grok": False,
                "gemini": False,
                "gpt4o": False,
            }

    # ------------------------
    # player_name
    # ------------------------
    @classmethod
    def _ensure_player_name(
        cls,
        *,
        state: Mapping[str, Any],
        persona: Any = None,
        snapshot: Optional[InitSnapshot] = None,
    ) -> None:
        s = state
        get_ = getattr(s, "get", lambda k, d=None: d)

        if snapshot and isinstance(snapshot.player_name, str) and snapshot.player_name.strip():
            player_name = snapshot.player_name.strip()
        else:
            raw = get_("player_name", None)
            if isinstance(raw, str) and raw.strip():
                player_name = raw.strip()
            else:
                p = getattr(persona, "player_name", None)
                player_name = str(p).strip() if isinstance(p, str) and str(p).strip() else "アツシ"

        try:
            s["player_name"] = player_name  # type: ignore[index]
        except Exception:
            pass

    # ------------------------
    # manual controls / dokipower
    # ------------------------
    @classmethod
    def _ensure_manual_controls(
        cls,
        *,
        state: Mapping[str, Any],
        snapshot: Optional[InitSnapshot] = None,
    ) -> None:
        s = state
        get_ = getattr(s, "get", lambda k, d=None: d)

        dp = get_(cls.DOKIPOWER_SESSION_KEY, None)
        if not isinstance(dp, dict):
            dp = _default_dokipower_state()

            if snapshot:
                dp["relationship_level"] = int(snapshot.relationship_level)
                dp["doki_power"] = float(snapshot.doki_power)
                dp["masking_level"] = int(snapshot.masking_level)
                dp["environment"] = str(snapshot.environment)
                dp["interaction_mode_hint"] = str(snapshot.interaction_mode_hint)

                dp["tension"] = float(snapshot.tension)
                dp["anger"] = float(snapshot.anger)
                dp["sadness"] = float(snapshot.sadness)
                dp["excitement"] = float(snapshot.excitement)

                dp["verbosity"] = str(snapshot.verbosity)
                dp["reasoning_effort"] = str(snapshot.reasoning_effort)

            try:
                s[cls.DOKIPOWER_SESSION_KEY] = dp  # type: ignore[index]
            except Exception:
                pass
        else:
            # 欠け補完
            for k, v in _default_dokipower_state().items():
                dp.setdefault(k, v)

        emc = get_("emotion_manual_controls", None)
        if not isinstance(emc, dict):
            emc = _default_emotion_manual_controls()

            if isinstance(dp, dict):
                emc["relationship_level"] = int(dp.get("relationship_level", emc["relationship_level"]))
                emc["doki_power"] = float(dp.get("doki_power", emc["doki_power"]))
                emc["masking_level"] = int(dp.get("masking_level", emc["masking_level"]))
                emc["environment"] = str(dp.get("environment", emc["environment"]))
                emc["interaction_mode_hint"] = str(dp.get("interaction_mode_hint", emc["interaction_mode_hint"]))

                emc["tension"] = float(dp.get("tension", emc["tension"]))
                emc["anger"] = float(dp.get("anger", emc["anger"]))
                emc["sadness"] = float(dp.get("sadness", emc["sadness"]))
                emc["excitement"] = float(dp.get("excitement", emc["excitement"]))

                emc["verbosity"] = str(dp.get("verbosity", emc["verbosity"]))
                emc["reasoning_effort"] = str(dp.get("reasoning_effort", emc["reasoning_effort"]))

            if snapshot:
                emc["relationship_level"] = int(snapshot.relationship_level)
                emc["doki_power"] = float(snapshot.doki_power)
                emc["masking_level"] = int(snapshot.masking_level)
                emc["environment"] = str(snapshot.environment)
                emc["interaction_mode_hint"] = str(snapshot.interaction_mode_hint)
                emc["others_present"] = bool(snapshot.others_present)

                emc["tension"] = float(snapshot.tension)
                emc["anger"] = float(snapshot.anger)
                emc["sadness"] = float(snapshot.sadness)
                emc["excitement"] = float(snapshot.excitement)

                emc["verbosity"] = str(snapshot.verbosity)
                emc["reasoning_effort"] = str(snapshot.reasoning_effort)

            if not isinstance(emc.get("others_present"), bool):
                env = emc.get("environment")
                emc["others_present"] = True if env == "with_others" else False

            try:
                s["emotion_manual_controls"] = emc  # type: ignore[index]
            except Exception:
                pass
        else:
            # 既存 dict は欠けキー補完
            for k, v in _default_emotion_manual_controls().items():
                emc.setdefault(k, v)

        wsm = get_("world_state_manual_controls", None)
        if not isinstance(wsm, dict):
            wsm = _default_world_state_manual_controls()

            if isinstance(emc, dict):
                if isinstance(emc.get("others_present"), bool):
                    wsm["others_present"] = emc["others_present"]
                hint = emc.get("interaction_mode_hint")
                if isinstance(hint, str):
                    wsm["interaction_mode_hint"] = hint

            if snapshot:
                wsm["others_present"] = bool(snapshot.others_present)
                wsm["interaction_mode_hint"] = str(snapshot.interaction_mode_hint)

            try:
                s["world_state_manual_controls"] = wsm  # type: ignore[index]
            except Exception:
                pass
        else:
            wsm.setdefault("others_present", False)
            wsm.setdefault("interaction_mode_hint", "auto")

    # ------------------------
    # world_state
    # ------------------------
    @classmethod
    def _ensure_world_state(
        cls,
        *,
        state: Mapping[str, Any],
        snapshot: Optional[InitSnapshot] = None,
    ) -> None:
        s = state
        get_ = getattr(s, "get", lambda k, d=None: d)

        player_name = get_("player_name", "アツシ")
        if not isinstance(player_name, str) or not player_name.strip():
            player_name = "アツシ"
        player_name = player_name.strip()

        ws = get_("world_state", None)
        if not isinstance(ws, dict):
            ws = {}

        ws.setdefault("player_name", player_name)

        loc = ws.get("locations") or {}
        if not isinstance(loc, dict):
            loc = {}

        default_room = f"{player_name}の部屋"
        player_loc = snapshot.player_location if snapshot else None
        partner_loc = snapshot.partner_location if snapshot else None

        loc["player"] = (player_loc or loc.get("player") or default_room)
        loc["floria"] = (partner_loc or loc.get("floria") or default_room)
        ws["locations"] = loc

        t = ws.get("time") or {}
        if not isinstance(t, dict):
            t = {}
        if snapshot:
            t["slot"] = snapshot.time_slot or t.get("slot") or "morning"
            t["time_str"] = snapshot.time_str or t.get("time_str") or "07:30"
        else:
            t.setdefault("slot", "morning")
            t.setdefault("time_str", "07:30")
        ws["time"] = t

        wsm = get_("world_state_manual_controls", None)
        if isinstance(wsm, dict) and isinstance(wsm.get("others_present"), bool):
            ws["others_present"] = wsm["others_present"]
        else:
            if snapshot:
                ws["others_present"] = bool(snapshot.others_present)
            else:
                v = ws.get("others_present")
                ws["others_present"] = bool(v) if isinstance(v, bool) else False

        if snapshot and isinstance(snapshot.weather, str) and snapshot.weather:
            ws["weather"] = snapshot.weather
        else:
            ws.setdefault("weather", "clear")

        party = ws.get("party") or {}
        if not isinstance(party, dict):
            party = {}
        party["mode"] = "both" if loc.get("player") == loc.get("floria") else "alone"
        ws["party"] = party

        try:
            s["world_state"] = ws  # type: ignore[index]
        except Exception:
            pass
