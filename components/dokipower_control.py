# components/dokipower_control.py
from __future__ import annotations

from typing import Dict, Any

import streamlit as st

from actors.emotion_ai import EmotionResult
from actors.emotion.emotion_levels import affection_to_level
from actors.emotion.emotion_state import relationship_stage_from_level


SESSION_KEY = "dokipower_state"


def _get_state() -> Dict[str, Any]:
    """
    サイドウインドウ内のスライダー状態を session_state に保持。
    """
    if SESSION_KEY not in st.session_state:
        st.session_state[SESSION_KEY] = {
            "mode": "normal",
            "affection": 0.5,
            "arousal": 0.3,

            # ★追加：基本感情（シーン変動）
            "tension": 0.2,
            "anger": 0.0,
            "sadness": 0.0,
            "excitement": 0.2,

            "doki_power": 0.0,
            "doki_level": 0,           # 0〜4
            "relationship_level": 20,  # 長期的な関係の深さ（0〜100）
            "masking_level": 30,       # ばけばけ度（0〜100）
            "environment": "alone",    # "alone" / "with_others"

            # Narrator / Scene 向けのシーン種別ヒント
            "interaction_mode_hint": "auto",

            # ★追加：gpt52向けパラメータ
            # まだ Models/Adapter 側が未対応でも、まず保持して流せるようにする
            "verbosity": "medium",          # low/medium/high
            "reasoning_effort": "medium",   # low/medium/high
        }
    return st.session_state[SESSION_KEY]


class DokiPowerController:
    def __init__(self, *, session_key: str = SESSION_KEY) -> None:
        self.session_key = session_key

    @property
    def state(self) -> Dict[str, Any]:
        return _get_state()

    def _set_state(self, data: Dict[str, Any]) -> None:
        st.session_state[self.session_key] = dict(data)

    def render(self) -> None:
        state = self.state

        # ===== 基本感情 =====
        st.subheader("基本感情値")

        mode = st.selectbox(
            "mode",
            options=["normal", "erotic", "debate"],
            index=["normal", "erotic", "debate"].index(
                state.get("mode", "normal")
                if state.get("mode", "normal") in ["normal", "erotic", "debate"]
                else "normal"
            ),
        )

        affection = st.slider(
            "affection（好意）",
            0.0, 1.0,
            float(state.get("affection", 0.5)),
            step=0.05,
        )

        arousal = st.slider(
            "arousal（感情の高まり）",
            0.0, 1.0,
            float(state.get("arousal", 0.3)),
            step=0.05,
        )

        # ★追加：感情軸
        st.subheader("追加の感情軸（Scene / Persona の揺れ）")
        tension = st.slider("tension（緊張）", 0.0, 1.0, float(state.get("tension", 0.2)), step=0.05)
        anger = st.slider("anger（苛立ち）", 0.0, 1.0, float(state.get("anger", 0.0)), step=0.05)
        sadness = st.slider("sadness（寂しさ）", 0.0, 1.0, float(state.get("sadness", 0.0)), step=0.05)
        excitement = st.slider("excitement（昂り/喜び）", 0.0, 1.0, float(state.get("excitement", 0.2)), step=0.05)

        # ===== gpt52 パラメータ =====
        st.subheader("gpt52 パラメータ（出力特性）")
        verbosity = st.selectbox(
            "verbosity",
            options=["low", "medium", "high"],
            index=["low", "medium", "high"].index(state.get("verbosity", "medium") or "medium"),
            help="出力の“厚み/説明量”の方向性。Responses API のパラメータとして公開されている。"
        )
        reasoning_effort = st.selectbox(
            "reasoning_effort",
            options=["low", "medium", "high"],
            index=["low", "medium", "high"].index(state.get("reasoning_effort", "medium") or "medium"),
            help="推論の粘り具合（重さ）。Responses API のパラメータとして公開されている。"
        )

        # ===== 長期関係度 & ばけばけ度 =====
        st.subheader("長期関係度 & ばけばけ度")

        relationship_level = st.slider(
            "relationship_level（長期的な関係の深さ・0〜100）",
            0, 100,
            int(state.get("relationship_level", 20)),
        )

        masking_level = st.slider(
            "masking_level（ばけばけ度：感情を“平静”に見せるうまさ・0〜100）",
            0, 100,
            int(state.get("masking_level", 30)),
        )

        # ===== ドキドキパワー =====
        st.subheader("ドキドキ💓パワー（その場の高揚感）")

        doki_power = st.slider(
            "doki_power（0〜100：目の前にしたときの一時的な胸の高鳴り）",
            0.0, 100.0,
            float(state.get("doki_power", 0.0)),
            step=1.0,
        )

        auto_level = 0
        if doki_power >= 85:
            auto_level = 4
        elif doki_power >= 60:
            auto_level = 3
        elif doki_power >= 40:
            auto_level = 2
        elif doki_power >= 20:
            auto_level = 1

        st.caption(f"自動レベル判定（暫定）: {auto_level}（20/40/60/85 付近で 1/2/3/4）")

        doki_level = st.slider(
            "doki_level（0〜4：段階インデックス・手動上書き可）",
            0, 4,
            int(state.get("doki_level", auto_level)),
        )

        # ===== 周囲の状況 =====
        env_default = state.get("environment", "alone")
        if env_default not in ("alone", "with_others"):
            env_default = "alone"

        environment = st.radio(
            "周囲の状況（others_present 用）",
            options=["alone", "with_others"],
            index=["alone", "with_others"].index(env_default),
            format_func=lambda k: "二人きり/一人きり (alone)" if k == "alone" else "周囲に他人がいる (with_others)",
            horizontal=True,
        )

        st.subheader("シーンモード（Narrator / Scene 用ヒント）")
        im_default = state.get("interaction_mode_hint", "auto")
        if im_default not in ("auto", "auto_with_others", "pair_private", "pair_public", "solo", "solo_with_others"):
            im_default = "auto"

        interaction_mode = st.radio(
            "シーン種別（手動ヒント）",
            options=["auto", "auto_with_others", "pair_private", "pair_public", "solo", "solo_with_others"],
            index=["auto", "auto_with_others", "pair_private", "pair_public", "solo", "solo_with_others"].index(im_default),
            format_func=lambda k: {
                "auto": "auto：SceneAI / Narrator におまかせ",
                "auto_with_others": "auto_with_others：外野あり前提",
                "pair_private": "pair_private：完全な二人きり",
                "pair_public": "pair_public：外野あり",
                "solo": "solo：先輩ひとり（リセ不在）",
                "solo_with_others": "solo_with_others：先輩＋外野（リセ不在）",
            }[k],
        )

        others_present_bool = True if (environment == "with_others" or interaction_mode == "auto_with_others") else False

        # ===== EmotionResult を構築（プレビュー） =====
        emo = EmotionResult(
            mode=mode,
            affection=affection,
            arousal=arousal,

            # ★追加
            tension=tension,
            anger=anger,
            sadness=sadness,
            excitement=excitement,

            doki_power=doki_power,
            doki_level=doki_level,
            relationship_level=float(relationship_level),
            masking_degree=float(masking_level) / 100.0,

            # ★追加：gpt52向け
            verbosity=verbosity,
            reasoning_effort=reasoning_effort,
        )

        stage = relationship_stage_from_level(float(relationship_level))
        stage_to_label = {
            "acquaintance": "neutral",
            "friendly": "friend",
            "close_friends": "close_friend",
            "dating": "lover",
            "soulmate": "soulmate",
        }
        emo.relationship_stage = stage
        emo.relationship_label = stage_to_label.get(stage, "neutral")

        st.markdown("---")
        st.subheader("現在の EmotionResult（スライダー値プレビュー）")
        st.json(emo.to_dict())

        aff_with_doki = getattr(emo, "affection_with_doki", emo.affection)
        level = affection_to_level(aff_with_doki)

        st.info(f"affection_with_doki = {aff_with_doki:.3f}（ドキドキ💓補正後の実効好感度）")

        level_label_map = {
            "low": "LOW（まだ憧れ段階）",
            "mid": "MID（かなり仲良し）",
            "high": "HIGH（ほぼ両想い）",
            "extreme": "EXTREME（婚前レベル）",
        }
        st.write("現在の好感度レベル:", level_label_map.get(level, level))

        st.markdown("---")
        st.subheader("環境ステータス（このコントローラ固有の情報）")
        env_label = "二人きり/一人きり (alone)" if environment == "alone" else "他にも人がいる (with_others)"
        st.markdown(f"- 周囲の状況: {env_label}")
        st.markdown(f"- world_state.others_present に渡す予定の値: **{others_present_bool}**")
        st.markdown(f"- interaction_mode_hint: **{interaction_mode}**")

        st.markdown("---")

        col_apply, col_reset = st.columns(2)

        with col_apply:
            if st.button("✅ この値を Mixer / Narrator 用に適用", type="primary"):
                new_state = {
                    "mode": mode,
                    "affection": affection,
                    "arousal": arousal,

                    # ★追加
                    "tension": tension,
                    "anger": anger,
                    "sadness": sadness,
                    "excitement": excitement,

                    "doki_power": doki_power,
                    "doki_level": doki_level,
                    "relationship_level": relationship_level,
                    "masking_level": masking_level,
                    "environment": environment,
                    "interaction_mode_hint": interaction_mode,

                    # ★追加：gpt52
                    "verbosity": verbosity,
                    "reasoning_effort": reasoning_effort,
                }
                self._set_state(new_state)

                st.session_state["mixer_debug_emotion"] = emo.to_dict()

                # ★ここが重要：後段が読みやすい形でまとめる
                st.session_state["emotion_manual_controls"] = {
                    "relationship_level": int(relationship_level),
                    "doki_power": float(doki_power),
                    "masking_level": int(masking_level),

                    # ★追加
                    "tension": float(tension),
                    "anger": float(anger),
                    "sadness": float(sadness),
                    "excitement": float(excitement),

                    "environment": environment,
                    "others_present": others_present_bool,
                    "interaction_mode_hint": interaction_mode,

                    # ★追加：gpt52
                    "verbosity": verbosity,
                    "reasoning_effort": reasoning_effort,
                }

                st.session_state["world_state_manual_controls"] = {
                    "others_present": others_present_bool,
                    "interaction_mode_hint": interaction_mode,
                }

                st.rerun()

        with col_reset:
            if st.button("🔁 初期値にリセット"):
                init_state = {
                    "mode": "normal",
                    "affection": 0.5,
                    "arousal": 0.3,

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

                    "verbosity": "medium",
                    "reasoning_effort": "medium",
                }
                self._set_state(init_state)

                for k in ("emotion_manual_controls", "mixer_debug_emotion", "world_state_manual_controls"):
                    if k in st.session_state:
                        del st.session_state[k]
                st.rerun()

        st.markdown("---")
        st.subheader("現在の emotion_manual_controls（Mixer / Scene / Narrator が読む値）")
        manual = st.session_state.get("emotion_manual_controls")
        if manual is None:
            st.info("まだ『適用』ボタンが押されていません。")
        else:
            st.json(manual)

        st.subheader("現在の world_state_manual_controls（world_state 用フラグ）")
        ws_manual = st.session_state.get("world_state_manual_controls")
        if ws_manual is None:
            st.caption("※ まだ world_state_manual_controls は設定されていません。")
        else:
            st.json(ws_manual)
