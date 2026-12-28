"""Python client for the Ora SGLang and TensorRT streaming policy servers.

    async with StreamingPolicyClient("ws://127.0.0.1:18203") as policy:
        await policy.start("pick up the cup", sampling={"action_temperature": 0.6})
        turn = await policy.act(images, state)          # reasoning turns are followed through to the action
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ora.robot.protocol import (
    MessageType,
    encode_jpeg_rgb,
    make_message,
    pack_chat_messages,
    pack_message,
    unpack_message,
)


@dataclass
class Observation:
    images: Sequence[np.ndarray]  # HWC uint8, server camera order
    state: np.ndarray  # float32 [state_dim]


@dataclass
class Turn:
    actions: np.ndarray | None  # [horizon, action_dim] model-native; None if the server closed the episode
    reasoning: list[str] = field(default_factory=list)  # reasoning turns that preceded this action
    debug: dict | None = None  # last per-turn debug echo (start(debug=True) on a server that offers it)
    close_reason: str | None = None


class PolicyError(RuntimeError):
    pass


class StreamingPolicyClient:
    """One WebSocket = one isolated server session (recurrent state, history, sampling, prompt)."""

    def __init__(self, url: str, *, robot_id: str = "policy-client", jpeg: bool = True, timeout_s: float = 300.0):
        self.url, self.robot_id, self.jpeg, self.timeout_s = url, robot_id, jpeg, timeout_s
        self.ws = self.hello = None
        self.session_id, self.seq, self.paused, self.sampling = None, 0, False, {}

    async def __aenter__(self) -> StreamingPolicyClient:
        import websockets

        self.ws = await websockets.connect(self.url, max_size=None, open_timeout=30)
        self.hello = unpack_message(await self.ws.recv())
        if self.hello["type"] != MessageType.SERVER_HELLO.value:
            raise PolicyError(f"expected server_hello, got {self.hello['type']}")
        self.jpeg = self.jpeg and bool(self.hello.get("jpeg_observations"))
        return self

    async def __aexit__(self, *exc) -> None:
        if self.session_id is not None:
            try:
                await self._send(MessageType.CLOSE_EPISODE)
            except Exception:  # noqa: BLE001 - the socket may already be gone
                pass
        await self.ws.close()

    async def _send(self, kind: MessageType, **payload) -> None:
        await self.ws.send(pack_message(make_message(kind, self.session_id, **payload)))

    async def _until(self, *kinds: str) -> list[dict]:
        events = []
        while True:
            m = unpack_message(await asyncio.wait_for(self.ws.recv(), self.timeout_s))
            events.append(m)
            if m["type"] == "error":
                raise PolicyError(f"{m.get('code')}: {m.get('message')}")
            if m["type"] == "observation_status" and m["status"] in ("rejected", "stale"):
                raise PolicyError(f"observation {m['observation_seq']} {m['status']}")
            if m["type"] in kinds:
                return events

    async def start(self, prompt: str, *, sampling: dict | None = None, seed: int | None = None,
                    debug: bool = False, camera_shapes: Sequence[Sequence[int]] | None = None) -> None:  # fmt: skip
        """Open the episode. ``sampling``: text/action temperature and top-k, sent with every observation."""
        if sampling and not self.hello.get("decode_options_override"):
            raise PolicyError("server does not accept per-session sampling overrides")
        self.session_id, self.sampling = f"{self.robot_id}-{uuid.uuid4().hex[:12]}", dict(sampling or {})
        extra = {"seed": seed} if seed is not None else {}
        debug = debug and bool(self.hello.get("debug_fields"))
        if camera_shapes is not None and self.hello.get("max_image_tokens") is not None:
            extra["camera_shapes"] = [list(s) for s in camera_shapes]
        await self._send(MessageType.START_EPISODE, prompt=prompt, robot_id=self.robot_id,
                         action_space_id=self.hello["action_space_id"], debug_fields=debug, **extra)  # fmt: skip
        await self._until("episode_started")

    def _observation(self, obs: Observation) -> dict:
        self.seq += 1
        images = [encode_jpeg_rgb(i) for i in obs.images] if self.jpeg else list(obs.images)
        return dict(observation_seq=self.seq, capture_time_ns=time.time_ns(), deadline_budget_ms=1000.0,
                    images=images, state=np.asarray(obs.state, np.float32),
                    **({"image_encoding": "jpeg"} if self.jpeg else {}), **self.sampling)  # fmt: skip

    async def act(self, images: Sequence[np.ndarray], state: np.ndarray, *, max_reasoning_turns: int = 8) -> Turn:
        """One action chunk for this observation; reasoning turns re-send the same frame (server routing)."""
        if self.paused:
            await self._send(MessageType.SET_AUTO_ADVANCE, enabled=True)
            await self._until("auto_advance_state")
            self.paused = False
        turn, obs = Turn(None), Observation(images, state)
        for _ in range(max_reasoning_turns + 1):
            await self._send(MessageType.OBSERVATION, **self._observation(obs))
            events = await self._until("action_chunk", "text_done", "episode_closed")
            text = "".join(e["text"] for e in events if e["type"] == "text_delta")
            turn.debug = next((e["fields"] for e in reversed(events) if e["type"] == "debug"), turn.debug)
            last = events[-1]
            if last["type"] == "action_chunk":
                turn.actions = np.asarray(last["actions"])
            if last["type"] == "episode_closed":
                turn.close_reason = last.get("reason") or "episode_closed"
            if last["type"] != "text_done":
                return turn
            turn.reasoning.append(text)
        raise PolicyError(f"no action after {max_reasoning_turns} reasoning turns")

    async def chat(self, text: str, *, observation: Observation | None = None, attachment: dict | None = None,
                   enable_thinking: bool = True) -> str:  # fmt: skip
        """Operator text, VQA (image attachment), or an in-context demo (video attachment + observation).
        Pauses robot turns until the next ``act``."""
        payload: dict[str, Any] = {"text": text}
        if observation is not None:
            payload["observation"] = make_message(MessageType.OBSERVATION, self.session_id, **self._observation(observation))
        else:
            payload.update({k: v for k, v in self.sampling.items() if k in ("text_temperature", "text_top_k")})
        if attachment is not None:
            payload["attachment"] = attachment
        if not enable_thinking:
            payload["enable_thinking"] = False
        for part in pack_chat_messages(make_message(MessageType.USER_CHAT, self.session_id, **payload),
                                       chunked=bool(self.hello.get("chat_attachment_chunks"))):  # fmt: skip
            await self.ws.send(part)
        events = await self._until("text_done")
        self.paused = True
        return "".join(e["text"] for e in events if e["type"] == "text_delta")

    async def reset(self) -> None:
        """Clear model state; the episode prompt is kept."""
        await self._send(MessageType.RESET_EPISODE)
        await self._until("episode_started")
        self.paused = False
