"""Local Karma HTTP endpoint using the same YAM Box FK and IK as the training station."""
import sys
import contextvars
from ora.inference.streaming.backend import BackendTextDeltaEvent
from omni_yam.act_server import AsyncChunkServer, serve
from omni_yam.bridge import EMBODIMENT
from omni_yam.remote import RemoteBackend
from ora.playground.stations.yam_real import RIGS, make_kinematics

# Capture Ora's emitted text stream without truncating it to the console log limit.
_turns = contextvars.ContextVar("ora_turns", default=None)


class TraceBackend(RemoteBackend):
    async def open_session(self, context):
        session = await super().open_session(context)
        original = session.infer

        async def infer(obs):
            parts = []
            async for event in original(obs):
                if isinstance(event, BackendTextDeltaEvent):
                    parts.append(event.text)
                yield event
            if _turns.get() is not None:
                _turns.get().append(dict(seq=int(obs.observation_seq), text="".join(parts)))

        session.infer = infer
        return session


class TraceServer(AsyncChunkServer):
    def status(self):
        return dict(super().status(), ora_text_trace=1)

    def act_current(self, *args, **kwargs):
        turns = []
        token = _turns.set(turns)
        try:
            result = super().act_current(*args, **kwargs)
            result["ora_turns"] = turns
            return result
        finally:
            _turns.reset(token)


if __name__ == "__main__":
    bridge = TraceServer(TraceBackend(sys.argv[1]), embodiment_id=EMBODIMENT,
                              horizon=5, start_offset_steps=5, mount_height_m=None,
                              kinematics=make_kinematics(RIGS["yam_box"]))
    httpd = serve(bridge, "127.0.0.1", int(sys.argv[2]))
    label = sys.argv[3] if len(sys.argv) > 3 else "Ora Batch 23"
    print(f"KARMA_READY · {label} · YAM Box", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
