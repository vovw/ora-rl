"""Read the in-progress AVC recording, with no connection to the model or control loop."""
from collections import deque
from pathlib import Path
import time

import av
import cv2

ROOT=Path(__file__).resolve().parents[2]/'outputs/spongebench-30-v1'
cv2.setNumThreads(1)


def relay(path,template):
    stream=av.CodecContext.create('h264','r')
    with av.open(str(template)) as source:
        stream.extradata=source.streams.video[0].codec_context.extradata
    stream.thread_count=1
    output=path.with_suffix('.jpg')
    frames=deque(maxlen=30)
    delay=.25
    with path.open('rb') as f:
        if f.read(48)[44:]!=b'mdat':
            return
        while path.exists():
            while True:
                at=f.tell()
                size=int.from_bytes(f.read(4),'big')
                if not 0<size<=5000000:
                    f.seek(at)
                    break
                packet=f.read(size)
                if len(packet)!=size:
                    f.seek(at)
                    break
                if packet[0]&31 in (1,5):
                    frames.extend(stream.decode(av.Packet(size.to_bytes(4,'big')+packet)))
            if frames:
                frame=frames.popleft().to_ndarray(format='bgr24')
                tmp=output.with_suffix('.tmp.jpg')
                cv2.imwrite(str(tmp),frame,[cv2.IMWRITE_JPEG_QUALITY,83])
                tmp.replace(output)
                time.sleep(.12 if len(frames)>17 else delay)
            else:
                time.sleep(.15)


if __name__=='__main__':
    folder=ROOT/'base'
    while not (folder/'H3.mp4').exists():
        for p in folder.glob('*.part.mp4'):
            try:
                relay(p,folder/'A1.mp4')
            except (OSError,av.error.FFmpegError) as exc:
                print(exc,flush=True)
        time.sleep(.5)
