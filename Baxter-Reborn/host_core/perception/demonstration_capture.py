"""Capture demonstration frames without publishing robot commands."""
import json
from pathlib import Path
import cv2
from pose_module.pose_recorder import PoseRecorder


class DemonstrationCapture:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.last = 0.0
        self.session = None
        self.index = 0

    def capture(self, color, skeleton, timestamp):
        marker = self.root / 'active.json'
        try:
            session = json.loads(marker.read_text())['id']
        except FileNotFoundError:
            return
        if session != self.session:
            self.session, self.index, self.last = session, 0, 0.0
        if timestamp - self.last < 0.5 or self.index >= 240:
            return
        folder = self.root / session
        if not folder.is_dir():
            return
        image = color.copy()
        height, width = image.shape[:2]
        if width > 768:
            image = cv2.resize(image, (768, max(1, round(height * 768 / width))))
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        name = f'{self.index:05d}.jpg'
        tmp = folder / (name + '.tmp')
        tmp.write_bytes(encoded.tobytes())
        tmp.replace(folder / name)
        row = {'timestamp': timestamp, 'image': name,
               'skeleton': PoseRecorder._serialise(skeleton)}
        with (folder / 'poses.jsonl').open('a') as out:
            out.write(json.dumps(row) + '\n')
        self.index += 1
        self.last = timestamp
