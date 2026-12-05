from dataclasses import dataclass
from collections import defaultdict
from math import hypot


@dataclass
class Track:
    object_id: str
    label: str
    center: tuple
    missed: int = 0


class ObjectTracker:

    def __init__(
        self,
        max_distance_px=120,
        max_missed_frames=5
    ):
        self.max_distance_px = max_distance_px
        self.max_missed_frames = max_missed_frames

        self.tracks = {}
        self.counters = defaultdict(int)

    def create_track(self, obj):

        label = obj["label"]
        self.counters[label] += 1

        object_id = (
            f"{label}_{self.counters[label]}"
        )

        self.tracks[object_id] = Track(
            object_id=object_id,
            label=label,
            center=tuple(obj["center_px"])
        )

        return object_id

    def update(self, objects):

        objects = [dict(obj) for obj in objects]

        candidates = []

        for object_id, track in self.tracks.items():

            for index, obj in enumerate(objects):

                if obj["label"] != track.label:
                    continue

                x, y = obj["center_px"]

                distance = hypot(
                    x - track.center[0],
                    y - track.center[1]
                )

                if distance <= self.max_distance_px:

                    candidates.append(
                        (distance, object_id, index)
                    )

        candidates.sort()

        matched_tracks = set()
        matched_objects = set()

        for distance, object_id, index in candidates:

            if object_id in matched_tracks:
                continue

            if index in matched_objects:
                continue

            track = self.tracks[object_id]

            track.center = tuple(
                objects[index]["center_px"]
            )

            track.missed = 0

            objects[index]["id"] = object_id

            matched_tracks.add(object_id)
            matched_objects.add(index)

        for object_id in list(self.tracks):

            if object_id not in matched_tracks:

                track = self.tracks[object_id]
                track.missed += 1

                if track.missed > self.max_missed_frames:
                    del self.tracks[object_id]

        for index, obj in enumerate(objects):

            if index not in matched_objects:

                obj["id"] = self.create_track(obj)

            obj["visible"] = True

        return objects