from clanka_perception.tracker import ObjectTracker


def detection(x, y, label="soda_can"):

    return {
        "label": label,
        "center_px": [x, y],
        "confidence": 0.9,
        "visible": True
    }


def test_unique_ids():

    tracker = ObjectTracker()

    objects = tracker.update([
        detection(100, 100),
        detection(300, 100),
        detection(500, 100)
    ])

    ids = [obj["id"] for obj in objects]

    assert len(set(ids)) == 3


def test_id_persistence():

    tracker = ObjectTracker()

    first = tracker.update([
        detection(100, 100)
    ])

    second = tracker.update([
        detection(120, 110)
    ])

    assert first[0]["id"] == second[0]["id"]


def test_detection_order_changes():

    tracker = ObjectTracker()

    first = tracker.update([
        detection(100, 100),
        detection(400, 100)
    ])

    second = tracker.update([
        detection(410, 100),
        detection(110, 100)
    ])

    assert first[0]["id"] == second[1]["id"]
    assert first[1]["id"] == second[0]["id"]


def test_different_classes():

    tracker = ObjectTracker()

    first = tracker.update([
        detection(100, 100, "soda_can")
    ])

    second = tracker.update([
        detection(100, 100, "cup")
    ])

    assert first[0]["id"] != second[0]["id"]


def test_temporary_disappearance():

    tracker = ObjectTracker()

    first = tracker.update([
        detection(100, 100)
    ])

    tracker.update([])

    second = tracker.update([
        detection(110, 100)
    ])

    assert first[0]["id"] == second[0]["id"]


def test_removed_object():

    tracker = ObjectTracker(
        max_missed_frames=2
    )

    first = tracker.update([
        detection(100, 100)
    ])

    for _ in range(3):
        tracker.update([])

    second = tracker.update([
        detection(100, 100)
    ])

    assert first[0]["id"] != second[0]["id"]


def test_new_distant_object():

    tracker = ObjectTracker(
        max_distance_px=100
    )

    first = tracker.update([
        detection(100, 100)
    ])

    second = tracker.update([
        detection(500, 500)
    ])

    assert first[0]["id"] != second[0]["id"]