from clanka_perception.pipeline import PerceptionPipeline


def make_pipeline(objects):

    # Create an instance without loading the
    # physical camera or AI model.
    pipeline = PerceptionPipeline.__new__(
        PerceptionPipeline
    )

    pipeline.latest_observation = {
        "objects": objects
    }

    return pipeline


def test_get_existing_object():

    pipeline = make_pipeline([
        {
            "label": "soda_can",
            "confidence": 0.9,
            "visible": True
        }
    ])

    obj = pipeline.get_object("soda_can")

    assert obj is not None
    assert obj["label"] == "soda_can"


def test_missing_object():

    pipeline = make_pipeline([])

    assert pipeline.get_object("cup") is None


def test_highest_confidence_object():

    pipeline = make_pipeline([
        {
            "label": "cup",
            "confidence": 0.5,
            "visible": True
        },
        {
            "label": "cup",
            "confidence": 0.9,
            "visible": True
        }
    ])

    obj = pipeline.get_object("cup")

    assert obj["confidence"] == 0.9


def test_invisible_object():

    pipeline = make_pipeline([
        {
            "label": "soda_can",
            "confidence": 0.9,
            "visible": False
        }
    ])

    assert pipeline.get_object("soda_can") is None


def test_no_observation():

    pipeline = make_pipeline([])
    pipeline.latest_observation = None

    assert pipeline.get_object("cup") is None


def test_latest_observation():

    pipeline = make_pipeline([])

    observation = pipeline.get_latest_observation()

    assert observation == {"objects": []}