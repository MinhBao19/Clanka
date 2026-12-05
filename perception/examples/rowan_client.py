import argparse
import requests


class PerceptionClient:

    def __init__(
        self,
        base_url="http://127.0.0.1:8001"
    ):
        self.base_url = base_url.rstrip("/")

    def get_health(self):

        response = requests.get(
            f"{self.base_url}/health",
            timeout=3
        )

        response.raise_for_status()

        return response.json()

    def get_scene(self):

        response = requests.get(
            f"{self.base_url}/scene",
            timeout=3
        )

        response.raise_for_status()

        return response.json()

    def get_object(self, label):

        response = requests.get(
            f"{self.base_url}/objects/{label}",
            timeout=3
        )

        if response.status_code == 404:
            return None

        response.raise_for_status()

        return response.json()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8001"
    )

    args = parser.parse_args()

    client = PerceptionClient(args.url)

    try:

        health = client.get_health()
        print("Health:", health)

        scene = client.get_scene()

        # Retrieve both objects from the same
        # scene to avoid mixing different frames.

        objects = {
            obj["label"]: obj
            for obj in scene["objects"]
            if obj.get("visible", True)
        }

        can = objects.get("soda_can")
        cup = objects.get("cup")

        if can is None:
            print("Cannot proceed: can missing")
            return

        if cup is None:
            print("Cannot proceed: cup missing")
            return

        if not (
            can["position_valid"]
            and cup["position_valid"]
        ):
            print("Physical positions unavailable")
            return

        print(
            "Can centre:",
            can["center_position_m"]
        )

        print(
            "Cup opening:",
            cup["opening_center_m"]
        )

        print(
            "Coordinate frame:",
            scene["coordinate_frame"]
        )

        if scene["simulated"]:
            print(
                "Simulation only. "
                "Do not execute on physical robot."
            )

        if not scene["execution_allowed"]:
            print("Physical execution disabled.")

    except requests.RequestException as error:

        print(
            f"Perception unavailable: {error}"
        )


if __name__ == "__main__":
    main()