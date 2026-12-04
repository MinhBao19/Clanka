from robotsim.sdk import RobotSimClient
from time import sleep
with RobotSimClient("http://localhost:8000") as client:
    robot=client.acquire("panda_1")
    for _ in range(20):
        print(robot.get_state()["time"])
        sleep(.1)
