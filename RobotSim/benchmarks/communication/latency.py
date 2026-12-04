from robotsim.sdk import RobotSimClient
from time import perf_counter
from statistics import mean, stdev
with RobotSimClient("http://localhost:8000") as client:
    robot=client.acquire("panda_1")
    for transport in ("REST","UDP"):
        samples=[]
        for _ in range(200):
            t=perf_counter()
            if transport=="REST": robot.get_state()
            else: robot.udp(("127.0.0.1",5550),"state")
            samples.append((perf_counter()-t)*1000)
        print(transport, "mean ms",mean(samples),"p95",sorted(samples)[189],"jitter SD",stdev(samples),"requests/s",1000/mean(samples))
