#!/usr/bin/env python
"""Expose read-only Baxter CameraInfo and capture-time TF from a ROS 1 SDK shell."""

from __future__ import print_function

import argparse
import sys
try:
    from SimpleXMLRPCServer import SimpleXMLRPCServer
except ImportError:
    from xmlrpc.server import SimpleXMLRPCServer

import rospy
import tf2_ros
from sensor_msgs.msg import CameraInfo
from tf.transformations import quaternion_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="head_camera")
    parser.add_argument("--port", type=int, default=8004)
    args = parser.parse_args()

    rospy.init_node("clanka_camera_calibration", anonymous=True)
    buffer = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buffer)
    camera_info = [None]

    def update(info):
        camera_info[0] = info

    topic = "/cameras/{}/camera_info".format(args.camera)
    subscriber = rospy.Subscriber(topic, CameraInfo, update, queue_size=1)

    def calibration(frame, seconds, nanoseconds):
        info = camera_info[0]
        if info is None or frame.strip("/") != info.header.frame_id.strip("/"):
            raise ValueError("Awaiting CameraInfo for {}".format(frame))
        fx, fy = info.P[0], info.P[5]
        if (info.distortion_model != "plumb_bob" or fx * fy <= 0
                or info.K[0] == 0 or info.K[4] == 0
                or info.P[3] or info.P[7]):
            raise ValueError("Unsupported or uncalibrated Baxter CameraInfo")
        # SDK head capture flips both pixel axes to make the image upright.
        # P carries signed scaling and the principal point for the active ROI.
        distortion = list(info.D)
        if fx < 0 and len(distortion) >= 4:
            distortion[2:4] = [-term for term in distortion[2:4]]
        stamp = rospy.Time(seconds, nanoseconds)
        if abs((info.header.stamp - stamp).to_sec()) > 0.5:
            raise ValueError("CameraInfo is stale for this image")
        pose = buffer.lookup_transform(
            "base", frame.strip("/"), stamp, rospy.Duration(0.25)
        ).transform
        rotation, position = pose.rotation, pose.translation
        matrix = quaternion_matrix([rotation.x, rotation.y, rotation.z, rotation.w])
        if fx < 0:
            matrix[:3, :2] *= -1
        matrix[:3, 3] = [position.x, position.y, position.z]
        return {
            "camera": {"width": info.width, "height": info.height, "fx": abs(fx),
                       "fy": abs(fy), "cx": info.P[2], "cy": info.P[6],
                       "distortion": distortion, "optical_frame_id": frame},
            "base_from_camera": matrix.tolist(),
        }

    server = SimpleXMLRPCServer(("127.0.0.1", args.port), logRequests=False)
    server.register_function(calibration)
    server.timeout = 0.5
    print("Camera calibration listening on 127.0.0.1:{} ({})".format(args.port, topic))
    sys.stdout.flush()
    try:
        while not rospy.is_shutdown():
            server.handle_request()
    finally:
        subscriber.unregister()
        listener.unregister()
        server.server_close()


if __name__ == "__main__":
    main()
