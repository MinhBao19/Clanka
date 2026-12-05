from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

d = generate_distutils_setup(
    packages=[
        "baxter_kinematics_pkg",
        "baxter_kinematics_pkg.core",
        "baxter_kinematics_pkg.robots",
    ],
    package_dir={"": "src"},
)

setup(**d)