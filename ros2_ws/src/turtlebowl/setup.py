from glob import glob
from setuptools import setup

setup(
    name="turtlebowl",
    version="0.1.0",
    packages=["turtlebowl", "turtlebowl.sim"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/turtlebowl"]),
        ("share/turtlebowl", ["package.xml"]),
        ("share/turtlebowl/launch", glob("launch/*.py")),
        ("share/turtlebowl/config", glob("config/*.yaml") + glob("config/*.json")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "sim_node = turtlebowl.sim_node:main",
        "perception_node = turtlebowl.perception_node:main",
        "bowler_node = turtlebowl.bowler_node:main",
        "bat_swing = turtlebowl.bat_swing_node:main",
        "safety_node = turtlebowl.safety_node:main",
        "preflight = turtlebowl.preflight_node:main",
        "grab_frame = turtlebowl.grab_frame_node:main",
    ]},
)
