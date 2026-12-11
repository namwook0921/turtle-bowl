from glob import glob
from setuptools import setup, find_packages

setup(
    name="tb3_bowling",
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/tb3_bowling"]),
        ("share/tb3_bowling", ["package.xml"]),
        ("share/tb3_bowling/launch", glob("launch/*.py")),
        ("share/tb3_bowling/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "mujoco_bridge = tb3_bowling.mujoco_bridge:main",
            "perception = tb3_bowling.perception_node:main",
            "bowler = tb3_bowling.bowler_node:main",
            "ram_ball = tb3_bowling.ram_ball_node:main",
            "bat_demo = tb3_bowling.bat_demo_node:main",
        ],
    },
)
