"""SkyTether: a drone camera that recognises one enrolled person and stays locked on them."""

from .config import Config
from .pipeline import FrameResult, State, TetherPipeline
from .recognition import Face, FaceEngine

__version__ = "1.0.0"
__all__ = ["Config", "Face", "FaceEngine", "FrameResult", "State", "TetherPipeline"]
