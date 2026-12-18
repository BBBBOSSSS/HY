import os
from pathlib import Path

SCENES = {"scene": dict(world=Path(os.environ["EMOSCENE_WORLD"]),
                        step=11999, emotion=os.environ["EMOSCENE_EMOTION"])}
