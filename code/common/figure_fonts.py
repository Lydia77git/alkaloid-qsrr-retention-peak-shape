"""Use Arial for both ordinary and mathematical labels in publication figures."""
from matplotlib import rcParams
from matplotlib.font_manager import findfont


def use_arial():
    for face in ("Arial", "Arial:italic", "Arial:bold"):
        findfont(face, fallback_to_default=False)
    rcParams.update({
        "font.family": "Arial",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.fallback": None,
    })
