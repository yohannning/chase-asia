"""reconstructed 2026-11-12; original cloud-session module unavailable — colours may differ."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#0b0b0b"
INK2 = "#52514e"
SCC = {
    "Frozen": "#9a9893", "Current Policies": "#2a78d6",
    "Pledge": "#1baf7a", "Pledge+": "#6250d6", "Maximum Feasible": "#e34948",
}
NAME = {
    "CHN": "China", "JPN": "Japan", "KOR": "South Korea", "TWN": "Taiwan",
    "MNG": "Mongolia", "IDN": "Indonesia", "THA": "Thailand", "VNM": "Vietnam",
    "PHL": "Philippines", "MYS": "Malaysia", "KHM": "Cambodia", "LAO": "Laos",
    "TLS": "Timor-Leste", "IND": "India", "PAK": "Pakistan", "BGD": "Bangladesh",
    "LKA": "Sri Lanka", "NPL": "Nepal", "BTN": "Bhutan",
}
ISO = list(NAME)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})
__all__ = ["plt", "INK", "INK2", "SCC", "NAME", "ISO"]
