import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"RAW": "#4d4d4d", "RAW-LC": "#e69f00", "ZEQ": "#009e73", "NEQ": "#cc79a7", "JEQ-1": "#56b4e9", "JEQ": "#0b4f9e"}
MK = {"RAW": "o", "RAW-LC": "s", "ZEQ": "^", "NEQ": "v", "JEQ-1": "D", "JEQ": "P"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 1.4, "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.fontset": "dejavusans"})
FN = {"ieee13": "IEEE-13", "ieee34": "IEEE-34", "ieee123": "IEEE-123", "ckt5": "EPRI Ckt5", "ieee8500": "IEEE-8500"}
