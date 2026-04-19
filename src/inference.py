import torch
import matplotlib.pyplot as plt
from argparse import ArgumentParser
from architecture import BreakPoint

parser = ArgumentParser()
parser.add_argument("--infill", required=True, type=float)
parser.add_argument("--layer_height", required=True, type=float)
parser.add_argument("--nozzle_temp", required=True, type=float)
parser.add_argument("--print_speed", required=True, type=float)
parser.add_argument("--max_strain", default=0.15, type=float)
parser.add_argument("--n_points", default=500, type=int)
parser.add_argument("--model_path", default="models/breakpoint_best.pt")
parser.add_argument(
    "--save",
    default=None,
    help="path to save plot (e.g. curve.png); omit to show interactively",
)
args = parser.parse_args()

model = BreakPoint.load(args.model_path)

config = torch.tensor(
    [args.infill, args.layer_height, args.nozzle_temp, args.print_speed],
    dtype=torch.float32,
)

# predict the stress and strains curves
strains, stresses = model.predict_curve(config, args.max_strain, args.n_points)
strains_np = strains.numpy()
stresses_np = stresses.numpy()

# extract the peak stress value index and use that to locate peak strain index as well
peak_idx = stresses_np.argmax()
peak_stress = stresses_np[peak_idx]
peak_strain = strains_np[peak_idx]

fig, ax = plt.subplots(figsize=(16, 8))
fig.canvas.manager.set_window_title("Stress-Strain Curve")
ax.plot(strains_np, stresses_np, linewidth=2, color="#2563eb", label="Predicted Curve")

# draw a vertcial line at the
ax.axvline(
    peak_strain,
    color="#dc2626",
    linestyle="--",
    linewidth=1,
    label=f"Peak {peak_stress:.1f} MPa @ ε = {peak_strain:.4f}",
)

# set the x-axis and y-axis label
ax.set_xlabel("Strain (mm/mm)")
ax.set_ylabel("Stress (MPa)")
ax.set_title(
    f"Infill: {args.infill}, Layer Height: {args.layer_height} mm, "
    f"Temperature: {args.nozzle_temp}°C, Speed: {args.print_speed} mm/s"
)
ax.legend()
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)
fig.tight_layout()

# save the plot
if args.save:
    fig.savefig(args.save, dpi=150)
    print(f"Saved: {args.save}")
else:
    plt.show()
