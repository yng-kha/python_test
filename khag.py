from IPython.display import Image, display
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import griddata

# 1. Load Datasets
filenames = [
    "ansysdata.csv",
    "ansys2data.csv",
    "ansys3data.csv",
    "ansys4data.csv",
]
dfs = []

for file in filenames:
  df = pd.read_csv(file, skiprows=5)
  df.columns = [c.strip() for c in df.columns]

  x_col = [c for c in df.columns if c.startswith("X")][0]
  y_col = [c for c in df.columns if c.startswith("Y")][0]
  v_col = [c for c in df.columns if "Velocity" in c][0]

  df = df.drop_duplicates(subset=[x_col, y_col])
  dfs.append(df)

# Bounding Box Setup
x_min = min(df[x_col].min() for df in dfs)
x_max = max(df[x_col].max() for df in dfs)

# Limit Y bounds tightly to nozzle fluid region to cut out wall artifacts
y_max_tight = max(df[y_col].max() for df in dfs)

xi = np.linspace(x_min, x_max, 300)
yi = np.linspace(-y_max_tight, y_max_tight, 300)
Xi, Yi = np.meshgrid(xi, yi)

# 2. Grid Interpolation with Nearest-Neighbor Fallback (Fixes White Box)
zi_grids = []

for df in dfs:
  x_top = df[x_col].values
  y_top = df[y_col].values
  v_top = df[v_col].values

  x_full = np.concatenate([x_top, x_top])
  y_full = np.concatenate([y_top, -y_top])
  v_full = np.concatenate([v_top, v_top])

  # Primary linear interpolation
  zi_linear = griddata((x_full, y_full), v_full, (Xi, Yi), method="linear")

  # Fill NaN gaps (white box near inlet) using nearest neighbor interpolation
  zi_nearest = griddata((x_full, y_full), v_full, (Xi, Yi), method="nearest")
  zi = np.where(np.isnan(zi_linear), zi_nearest, zi_linear)

  zi_grids.append(zi)

# 3. Create Smooth Frame Sequence
steps_per_transition = 15
grid_sequence = []

for i in range(len(zi_grids) - 1):
  z1, z2 = zi_grids[i], zi_grids[i + 1]
  for alpha in np.linspace(0, 1, steps_per_transition, endpoint=False):
    z_blend = (1 - alpha) * z1 + alpha * z2
    grid_sequence.append(z_blend)

grid_sequence.append(zi_grids[-1])
looping_grids = grid_sequence + grid_sequence[-2:0:-1]

# 4. Setup Animation Figure
fig, ax = plt.subplots(figsize=(10, 5))
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])

# Determine robust percentile velocity limit for sharp contrast
v_max_contrast = np.percentile(zi_grids[0][~np.isnan(zi_grids[0])], 99)


def update(frame_idx):
  ax.clear()
  cbar_ax.clear()

  Zi = looping_grids[frame_idx]

  contour = ax.contourf(
      Xi, Yi, Zi, levels=60, cmap="jet", vmin=0, vmax=v_max_contrast
  )
  ax.axhline(0, color="white", linestyle="--", linewidth=0.8, alpha=0.7)

  ax.set_xlim(x_min, x_max)
  ax.set_ylim(-y_max_tight, y_max_tight)
  ax.set_xlabel(x_col)
  ax.set_ylabel(y_col)
  ax.set_title("Multi-Angle Jet Nozzle Flow Field Animation")
  ax.set_aspect("equal", adjustable="box")

  fig.colorbar(contour, cax=cbar_ax, label=v_col)


# 5. Build GIF
gif_filename = "4state_nozzle_clean.gif"
anim = animation.FuncAnimation(
    fig, update, frames=len(looping_grids), interval=60
)
anim.save(gif_filename, writer="pillow", fps=15)
plt.close(fig)

display(Image(filename=gif_filename))