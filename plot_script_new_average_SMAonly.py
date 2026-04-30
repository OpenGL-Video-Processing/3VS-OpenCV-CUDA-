import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

data = pd.read_csv("csvfile.csv")
print(data.describe())

fig, ax = plt.subplots(figsize=(20, 16))
ax.tick_params(axis='both', labelsize=60)

ax.plot(data["Frame"], data["MAvg"], linestyle='-', label='SMA')
ax.grid(linewidth=2)

ax.set_xlabel("Frame", fontsize=70)
ax.set_ylabel("FPS", fontsize=70)

y_max = ax.get_ylim()[1]
y_max = 10 * np.ceil(y_max / 10)
ax.set_ylim(0, y_max)
ax.set_yticks(np.arange(0, y_max + 1, 10))

ax.legend(title='Result with window size 100', fontsize=45, title_fontsize=60, loc='lower right')
plt.savefig("OpenGL_FPS.png", bbox_inches='tight')

print("Average SMA:", data["MAvg"].mean())
print("Done...")