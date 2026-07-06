import matplotlib as mpl
mpl.use("pgf")

import matplotlib.pyplot as plt
import os

# =========================
# PGF / LaTeX style setting
# =========================
mpl.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "text.usetex": True,
    "pgf.rcfonts": False,
    "font.family": "serif",
    "font.size": 20,
    "axes.labelsize": 24,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 18,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    "pgf.preamble": r"""
        \usepackage{amsmath}
        \usepackage{newtxtext}
        \usepackage{newtxmath}
    """,
})

# =========================
# 1. Data
# =========================
x = list(range(1, 21))

code = [
    1.0, 0.9401097, 0.83997612, 0.72002213, 0.59685531, 0.48163004,
    0.38040317, 0.29538148, 0.22629768, 0.17154335, 0.1289586, 0.09631406,
    0.07156616, 0.05296494, 0.03907619, 0.02875917, 0.02112585, 0.01549556,
    0.01135267, 0.00830993
]

book = [
    1.0, 0.86628875, 0.69217826, 0.52963338, 0.39623995, 0.29304814,
    0.21546712, 0.15795745, 0.11562516, 0.08457437, 0.06183881, 0.04520651,
    0.03304451, 0.02415331, 0.01765402, 0.01290343, 0.00943114, 0.00689321,
    0.00503824, 0.00368244
]

robot = [
    1.0, 0.9791062, 0.94104122, 0.8898902, 0.82966398, 0.76400021,
    0.69599308, 0.62812725, 0.56228641, 0.49980854, 0.44156561, 0.38805116,
    0.33946515, 0.29578994, 0.25685466, 0.2223873, 0.19205539, 0.16549648,
    0.14234035, 0.12222433
]

chat = [
    1.0, 0.99902459, 0.99712319, 0.99434537, 0.99074048, 0.98635746,
    0.98124454, 0.97544908, 0.96901736, 0.96199447, 0.95442416, 0.94634877,
    0.93780914, 0.92884455, 0.91949267, 0.90978957, 0.89976967, 0.88946578,
    0.87890906, 0.86812908
]

byte = [
    1.0, 0.94566975, 0.88943622, 0.83611508, 0.78595217, 0.7387954,
    0.69446771, 0.65279965, 0.61363167, 0.57681377, 0.54220494, 0.50967265,
    0.47909229, 0.45034675, 0.42332594, 0.39792639, 0.3740508, 0.35160776,
    0.33051129, 0.31068061
]

# =========================
# 2. Style
# 기존 PGF 스타일에 맞춤
# =========================
styles = {
    'Chat': {
        'color': '#442d1c',
        'linestyle': '-.',
        'marker': '<',
    },
    'Robot': {
        'color': '#96966e',
        'linestyle': (0, (6.4, 1.6, 1.0, 1.6)),
        'marker': '^',
    },
    'Byte': {
        'color': '#8b6220',
        'linestyle': ':',
        'marker': 'o',
    },
    'Code': {
        'color': '#743014',
        'linestyle': '--',
        'marker': 's',
    },
    'Book': {
        'color': '#84592b',
        'linestyle': '-',
        'marker': 'D',
    },
}

probs = {
    'Chat': chat,
    'Robot': robot,
    'Byte': byte,
    'Code': code,
    'Book': book,
}

# =========================
# 3. Plot
# =========================
fig, ax = plt.subplots(figsize=(9.6, 5.6))

handles = {}

# plot 순서는 기존 PGF와 동일하게 유지
for key, value in probs.items():
    style = styles[key]
    line, = ax.plot(
        x,
        value,
        color=style['color'],
        linestyle=style['linestyle'],
        marker=style['marker'],
        label=key,
    )
    handles[key] = line

# =========================
# 4. Axis / Grid
# =========================
ax.set_xlabel(r'Number of Heads ($\boldsymbol{\eta}$)')
ax.set_ylabel(r'Survival Probability $\boldsymbol{p_k(\eta)}$')

ax.set_xlim(0.05, 20.95)
ax.set_ylim(-0.05, 1.05)

ax.set_xticks(x)
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

ax.grid(True, linestyle='--', alpha=0.7)

# =========================
# 5. Legend
# Robot / Byte 위치만 교체
# 기존: Chat, Robot, Byte, Code, Book
# 변경: Chat, Byte, Robot, Code, Book
# =========================
legend_order = ['Chat', 'Byte', 'Robot', 'Code', 'Book']

ax.legend(
    [handles[k] for k in legend_order],
    legend_order,
    loc='lower left',
    framealpha=0.8,
)

fig.tight_layout()

# =========================
# 6. Save
# =========================
out_dir = 'results/graph/accepted_joint_prob_graph'
os.makedirs(out_dir, exist_ok=True)

pgf_path = os.path.join(out_dir, 'probability_comb.pgf')
png_path = os.path.join(out_dir, 'probability_comb.png')

fig.savefig(pgf_path, bbox_inches='tight')
fig.savefig(png_path, dpi=300, bbox_inches='tight')

plt.close(fig)
