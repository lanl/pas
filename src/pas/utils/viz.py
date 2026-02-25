# © 2026. Triad National Security, LLC. All rights reserved.
# This program was produced under U.S. Government contract 89233218CNA000001
# for Los Alamos National Laboratory (LANL), which is operated by Triad
# National Security, LLC for the U.S. Department of Energy/National Nuclear
# Security Administration. All rights in the program are reserved by Triad
# National Security, LLC, and the U.S. Department of Energy/National Nuclear
# Security Administration. The Government is granted for itself and others
# acting on its behalf a nonexclusive, paid-up, irrevocable worldwide license
# in this material to reproduce, prepare derivative works, distribute copies
# to the public, perform publicly and display publicly, and to permit others
# to do so.
"""Visualization utilities for attention heatmaps and score distributions."""

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors
def _draw_attention_heatmap(
    ax,
    tokens,
    attention_matrix,
    scale_to_one=False,
    y_label_colors=None,
    n_buckets=None,
    title_prefix=None  # New argument
):
    """Draws a single attention heatmap on a given Matplotlib Axes object."""
    num_tokens = len(tokens)

    # --- Build the title string ---
    # Start with the user-provided prefix
    final_title = f"{title_prefix}\n" if title_prefix else ""
    # Add auto-generated info about scaling and bucketing
    if scale_to_one:
        vmax = 1.0
        info_string = "Scaled to 1.0"
    else:
        vmax = attention_matrix.max() if attention_matrix.max() > 0 else 1.0
        info_string = f"Scaled to Max ({vmax:.2f})"
    
    if n_buckets and n_buckets > 0:
        info_string += f", {n_buckets} Buckets"
    final_title += info_string

    base_cmap = plt.get_cmap("Reds")
    if n_buckets and n_buckets > 0:
        colors = base_cmap(np.linspace(0, 1, n_buckets))
        colors[0] = (1, 1, 1, 1)
        cmap = mcolors.ListedColormap(colors)
    else:
        cmap = base_cmap

    # Draw the heatmap
    cmap.set_bad(color='lightgray')
    mask = np.triu(np.ones_like(attention_matrix, dtype=bool), k=1)
    masked_attention = np.ma.array(attention_matrix, mask=mask)
    ax.imshow(masked_attention, cmap=cmap, vmin=0, vmax=vmax)

    # Configure ticks and labels
    tick_labels = [f"{token} ({i})" for i, token in enumerate(tokens)]
    ax.set_xticks(np.arange(num_tokens))
    ax.set_yticks(np.arange(num_tokens))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_yticklabels(tick_labels, ha="right", fontsize=8)
    ax.set_title(final_title, fontsize=10, pad=10) # Use the new combined title

    # Add legend for quantized colors
    if n_buckets and n_buckets > 0:
        x_start, y_start = num_tokens * 0.6, num_tokens * 0.05
        swatch_size, y_step = num_tokens * 0.05, num_tokens * 0.05 * 1.3
        for i, color in enumerate(cmap.colors):
            range_start = (i / n_buckets) * vmax
            range_end = ((i + 1) / n_buckets) * vmax
            label_text = f"{range_start:.2f}-{range_end:.2f}"
            y_pos = y_start + i * y_step
            rect = plt.Rectangle((x_start, y_pos), swatch_size, swatch_size, facecolor=color, edgecolor='black', linewidth=0.5)
            ax.add_patch(rect)
            ax.text(x_start + swatch_size * 1.2, y_pos + swatch_size / 2, label_text, va='center', ha='left', fontsize=7)

    # Set y-axis label colors
    if y_label_colors is not None:
        for i, label in enumerate(ax.get_yticklabels()):
            if y_label_colors[i] == 1:
                label.set_color('green')
            elif y_label_colors[i] == 2:
                label.set_color('red')
    ax.grid(False)

# --- 2. Single Plot Function (Convenience Wrapper) ---
def plot_attention_heatmap(save_path=None, **kwargs):
    """Creates a single attention heatmap plot."""
    fig, ax = plt.subplots(figsize=(10, 10))
    # The title_prefix is passed through via **kwargs
    _draw_attention_heatmap(ax, **kwargs)
    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"✅ Plot successfully saved to: {save_path}")
    else:
        plt.show()

# --- 3. Grid Plot Function ---
def plot_attention_grid(plot_configs, grid_size, save_path):
    """Stacks multiple attention heatmaps into a grid."""
    rows, cols = grid_size
    if rows * cols < len(plot_configs):
        raise ValueError("Grid size is too small for the number of plots.")

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 6))
    axes = np.array(axes).flatten()

    for i, config in enumerate(plot_configs):
        _draw_attention_heatmap(ax=axes[i], **config)

    for j in range(len(plot_configs), len(axes)):
        axes[j].axis('off')

    fig.tight_layout(pad=3.0)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"✅ Grid plot successfully saved to: {save_path}")


import scipy.stats as stats


def plot_histograms(values: np.ndarray, labels: np.ndarray) -> None:
    """Plot overlaid histograms of hallucinated vs. non-hallucinated score distributions.

    Fits normal curves to each group and marks their means with vertical lines.

    Args:
        values: 1-D array of score values.
        labels: 1-D binary array (0 = non-hallucinated, 1 = hallucinated).
    """
    # Separate the values by label
    values_0 = values[labels == 0]
    values_1 = values[labels == 1]

    # Calculate weights so both histograms together sum to 1
    n_total = len(values)
    weights_0 = np.ones(len(values_0)) / n_total
    weights_1 = np.ones(len(values_1)) / n_total

    # Calculate means and standard deviations
    overall_mean, overall_std = np.mean(values), np.std(values)
    mean_0, std_0 = np.mean(values_0), np.std(values_0)
    mean_1, std_1 = np.mean(values_1), np.std(values_1)

    # Create the plot
    plt.figure(figsize=(10, 6))

    x_range = (overall_mean - 4 * overall_std, overall_mean + 4 * overall_std)
    # x_range = (0.7, 1)
    x_min, x_max = x_range
    x = np.linspace(x_min, x_max, 1000)

    # Calculate bin width for proper scaling
    _, bin_edges = np.histogram(values, bins=30)
    bin_width = bin_edges[1] - bin_edges[0]

    plt.hist(values_0, bins=50, alpha=0.7, weights=weights_0, range=x_range, label=f'Non-hallucinated', color='blue')
    plt.hist(values_1, bins=50, alpha=0.7, weights=weights_1, range=x_range, label=f'Hallucinated', color='red')

    # Plot fitted normal distributions
    proportion_0 = len(values_0) / n_total
    proportion_1 = len(values_1) / n_total

    plt.plot(x, proportion_0 * bin_width * stats.norm.pdf(x, mean_0, std_0), 'b-', linewidth=2, label='Normal Fit')
    plt.plot(x, proportion_1 * bin_width * stats.norm.pdf(x, mean_1, std_1), 'r-', linewidth=2, label='Normal Fit')
    plt.plot(x, bin_width * stats.norm.pdf(x, overall_mean, overall_std), 'k-', linewidth=2, label='Overall Normal Fit')

    # Add vertical lines for means
    plt.axvline(overall_mean, color='black', linestyle='--', linewidth=2, label=f'Overall Mean = {overall_mean:.2f}')
    plt.axvline(mean_0, color='blue', linestyle=':', linewidth=2, label=f'Non-hallucinated Mean = {mean_0:.2f}')
    plt.axvline(mean_1, color='red', linestyle=':', linewidth=2, label=f'Hallucinated Mean = {mean_1:.2f}')

    # plt.xlabel(value_type.capitalize())
    plt.ylabel('Density')
    plt.legend(loc='upper left')
    # plt.title(f'Histogram of {value_type} density of \"{target_object}\" given \"{induce_object}\"')
    plt.show()