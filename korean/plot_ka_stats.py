#!/usr/bin/env python3
"""
Plot Korean -ka adoption statistics from simulation data.

Reads ka_stats_2.txt and produces a plot showing:
- Mean proportion of V-final words marked with -ka over time
- Min/max spread across agents
- Event annotations
"""

import matplotlib.pyplot as plt
import numpy as np


from absl import app
from absl import flags


def parse_stats_file(filename):
    """
    Parse the statistics file and extract tick data.

    Returns:
        ticks: list of tick numbers
        means: list of mean proportions
        mins: list of minimum proportions across agents
        maxs: list of maximum proportions across agents
        events: dict mapping tick to event name
    """
    ticks = []
    means = []
    mins = []
    maxs = []
    events = {}

    with open(filename, 'r') as f:
        current_tick = None
        current_event = None
        agent_values = []

        for line in f:
            line = line.strip()

            if line.startswith('Tick:'):
                # Save previous tick data if we have it
                if current_tick is not None and len(agent_values) > 0:
                    ticks.append(current_tick)
                    means.append(np.mean(agent_values))
                    mins.append(np.min(agent_values))
                    maxs.append(np.max(agent_values))
                    if current_event:
                        events[current_tick] = current_event

                # Start new tick
                current_tick = int(line.split()[1])
                current_event = None
                agent_values = []

            elif line.startswith('Event:'):
                current_event = line.split('Event:')[1].strip()

            elif line.startswith('Agent'):
                # Parse agent line: "Agent *0\t0.00" or "Agent  2\t0.00"
                parts = line.split('\t')
                if len(parts) == 2:
                    value = float(parts[1])
                    agent_values.append(value)

            elif line.startswith('Mean:'):
                # We could use this, but we'll recalculate from agent values
                # to also get min/max
                pass

        # Don't forget the last tick
        if current_tick is not None and len(agent_values) > 0:
            ticks.append(current_tick)
            means.append(np.mean(agent_values))
            mins.append(np.min(agent_values))
            maxs.append(np.max(agent_values))
            if current_event:
                events[current_tick] = current_event

    return ticks, means, mins, maxs, events


def plot_ka_adoption(ticks, means, mins, maxs, events, output_file):
    """
    Create plot showing mean and spread of -ka adoption over time.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot mean line
    ax.plot(ticks, means, 'b-', linewidth=2, label='Mean')

    # Plot spread (min/max) as shaded area
    ax.fill_between(ticks, mins, maxs, alpha=0.3, color='blue', label='Min-Max range')

    # Add event annotations
    for tick, event_name in events.items():
        # Find the index of this tick
        idx = ticks.index(tick)
        mean_val = means[idx]

        # Annotate with event name
        ax.annotate(event_name,
                   xy=(tick, mean_val),
                   xytext=(10, 10),
                   textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

    # Labels and formatting
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Proportion of V-final words marked with -ka', fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

    # Save to PDF
    plt.tight_layout()
    plt.savefig(output_file, format='pdf', bbox_inches='tight')
    print(f"Plot saved to {output_file}")


INPUT = flags.DEFINE_string("input", "ka_stats_2.txt", "Input stats file.")


def main(unused_argv):
    input_file = INPUT.value
    output_file = input_file.replace(".txt", ".pdf")

    print(f"Reading data from {input_file}...")
    ticks, means, mins, maxs, events = parse_stats_file(input_file)

    print(f"Found {len(ticks)} time ticks")
    print(f"Found {len(events)} events: {list(events.values())}")

    print(f"Creating plot...")
    plot_ka_adoption(ticks, means, mins, maxs, events, output_file)


if __name__ == "__main__":
    app.run(main)
