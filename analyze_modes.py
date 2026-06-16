import os
import numpy as np
import matplotlib.pyplot as plt
from src.coupled_pendulums import CoupledPendulums
from src.triple_pendulum import TriplePendulum

def print_table_header(title):
    print("\n" + "=" * 60)
    print(f" {title:^58} ")
    print("=" * 60)

def print_modes_summary(name, frequencies, eigenvectors):
    print_table_header(f"{name} Normal Modes")
    for i in range(3):
        freq = frequencies[i]
        omega = 2 * np.pi * freq
        period = 1.0 / freq if freq > 0 else float('inf')
        vec = eigenvectors[:, i]
        # Normalize eigenvector so the largest absolute value is 1.0 for easier physical reading
        display_vec = vec / np.max(np.abs(vec))
        
        print(f"Mode {i+1}:")
        print(f"  Angular Frequency (omega) : {omega:.4f} rad/s")
        print(f"  Frequency (f)            : {freq:.4f} Hz")
        print(f"  Period (T)               : {period:.4f} s")
        print(f"  Eigenvector (theta1-3)   : [{display_vec[0]:.4f}, {display_vec[1]:.4f}, {display_vec[2]:.4f}]")
        print("-" * 60)

def plot_coupled_modes(cp, frequencies, eigenvectors, axes, amplitude=0.25):
    """
    Plots the physical configurations of the 3 coupled pendulums for each mode.
    """
    D1, D2 = cp.D
    for i in range(3):
        ax = axes[i]
        freq = frequencies[i]
        vec = eigenvectors[:, i]
        # Scale eigenvector for visualization
        scaled_vec = amplitude * (vec / np.max(np.abs(vec)))
        
        # Get coordinates at maximum deflection (theta = scaled_vec)
        p_coords, m_coords = cp.get_positions(scaled_vec)
        
        # Plot support line
        ax.plot([0, D1 + D2], [0, 0], 'k-', lw=3, label='Ceiling' if i==0 else "")
        
        # Plot equilibrium (hanging straight down) in light dashed gray
        eq_p, eq_m = cp.get_positions([0, 0, 0])
        for idx in range(3):
            ax.plot([eq_p[idx, 0], eq_p[idx, 1]], [0, eq_m[idx, 1]], ':', color='gray', alpha=0.5)
            ax.plot(eq_p[idx, 1], eq_m[idx, 1], 'o', color='gray', alpha=0.3, markersize=8)
            
        # Plot actual mode positions
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        # Draw pendulums
        for idx in range(3):
            ax.plot([p_coords[idx, 0], p_coords[idx, 1]], [0, m_coords[idx, 1]], 
                    '-', color='#2c3e50', lw=2, zorder=2)
            ax.plot(p_coords[idx, 1], m_coords[idx, 1], 
                    'o', color=colors[idx], markersize=12, zorder=3,
                    label=f'Mass {idx+1}' if i==0 else "")
            
        # Draw springs
        # Spring 1 connecting Mass 1 and Mass 2
        ax.plot([p_coords[0, 1], p_coords[1, 1]], [m_coords[0, 1], m_coords[1, 1]], 
                '--', color='#e74c3c', lw=2.5, zorder=1, label='Springs' if i==0 else "")
        # Spring 2 connecting Mass 2 and Mass 3
        ax.plot([p_coords[1, 1], p_coords[2, 1]], [m_coords[1, 1], m_coords[2, 1]], 
                '--', color='#e74c3c', lw=2.5, zorder=1)
        
        ax.set_title(f"Mode {i+1}: f = {freq:.3f} Hz", fontsize=11, fontweight='semibold')
        ax.set_xlim(-0.5, D1 + D2 + 0.5)
        ax.set_ylim(-1.3 * max(cp.l), 0.2)
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.5)
        if i == 0:
            ax.legend(loc='lower left', fontsize=8)

def plot_triple_modes(tp, frequencies, eigenvectors, axes, amplitude=0.25):
    """
    Plots the physical configuration of the triple pendulum for each mode.
    """
    for i in range(3):
        ax = axes[i]
        freq = frequencies[i]
        vec = eigenvectors[:, i]
        scaled_vec = amplitude * (vec / np.max(np.abs(vec)))
        
        # Get coordinates for this configuration
        x, y = tp.get_positions(scaled_vec)
        
        # Plot support line
        ax.plot([-0.5, 0.5], [0, 0], 'k-', lw=3)
        
        # Plot equilibrium (hanging straight down) in light dashed gray
        ax.plot([0, 0, 0, 0], [0, -tp.l[0], -tp.l[0]-tp.l[1], -np.sum(tp.l)], ':', color='gray', alpha=0.5)
        for idx in range(1, 4):
            ax.plot(0, -np.sum(tp.l[:idx]), 'o', color='gray', alpha=0.3, markersize=8)

        # Plot actual mode positions
        ax.plot(x, y, '-', color='#2c3e50', lw=2.5, zorder=2)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        # Plot mass points
        for idx in range(1, 4):
            ax.plot(x[idx], y[idx], 'o', color=colors[idx-1], markersize=12, zorder=3,
                    label=f'Mass {idx}' if i==0 else "")
            
        ax.set_title(f"Mode {i+1}: f = {freq:.3f} Hz", fontsize=11, fontweight='semibold')
        limit = np.sum(tp.l) * 1.1
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit * 0.1)
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.5)
        if i == 0:
            ax.legend(loc='lower left', fontsize=8)

def main():
    # 1. Define physical systems
    # Coupled pendulums
    m_coupled = (1.0, 1.0, 1.0)
    l_coupled = (1.0, 1.0, 1.0)
    k_coupled = (2.0, 2.0)
    D_coupled = (1.0, 1.0)
    cp = CoupledPendulums(m=m_coupled, l=l_coupled, k=k_coupled, D=D_coupled)
    
    # Triple pendulum
    m_triple = (1.0, 1.0, 1.0)
    l_triple = (1.0, 1.0, 1.0)
    tp = TriplePendulum(m=m_triple, l=l_triple)

    # 2. Solve normal modes
    cp_eigenvalues, cp_frequencies, cp_eigenvectors = cp.solve_normal_modes()
    tp_eigenvalues, tp_frequencies, tp_eigenvectors = tp.solve_normal_modes()

    # 3. Print summaries to terminal
    print_modes_summary("Coupled Pendulums", cp_frequencies, cp_eigenvectors)
    print_modes_summary("Triple Pendulum (Linearized)", tp_frequencies, tp_eigenvectors)

    # 4. Generate beautiful normal modes plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Top Row: Coupled Pendulums
    fig.suptitle("Normal Modes Analysis", fontsize=16, fontweight='bold', y=0.98)
    fig.text(0.5, 0.93, "Visualizing configurations at maximum amplitude (linearized approximations)", 
             ha='center', fontsize=12, style='italic')
    
    plot_coupled_modes(cp, cp_frequencies, cp_eigenvectors, axes[0])
    axes[0, 0].set_ylabel("Coupled Pendulums\n(y-coord)", fontsize=12, fontweight='bold')
    
    # Bottom Row: Triple Pendulums
    plot_triple_modes(tp, tp_frequencies, tp_eigenvectors, axes[1])
    axes[1, 0].set_ylabel("Triple Pendulum\n(y-coord)", fontsize=12, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    
    # Save the output image
    output_path = "normal_modes.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved normal modes visualization to {os.path.abspath(output_path)}")

if __name__ == "__main__":
    main()
