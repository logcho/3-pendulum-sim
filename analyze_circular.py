import os
import numpy as np
import matplotlib.pyplot as plt
from src.circular_coupled import CircularSprings

def print_table_header(title):
    print("\n" + "=" * 60)
    print(f" {title:^58} ")
    print("=" * 60)

def draw_circular_spring(ax, theta_start, theta_end, R, num_coils=12, amplitude=0.04, color='#e74c3c'):
    """
    Draws a spring along a circular arc by modulating the radius sinusoidally.
    """
    # Compute the angular span ensuring clockwise/correct connection order
    delta_theta = (theta_end - theta_start) % (2 * np.pi)
    # If delta_theta is very close to 0 or 2*pi, handle it
    if np.isclose(delta_theta, 0):
        delta_theta = 2.0 * np.pi

    t = np.linspace(0, 1, 300)
    # Sine wave modulation for coils, starting and ending at 0 amplitude
    envelope = np.sin(np.pi * t) # smooth fade-in/fade-out of spring coils
    r = R + amplitude * np.sin(2.0 * np.pi * num_coils * t) * envelope
    phi = theta_start + t * delta_theta
    
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    
    ax.plot(x, y, color=color, lw=1.5, zorder=1)

def plot_circular_modes(cs, frequencies, eigenvectors, amplitude=0.35):
    """
    Plots the normal mode shapes of the circular mass-spring system.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Circular Mass-Spring Normal Modes", fontsize=16, fontweight='bold', y=1.02)
    fig.text(0.5, 0.94, "Visualizing configurations at maximum amplitude (with coiled springs)", 
             ha='center', fontsize=11, style='italic')
    
    # Equilibrium angles: evenly spaced on a circle
    theta_eq = np.array([0.0, 2.0*np.pi/3.0, 4.0*np.pi/3.0])
    R = cs.R
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # Mode names
    mode_names = [
        "Mode 1: Rigid Rotation",
        "Mode 2: Degenerate Vibration A",
        "Mode 3: Degenerate Vibration B"
    ]
    
    for i in range(3):
        ax = axes[i]
        freq = frequencies[i]
        vec = eigenvectors[:, i]
        
        # Scale eigenvector for displacement
        max_abs = np.max(np.abs(vec))
        scaled_vec = amplitude * (vec / max_abs) if max_abs > 0 else vec
        
        # Current angles at maximum deflection
        theta_current = theta_eq + scaled_vec
        
        # Draw circular track
        track_theta = np.linspace(0, 2*np.pi, 200)
        ax.plot(R * np.cos(track_theta), R * np.sin(track_theta), ':', color='gray', alpha=0.5, lw=1.5)
        
        # Draw equilibrium positions
        for idx in range(3):
            ax.plot(R * np.cos(theta_eq[idx]), R * np.sin(theta_eq[idx]), 'o', color='gray', alpha=0.3, markersize=8)
            
        # Draw current springs
        draw_circular_spring(ax, theta_current[0], theta_current[1], R)
        draw_circular_spring(ax, theta_current[1], theta_current[2], R)
        draw_circular_spring(ax, theta_current[2], theta_current[0], R)
        
        # Draw current masses
        x_m, y_m = cs.get_positions(theta_current)
        for idx in range(3):
            ax.plot(x_m[idx], y_m[idx], 'o', color=colors[idx], markersize=14, zorder=3,
                    label=f'Mass {idx+1}' if i==0 else "")
            # Add small arrow indicating displacement direction
            disp = scaled_vec[idx]
            if abs(disp) > 1e-4:
                # Tangential vector direction
                tangent_x = -np.sin(theta_eq[idx])
                tangent_y = np.cos(theta_eq[idx])
                arrow_scale = 0.2 * np.sign(disp)
                ax.arrow(R * np.cos(theta_eq[idx]), R * np.sin(theta_eq[idx]), 
                         tangent_x * arrow_scale, tangent_y * arrow_scale,
                         head_width=0.04, head_length=0.04, fc='black', ec='black', zorder=2)
                
        ax.set_title(f"{mode_names[i]}\nf = {freq:.4f} Hz", fontsize=11, fontweight='semibold')
        ax.set_xlim(-1.3*R, 1.3*R)
        ax.set_ylim(-1.3*R, 1.3*R)
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.3)
        if i == 0:
            ax.legend(loc='lower left', fontsize=8)
            
    plt.tight_layout()
    output_path = "circular_modes.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved circular normal modes visualization to {os.path.abspath(output_path)}")

def main():
    # Instantiate circular spring system (identical masses and springs)
    cs = CircularSprings(m=(1.0, 1.0, 1.0), k=(3.0, 3.0, 3.0))
    
    # Solve normal modes
    eigenvalues, frequencies, eigenvectors = cs.solve_normal_modes()
    
    # Print results to terminal
    print_table_header("Circular Spring-Mass System Normal Modes")
    for i in range(3):
        freq = frequencies[i]
        omega = 2.0 * np.pi * freq
        vec = eigenvectors[:, i]
        
        # Max-normalize for display readability
        max_val = np.max(np.abs(vec))
        display_vec = vec / max_val if max_val > 0 else vec
        
        print(f"Mode {i+1}:")
        print(f"  Eigenvalue (omega^2)     : {eigenvalues[i]:.4f} rad^2/s^2")
        print(f"  Angular Frequency (omega) : {omega:.4f} rad/s")
        print(f"  Frequency (f)            : {freq:.4f} Hz")
        print(f"  Eigenvector (displacement): [{display_vec[0]:.4f}, {display_vec[1]:.4f}, {display_vec[2]:.4f}]")
        print("-" * 60)
        
    # Generate visualization plot
    plot_circular_modes(cs, frequencies, eigenvectors)

if __name__ == "__main__":
    main()
