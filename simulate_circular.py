import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp
from src.circular_coupled import CircularSprings
from analyze_circular import draw_circular_spring

def run_simulation(cs, y0, t_span, t_eval, method='RK45'):
    """
    Integrates the equations of motion for both linear and non-linear circular systems.
    """
    # Non-linear integration
    sol_nonlin = solve_ivp(
        cs.nonlinear_derivative,
        t_span,
        y0,
        t_eval=t_eval,
        method=method,
        rtol=1e-9,
        atol=1e-9
    )
    
    # Linearized integration (state is displacement from equilibrium)
    # The initial condition for linear model is displacements from equilibrium:
    theta_eq = np.array([0.0, 2.0*np.pi/3.0, 4.0*np.pi/3.0])
    q0_theta = y0[:3] - theta_eq
    q0_omega = y0[3:]
    q0 = np.concatenate((q0_theta, q0_omega))
    
    sol_lin = solve_ivp(
        cs.linear_derivative,
        t_span,
        q0,
        t_eval=t_eval,
        method=method,
        rtol=1e-9,
        atol=1e-9
    )
    
    # Reconstruct absolute angles for the linear solution for plotting
    sol_lin.y_absolute = np.zeros_like(sol_lin.y)
    for i in range(3):
        sol_lin.y_absolute[i, :] = sol_lin.y[i, :] + theta_eq[i]
    sol_lin.y_absolute[3:, :] = sol_lin.y[3:, :]
    
    return sol_nonlin, sol_lin

def plot_circular_results(t, sol_nonlin, sol_lin, cs, save_prefix):
    """
    Plots angular positions over time and energy conservation.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Circular Spring-Mass Simulation Analysis", fontsize=14, fontweight='bold')
    
    # Subplot 1: Angles
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for i in range(3):
        # Unwrap angles so they don't jump on plots
        unwrapped_nonlin = np.unwrap(sol_nonlin.y[i])
        unwrapped_lin = np.unwrap(sol_lin.y_absolute[i])
        
        axes[0].plot(t, np.degrees(unwrapped_nonlin), color=colors[i], label=f'Mass {i+1} (Non-linear)')
        axes[0].plot(t, np.degrees(unwrapped_lin), color=colors[i], linestyle='--', alpha=0.6, label=f'Mass {i+1} (Linear)')
        
    axes[0].set_ylabel("Angle (degrees)", fontsize=11)
    axes[0].grid(True, linestyle=':', alpha=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[0].legend(by_label.values(), by_label.keys(), loc='upper right', ncol=3, fontsize=9)
    axes[0].set_title("Absolute Angles (Non-linear vs Linear)", fontsize=12, fontweight='semibold')
    
    # Subplot 2: Energy Conservation
    energies = [cs.get_total_energy(sol_nonlin.y[:, step]) for step in range(len(t))]
    energies = np.array(energies)
    initial_energy = energies[0]
    relative_energy_error = (energies - initial_energy) / max(abs(initial_energy), 1e-6)
    
    axes[1].plot(t, relative_energy_error, color='#e74c3c', lw=2)
    axes[1].set_xlabel("Time (s)", fontsize=11)
    axes[1].set_ylabel("Relative Energy Error", fontsize=11)
    axes[1].grid(True, linestyle=':', alpha=0.6)
    axes[1].set_title(f"Non-linear System Energy Conservation (Initial: {initial_energy:.4f} J)", fontsize=12, fontweight='semibold')
    
    plt.tight_layout()
    plot_path = f"{save_prefix}_analysis.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved circular simulation analysis to {os.path.abspath(plot_path)}")

def animate_circular_system(cs, t_eval, sol_nonlin, filename, fps=30):
    """
    Renders an animated GIF of the 3 masses sliding on the circular track.
    """
    print("Generating circular system animation...")
    
    duration = t_eval[-1]
    num_frames = int(duration * fps)
    indices = np.linspace(0, len(t_eval) - 1, num_frames, dtype=int)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title("Circular Spring-Mass Simulation (Non-linear)", fontsize=14, fontweight='bold')
    
    R = cs.R
    ax.set_xlim(-1.4 * R, 1.4 * R)
    ax.set_ylim(-1.4 * R, 1.4 * R)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.3)
    
    # Draw track
    track_theta = np.linspace(0, 2*np.pi, 200)
    ax.plot(R * np.cos(track_theta), R * np.sin(track_theta), '-', color='#bdc3c7', lw=3, zorder=1)
    
    # Animated elements
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    nodes = [ax.plot([], [], 'o', color=colors[i], markersize=14, zorder=3)[0] for i in range(3)]
    
    time_text = ax.text(0.05, 0.95, '', transform=ax.transAxes, fontsize=11, 
                        bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # We will redraw springs on each frame, so we don't return lines for them,
    # instead we draw them in the animate function and clear them at each step.
    # To do this safely with blitting off:
    
    # We will store springs as a list of plot objects that we clear
    spring_artists = []
    
    def init():
        for node in nodes:
            node.set_data([], [])
        time_text.set_text('')
        return nodes + [time_text]
        
    def animate(frame_idx):
        idx = indices[frame_idx]
        t = t_eval[idx]
        theta = sol_nonlin.y[:3, idx]
        
        # Remove previous springs
        nonlocal spring_artists
        for artist in spring_artists:
            artist.remove()
        spring_artists.clear()
        
        # Draw current springs
        # We temporarily intercept the plots drawn by draw_circular_spring
        # to clear them in the next frame.
        def custom_draw_spring(t_start, t_end):
            # Same logic as draw_circular_spring but returning the line artist
            delta_theta = (t_end - t_start) % (2 * np.pi)
            if np.isclose(delta_theta, 0):
                delta_theta = 2.0 * np.pi
            pts = np.linspace(0, 1, 150)
            envelope = np.sin(np.pi * pts)
            r = R + 0.04 * np.sin(2.0 * np.pi * 12 * pts) * envelope
            phi = t_start + pts * delta_theta
            x = r * np.cos(phi)
            y = r * np.sin(phi)
            line, = ax.plot(x, y, color='#e74c3c', lw=1.5, zorder=1)
            spring_artists.append(line)

        custom_draw_spring(theta[0], theta[1])
        custom_draw_spring(theta[1], theta[2])
        custom_draw_spring(theta[2], theta[0])
        
        # Update node positions
        x_m, y_m = cs.get_positions(theta)
        for i in range(3):
            nodes[i].set_data([x_m[i]], [y_m[i]])
            
        # Update time and energy text
        E = cs.get_total_energy(sol_nonlin.y[:, idx])
        time_text.set_text(f"Time: {t:.2f} s\nEnergy: {E:.4f} J")
        
        return nodes + [time_text] + spring_artists

    # Save animation using Pillow (blitting=False because we dynamically create spring lines)
    anim = animation.FuncAnimation(
        fig, animate, init_func=init, frames=num_frames, interval=1000/fps, blit=False
    )
    
    try:
        anim.save(filename, writer='pillow', fps=fps)
        print(f"Saved circular simulation animation to {os.path.abspath(filename)}")
    except Exception as e:
        print(f"Error saving circular animation: {e}")
        
    plt.close()

def main():
    cs = CircularSprings(m=(1.0, 1.0, 1.0), k=(3.0, 3.0, 3.0))
    
    # Simulation settings
    t_start = 0.0
    t_end = 15.0
    fps = 30
    num_steps = int((t_end - t_start) * fps * 2)
    t_eval = np.linspace(t_start, t_end, num_steps)
    t_span = (t_start, t_end)
    
    # ----------------------------------------------------
    # Scenario: Vibrational Mode + Translation (Rigid motion)
    # Let's excite a combination of modes:
    # Displacement contains a translation and a breathing-like expansion.
    # ----------------------------------------------------
    # Equilibrium angles are: [0, 2*pi/3, 4*pi/3] ~ [0, 2.094, 4.188]
    theta_eq = np.array([0.0, 2.0*np.pi/3.0, 4.0*np.pi/3.0])
    
    # Displace mass 1 by +15 deg, mass 2 by -10 deg, mass 3 by +10 deg
    displacements = np.radians([15.0, -10.0, 10.0])
    theta0 = theta_eq + displacements
    
    # Give it an initial overall rotation (translation speed of 0.2 rad/s)
    omega0 = [0.2, 0.2, 0.2]
    # Let's add some relative velocity too
    omega0[0] += 0.1
    omega0[1] -= 0.1
    
    y0 = np.concatenate((theta0, omega0))
    
    print("\n--- Running Circular Spring-Mass Simulation ---")
    sol_nonlin, sol_lin = run_simulation(cs, y0, t_span, t_eval)
    
    plot_circular_results(t_eval, sol_nonlin, sol_lin, cs, "circular")
    animate_circular_system(cs, t_eval, sol_nonlin, "circular_simulation.gif", fps=fps)

if __name__ == "__main__":
    main()
