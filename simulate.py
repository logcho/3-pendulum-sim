import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp
from src.coupled_pendulums import CoupledPendulums
from src.triple_pendulum import TriplePendulum

def run_numerical_simulation(system, is_coupled, y0, t_span, t_eval, method='RK45'):
    """
    Integrates the equations of motion for both linear and non-linear models.
    """
    # Integrate non-linear system
    sol_nonlin = solve_ivp(
        system.nonlinear_derivative,
        t_span,
        y0,
        t_eval=t_eval,
        method=method,
        rtol=1e-9,
        atol=1e-9
    )
    
    # Integrate linear system
    sol_lin = solve_ivp(
        system.linear_derivative,
        t_span,
        y0,
        t_eval=t_eval,
        method=method,
        rtol=1e-9,
        atol=1e-9
    )
    
    return sol_nonlin, sol_lin

def plot_simulation_results(t, sol_nonlin, sol_lin, name, save_prefix):
    """
    Plots time series of angles comparing linear and non-linear models,
    and shows total energy conservation for the non-linear model.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Title and labels
    fig.suptitle(f"{name} Simulation Analysis", fontsize=14, fontweight='bold')
    
    # Subplot 1: Angles comparison
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for i in range(3):
        axes[0].plot(t, np.degrees(sol_nonlin.y[i]), color=colors[i], label=f'theta_{i+1} (Non-linear)')
        axes[0].plot(t, np.degrees(sol_lin.y[i]), color=colors[i], linestyle='--', alpha=0.6, label=f'theta_{i+1} (Linear)')
        
    axes[0].set_ylabel("Angle (degrees)", fontsize=11)
    axes[0].grid(True, linestyle=':', alpha=0.6)
    # Deduplicate legend
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[0].legend(by_label.values(), by_label.keys(), loc='upper right', ncol=3, fontsize=9)
    axes[0].set_title("Angle Displacements (Linear vs Non-linear)", fontsize=12, fontweight='semibold')
    
    # Subplot 2: Energy Conservation
    # We'll calculate energy at each step
    energies = []
    for step in range(len(t)):
        state = sol_nonlin.y[:, step]
        energies.append(sol_nonlin.sol_energy[step])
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
    print(f"Saved simulation analysis plot to {os.path.abspath(plot_path)}")

def create_combined_animation(cp, tp, t_eval, cp_sol, tp_sol, filename, fps=30):
    """
    Creates a side-by-side animation of the Coupled Pendulums and Triple Pendulum.
    """
    print("Generating side-by-side animation...")
    
    # Downsample time steps to match desired fps if necessary
    # Let's say simulation runs for T seconds. Total frames = T * fps
    duration = t_eval[-1]
    num_frames = int(duration * fps)
    indices = np.linspace(0, len(t_eval) - 1, num_frames, dtype=int)
    
    # Set up matplotlib figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle("Three-Pendulum Simulations (Non-linear Models)", fontsize=16, fontweight='bold', y=0.96)
    
    # Left subplot: Coupled Pendulums
    ax1.set_title("Three Coupled Pendulums (Horizontal Springs)", fontsize=12, fontweight='semibold')
    D1, D2 = cp.D
    ax1.set_xlim(-0.5, D1 + D2 + 0.5)
    ax1.set_ylim(-1.3 * max(cp.l), 0.2)
    ax1.set_aspect('equal')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.plot([0, D1 + D2], [0, 0], 'k-', lw=3) # ceiling
    
    # Left elements
    cp_lines = [ax1.plot([], [], '-', color='#2c3e50', lw=2, zorder=2)[0] for _ in range(3)]
    cp_springs = [ax1.plot([], [], '--', color='#e74c3c', lw=2.5, zorder=1)[0] for _ in range(2)]
    cp_nodes = [ax1.plot([], [], 'o', color=['#1f77b4', '#ff7f0e', '#2ca02c'][i], markersize=12, zorder=3)[0] for i in range(3)]
    
    # Right subplot: Triple Pendulum
    ax2.set_title("Triple Pendulum (Chaotic Multi-link)", fontsize=12, fontweight='semibold')
    limit = np.sum(tp.l) * 1.15
    ax2.set_xlim(-limit, limit)
    ax2.set_ylim(-limit, limit * 0.2)
    ax2.set_aspect('equal')
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.plot([-0.5, 0.5], [0, 0], 'k-', lw=3) # support
    
    # Right elements
    tp_line, = ax2.plot([], [], '-', color='#2c3e50', lw=2.5, zorder=2)
    tp_nodes = [ax2.plot([], [], 'o', color=['#1f77b4', '#ff7f0e', '#2ca02c'][i], markersize=12, zorder=3)[0] for i in range(3)]
    
    # Traces for chaotic behavior (tip of triple pendulum)
    tp_trace_len = 100
    tp_trace_x = []
    tp_trace_y = []
    tp_trace, = ax2.plot([], [], '-', color='#2ca02c', lw=1.5, alpha=0.4, zorder=1)
    
    time_text1 = ax1.text(0.05, 0.93, '', transform=ax1.transAxes, fontsize=10, bbox=dict(facecolor='white', alpha=0.8))
    time_text2 = ax2.text(0.05, 0.93, '', transform=ax2.transAxes, fontsize=10, bbox=dict(facecolor='white', alpha=0.8))
    
    def init():
        for line in cp_lines:
            line.set_data([], [])
        for spring in cp_springs:
            spring.set_data([], [])
        for node in cp_nodes:
            node.set_data([], [])
        tp_line.set_data([], [])
        for node in tp_nodes:
            node.set_data([], [])
        tp_trace.set_data([], [])
        time_text1.set_text('')
        time_text2.set_text('')
        return cp_lines + cp_springs + cp_nodes + [tp_line] + tp_nodes + [tp_trace, time_text1, time_text2]
    
    def animate(frame_idx):
        idx = indices[frame_idx]
        t = t_eval[idx]
        
        # 1. Update Coupled Pendulums
        cp_theta = cp_sol.y[:3, idx]
        p_coords, m_coords = cp.get_positions(cp_theta)
        
        # Draw rods
        for i in range(3):
            cp_lines[i].set_data([p_coords[i, 0], p_coords[i, 1]], [0, m_coords[i, 1]])
            cp_nodes[i].set_data([p_coords[i, 1]], [m_coords[i, 1]])
            
        # Draw springs
        cp_springs[0].set_data([p_coords[0, 1], p_coords[1, 1]], [m_coords[0, 1], m_coords[1, 1]])
        cp_springs[1].set_data([p_coords[1, 1], p_coords[2, 1]], [m_coords[1, 1], m_coords[2, 1]])
        
        # 2. Update Triple Pendulum
        tp_theta = tp_sol.y[:3, idx]
        tx, ty = tp.get_positions(tp_theta)
        
        # Draw chain
        tp_line.set_data(tx, ty)
        for i in range(3):
            tp_nodes[i].set_data([tx[i+1]], [ty[i+1]])
            
        # Draw trace (tip of triple pendulum is the 3rd mass, index 3 in tx/ty)
        tp_trace_x.append(tx[3])
        tp_trace_y.append(ty[3])
        if len(tp_trace_x) > tp_trace_len:
            tp_trace_x.pop(0)
            tp_trace_y.pop(0)
        tp_trace.set_data(tp_trace_x, tp_trace_y)
        
        # Energy calculations for display
        cp_E = cp_sol.sol_energy[idx]
        tp_E = tp_sol.sol_energy[idx]
        
        time_text1.set_text(f"Time: {t:.2f} s\nEnergy: {cp_E:.3f} J")
        time_text2.set_text(f"Time: {t:.2f} s\nEnergy: {tp_E:.3f} J")
        
        return cp_lines + cp_springs + cp_nodes + [tp_line] + tp_nodes + [tp_trace, time_text1, time_text2]
    
    anim = animation.FuncAnimation(
        fig, animate, init_func=init, frames=num_frames, interval=1000/fps, blit=True
    )
    
    # Save the animation using Pillow writer
    try:
        anim.save(filename, writer='pillow', fps=fps)
        print(f"Saved simulation animation to {os.path.abspath(filename)}")
    except Exception as e:
        print(f"Error saving animation: {e}")
        print("Continuing without saving animation. Plots are still saved.")
    
    plt.close()

def main():
    # Simulation settings
    t_start = 0.0
    t_end = 15.0
    fps = 30
    num_steps = int((t_end - t_start) * fps * 2) # twice the steps for integrator accuracy
    t_eval = np.linspace(t_start, t_end, num_steps)
    t_span = (t_start, t_end)
    
    # ----------------------------------------------------
    # Case 1: Small Oscillations (Verify linear regime)
    # ----------------------------------------------------
    print("\n--- Running Case 1: Small Angles (Verification) ---")
    
    # Instantiate models
    cp = CoupledPendulums()
    tp = TriplePendulum()
    
    # Set identical small initial angles: 5 degrees
    theta0_small = np.radians([5.0, 3.0, -4.0])
    omega0 = [0.0, 0.0, 0.0]
    y0 = np.concatenate((theta0_small, omega0))
    
    cp_nonlin, cp_lin = run_numerical_simulation(cp, True, y0, t_span, t_eval)
    tp_nonlin, tp_lin = run_numerical_simulation(tp, False, y0, t_span, t_eval)
    
    # Append energy solutions to object for easier plotting/animating
    cp_nonlin.sol_energy = [cp.get_total_energy(cp_nonlin.y[:, i]) for i in range(len(t_eval))]
    tp_nonlin.sol_energy = [tp.get_total_energy(tp_nonlin.y[:, i]) for i in range(len(t_eval))]
    
    plot_simulation_results(t_eval, cp_nonlin, cp_lin, "Coupled Pendulums (Small Angles)", "coupled_small")
    plot_simulation_results(t_eval, tp_nonlin, tp_lin, "Triple Pendulum (Small Angles)", "triple_small")
    
    # ----------------------------------------------------
    # Case 2: Large Oscillations (Chaotic & Non-linear)
    # ----------------------------------------------------
    print("\n--- Running Case 2: Large Angles (Chaos/Non-linear) ---")
    
    # Large initial displacements (e.g. 50, -40, 60 degrees)
    theta0_large = np.radians([50.0, -45.0, 60.0])
    y0_large = np.concatenate((theta0_large, omega0))
    
    cp_nonlin_lg, cp_lin_lg = run_numerical_simulation(cp, True, y0_large, t_span, t_eval)
    tp_nonlin_lg, tp_lin_lg = run_numerical_simulation(tp, False, y0_large, t_span, t_eval)
    
    cp_nonlin_lg.sol_energy = [cp.get_total_energy(cp_nonlin_lg.y[:, i]) for i in range(len(t_eval))]
    tp_nonlin_lg.sol_energy = [tp.get_total_energy(tp_nonlin_lg.y[:, i]) for i in range(len(t_eval))]
    
    plot_simulation_results(t_eval, cp_nonlin_lg, cp_lin_lg, "Coupled Pendulums (Large Angles)", "coupled_large")
    plot_simulation_results(t_eval, tp_nonlin_lg, tp_lin_lg, "Triple Pendulum (Large Angles)", "triple_large")
    
    # Generate animation for the large angle case to show visual chaos vs coupling
    create_combined_animation(cp, tp, t_eval, cp_nonlin_lg, tp_nonlin_lg, "pendulum_simulation.gif", fps=fps)

if __name__ == "__main__":
    main()
