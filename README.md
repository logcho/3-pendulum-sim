# Three-Pendulum Dynamics Modeling & Simulation in Python

This project provides a comprehensive Python-based framework for modeling, simulating, and analyzing two different types of three-pendulum systems using linear algebra, normal mode analysis, and numerical integration:

1. **Three Coupled Pendulums**: Three independent pendulums connected by two horizontal springs. This system exhibits linear behavior under small-angle approximations, making it a classic example of generalized eigenvalue problems and normal modes.
2. **Triple Pendulum**: Three links joined end-to-end. This is a highly non-linear, multi-body system that exhibits chaotic motion at large angles, demonstrating Lagrangian dynamics and numerical integration with state-dependent matrix inversion.

---

## Physical and Mathematical Formulation

### 1. Three Coupled Pendulums
For three pendulums (masses $m_i$, lengths $l_i$) separated by horizontal distances $D_1, D_2$, and coupled by springs (constants $k_1, k_2$), the linearized equations of motion for small angles $\vec{\theta} = [\theta_1, \theta_2, \theta_3]^T$ can be written in matrix form:

$$M \ddot{\vec{\theta}} + K \vec{\theta} = 0$$

Where:
*   **Mass Matrix** $M$:
    $$M = \begin{pmatrix} m_1 l_1^2 & 0 & 0 \\ 0 & m_2 l_2^2 & 0 \\ 0 & 0 & m_3 l_3^2 \end{pmatrix}$$
*   **Stiffness Matrix** $K$:
    $$K = \begin{pmatrix} m_1 g l_1 + k_1 l_1^2 & -k_1 l_1 l_2 & 0 \\ -k_1 l_1 l_2 & m_2 g l_2 + (k_1 + k_2) l_2^2 & -k_2 l_2 l_3 \\ 0 & -k_2 l_2 l_3 & m_3 g l_3 + k_2 l_3^2 \end{pmatrix}$$

By assuming harmonic solutions $\vec{\theta}(t) = \vec{v} \cos(\omega t + \phi)$, we obtain the generalized eigenvalue problem:

$$K \vec{v} = \omega^2 M \vec{v}$$

The eigenvalues $\omega^2$ give the natural frequencies of the system, and the eigenvectors $\vec{v}$ represent the normal modes.

### 2. Triple Pendulum
For a triple pendulum (three links connected end-to-end), the equations of motion are derived using Lagrangian mechanics:

$$L = T - V$$

Because the coordinate transformations are non-linear, the kinetic energy contains velocity-coupling terms. The resulting Euler-Lagrange equations can be structured in matrix form:

$$A(\vec{\theta}) \ddot{\vec{\theta}} = \vec{b}(\vec{\theta}, \dot{\vec{\theta}})$$

Where $A(\vec{\theta})$ is the state-dependent symmetric positive-definite $3 \times 3$ mass matrix, and $\vec{b}(\vec{\theta}, \dot{\vec{\theta}})$ contains the gravitational forces, Coriolis forces, and centrifugal forces.
To solve for accelerations at each time step during integration, we perform a matrix inversion:

$$\ddot{\vec{\theta}} = A(\vec{\theta})^{-1} \vec{b}(\vec{\theta}, \dot{\vec{\theta}})$$

Linearizing this system around $\vec{\theta} = \vec{0}$ yields:

$$M_{lin} \ddot{\vec{\theta}} + K_{lin} \vec{\theta} = 0$$

Where:
$$M_{lin} = \begin{pmatrix}
(m_1 + m_2 + m_3) l_1^2 & (m_2 + m_3) l_1 l_2 & m_3 l_1 l_3 \\
(m_2 + m_3) l_1 l_2 & (m_2 + m_3) l_2^2 & m_3 l_2 l_3 \\
m_3 l_1 l_3 & m_3 l_2 l_3 & m_3 l_3^2
\end{pmatrix}$$
$$K_{lin} = \text{diag}\left((m_1+m_2+m_3)gl_1, \ (m_2+m_3)gl_2, \ m_3gl_3\right)$$

### 3. Circular Ring Mass-Spring System
For three masses $m_i$ sliding on a circle of radius $R$ and connected by springs $k_{ij}$ with rest angles $\alpha_{ij}$ in a loop, the linearized equations of motion for displacements $q_i = R\delta\theta_i$ along the arc are:

$$M \ddot{\vec{q}} + K \vec{q} = 0$$

Where:
*   **Mass Matrix** $M = \text{diag}(m_1, m_2, m_3)$
*   **Stiffness Matrix** $K$:
    $$K = \begin{pmatrix} k_{12} + k_{31} & -k_{12} & -k_{31} \\ -k_{12} & k_{12} + k_{23} & -k_{23} \\ -k_{31} & -k_{23} & k_{23} + k_{31} \end{pmatrix}$$

This stiffness matrix has a zero row-sum, meaning the first normal mode is a rigid rotation mode ($\omega^2 = 0$ with eigenvector $[1, 1, 1]^T$). For identical masses and springs, the other two modes are degenerate with frequency $\omega = \sqrt{3k/m}$.

---

## Project Structure

*   `src/coupled_pendulums.py`: Physical class containing linear/non-linear derivatives and normal mode solvers for coupled pendulums.
*   `src/triple_pendulum.py`: Physical class containing linear/non-linear derivatives and normal mode solvers for the triple pendulum.
*   `src/circular_coupled.py`: Physical class containing linear/non-linear derivatives and normal mode solvers for the circular ring mass-spring system.
*   `analyze_modes.py`: Analytical script that solves the eigenvalue problem, prints frequencies/eigenvectors, and saves mode configurations for pendulums.
*   `analyze_circular.py`: Analytical script that solves normal modes and plots configurations for the circular mass-spring system.
*   `simulate.py`: Numerical simulation script that integrates the equations of motion (using SciPy's `solve_ivp`), plots time-series comparisons, and renders a side-by-side animated GIF for pendulums.
*   `simulate_circular.py`: Numerical simulation script and track animator for the circular mass-spring system.
*   `tests/test_simulation.py`: Unit test suite verifying model equations, eigenvalue solver correctness, and energy conservation for pendulums.
*   `tests/test_circular.py`: Unit test suite verifying matrix properties, degenerate modes, and constant velocity rotation for the circular track system.
*   `requirements.txt`: Environment dependencies list.

---

## Setup & Installation

Ensure you have Python 3 installed. Install the dependencies using:

```bash
pip install -r requirements.txt
```

---

## Running the Application

### 1. Normal Mode Analysis
To compute the normal frequencies and print the eigenvectors for the pendulum systems:
```bash
python analyze_modes.py
```
This saves a visualization named `normal_modes.png` showing the physical configuration of the pendulums in each mode.

To analyze the circular mass-spring system:
```bash
python analyze_circular.py
```
This prints the normal frequencies (including the $\omega=0$ rigid translation mode) and saves `circular_modes.png` showing the masses and coiled springs.

### 2. Numerical Simulations and Animations
To run the pendulum simulations:
```bash
python simulate.py
```
This script saves the linear/non-linear comparison analysis plots (`coupled_small_analysis.png`, `coupled_large_analysis.png`, `triple_small_analysis.png`, `triple_large_analysis.png`) and renders a side-by-side animation: `pendulum_simulation.gif`.

To run the circular mass-spring simulation:
```bash
python simulate_circular.py
```
This simulates a combination of translation and oscillation, saves `circular_analysis.png`, and renders an animated GIF: `circular_simulation.gif` of the masses sliding on the circular track.

### 3. Run Unit Tests
To run individual test files:
```bash
python -m unittest tests/test_simulation.py
python -m unittest tests/test_circular.py
```

To run all tests in the project:
```bash
python -m unittest discover tests
```
