import numpy as np
import scipy.linalg as la

class TriplePendulum:
    """
    Models a triple pendulum (three links connected end-to-end).
    The system is highly non-linear and exhibits chaotic behavior for large angles.
    For small angles, it can be linearized to calculate its normal modes.
    """
    def __init__(self, m=(1.0, 1.0, 1.0), l=(1.0, 1.0, 1.0), g=9.81):
        """
        Parameters:
        -----------
        m : tuple of float
            Masses of the three links (m1, m2, m3) in kg.
        l : tuple of float
            Lengths of the three links (l1, l2, l3) in meters.
        g : float
            Acceleration due to gravity in m/s^2.
        """
        self.m = np.array(m, dtype=float)
        self.l = np.array(l, dtype=float)
        self.g = g

    def get_linear_matrices(self):
        """
        Computes the linearized mass matrix M and stiffness matrix K around
        the equilibrium theta = [0, 0, 0].
        
        M_lin d^2(theta)/dt^2 + K_lin theta = 0
        """
        m1, m2, m3 = self.m
        l1, l2, l3 = self.l
        g = self.g

        # Mass matrix M_lin
        M_lin = np.zeros((3, 3))
        M_lin[0, 0] = (m1 + m2 + m3) * l1**2
        M_lin[0, 1] = (m2 + m3) * l1 * l2
        M_lin[0, 2] = m3 * l1 * l3

        M_lin[1, 0] = (m2 + m3) * l1 * l2
        M_lin[1, 1] = (m2 + m3) * l2**2
        M_lin[1, 2] = m3 * l2 * l3

        M_lin[2, 0] = m3 * l1 * l3
        M_lin[2, 1] = m3 * l2 * l3
        M_lin[2, 2] = m3 * l3**2

        # Stiffness matrix K_lin
        K_lin = np.diag([
            (m1 + m2 + m3) * g * l1,
            (m2 + m3) * g * l2,
            m3 * g * l3
        ])

        return M_lin, K_lin

    def solve_normal_modes(self):
        """
        Solves the generalized eigenvalue problem:
            K_lin * v = omega^2 * M_lin * v
        
        Returns:
        --------
        eigenvalues : ndarray (3,)
            Omega^2 values sorted in ascending order.
        frequencies : ndarray (3,)
            Normal mode frequencies in Hertz (Hz), f = omega / (2 * pi).
        eigenvectors : ndarray (3, 3)
            Normalized eigenvectors as columns.
        """
        M_lin, K_lin = self.get_linear_matrices()
        
        # Solve generalized eigenvalue problem
        eigenvalues, eigenvectors = la.eigh(K_lin, M_lin)
        
        # Ensure they are sorted and positive
        eigenvalues = np.clip(eigenvalues, 0, None)
        frequencies = np.sqrt(eigenvalues) / (2 * np.pi)
        
        # Normalize eigenvectors such that v.T @ M_lin @ v = I
        for i in range(3):
            scale = np.sqrt(eigenvectors[:, i].T @ M_lin @ eigenvectors[:, i])
            eigenvectors[:, i] /= scale

        return eigenvalues, frequencies, eigenvectors

    def get_positions(self, theta):
        """
        Computes the (x, y) coordinates of each pendulum mass relative to the pivot.
        
        Returns:
        --------
        x : ndarray (4,)
            x-coordinates: pivot [0] and masses [1, 2, 3]
        y : ndarray (4,)
            y-coordinates: pivot [0] and masses [1, 2, 3]
        """
        t1, t2, t3 = theta
        l1, l2, l3 = self.l

        x = np.zeros(4)
        y = np.zeros(4)

        # Pivot point is (0, 0)
        x[0] = 0.0
        y[0] = 0.0

        x[1] = l1 * np.sin(t1)
        y[1] = -l1 * np.cos(t1)

        x[2] = x[1] + l2 * np.sin(t2)
        y[2] = y[1] - l2 * np.cos(t2)

        x[3] = x[2] + l3 * np.sin(t3)
        y[3] = y[2] - l3 * np.cos(t3)

        return x, y

    def linear_derivative(self, t, state):
        """
        Computes the state derivative for the linearized system.
        state = [theta1, theta2, theta3, omega1, omega2, omega3]
        """
        theta = state[:3]
        omega = state[3:]

        M_lin, K_lin = self.get_linear_matrices()
        
        # M_lin \ddot{theta} = -K_lin \theta  =>  \ddot{theta} = -M_lin^-1 K_lin \theta
        d2theta = -la.solve(M_lin, K_lin @ theta)

        return np.concatenate((omega, d2theta))

    def get_equations_of_motion(self, theta, omega):
        """
        Calculates the Mass matrix A(theta) and force vector b(theta, omega)
        for the full non-linear triple pendulum equations of motion:
            A(theta) * d2theta = b(theta, omega)
        """
        t1, t2, t3 = theta
        w1, w2, w3 = omega
        m1, m2, m3 = self.m
        l1, l2, l3 = self.l
        g = self.g

        # Mass matrix A(theta)
        A = np.zeros((3, 3))
        
        A[0, 0] = (m1 + m2 + m3) * l1**2
        A[0, 1] = (m2 + m3) * l1 * l2 * np.cos(t1 - t2)
        A[0, 2] = m3 * l1 * l3 * np.cos(t1 - t3)

        A[1, 0] = (m2 + m3) * l1 * l2 * np.cos(t1 - t2)
        A[1, 1] = (m2 + m3) * l2**2
        A[1, 2] = m3 * l2 * l3 * np.cos(t2 - t3)

        A[2, 0] = m3 * l1 * l3 * np.cos(t1 - t3)
        A[2, 1] = m3 * l2 * l3 * np.cos(t2 - t3)
        A[2, 2] = m3 * l3**2

        # Right-hand side force vector b(theta, omega)
        b = np.zeros(3)
        
        b[0] = ( -(m2 + m3) * l1 * l2 * w2**2 * np.sin(t1 - t2)
                 - m3 * l1 * l3 * w3**2 * np.sin(t1 - t3)
                 - g * (m1 + m2 + m3) * l1 * np.sin(t1) )

        b[1] = ( (m2 + m3) * l1 * l2 * w1**2 * np.sin(t1 - t2)
                 - m3 * l2 * l3 * w3**2 * np.sin(t2 - t3)
                 - g * (m2 + m3) * l2 * np.sin(t2) )

        b[2] = ( m3 * l1 * l3 * w1**2 * np.sin(t1 - t3)
                 + m3 * l2 * l3 * w2**2 * np.sin(t2 - t3)
                 - g * m3 * l3 * np.sin(t3) )

        return A, b

    def nonlinear_derivative(self, t, state):
        """
        Computes the state derivative for the exact non-linear system.
        state = [theta1, theta2, theta3, omega1, omega2, omega3]
        """
        theta = state[:3]
        omega = state[3:]

        A, b = self.get_equations_of_motion(theta, omega)
        
        # Solve A * d2theta = b for the angular accelerations
        d2theta = la.solve(A, b)

        return np.concatenate((omega, d2theta))

    def get_total_energy(self, state):
        """
        Computes the total mechanical energy (T + V) of the triple pendulum.
        """
        theta = state[:3]
        omega = state[3:]

        t1, t2, t3 = theta
        w1, w2, w3 = omega
        m1, m2, m3 = self.m
        l1, l2, l3 = self.l
        g = self.g

        # Velocities computed relative to pivot
        vx1 = l1 * w1 * np.cos(t1)
        vy1 = l1 * w1 * np.sin(t1)

        vx2 = vx1 + l2 * w2 * np.cos(t2)
        vy2 = vy1 + l2 * w2 * np.sin(t2)

        vx3 = vx2 + l3 * w3 * np.cos(t3)
        vy3 = vy2 + l3 * w3 * np.sin(t3)

        # Kinetic energy
        T = 0.5 * (m1 * (vx1**2 + vy1**2) +
                   m2 * (vx2**2 + vy2**2) +
                   m3 * (vx3**2 + vy3**2))

        # Potential energy
        y1 = -l1 * np.cos(t1)
        y2 = y1 - l2 * np.cos(t2)
        y3 = y2 - l3 * np.cos(t3)
        V = g * (m1 * y1 + m2 * y2 + m3 * y3)

        return T + V
