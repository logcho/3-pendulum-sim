import numpy as np
import scipy.linalg as la

class CoupledPendulums:
    """
    Models three pendulums coupled by two horizontal springs.
    The supports of the pendulums are separated by distances D1 and D2.
    At equilibrium (theta = 0), the springs are assumed to be horizontal and unstretched,
    meaning the rest lengths of the springs are D1 and D2 respectively.
    """
    def __init__(self, m=(1.0, 1.0, 1.0), l=(1.0, 1.0, 1.0), k=(2.0, 2.0), g=9.81, D=(1.0, 1.0)):
        """
        Parameters:
        -----------
        m : tuple of float
            Masses of the three pendulums (m1, m2, m3) in kg.
        l : tuple of float
            Lengths of the three pendulums (l1, l2, l3) in meters.
        k : tuple of float
            Spring constants (k1, k2) in N/m. k1 couples 1-2, k2 couples 2-3.
        g : float
            Acceleration due to gravity in m/s^2.
        D : tuple of float
            Horizontal distances between the support points (D1, D2) in meters.
        """
        self.m = np.array(m, dtype=float)
        self.l = np.array(l, dtype=float)
        self.k = np.array(k, dtype=float)
        self.g = g
        self.D = np.array(D, dtype=float)

    def get_linear_matrices(self):
        """
        Computes the mass matrix M and stiffness matrix K for the linearized system
        under small-angle approximations (sin(theta) ~ theta, cos(theta) ~ 1).
        
        M d^2(theta)/dt^2 + K theta = 0
        """
        m1, m2, m3 = self.m
        l1, l2, l3 = self.l
        k1, k2 = self.k
        g = self.g

        # Mass matrix M
        M = np.diag([m1 * l1**2, m2 * l2**2, m3 * l3**2])

        # Stiffness matrix K
        K = np.zeros((3, 3))
        
        # Row 1 (theta1)
        K[0, 0] = m1 * g * l1 + k1 * l1**2
        K[0, 1] = -k1 * l1 * l2
        
        # Row 2 (theta2)
        K[1, 0] = -k1 * l1 * l2
        K[1, 1] = m2 * g * l2 + (k1 + k2) * l2**2
        K[1, 2] = -k2 * l2 * l3
        
        # Row 3 (theta3)
        K[2, 1] = -k2 * l2 * l3
        K[2, 2] = m3 * g * l3 + k2 * l3**2

        return M, K

    def solve_normal_modes(self):
        """
        Solves the generalized eigenvalue problem:
            K * v = omega^2 * M * v
        
        Returns:
        --------
        eigenvalues : ndarray (3,)
            Omega^2 values sorted in ascending order.
        frequencies : ndarray (3,)
            Normal mode frequencies in Hertz (Hz), f = omega / (2 * pi).
        eigenvectors : ndarray (3, 3)
            Normalized eigenvectors as columns.
        """
        M, K = self.get_linear_matrices()
        
        # Solve generalized eigenvalue problem for symmetric matrices
        eigenvalues, eigenvectors = la.eigh(K, M)
        
        # Ensure they are sorted and positive (physically omega^2 must be positive)
        # Any slightly negative due to numerical noise are clipped to 0
        eigenvalues = np.clip(eigenvalues, 0, None)
        frequencies = np.sqrt(eigenvalues) / (2 * np.pi)
        
        # Normalize eigenvectors such that v.T @ M @ v = I
        for i in range(3):
            scale = np.sqrt(eigenvectors[:, i].T @ M @ eigenvectors[:, i])
            eigenvectors[:, i] /= scale

        return eigenvalues, frequencies, eigenvectors

    def linear_derivative(self, t, state):
        """
        Computes the state derivative for the linearized system.
        state = [theta1, theta2, theta3, omega1, omega2, omega3]
        """
        theta = state[:3]
        omega = state[3:]

        M, K = self.get_linear_matrices()
        
        # M \ddot{theta} = -K \theta  =>  \ddot{theta} = -M^-1 K \theta
        # Since M is diagonal, inverse is trivial:
        inv_M_diag = 1.0 / np.diag(M)
        d2theta = -inv_M_diag * (K @ theta)

        return np.concatenate((omega, d2theta))

    def get_positions(self, theta):
        """
        Computes the (x, y) coordinates of each pendulum mass given the angles.
        """
        t1, t2, t3 = theta
        l1, l2, l3 = self.l
        D1, D2 = self.D

        x1 = l1 * np.sin(t1)
        y1 = -l1 * np.cos(t1)

        x2 = D1 + l2 * np.sin(t2)
        y2 = -l2 * np.cos(t2)

        x3 = D1 + D2 + l3 * np.sin(t3)
        y3 = -l3 * np.cos(t3)

        return np.array([[0.0, x1], [D1, x2], [D1 + D2, x3]]), np.array([[0.0, y1], [0.0, y2], [0.0, y3]])

    def nonlinear_derivative(self, t, state):
        """
        Computes the state derivative for the exact non-linear system.
        state = [theta1, theta2, theta3, omega1, omega2, omega3]
        """
        theta = state[:3]
        omega = state[3:]

        t1, t2, t3 = theta
        m1, m2, m3 = self.m
        l1, l2, l3 = self.l
        k1, k2 = self.k
        g = self.g
        D1, D2 = self.D

        # Coordinate definitions
        # Mass 1: (x1, y1)
        # Mass 2: (D1 + x2_rel, y2)
        # Mass 3: (D1 + D2 + x3_rel, y3)
        
        # Spring 1 details
        u1 = D1 + l2 * np.sin(t2) - l1 * np.sin(t1)
        v1 = l1 * np.cos(t1) - l2 * np.cos(t2)
        r12 = np.sqrt(u1**2 + v1**2)
        
        # Spring 2 details
        u2 = D2 + l3 * np.sin(t3) - l2 * np.sin(t2)
        v2 = l2 * np.cos(t2) - l3 * np.cos(t3)
        r23 = np.sqrt(u2**2 + v2**2)

        # Derivatives of r12
        # Avoid division by zero if r12 is somehow 0 (physically impossible under normal operation)
        eps = 1e-9
        r12_safe = max(r12, eps)
        dr12_dt1 = -l1 * (u1 * np.cos(t1) + v1 * np.sin(t1)) / r12_safe
        dr12_dt2 = l2 * (u1 * np.cos(t2) + v1 * np.sin(t2)) / r12_safe

        # Derivatives of r23
        r23_safe = max(r23, eps)
        dr23_dt2 = -l2 * (u2 * np.cos(t2) + v2 * np.sin(t2)) / r23_safe
        dr23_dt3 = l3 * (u2 * np.cos(t3) + v2 * np.sin(t3)) / r23_safe

        # Potential energy gradients
        dV_dt1 = m1 * g * l1 * np.sin(t1) + k1 * (r12 - D1) * dr12_dt1
        dV_dt2 = m2 * g * l2 * np.sin(t2) + k1 * (r12 - D1) * dr12_dt2 + k2 * (r23 - D2) * dr23_dt2
        dV_dt3 = m3 * g * l3 * np.sin(t3) + k2 * (r23 - D2) * dr23_dt3

        # Accelerations: m_i * l_i^2 * \ddot{theta}_i = - dV/dtheta_i
        d2theta1 = -dV_dt1 / (m1 * l1**2)
        d2theta2 = -dV_dt2 / (m2 * l2**2)
        d2theta3 = -dV_dt3 / (m3 * l3**2)

        return np.array([omega[0], omega[1], omega[2], d2theta1, d2theta2, d2theta3])

    def get_total_energy(self, state):
        """
        Computes the total mechanical energy (T + V) of the exact non-linear system.
        """
        theta = state[:3]
        omega = state[3:]

        t1, t2, t3 = theta
        w1, w2, w3 = omega
        m1, m2, m3 = self.m
        l1, l2, l3 = self.l
        k1, k2 = self.k
        g = self.g
        D1, D2 = self.D

        # Kinetic energy
        T = 0.5 * (m1 * l1**2 * w1**2 + m2 * l2**2 * w2**2 + m3 * l3**2 * w3**2)

        # Potential energy (gravity)
        V_grav = -g * (m1 * l1 * np.cos(t1) + m2 * l2 * np.cos(t2) + m3 * l3 * np.cos(t3))

        # Potential energy (springs)
        u1 = D1 + l2 * np.sin(t2) - l1 * np.sin(t1)
        v1 = l1 * np.cos(t1) - l2 * np.cos(t2)
        r12 = np.sqrt(u1**2 + v1**2)

        u2 = D2 + l3 * np.sin(t3) - l2 * np.sin(t2)
        v2 = l2 * np.cos(t2) - l3 * np.cos(t3)
        r23 = np.sqrt(u2**2 + v2**2)

        V_spring = 0.5 * k1 * (r12 - D1)**2 + 0.5 * k2 * (r23 - D2)**2

        return T + V_grav + V_spring
