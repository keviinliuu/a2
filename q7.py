import numpy as np
import matplotlib.pyplot as plt
import control as ct

# --- System Parameters ---
J1, J2, J3 = 0.0025, 0.0018, 0.0018
b1, b2, b3 = 0.0023, 0.0002, 0.0001
k1, k2 = 2.7, 2.6
C = 0.1

# --- 1. Full Order Plant Model Construction G(s) (Input to Theta3 Position) ---
# State vector x = [theta1, theta1_dot, theta2, theta2_dot, theta3, theta3_dot]
A = np.zeros((6, 6))
A[0, 1] = 1; A[2, 3] = 1; A[4, 5] = 1
M = np.diag([J1, J2, J3])
K_mat = np.array([
    [k1, -k1, 0],
    [-k1, k1+k2, -k2],
    [0, -k2, k2]
])
B_damp_mat = np.diag([b1, b2, b3])
Minv = np.linalg.inv(M)
A[1::2, 0::2] = -Minv @ K_mat
A[1::2, 1::2] = -Minv @ B_damp_mat
B = np.zeros((6, 1))
B[1] = C / J1
C_pos = np.array([[0, 0, 0, 0, 1, 0]])
G_s = ct.ss(A, B, C_pos, np.array([[0]]))

# --- 2. P-Lead Controllers (from Q5 Design) ---
# D1: alpha=0.2 (wc ~ 3.0 rad/s) --> Expected to be faster
K1, T1, alpha1 = 0.0484, 1.72, 0.2
D1_s = ct.tf([K1 * T1, K1], [alpha1 * T1, 1])

# D2: alpha=0.35 (wc ~ 1.5 rad/s) --> Expected to be slower
K2, T2, alpha2 = 0.017, 2.7, 0.35
D2_s = ct.tf([K2 * T2, K2], [alpha2 * T2, 1])

# --- 3. Closed-Loop Systems T(s) = D(s)G(s) / (1 + D(s)G(s)) ---
L1_s = D1_s * G_s
T1_s = ct.feedback(L1_s, 1)

L2_s = D2_s * G_s
T2_s = ct.feedback(L2_s, 1)

# --- 4. Simulation: Step Response ---
# Simulate for 10 seconds to see the full transient response
t_time = np.linspace(0, 20, 1000)

# Step response for the fast controller (T1)
t1, y1 = ct.step_response(T1_s, T=t_time)

# Step response for the slower controller (T2)
t2, y2 = ct.step_response(T2_s, T=t_time)

# --- 5. Plotting Results ---
plt.figure(figsize=(10, 6))

plt.plot(t1, y1, 'b-', linewidth=2.5, label=r'$T_1(s)$ ($\alpha=0.2$, $\omega_c \approx 1.3$ rad/s) - Faster')
plt.plot(t2, y2, 'r-', linewidth=2.5, label=r'$T_2(s)$ ($\alpha=0.35$, $\omega_c \approx 0.625$ rad/s) - Slower')

# Draw the final command (Steady State is 1)
plt.axhline(1.0, color='gray', linestyle=':', label='Target Position (1.0 rad)')

plt.title('Closed-Loop Step Response Comparison (P-Lead Controllers)')
plt.xlabel('Time (seconds)')
plt.ylabel(r'Angular Position $\Theta_3$ (rad)')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()