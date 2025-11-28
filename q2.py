import numpy as np
import matplotlib.pyplot as plt
import control as ct

# --- 1. System Parameters (from Assignment 1 Submission) ---
J1, J2, J3 = 0.0025, 0.0018, 0.0018
b1, b2, b3 = 0.0023, 0.0002, 0.0001
k1, k2 = 2.7, 2.6
C = 0.1

# Calculate Totals for Reduced Model
J_tot = J1 + J2 + J3
b_tot = b1 + b2 + b3

# --- 2. Full Order Model Construction (State Space) ---
# State vector x = [theta1, theta1_dot, theta2, theta2_dot, theta3, theta3_dot]
# We want the output y to be theta3_dot (Index 5 in 0-based indexing)

# Mass, Stiffness, and Damping Matrices
M = np.diag([J1, J2, J3])
K = np.array([
    [k1, -k1, 0],
    [-k1, k1+k2, -k2],
    [0, -k2, k2]
])
B_damp = np.diag([b1, b2, b3])

# A matrix construction (x_dot = Ax + Bu)
A = np.zeros((6, 6))
# Kinematic relationships (d(theta)/dt = omega)
A[0, 1] = 1
A[2, 3] = 1
A[4, 5] = 1 

# Dynamic relationships (d(omega)/dt = M_inv * (Forces))
Minv = np.linalg.inv(M)
A[1::2, 0::2] = -Minv @ K       # Stiffness terms
A[1::2, 1::2] = -Minv @ B_damp  # Damping terms

# B matrix (Torque applied to Disk 1)
B = np.zeros((6, 1))
B[1] = C / J1

# C matrix for Question 2: Output is Angular Velocity of Disk 3
# State x5 is theta3_dot
C_vel = np.array([[0, 0, 0, 0, 0, 1]]) 
D_mat = np.array([[0]])

# Create Full System: Input U -> Output Velocity (Disk 3)
sys_full_vel = ct.ss(A, B, C_vel, D_mat)

# --- 3. Reduced Order Model Gr1(s) ---
# Gr1 is a simple first order system: J_tot * w_dot + b_tot * w = C * u
# Transfer function: C / (J_tot*s + b_tot)
Gr1 = ct.tf([C], [J_tot, b_tot])

# --- 4. Simulation: Step Response ---
# Simulate for 15 seconds to see the steady state
t_time = np.linspace(0, 15, 1000)

# Step response for Full Model
t1, y_full_vel = ct.step_response(sys_full_vel, T=t_time)

# Step response for Reduced Model
t2, y_red_vel = ct.step_response(Gr1, T=t_time)

# --- 5. Plotting Results ---
plt.figure(figsize=(10, 6))
plt.plot(t1, y_full_vel, 'b-', linewidth=1.5, label='Full Model (Disk 3 Velocity)')
plt.plot(t2, y_red_vel, 'r--', linewidth=2.0, label='Reduced Model Gr1(s)')

plt.title('Step Response (Input to Angular Velocity)')
plt.xlabel('Time (seconds)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)
plt.tight_layout()

# Print Steady State Calculation for verification
ss_gain = C / b_tot
print(f"Theoretical Steady State Velocity: {ss_gain:.4f} rad/s")
print(f"Reduced Model Pole location: {-b_tot/J_tot:.4f} rad/s")

plt.show()