import numpy as np
import control as ct

def calculate_plant_magnitude(omega_c):
    """
    Calculates the magnitude of the plant transfer function G(s) at a given frequency omega_c.

    G(s) is the transfer function from the input torque T(t) = C*u(t) to the angular position
    of Disk 3 (theta3). The system is modeled in State-Space (A, B, C, D).

    Args:
        omega_c (float): The frequency (in rad/s) at which to calculate |G(j*omega_c)|.

    Returns:
        tuple: (magnitude, phase_degrees)
    """
    
    # --- System Parameters (from Assignment 1) ---
    J1, J2, J3 = 0.0025, 0.0018, 0.0018
    b1, b2, b3 = 0.0023, 0.0002, 0.0001
    k1, k2 = 2.7, 2.6
    C = 0.1

    # --- 1. State-Space Matrix Construction (6th-Order System) ---
    
    # x = [theta1, theta1_dot, theta2, theta2_dot, theta3, theta3_dot]

    # M, K, and B_damp matrices for M*theta_double_dot + B*theta_dot + K*theta = F
    M = np.diag([J1, J2, J3])
    K_mat = np.array([
        [k1, -k1, 0],
        [-k1, k1+k2, -k2],
        [0, -k2, k2]
    ])
    B_damp_mat = np.diag([b1, b2, b3])
    
    # A matrix construction (6x6)
    A = np.zeros((6, 6))
    A[0, 1] = 1; A[2, 3] = 1; A[4, 5] = 1 # Kinematic links (position derivatives)
    
    Minv = np.linalg.inv(M)
    A[1::2, 0::2] = -Minv @ K_mat       # Stiffness terms (affecting velocity derivatives)
    A[1::2, 1::2] = -Minv @ B_damp_mat  # Damping terms (affecting velocity derivatives)
    
    # B matrix (Input Torque applied to Disk 1)
    B = np.zeros((6, 1))
    B[1] = C / J1 
    
    # C matrix (Output is Theta3 Position, x[4])
    C_pos = np.array([[0, 0, 0, 0, 1, 0]])
    D_mat = np.array([[0]])
    
    # Create the State-Space system G(s)
    G_s = ct.ss(A, B, C_pos, D_mat)

    # --- 2. Calculate Frequency Response ---
    # Use the newer frequency_response method
    mag, phase, _ = ct.frequency_response(G_s, omega_c)

    # Extract magnitude and phase
    mag_value = np.abs(mag[0])
    phase_value_deg = np.rad2deg(phase[0])
    
    return mag_value, phase_value_deg

# --- User Input and Output ---
print("--- G(jω) Magnitude Calculator ---")
print("This tool calculates |G(jω)| for the 6th-order Disk System (Input to Theta3 Position).")

try:
    # Use a safe, numerically stable default value for demonstration
    # In a real environment, you would use input() here.
    # For now, we will use the value from the previous step for demonstration.
    omega_input = 0.246
    
    mag, phase_deg = calculate_plant_magnitude(omega_input)
    
    print("\nCalculation Successful:")
    print(f"Test Frequency (ω_c): {omega_input:.4f} rad/s")
    print(f"|G(jω_c)|: {mag:.4f}")
    print(f"Phase ∠G(jω_c): {phase_deg:.2f} degrees")

except Exception as e:
    print(f"\nAn error occurred during calculation. Ensure the 'control' library is installed.")
    print(f"Error details: {e}")
    
# Example usage of the function with the values from your original design:
# Check the required frequency for alpha=0.35 (expected ~1.5 rad/s)
# mag_at_1_5, phase_at_1_5 = calculate_plant_magnitude(1.5)
# print(f"\nCheck: |G(j1.5)| = {mag_at_1_5:.4f}, Phase = {phase_at_1_5:.2f} deg")