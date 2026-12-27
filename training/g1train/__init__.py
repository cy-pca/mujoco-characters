"""Training new G1 behaviours for libcvc's C++ policy evaluator.

The robot is the one libcvc runs (cvc::physics::g1_walker on a mujoco_robot): the Menagerie's G1
with a 1.658858 kg battery in its torso (35 kg in all), position servos at the gains its policy
was trained with, the Menagerie's torque limits, a 2 ms step and a 20 ms control period. Physics
is MuJoCo 4.0.0 on the CPU, the version libcvc links; the networks train on the GPU.

See training/README.md.
"""
