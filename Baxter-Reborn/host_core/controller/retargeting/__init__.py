"""
Human-to-robot retargeting package.

Modules:

    baxter_arm_model
        Baxter arm kinematic model and forward kinematics.

    human_arm_preprocessor
        Human shoulder/elbow/wrist preprocessing.

    model_calibration
        Optional model-to-measured-frame calibration.

    ocra_optimizer
        Numerical OCRA-style retargeting optimiser.

    optimization_result
        Stable optimisation result structures.

    polyline_distance
        Skeleton/polyline distance calculations.

    retargeting_cost
        Human-to-Baxter retargeting objective.

Robot-state communication is shared through:

    communication.robot_state_receiver
"""
