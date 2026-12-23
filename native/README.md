# MotionLab native bench service

Render deployment source for the MotionLab Site. Python 3.12. Install requirements.txt, run python fetch_model.py, supply MOTIONLAB_TOKEN as a deployment secret and run python api.py. No account data is required. The Site supplies a symmetric trajectory, and the single CPU worker solves a 100 kg reference bench at 1× model strength. Outputs are estimates for model exploration only.

The build fetches the pinned [RMR solver and shoulder model](https://github.com/ComputationalBiomechanicsLab/rmr-solver-py/tree/f6460312215a22a9a6f400e8ca7a0cf826ffad9b) separately. See upstream licenses and attribution for that model. OpenSim is installed independently from PyPI.
