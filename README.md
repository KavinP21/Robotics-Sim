# Robotics-Sim

A rigid-body simulator for training the Unitree G1 humanoid with reinforcement learning. I built the physics step in C++ and CUDA, trained walking policies with PPO, and replayed them in MuJoCo to check how well they transferred between engines.

## How it works

The simulator uses Featherstone's articulated-body algorithm, spring-damper ground contact, joint limits, and PD position actuators. Each CUDA thread advances one robot. All physics substeps for a control interval run inside one kernel launch. The same C++ physics code also runs on the CPU for testing.

MuJoCo's compiler reads the robot's MJCF description. The project then uses its own dynamics and integration code to advance the state. There are also a double-precision NumPy reference, a batched PyTorch backend, and tests against MuJoCo.

The walking policy controls the 12 leg joints and tracks forward, sideways, and turning commands. A foot-height reward encourages the feet to clear the ground. The punching task controls 23 joints and rewards arm-driven strikes near virtual targets while maintaining balance.

## Recorded results

These runs used one NVIDIA H100 80 GB on Georgia Tech's PACE ICE cluster. The saved runtime was PyTorch 2.14.1 with CUDA 12.6 and MuJoCo 4.0.0. MJX used its JAX backend, version 0.12.0.1.

### Physics throughput

At 65,536 parallel environments, with a 20 ms control interval and float32 state, the measured rates were

| Implementation | Physics timestep | Substeps per control step | Control steps/s |
| --- | --- | --- | --- |
| Custom CUDA kernel | 1 ms | 20 | 3,857,810 |
| MJX, scene defaults | 4 ms | 5 | 86,857 |
| MJX, reduced solver iterations | 4 ms | 5 | 151,084 |

The custom kernel reached 44.4x the default MJX rate and 25.5x the reduced-iteration rate on this workload. The contact models and supported collision pairs differ. Compilation and warmup were excluded, and each entry is the median of five repeats. A control step counts once per robot, so advancing a batch of 65,536 robots once counts as 65,536 steps.

The full rollout benchmark, which adds observations, rewards, resets, and policy inference, reached 2.95M environment steps/s at the same batch size. PPO training used 16,384 environments per seed and sustained about 840K environment steps/s including policy updates. [Throughput measurements](measurements/throughput.json)

### Walking and transfer

All three walking seeds first passed the simulator's forward-gait check after 94-140 seconds of training, with a median of 100 seconds. That clock excludes the gait checks. Full training ran for 2,000 iterations, about 15.5 minutes per seed. The final policies averaged 0.46-0.50 m/s on a 0.5 m/s forward command in the custom simulator.

The default policies fell 40, 10, and 4 times during their MuJoCo evaluations. Each evaluation ran eight 28-second command sequences. Transfer was much better for some settings in the contact study. [Policy measurements](measurements/policies.json)

### Contact study

The sweep trained one policy per combination of four contact stiffnesses and three physics timesteps, using seed 0 throughout. Each configuration was evaluated on the same MuJoCo command schedule.

| Training configuration | Physics steps/s at 16,384 envs | MuJoCo tracking error | MuJoCo falls |
| --- | --- | --- | --- |
| Original defaults, 1 ms and stiffness 60,000 | 2,430,112 | 0.596 | 40 |
| Tuned setting, 2 ms and stiffness 120,000 | 4,806,762 | 0.300 | 0 |

This setting nearly doubled physics throughput and roughly halved the recorded tracking error. It also used ten physics substeps per control interval. The tracking metric adds planar velocity error and turning-rate error. The comparison is one training seed per setting. [All 12 configurations](measurements/fidelity.json)

## Run locally

Python 3.12, a C++ compiler, and `uv` are needed. The compiled extension builds on first use. CUDA execution also needs an NVIDIA GPU and a CUDA toolkit compatible with the installed PyTorch build.

```bash
uv sync --locked --extra torch --extra viz
uv run pytest -m "not gpu and not slow" -q

# Small CPU training run
uv run python -m rl.train cartpole --device cpu --iterations 100 --out runs/cartpole

# G1 training on a CUDA machine
uv run python -m rl.train g1 --device cuda --seed 0 --out runs/g1_s0
uv run python tools/gait_check.py runs/g1_s0
uv run python tools/sim2sim.py runs/g1_s0 --episodes 8 --out runs/g1_s0/sim2sim.json
uv run python tools/play.py runs/g1_s0 --video runs/g1_s0/play.mp4
```

For the physics comparison and the full contact sweep, install the MJX extra on the CUDA machine.

```bash
uv sync --locked --extra torch --extra viz --extra mjx
uv run pytest -m gpu -q
uv run python bench/throughput.py --backend cuda --batch 65536 --out runs/cuda.json
uv run python bench/mjx_baseline.py --setting native --batch 65536 --out runs/mjx.json
uv run python bench/fidelity_sweep.py --device cuda --out runs/fidelity
```

On PACE ICE, run from a checkout in scratch. The scripts put dependencies and caches in `.work/`. Adjust the GPU request and CUDA module for the cluster.

```bash
bash jobs/setup_pace.sh
sbatch jobs/gpu_check.sbatch
# After the check succeeds
sbatch jobs/train.sbatch g1 "0 1 2"
sbatch jobs/train.sbatch g1_punch "0"
sbatch jobs/fidelity.sbatch
```

## Where to read the code

- [`sim/cuda/physics.h`](sim/cuda/physics.h) implements the physics step. [`kernel.cu`](sim/cuda/kernel.cu) distributes it across environments.
- [`sim/model/mjcf.py`](sim/model/mjcf.py) loads the robot. [`sim/reference`](sim/reference) and [`tests`](tests) check the math and runtime behavior.
- [`rl/ppo.py`](rl/ppo.py) implements PPO. [`envs/g1_reward.py`](envs/g1_reward.py) defines the walking rewards.
- [`tools/sim2sim.py`](tools/sim2sim.py) runs the trained policy in MuJoCo. [`bench`](bench) contains the benchmark and sweep scripts.

## Scope and known limits

Ground collision uses spheres, with capsules approximated by their endpoints. Robot self-collisions are omitted. The 1e-9 tolerances in the reference dynamics tests apply with contact and other constraint effects disabled. Walking with contact is evaluated separately through rollouts.

The gait gate pools measurements across robots and tests forward walking. The two simulators also use different reset conditions in the transfer check. The punching score measures a strike near a point in space, and its fall counter can miss non-finite physics resets. Its saved hit rate should be read with that limitation. These experiments have only been run in simulation.

## Model attribution

The G1 model and the meshes required by `scene_mjx.xml` come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1), commit `98a70c5`. Their [BSD license](assets/unitree_g1/LICENSE) is included.
