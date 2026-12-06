# AutoBots - CARLA Autonomous Vehicle Simulator

Project goal is to have a developed simulation inside CARLA with a vehicle with fully attached LiDAR and cameras. The end product will be able to demonstrate autonomous driving under a large number of simulations.

## Team

| Name | GitHub | Email |
|------|--------|-------|
| Timothy Fan | [@timfan705](https://github.com/timfan705) | timothy.fan@sjsu.edu |
| Juan Tehuintle Temor | [@JTehuintle](https://github.com/JTehuintle) | juan.tehuintletemor@sjsu.edu |
| Arnav Kumar | [@AresIntrepid](https://github.com/AresIntrepid) | arnav.n.kumar@sjsu.edu |
| Zahid Khan | [@username](https://github.com/zkhan-32) | zahid.khan@sjsu.edu |

**Advisor:** Dr. Wencen Wu

---

## Problem Statement

Autonomous vehicle testing is expensive, time consuming, and risky, especially when testing situations involve pedestrians, cyclists, and unexpected obstacles. This project will use CARLA to develop a simulated autonomous vehicle with cameras and LiDAR that can identify different object classes and respond appropriately by stopping, braking, yielding, following, or avoiding them.

## Solution

This project simulates an autonomous vehicle which interacts with objects in its surroundings based on their nature, as opposed to simply identifying whether or not the object is present. The car makes use of a front camera and LiDAR sensors to detect objects on the road. Every object detected by the car is classified, and assigned a distance, and a decision layer decides how the car should respond according to each classification type. We test our system using different scenarios.

### Pipeline

```
simulation/   CARLA World (synchronous mode, fixed time step)
                 │
                 ├── RGB Front Camera ──► YOLO Detection (class + 2D box)
                 │                                │
                 └── LiDAR ──────────────► Point Cloud Processing (distance)
                                                  │
perception/                                       ▼
                                       Camera + LiDAR Fusion
                                   (class, distance, relative position)
                                                  │
decision/                                         ▼
                                    Class-Aware Decision Layer
                           (stop / brake / yield / follow / avoid)
                                                  │
control/                                          ▼
                             BehaviorAgent + PID Controller ──► Ego Vehicle
                                                  │
results/                                          ▼
                        Evaluation (collision + lane invasion sensors, metrics)
```

## Key Features

- **Class-aware decision making**: responds differently to pedestrians, cyclists, and vehicles instead of treating every obstacle the same
- **Camera + LiDAR sensor fusion**: YOLO provides object class, LiDAR provides distance, synchronized frame by frame
- **Scripted scenario testing**: repeatable scenarios (pedestrian crosswalk, stopped car ahead, cyclist in lane, and more)
- **Automated evaluation**: collision, lane invasion, clearance distance, and detection recall tracked per run
- **Baseline comparison**: class-aware system benchmarked against a baseline that treats all objects identically

### Initial Decision Rules

| Detected Class | Condition | Action |
|----------------|-----------|--------|
| Pedestrian | In or near path | Stop / Yield |
| Cyclist | In lane ahead | Brake, then Follow at safe distance |
| Vehicle (moving) | Ahead in lane | Follow |
| Vehicle (stopped) | Blocking lane | Brake, then Avoid if lane change is safe |
| No object | Path clear | Continue route |

*Rules are a starting point and will be tuned during testing.*

## Demo
Click to watch 

[![AutoBots demo video](https://img.youtube.com/vi/7ROOJZEkR0I/hqdefault.jpg)](https://www.youtube.com/watch?v=7ROOJZEkR0I)


## Screenshots

| Feature | Screenshot |
|---------|------------|
| Sensor view (camera + LiDAR) | ![Car view, ego camera with detections, and LiDAR top view](docs/images/sensors.jpg) |
| Pedestrian crosswalk scenario | ![Ego stopped for a pedestrian crossing](docs/images/pedestrian.jpg) |
| Stopped car ahead scenario | ![Ego changing lanes around a stopped car](docs/images/stopped-car.jpg) |
| Cyclist in lane scenario | ![Ego following a cyclist at a safe gap](docs/images/cyclist.jpg) |

Each screenshot is one frame from a live CARLA run: the car view (top left), the ego camera with detections and the planned path (bottom left), and the LiDAR top view (right).

---

## Tech Stack

| Category | Technology |
|----------|------------|
| Simulation | CARLA 0.9.16 (Python API), CARLA ScenarioRunner |
| Perception | Python 3.12, PyTorch, Ultralytics YOLO, NumPy, Open3D |
| Decision and Control | Custom rule-based module on CARLA BehaviorAgent + PID controller |
| Evaluation | CARLA collision and lane invasion sensors, pandas, Matplotlib |
| Testing | Python test scripts against a live CARLA server |
| Hardware | NVIDIA GPU with 8 GB+ VRAM |

---

## Getting Started

### Prerequisites

- [CARLA](https://github.com/carla-simulator/carla/releases) 0.9.16
- Python 3.12
- NVIDIA GPU with 8 GB+ VRAM and CUDA drivers

### Installation

```bash
# Clone the repository
git clone https://github.com/[org]/[repo].git
cd [repo]

# Create and activate a virtual environment
python3.12 -m venv venv312
source venv312/bin/activate        # macOS / Linux
venv312\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running Locally

```bash
# 1. Start the CARLA server (separate terminal, from your CARLA install folder)
./CarlaUE4.sh -quality-level=Low   # Linux
CarlaUE4.exe -quality-level=Low    # Windows

# 2. Spawn the ego vehicle
python simulation/spawn-vehicle.py
```

The CARLA server listens on `localhost:2000` by default.

### Running Tests

Start the CARLA server first, since both tests connect to it.

```bash
# Check that the client can reach the CARLA server
python tests/test_connection.py

# Check that the camera sensor attaches and captures frames
python tests/camera_test.py
```

---

## Project Structure

```
.
├── simulation/             # CARLA client setup, world config, vehicle and sensor spawning
│   └── spawn-vehicle.py    # Spawns the ego vehicle in the CARLA world
├── perception/             # YOLO camera detection, LiDAR processing, sensor fusion
├── decision/               # Class-aware rule-based decision layer
├── control/                # BehaviorAgent wrapper and PID control
├── results/                # Scenario run outputs, metrics, and plots
├── src/                    # Shared utilities
├── tests/                  # Sensor and connection tests
│   ├── test_connection.py  # Verifies client connection to the CARLA server
│   └── camera_test.py      # Verifies camera sensor attachment and capture
├── docs/                   # Reports, diagrams, screenshots
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Milestones

### CMPE 195A (Proof of Concept)
- [ ] Ego vehicle with one RGB front camera and one LiDAR in synchronous mode at 10+ FPS on team hardware
- [ ] 80%+ recall detecting pedestrians, cyclists, and cars within 30 m, measured against CARLA ground truth over 500 frames
- [ ] Three scenarios (pedestrian crosswalk, stopped car ahead, cyclist in lane) completed collision-free in 9 of 10 runs each

### CMPE 195B (Full Implementation)
- [ ] Scenario library of 15+ scenarios across 3 environmental settings, with 5+ based on published AV accident reports
- [ ] Correct action in 90%+ of scenarios with zero pedestrian collisions and 2 m+ minimum pedestrian clearance
- [ ] Full scenario suite runs with one command and outputs a per-scenario report
- [ ] Performance comparison between class-aware system and treat-all-objects-equally baseline

---

## Contributing

1. Create a feature branch (`git checkout -b feature/amazing-feature`)
2. Commit your changes (`git commit -m 'Add amazing feature'`)
3. Push to the branch (`git push origin feature/amazing-feature`)
4. Open a Pull Request

### Branch Naming
- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation updates
- `refactor/` - Code refactoring

### Commit Messages
Use clear, descriptive commit messages:
- `Add LiDAR point cloud distance estimation`
- `Fix sensor desync in synchronous mode`
- `Update README with setup instructions`

---

## Acknowledgments

- [CARLA Simulator](https://carla.org/)
- [CARLA ScenarioRunner](https://github.com/carla-simulator/scenario_runner)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Open3D](http://www.open3d.org/)
- [SJSU CMPE 195 Template](https://github.com/SJSU-CMPE-195/CMPE195_Template)
- Dr. Wencen Wu, Project Advisor

## License

This project is licensed under the terms in the [LICENSE](LICENSE) file.

---

*CMPE 195A/B - Senior Design Project | San José State University*
