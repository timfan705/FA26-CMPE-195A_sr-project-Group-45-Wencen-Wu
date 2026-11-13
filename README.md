# AutoBots - CARLA Autonomous Vehicle Simulator

Project goal is to have a developed simulation inside CARLA with a vehicle with fully attached LiDAR and cameras. The end product will be able to demonstrate autonomous driving under a large number of simulations. 

## Team

| Name | GitHub | Email |
|------|--------|-------|
| Timothy Fan | [@timfan705](https://github.com/timfan705) | timothy.fan@sjsu.edu |
| Name 2 | [@username](https://github.com/username) | name@sjsu.edu |
| Name 3 | [@username](https://github.com/username) | name@sjsu.edu |
| Name 4 | [@username](https://github.com/username) | name@sjsu.edu |

**Advisor:** [Wencen Wu]

---

## Problem Statement

Autonomous vehicle testing is expensive, time consuming, and risky, especially when testing situations involve pedestrians, cyclists, and unexpected obstacles. This project will use CARLA to develop a simulated autonomous vehicle with cameras and LiDAR that can identify different object classes and respond appropriately by stopping, braking, yielding, following, or avoiding them

## Solution

This project simulates an autonomous vehicle which interacts with objects in its surroundings based on their nature, as opposed to simply identifying whether or not the object is present. The car makes use of a front camera and LiDAR sensors to detect objects on the road. Every object detected by the car is classified, and assigned a distance, and a decision layer decides how the car should respond according to each classification type. We test our system using different scenarios.

### Key Features

- Feature 1
- Feature 2
- Feature 3

---

## Demo

[Link to demo video or GIF]

**Live Demo:** [URL if deployed]

---

## Screenshots

| Feature | Screenshot |
|---------|------------|
| [Feature 1] | ![Screenshot](docs/screenshots/feature1.png) |
| [Feature 2] | ![Screenshot](docs/screenshots/feature2.png) |

---

## Tech Stack

| Category | Technology |
|----------|------------|
| Frontend | |
| Backend | |
| Database | |
| Deployment | |

---

## Getting Started

### Prerequisites

- [Prerequisite 1] v.X.X+
- [Prerequisite 2] v.X.X+

### Installation

```bash
# Clone the repository
git clone https://github.com/[org]/[repo].git
cd [repo]

# Install dependencies
[install command]

# Set up environment variables
cp .env.example .env
# Edit .env with your values

# Run database migrations (if applicable)
[migration command]
```

### Running Locally

```bash
# Development mode
[dev command]

# The app will be available at http://localhost:XXXX
```

### Running Tests

```bash
[test command]
```

---

## API Reference

<details>
<summary>Click to expand API endpoints</summary>

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/resource` | Get all resources |
| GET | `/api/resource/:id` | Get resource by ID |
| POST | `/api/resource` | Create new resource |
| PUT | `/api/resource/:id` | Update resource |
| DELETE | `/api/resource/:id` | Delete resource |

</details>

---

## Project Structure

```
.
├── [folder]/           # Description
├── src/                # Source code files
├── tests/              # Test files
├── docs/               # Documentation files
└── README.md
```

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
- `Add user authentication endpoint`
- `Fix database connection timeout issue`
- `Update README with setup instructions`

---

## Acknowledgments

- [Resource/Library/Person]
- [Resource/Library/Person]

---

## License

This project is licensed under the <FILL IN> License - see the [LICENSE](LICENSE) file for details.

---

*CMPE 195A/B - Senior Design Project | San José State University*
