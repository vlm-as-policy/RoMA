# Reference Tabletop Simulator

`tabletop_sim.py` is a lightweight, self-contained 3D kinematic tabletop HTTP server implementing the complete [RoMA simulator contract](../../docs/simulator.md):

- Concurrent episode handling over `GET /health`, `POST /reset`, `POST /step`, `POST /keepalive`, and `POST /close` (with optional `--max-episodes` capacity limit returning `HTTP 429`)
- Calibrated 384×384 pinhole `front` and moving `wrist` JPEG views
- Full parsing and execution of all eight primitive commands (up to 4 per turn), workspace limit feedback with `SKIPPED` propagation, persistent `NOTES`, and binary terminal `check()`

## Run

```bash
python3 examples/simulators/tabletop_sim.py --host 127.0.0.1 --port 8080
```

Check server health:

```bash
curl -s http://127.0.0.1:8080/health
```

Supported task specs (see [`examples/data/rl_tasks_sample.jsonl`](../data/rl_tasks_sample.jsonl)):

- `place_cube_on_plate` — pick up the red cube and place it on the blue plate
- `pick_cube_to_bin` — grasp the red cube and drop it inside the green bin
