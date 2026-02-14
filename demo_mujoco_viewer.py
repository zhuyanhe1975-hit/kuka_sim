import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer


def main() -> None:
    parser = argparse.ArgumentParser(description="Load and view a MuJoCo XML model.")
    parser.add_argument(
        "--xml",
        type=Path,
        default=Path("kuka_kr300_r2500_ultra_with_hydraulic_loop.xml"),
        help="Path to MJCF/XML file.",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Sleep to roughly match wall-clock time.",
    )
    args = parser.parse_args()

    if not args.xml.exists():
        raise FileNotFoundError(f"XML not found: {args.xml}")

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)

    print(f"Loaded: {args.xml.resolve()}")
    print("Close the viewer window to exit.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()

            if args.realtime:
                dt = model.opt.timestep - (time.time() - step_start)
                if dt > 0:
                    time.sleep(dt)


if __name__ == "__main__":
    main()
