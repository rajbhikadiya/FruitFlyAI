import csv
from pathlib import Path

import mujoco

from body.mujoco_body import MujocoBody


TIMESTEP = 0.0001
DURATION = 0.070
REPORT_INTERVAL = 0.005

TARGET_JOINTS = [
    "coxa_T3_left",
    "coxa_T3_right",
]


def main():

    body = MujocoBody(
        mode="force",
        timestep_s=TIMESTEP,
    )

    try:
        model = body.model
        data = body.data

        joint_info = {}

        for name in TARGET_JOINTS:

            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            if joint_id < 0:
                raise RuntimeError(
                    f"Joint not found: {name}"
                )

            joint_info[name] = {
                "qpos": int(model.jnt_qposadr[joint_id]),
                "dof": int(model.jnt_dofadr[joint_id]),
            }

        print("MuJoCo:", mujoco.__version__)
        print("Timestep:", TIMESTEP)
        print("Duration:", DURATION)

        print("\n=== INITIAL JOINT STATE ===")

        for name, info in joint_info.items():

            qadr = info["qpos"]
            dof = info["dof"]

            print(
                f"{name}: "
                f"angle={data.qpos[qadr]:+.6f}, "
                f"velocity={data.qvel[dof]:+.6f}"
            )

        records = []

        total_steps = round(
            DURATION / TIMESTEP
        )

        report_steps = round(
            REPORT_INTERVAL / TIMESTEP
        )

        print("\n=== FORCE MEASUREMENTS ===")

        for step in range(total_steps + 1):

            if step % report_steps == 0:

                time_s = step * TIMESTEP

                row = {
                    "time_s": time_s,
                    "contacts": int(data.ncon),
                }

                for name, info in joint_info.items():

                    qadr = info["qpos"]
                    dof = info["dof"]

                    row[f"{name}_angle"] = float(
                        data.qpos[qadr]
                    )

                    row[f"{name}_velocity"] = float(
                        data.qvel[dof]
                    )

                    row[f"{name}_passive_force"] = float(
                        data.qfrc_passive[dof]
                    )

                    row[f"{name}_constraint_force"] = float(
                        data.qfrc_constraint[dof]
                    )

                    row[f"{name}_actuator_force"] = float(
                        data.qfrc_actuator[dof]
                    )

                records.append(row)

                print(f"\nTime: {time_s:.3f}s")

                for name in TARGET_JOINTS:

                    print(
                        f"  {name}\n"
                        f"    angle: "
                        f"{row[f'{name}_angle']:+.6f} rad\n"
                        f"    velocity: "
                        f"{row[f'{name}_velocity']:+.6f} rad/s\n"
                        f"    passive force: "
                        f"{row[f'{name}_passive_force']:+.6f} N m\n"
                        f"    constraint force: "
                        f"{row[f'{name}_constraint_force']:+.6f} N m\n"
                        f"    actuator force: "
                        f"{row[f'{name}_actuator_force']:+.6f} N m"
                    )

                print("  Contacts:", data.ncon)

            if step < total_steps:

                mujoco.mj_step(
                    model,
                    data,
                )

        output_dir = Path("build")
        output_dir.mkdir(exist_ok=True)

        output_path = (
            output_dir
            / "t3_coxa_force_measurements.csv"
        )

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=records[0].keys(),
            )

            writer.writeheader()
            writer.writerows(records)

        print("\n=== RESULT ===")
        print("Saved:", output_path)
        print("Original model parameters were not modified.")

    finally:
        body.close()


if __name__ == "__main__":
    main()