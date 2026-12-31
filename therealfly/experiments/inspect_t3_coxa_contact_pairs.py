import csv
from pathlib import Path

import mujoco
import numpy as np

from body.mujoco_body import MujocoBody


TIMESTEP = 0.0001
DURATION = 0.070
REPORT_INTERVAL = 0.005

TARGET_BODIES = {
    "coxa_T3_left",
    "coxa_T3_right",
}


def body_name(model, body_id):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
        )
        or f"body_{body_id}"
    )


def main():

    body = MujocoBody(
        mode="force",
        timestep_s=TIMESTEP,
    )

    try:
        model = body.model
        data = body.data

        print("MuJoCo:", mujoco.__version__)
        print("Timestep:", TIMESTEP)
        print("Duration:", DURATION)

        print("\n=== INITIAL CONTACT INSPECTION ===")

        mujoco.mj_forward(model, data)

        contact_pairs = {}

        total_steps = round(DURATION / TIMESTEP)
        report_steps = round(REPORT_INTERVAL / TIMESTEP)

        for step in range(total_steps + 1):

            if step % report_steps == 0:

                current_time = step * TIMESTEP

                print(
                    f"\nTime: {current_time:.3f}s "
                    f"| Contacts: {data.ncon}"
                )

                for contact_id in range(data.ncon):

                    contact = data.contact[contact_id]

                    geom1 = int(contact.geom1)
                    geom2 = int(contact.geom2)

                    body1_id = int(model.geom_bodyid[geom1])
                    body2_id = int(model.geom_bodyid[geom2])

                    name1 = body_name(model, body1_id)
                    name2 = body_name(model, body2_id)

                    if (
                        name1 not in TARGET_BODIES
                        and name2 not in TARGET_BODIES
                    ):
                        continue

                    if name1 in TARGET_BODIES:
                        target = name1
                        other = name2
                    else:
                        target = name2
                        other = name1

                    force = np.zeros(6, dtype=np.float64)

                    mujoco.mj_contactForce(
                        model,
                        data,
                        contact_id,
                        force,
                    )

                    normal_force = float(force[0])

                    key = (target, other)

                    if key not in contact_pairs:
                        contact_pairs[key] = {
                            "observations": 0,
                            "max_normal_force": 0.0,
                            "sum_normal_force": 0.0,
                            "first_time": current_time,
                            "last_time": current_time,
                        }

                    record = contact_pairs[key]

                    record["observations"] += 1

                    record["sum_normal_force"] += normal_force

                    record["max_normal_force"] = max(
                        record["max_normal_force"],
                        normal_force,
                    )

                    record["last_time"] = current_time

                    print(
                        f"  {target} <-> {other} "
                        f"| normal force={normal_force:.6f} N"
                    )

            if step < total_steps:
                mujoco.mj_step(model, data)

        output_dir = Path("build")
        output_dir.mkdir(exist_ok=True)

        output_path = (
            output_dir
            / "t3_coxa_contact_pair_summary.csv"
        )

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "target_body",
                "other_body",
                "observations",
                "max_normal_force_N",
                "average_normal_force_N",
                "first_time_s",
                "last_time_s",
            ])

            for (target, other), record in sorted(
                contact_pairs.items(),
                key=lambda item: item[1]["max_normal_force"],
                reverse=True,
            ):

                average_force = (
                    record["sum_normal_force"]
                    / record["observations"]
                )

                writer.writerow([
                    target,
                    other,
                    record["observations"],
                    record["max_normal_force"],
                    average_force,
                    record["first_time"],
                    record["last_time"],
                ])

        print("\n=== CONTACT PAIR SUMMARY ===")

        for (target, other), record in sorted(
            contact_pairs.items(),
            key=lambda item: item[1]["max_normal_force"],
            reverse=True,
        ):

            print(
                f"{target} <-> {other} "
                f"| observations={record['observations']} "
                f"| max force={record['max_normal_force']:.6f} N"
            )

        print("\nSaved:", output_path)

    finally:
        body.close()


if __name__ == "__main__":
    main()