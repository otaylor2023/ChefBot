"""Copy cookkit.py (the original, here) into every cooking skill's folder: python -m chefbot.skills._cooking.sync"""

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parent
USERS = ["press_button/v1", "grasp_cup/v1", "pour/cup_v1", "pour/can_v1", "close/fridge_right_v1", "pour/pasta_box_v1", "set_down/v1", "stir/spoon_v1", "sieve_dump/v1", "stove_controls/v1", "rack_spoon/v1", "pour/bowl_v1", "pick_up/fridge_bowl_v1"]


def main() -> None:
    for source, name in (("grasp_cup/v1", "cup_grasp"), ("pour/cup_v1", "cup_pour")):
        shutil.copyfile(SKILLS / source / "main.py", SKILLS / "pour/can_v1" / (name + ".py"))
    for asset in ("spoon.py", "rack_reference.png"):
        shutil.copyfile(SKILLS / "rack_spoon/v1" / asset, SKILLS / "stir/spoon_v1" / asset)
    for s in USERS:
        dst = SKILLS / s / "cookkit.py"
        if dst.parent.is_dir():
            shutil.copyfile(HERE / "cookkit.py", dst)
            print("copied to", dst.relative_to(SKILLS))


if __name__ == "__main__":
    main()
