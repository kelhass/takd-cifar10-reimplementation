import json
from pathlib import Path

import torch

from k_data_loader import get_cifar, seed_everything
from k_train_student import (
    BATCH_SIZE,
    SEED,
    STUDENT_CHECKPOINT_DIR,
    load_checkpoint,
    train_student,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "takd_results.json"

fixed_student_size = "plain2" # change here if want to change student size
fixed_teacher_size = "plain10" # change here if want to change teacher size


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def teacher_checkpoint_name(model_size): # NOKD models trained directly with labels
    return f"k_{model_size}_teacher.pth"


def ta_checkpoint_name(ta_size): # TA checkpoint name for loading
    return f"k_student:{ta_size}_teacher:{fixed_teacher_size}.pth"


if __name__ == "__main__":
    seed_everything(SEED) # for reproducibility

    ta_sizes = ["plain4", "plain6", "plain8"] # TA sizes
    results = [] # stores one result dictionary per TA

    device = get_device()
    print(f"Using device for checkpoint evaluation: {device}")

    _, testloader = get_cifar(batch_size=BATCH_SIZE, seed=SEED)

    nokd_checkpoint = teacher_checkpoint_name(fixed_student_size) # NOKD student
    nokd_accuracy, _ = load_checkpoint(
        fixed_student_size,
        nokd_checkpoint,
        testloader,
        device,
    )
    blkd_checkpoint = ta_checkpoint_name(fixed_student_size)
    blkd_accuracy, _ = load_checkpoint( # BLKD student
        fixed_student_size,
        blkd_checkpoint,
        testloader,
        device,
        checkpoint_dir=STUDENT_CHECKPOINT_DIR,
    )
    teacher_checkpoint = teacher_checkpoint_name(fixed_teacher_size) # fixed teacher
    teacher_accuracy, _ = load_checkpoint(
        fixed_teacher_size,
        teacher_checkpoint,
        testloader,
        device
    )

    for ta_size in ta_sizes: # TAKD
        ta_checkpoint = ta_checkpoint_name(ta_size)
        ta_accuracy, _ = load_checkpoint( # load TA checkpoint
            ta_size,
            ta_checkpoint,
            testloader,
            device,
            checkpoint_dir=STUDENT_CHECKPOINT_DIR,
        )

        print("=" * 60)
        print(f"Distilling {fixed_student_size} student from {ta_size} TA from {fixed_teacher_size} teacher")

        student_accuracy, student_checkpoint, student_best_epoch = train_student( # distill student from teacher
            teacher_size=ta_size,
            student_size=fixed_student_size,
            teacher_checkpoint=ta_checkpoint,
            teacher_checkpoint_dir=STUDENT_CHECKPOINT_DIR,
            run_tag=f"takd_{fixed_teacher_size}",
        )

        nokd_accuracy_gain = student_accuracy - nokd_accuracy # calculate accuracy gain from NOKD
        nokd_relative_gain = (nokd_accuracy_gain / nokd_accuracy) * 100

        blkd_accuracy_gain = student_accuracy - blkd_accuracy # calculate accuracy gain from BLKD
        blkd_relative_gain = (blkd_accuracy_gain / blkd_accuracy) * 100

        teacher_to_ta_accuracy_drop = teacher_accuracy - ta_accuracy # calculate accuracy drop from teacher to TA
        ta_to_student_accuracy_drop = ta_accuracy - student_accuracy # calculate accuracy drop from TA to student

        result = {
            "final_teacher_size": fixed_teacher_size,
            "final_teacher_checkpoint": teacher_checkpoint,
            "final_teacher_accuracy": teacher_accuracy,
            "ta_size": ta_size,
            "ta_checkpoint": ta_checkpoint,
            "ta_accuracy": ta_accuracy,
            "student_size": fixed_student_size,
            "student_checkpoint": str(student_checkpoint),
            "student_accuracy": student_accuracy,
            "student_best_epoch": student_best_epoch,
            "baseline_nokd_student_checkpoint": nokd_checkpoint,
            "baseline_nokd_student_accuracy": nokd_accuracy,
            "baseline_blkd_student_checkpoint": blkd_checkpoint,
            "baseline_blkd_student_accuracy": blkd_accuracy,
            "accuracy_gain_from_nokd": nokd_accuracy_gain,
            "relative_gain_from_nokd_percent": nokd_relative_gain,
            "accuracy_gain_from_blkd": blkd_accuracy_gain,
            "relative_gain_from_blkd_percent": blkd_relative_gain,
            "teacher_to_ta_accuracy_drop": teacher_to_ta_accuracy_drop,
            "ta_to_student_accuracy_drop": ta_to_student_accuracy_drop,
        }
        results.append(result)

        with open(RESULTS_PATH, "w") as f:
            json.dump(results, f, indent=4)

        print(
            f"{fixed_student_size} distilled from {ta_size} TA: "
            f"student={student_accuracy:.2f}%, TA={ta_accuracy:.2f}%, "
            f"teacher={teacher_accuracy:.2f}%, best_epoch={student_best_epoch}, "
            f"gain_vs_nokd={nokd_accuracy_gain:.2f} points, "
            f"gain_vs_blkd={blkd_accuracy_gain:.2f} points"
        )

    print("=" * 60)
    print("Final Results")

    for result in results:
        print(
            f"{result['student_size']} from {result['ta_size']} TA "
            f"(TA from {result['final_teacher_size']}): "
            f"teacher_acc={result['final_teacher_accuracy']:.2f}%, "
            f"ta_acc={result['ta_accuracy']:.2f}%, "
            f"student_acc={result['student_accuracy']:.2f}%, "
            f"best_epoch={result['student_best_epoch']}, "
            f"gain_vs_nokd={result['accuracy_gain_from_nokd']:.2f} points, "
            f"gain_vs_blkd={result['accuracy_gain_from_blkd']:.2f} points"
        )

    print(f"Saved results to: {RESULTS_PATH}")
