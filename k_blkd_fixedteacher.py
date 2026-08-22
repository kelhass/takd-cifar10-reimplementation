import json
from pathlib import Path

import torch

from k_data_loader import get_cifar, seed_everything
from k_train_student import BATCH_SIZE, SEED, load_checkpoint, train_student

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "blkd_fixedteacher_results.json"

fixed_teacher_size = "plain10" # change here if want to change teacher size


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def teacher_checkpoint_name(model_size):
    return f"k_{model_size}_teacher.pth"


if __name__ == "__main__":
    seed_everything(SEED)

    # note: results for plain2 are in the fixed student experiment
    student_sizes = ["plain4", "plain6", "plain8"] # student sizes
    results = [] # stores one result dictionary per student

    device = get_device()
    print(f"Using device for checkpoint evaluation: {device}")

    _, testloader = get_cifar(batch_size=BATCH_SIZE, seed=SEED)

    teacher_checkpoint = teacher_checkpoint_name(fixed_teacher_size)
    teacher_accuracy, _ = load_checkpoint(
            fixed_teacher_size,
            teacher_checkpoint,
            testloader,
            device,
        )

    for student_size in student_sizes: # direct KD loop (no TA)
        
        baseline_checkpoint = teacher_checkpoint_name(student_size)
        baseline_accuracy, _ = load_checkpoint(
            student_size,
            baseline_checkpoint,
            testloader,
            device,
        )
        print(f"Baseline NOKD {student_size} accuracy: {baseline_accuracy:.2f}%")

        print("=" * 60)
        print(f"Distilling {student_size} student from {fixed_teacher_size}")

        student_accuracy, student_checkpoint, student_best_epoch = train_student( # distill student from teacher
            teacher_size=fixed_teacher_size,
            student_size=student_size,
            teacher_checkpoint=teacher_checkpoint,
        )

        accuracy_gain = student_accuracy - baseline_accuracy
        relative_gain = (accuracy_gain / baseline_accuracy) * 100

        result = {
            "teacher_size": fixed_teacher_size,
            "teacher_checkpoint": teacher_checkpoint,
            "teacher_accuracy": teacher_accuracy,
            "student_size": student_size,
            "student_checkpoint": str(student_checkpoint),
            "student_accuracy": student_accuracy,
            "student_best_epoch": student_best_epoch,
            "baseline_nokd_student_checkpoint": baseline_checkpoint,
            "baseline_nokd_student_accuracy": baseline_accuracy,
            "accuracy_gain_from_baseline": accuracy_gain,
            "relative_gain_from_baseline_percent": relative_gain,
        }
        results.append(result)

        with open(RESULTS_PATH, "w") as f:
            json.dump(results, f, indent=4)

        print(
            f"{student_size} distilled from {fixed_teacher_size}: "
            f"student={student_accuracy:.2f}%, teacher={teacher_accuracy:.2f}%, "
            f"best_epoch={student_best_epoch}, gain={accuracy_gain:.2f} points"
        )

    print("=" * 60)
    print("Final Results")

    for result in results:
        print(
            f"{result['student_size']} from {result['teacher_size']}: "
            f"teacher_acc={result['teacher_accuracy']:.2f}%, "
            f"student_acc={result['student_accuracy']:.2f}%, "
            f"best_epoch={result['student_best_epoch']}, "
            f"gain={result['accuracy_gain_from_baseline']:.2f} points"
        )

    print(f"Saved results to: {RESULTS_PATH}")
