import json
from pathlib import Path

import torch

from k_data_loader import get_cifar, seed_everything
from k_train_student import (
    BATCH_SIZE,
    SEED,
    STUDENT_CHECKPOINT_DIR,
    TEACHER_CHECKPOINT_DIR,
    load_checkpoint,
    train_student,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "multiple_takd_results.json"

TAKD_PATHS = [ # each list is one complete distillation chain, from largest teacher to final student
    ["plain10", "plain6", "plain4", "plain2"],
    ["plain10", "plain8", "plain4", "plain2"],
    ["plain10", "plain8", "plain6", "plain2"],
    ["plain10", "plain8", "plain6", "plain4", "plain2"],
]

def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

def teacher_checkpoint_name(model_size): # NOKD models trained directly with labels
    return f"k_{model_size}_teacher.pth"

def direct_student_checkpoint_name(student_size, teacher_size): # direct BLKD checkpoints
    return f"k_student:{student_size}_teacher:{teacher_size}.pth"

def multi_step_run_tag(path_prefix):
    # example: plain10-plain6-plain4 becomes
    # k_student:plain4_teacher:plain6_multi_takd_plain10-plain6-plain4.pth
    return f"multi_takd_{'-'.join(path_prefix)}"

def multi_step_checkpoint_name(student_size, teacher_size, path_prefix):
    # creates a unique checkpoint name for each step in a multi-step distillation path
    return (
        f"k_student:{student_size}_teacher:{teacher_size}_"
        f"{multi_step_run_tag(path_prefix)}.pth"
    )

def step_output_checkpoint_name(path, step_index): # student checkpoint name for the given step in the path
    teacher_size = path[step_index]
    student_size = path[step_index + 1]

    if step_index == 0:
        return direct_student_checkpoint_name(student_size, teacher_size)

    return multi_step_checkpoint_name(
        student_size,
        teacher_size,
        path[: step_index + 2],
    )

def checkpoint_exists(checkpoint_name, checkpoint_dir): # confirms checkpoint exists in the given directory
    return (checkpoint_dir / checkpoint_name).exists()

def evaluate_checkpoint(model_size, checkpoint_name, checkpoint_dir, testloader, device):
    # loaded checkpoint is evaluated on the test set and accuracy is returned
    accuracy, _ = load_checkpoint(
        model_size,
        checkpoint_name,
        testloader,
        device,
        checkpoint_dir=checkpoint_dir,
    )
    return accuracy

def save_results(results):
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=4)

def get_step_checkpoint_info(path, step_index):
    teacher_size = path[step_index] # teacher size is the model at the current step
    student_size = path[step_index + 1] # student size is the model at the next step
    path_prefix = path[: step_index + 2] # path prefix includes all models up to and including the current step
    checkpoint_name = step_output_checkpoint_name(path, step_index) # unique checkpoint name for the student model at the current step

    if step_index == 0: # first step is the original plain10 teacher
        teacher_checkpoint = teacher_checkpoint_name(teacher_size)
        teacher_checkpoint_dir = TEACHER_CHECKPOINT_DIR
    else: # later steps depend on the exact chain used to create the intermediate TA
        teacher_checkpoint = step_output_checkpoint_name(path, step_index - 1)
        teacher_checkpoint_dir = STUDENT_CHECKPOINT_DIR

    return {
        "teacher_size": teacher_size,
        "student_size": student_size,
        "checkpoint_name": checkpoint_name,
        "checkpoint_dir": STUDENT_CHECKPOINT_DIR,
        "teacher_checkpoint": teacher_checkpoint,
        "teacher_checkpoint_dir": teacher_checkpoint_dir,
        "run_tag": "" if step_index == 0 else multi_step_run_tag(path_prefix),
    }

def make_step_result(step, status, accuracy, best_epoch=None, saved_checkpoint_path=None):
    # returns a dictionary containing the results of a single distillation step
    return {
        "teacher_size": step["teacher_size"],
        "student_size": step["student_size"],
        "checkpoint_name": step["checkpoint_name"],
        "checkpoint_dir": str(step["checkpoint_dir"]),
        "teacher_checkpoint": step["teacher_checkpoint"],
        "teacher_checkpoint_dir": str(step["teacher_checkpoint_dir"]),
        "run_tag": step["run_tag"],
        "status": status,
        "accuracy": accuracy,
        "best_epoch": best_epoch,
        "saved_checkpoint_path": saved_checkpoint_path,
    }

def ensure_step_trained(path, step_index, testloader, device):
    # ensures that the student model for the given step in the path is trained and returns the results
    step = get_step_checkpoint_info(path, step_index)

    if checkpoint_exists(step["checkpoint_name"], step["checkpoint_dir"]):
        accuracy = evaluate_checkpoint(
            step["student_size"],
            step["checkpoint_name"],
            step["checkpoint_dir"],
            testloader,
            device,
        )
        return make_step_result( # if checkpoint exists, return the results with status "reused_existing_checkpoint"
            step,
            status="reused_existing_checkpoint",
            accuracy=accuracy,
        )

    if not checkpoint_exists(step["teacher_checkpoint"], step["teacher_checkpoint_dir"]):
        raise FileNotFoundError( # if the teacher checkpoint for this step does not exist, raise an error
            "Missing teacher checkpoint needed for this step: "
            f"{step['teacher_checkpoint_dir'] / step['teacher_checkpoint']}"
        )

    print("=" * 60)
    print(
        f"Training missing step: {step['teacher_size']} -> {step['student_size']}"
    )
    print(f"Teacher checkpoint: {step['teacher_checkpoint']}")
    print(f"Will save student checkpoint: {step['checkpoint_name']}")

    accuracy, checkpoint_path, best_epoch = train_student( # train the student model for this step
        teacher_size=step["teacher_size"],
        student_size=step["student_size"],
        teacher_checkpoint=step["teacher_checkpoint"],
        teacher_checkpoint_dir=step["teacher_checkpoint_dir"],
        seed=SEED,
        run_tag=step["run_tag"],
    )

    return make_step_result( # return the results of the training step with status "trained_new_checkpoint"
        step,
        status="trained_new_checkpoint",
        accuracy=accuracy,
        best_epoch=best_epoch,
        saved_checkpoint_path=str(checkpoint_path),
    )


if __name__ == "__main__":
    seed_everything(SEED) # for reproducibility

    results = [] # stores one result dictionary per path
    device = get_device()
    print(f"Using device: {device}")

    _, testloader = get_cifar(batch_size=BATCH_SIZE, seed=SEED)

    for path in TAKD_PATHS: # iterate through each distillation path
        path_name = " -> ".join(path)
        print("=" * 60)
        print(f"Running multiple-TAKD path: {path_name}")

        path_result = {
            "path": path,
            "path_name": path_name,
            "steps": [],
        }

        for step_index in range(len(path) - 1):
            step_result = ensure_step_trained(path, step_index, testloader, device)
            path_result["steps"].append(step_result)

            print(
                f"{step_result['teacher_size']} -> {step_result['student_size']}: "
                f"{step_result['accuracy']:.2f}% "
                f"({step_result['status']})"
            )
            
            partial_results = results + [path_result] # save progress if scipt is interrupted
            save_results(partial_results)

        final_step = path_result["steps"][-1]
        path_result["final_student_size"] = final_step["student_size"]
        path_result["final_student_checkpoint"] = final_step["checkpoint_name"]
        path_result["final_student_accuracy"] = final_step["accuracy"]
        path_result["final_student_best_epoch"] = final_step["best_epoch"]

        results.append(path_result)
        save_results(results)

    print("=" * 60)
    print("Final Multiple-TAKD Results")
    for result in results:
        print(
            f"{result['path_name']}: "
            f"{result['final_student_accuracy']:.2f}% "
            f"checkpoint={result['final_student_checkpoint']}"
        )

    print(f"Saved results to: {RESULTS_PATH}")
