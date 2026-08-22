import json
from pathlib import Path
import torch

from k_data_loader import get_cifar, seed_everything
from k_model_factory import create_cnn_model
from k_train_teacher import BATCH_SIZE, SEED, validate

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
BASE_DIR = Path(__file__).resolve().parent
TEACHER_CHECKPOINT_DIR = BASE_DIR / "k_saved_teachers"
STUDENT_CHECKPOINT_DIR = BASE_DIR / "k_saved_students"
TUNING_RESULT_PATHS = [
    BASE_DIR / "plain10_plain4_plain2_tuning_results.json",
    BASE_DIR / "plain10_plain6_plain2_tuning_results.json",
    BASE_DIR / "plain10_plain8_plain2_tuning_results.json",
]

models_to_check = [
    ("NOKD plain2", "plain2", TEACHER_CHECKPOINT_DIR, "k_plain2_teacher.pth"),
    ("NOKD plain4", "plain4", TEACHER_CHECKPOINT_DIR, "k_plain4_teacher.pth"),
    ("NOKD plain6", "plain6", TEACHER_CHECKPOINT_DIR, "k_plain6_teacher.pth"),
    ("NOKD plain8", "plain8", TEACHER_CHECKPOINT_DIR, "k_plain8_teacher.pth"),
    ("NOKD plain10", "plain10", TEACHER_CHECKPOINT_DIR, "k_plain10_teacher.pth"),

    ("BLKD fixed student: plain4 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain4.pth"),
    ("BLKD fixed student: plain6 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain6.pth"),
    ("BLKD fixed student: plain8 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain8.pth"),
    ("BLKD fixed student: plain10 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain10.pth"),

    ("BLKD fixed teacher: plain10 -> plain4", "plain4", STUDENT_CHECKPOINT_DIR, "k_student:plain4_teacher:plain10.pth"),
    ("BLKD fixed teacher: plain10 -> plain6", "plain6", STUDENT_CHECKPOINT_DIR, "k_student:plain6_teacher:plain10.pth"),
    ("BLKD fixed teacher: plain10 -> plain8", "plain8", STUDENT_CHECKPOINT_DIR, "k_student:plain8_teacher:plain10.pth"),

    ("Single-step TAKD: plain10 -> plain4 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain4_takd_plain10.pth"),
    ("Single-step TAKD: plain10 -> plain6 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain6_takd_plain10.pth"),
    ("Single-step TAKD: plain10 -> plain8 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain8_takd_plain10.pth"),

    ("Multi-step TAKD: plain10 -> plain6 -> plain4 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain4_multi_takd_plain10-plain6-plain4-plain2.pth"),
    ("Multi-step TAKD: plain10 -> plain8 -> plain4 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain4_multi_takd_plain10-plain8-plain4-plain2.pth"),
    ("Multi-step TAKD: plain10 -> plain8 -> plain6 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain6_multi_takd_plain10-plain8-plain6-plain2.pth"),
    ("Multi-step TAKD: plain10 -> plain8 -> plain6 -> plain4 -> plain2", "plain2", STUDENT_CHECKPOINT_DIR, "k_student:plain2_teacher:plain4_multi_takd_plain10-plain8-plain6-plain4-plain2.pth"),
]

def load_model(model_name, checkpoint_dir, checkpoint_name):
    checkpoint_path = checkpoint_dir / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    model = create_cnn_model(model_name)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    return model


def print_best_tuned_models(tuning_result_paths=TUNING_RESULT_PATHS):
    # print the best trial from each hyperparameter tuning results file

    print("\nBest tuned models from hyperparameter search:")

    # reads saved JSON files rather than reloading checkpoints and re-running validation
    for tuning_result_path in tuning_result_paths:
        if not tuning_result_path.exists():
            print(f"\nMissing tuning results file: {tuning_result_path}")
            continue

        with open(tuning_result_path, "r") as f:
            trial_results = json.load(f)

        if not trial_results:
            print(f"\nNo trials found in: {tuning_result_path}")
            continue

        best_trial = max(
            trial_results,
            key=lambda trial: trial["student_accuracy"],
        )

        path_name = (
            f"{best_trial['teacher_size']} -> "
            f"{best_trial['ta_size']} -> "
            f"{best_trial['student_size']}"
        )

        print(f"\n{path_name}")
        print(f"  Results file: {tuning_result_path.name}")
        print(f"  Best trial: {best_trial['trial_number']}")
        print(f"  Student accuracy: {best_trial['student_accuracy']:.2f}%")
        print(f"  Teacher accuracy: {best_trial['teacher_accuracy']:.2f}%")
        print(f"  TA accuracy: {best_trial['ta_accuracy']:.2f}%")
        print(f"  Best epoch: {best_trial['student_best_epoch']}")
        print(f"  T_student: {best_trial['T_student']}")
        print(f"  lambda_student: {best_trial['lambda_student']}")
        print(f"  Training seed: {best_trial['seed']}")
        print(f"  Accuracy gain vs NOKD: {best_trial['accuracy_gain_from_nokd']:.2f}")
        print(f"  Accuracy gain vs BLKD: {best_trial['accuracy_gain_from_blkd']:.2f}")
        print(f"  Checkpoint: {best_trial['student_checkpoint']}")


def evaluate_best_tuned_models(
    testloader,
    tuning_result_paths=TUNING_RESULT_PATHS,
):
    # reload and evaluate the best checkpoint from each tuning results file
    print("\nEvaluating best tuned model checkpoints:")

    for tuning_result_path in tuning_result_paths:
        if not tuning_result_path.exists():
            print(f"\nMissing tuning results file: {tuning_result_path}")
            continue

        with open(tuning_result_path, "r") as f:
            trial_results = json.load(f)

        if not trial_results:
            print(f"\nNo trials found in: {tuning_result_path}")
            continue

        best_trial = max(
            trial_results,
            key=lambda trial: trial["student_accuracy"],
        )
        checkpoint_path = Path(best_trial["student_checkpoint"])

        path_name = (
            f"{best_trial['teacher_size']} -> "
            f"{best_trial['ta_size']} -> "
            f"{best_trial['student_size']}"
        )

        model = load_model( # reloads the best checkpoint from disk
            best_trial["student_size"],
            checkpoint_path.parent,
            checkpoint_path.name,
        )
        evaluated_accuracy = validate(model, testloader, DEVICE)

        print(f"\n{path_name}")
        print(f"  Best trial: {best_trial['trial_number']}")
        print(f"  JSON accuracy: {best_trial['student_accuracy']:.2f}%")
        print(f"  Re-evaluated accuracy: {evaluated_accuracy:.2f}%")
        print(f"  T_student: {best_trial['T_student']}")
        print(f"  lambda_student: {best_trial['lambda_student']}")
        print(f"  Training seed: {best_trial['seed']}")
        print(f"  Checkpoint: {checkpoint_path.name}")


if __name__ == "__main__":
    seed_everything(SEED)
    print(f"Using device: {DEVICE}")
    print(f"Loading teacher checkpoints from: {TEACHER_CHECKPOINT_DIR}")
    print(f"Loading student checkpoints from: {STUDENT_CHECKPOINT_DIR}")

    _, testloader = get_cifar(batch_size=BATCH_SIZE, seed=SEED)

    for display_name, model_name, checkpoint_dir, checkpoint_name in models_to_check:
        model = load_model(model_name, checkpoint_dir, checkpoint_name)
        accuracy = validate(model, testloader, DEVICE)
        print(f"{display_name}: {accuracy:.2f}%")

    # optional tuning evaluation
    print_best_tuned_models()
    # evaluate_best_tuned_models(testloader)
