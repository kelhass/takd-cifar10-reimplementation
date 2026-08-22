import json
from pathlib import Path
import optuna

import torch

from k_data_loader import get_cifar, seed_everything
from k_train_student import (
    BATCH_SIZE,
    STUDENT_CHECKPOINT_DIR,
    load_checkpoint,
    train_student,
)

# directories and paths
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "k_takd_tuning_config.json" # config file for hyperparameter tuning
RESULTS_PATH = BASE_DIR / "plain10_plain8_plain2_tuning_results.json" # change if tuning different student/teacher sizes
STUDY_DB_PATH = BASE_DIR / "plain10_plain8_plain2_optuna.db" # change if tuning different student/teacher sizes

def load_tuning_config(): # loads the hyperparameter tuning configuration from a JSON file
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)

def save_trial_result(result): # saves trial results to a JSON file

    if RESULTS_PATH.exists(): # appends to existing results if the file already exists
        with open(RESULTS_PATH, "r") as f:
            results = json.load(f)
    else: # otherwise creates a new file
        results = []

    results.append(result)

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=4)

def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

def teacher_checkpoint_name(model_size): # NOKD models trained directly with labels
    return f"k_{model_size}_teacher.pth"

def ta_checkpoint_name(ta_size, teacher_size): # TA checkpoint name for loading
    return f"k_student:{ta_size}_teacher:{teacher_size}.pth"

# runs a single trial of TAKD hyperparameter tuning using Optuna
# takes a trial object and a configuration dictionary, suggesting hyperparameters for the student model
# and evaluates its performance against a baseline
def run_takd_trial(trial, config):
    student_size = config["student_size"]
    teacher_size = config["teacher_size"]
    ta_size = config["ta_size"]
    sampler_seed = config["sampler_seed"]

    search_space = config["search_space"]
    lambda_values = search_space["lambda_student"]

    # same hyperparameters searched in the original repo: lambda_student uses quniform-style values, T_student and seed use choices
    lambda_student = trial.suggest_float(
        "lambda_student",
        lambda_values["low"],
        lambda_values["high"],
        step=lambda_values["step"],
    )
    temperature = trial.suggest_categorical(
        "T_student",
        search_space["T_student"],
    )
    trial_seed = trial.suggest_categorical(
        "seed",
        search_space["seed"],
    )

    seed_everything(trial_seed) # for reproducibility, uses chosen trial seed

    device = get_device()
    print(f"Using device for checkpoint evaluation: {device}")
    print(f"Tuning TAKD path: {teacher_size} -> {ta_size} -> {student_size}")
    print(
        f"Trial {trial.number}: T={temperature}, "
        f"lambda={lambda_student}, seed={trial_seed}"
    )

    _, testloader = get_cifar(batch_size=BATCH_SIZE, seed=trial_seed)

    nokd_checkpoint = teacher_checkpoint_name(student_size) # plain2 trained directly
    nokd_accuracy, _ = load_checkpoint(
        student_size,
        nokd_checkpoint,
        testloader,
        device,
    )

    blkd_checkpoint = ta_checkpoint_name(student_size, teacher_size) # plain2 distilled directly from plain10
    blkd_accuracy, _ = load_checkpoint(
        student_size,
        blkd_checkpoint,
        testloader,
        device,
        checkpoint_dir=STUDENT_CHECKPOINT_DIR,
    )

    teacher_checkpoint = teacher_checkpoint_name(teacher_size) # plain10 trained directly
    teacher_accuracy, _ = load_checkpoint(
        teacher_size,
        teacher_checkpoint,
        testloader,
        device,
    )

    ta_checkpoint = ta_checkpoint_name(ta_size, teacher_size) # TA distilled from plain10
    ta_accuracy, _ = load_checkpoint(
        ta_size,
        ta_checkpoint,
        testloader,
        device,
        checkpoint_dir=STUDENT_CHECKPOINT_DIR,
    )

    run_tag = ( # include the Optuna trial number so repeated parameter suggestions do not overwrite each other's saved student checkpoints
        f"takd_{teacher_size}-{ta_size}-{student_size}_optuna_trial-{trial.number}"
        f"_T{temperature}_L{lambda_student}_seed{trial_seed}"
    )
    student_accuracy, student_checkpoint, student_best_epoch = train_student( # distill student from teacher/TA
        teacher_size=ta_size,
        student_size=student_size,
        teacher_checkpoint=ta_checkpoint,
        teacher_checkpoint_dir=STUDENT_CHECKPOINT_DIR,
        temperature=temperature,
        lambda_student=lambda_student,
        seed=trial_seed,
        run_tag=run_tag,
    )

    accuracy_gain = student_accuracy - nokd_accuracy # calculate accuracy gain from NOKD
    relative_gain = (accuracy_gain / nokd_accuracy) * 100
    blkd_accuracy_gain = student_accuracy - blkd_accuracy # calculate accuracy gain from BLKD
    blkd_relative_gain = (blkd_accuracy_gain / blkd_accuracy) * 100

    result = {
        "trial_number": trial.number,
        "sampler": "TPESampler",
        "sampler_seed": sampler_seed,
        "teacher_size": teacher_size,
        "teacher_checkpoint": teacher_checkpoint,
        "teacher_accuracy": teacher_accuracy,
        "ta_size": ta_size,
        "ta_checkpoint": ta_checkpoint,
        "ta_accuracy": ta_accuracy,
        "student_size": student_size,
        "student_checkpoint": str(student_checkpoint),
        "student_accuracy": student_accuracy,
        "student_best_epoch": student_best_epoch,
        "baseline_nokd_student_checkpoint": nokd_checkpoint,
        "baseline_nokd_student_accuracy": nokd_accuracy,
        "baseline_blkd_student_checkpoint": blkd_checkpoint,
        "baseline_blkd_student_accuracy": blkd_accuracy,
        "accuracy_gain_from_nokd": accuracy_gain,
        "relative_gain_from_nokd_percent": relative_gain,
        "accuracy_gain_from_blkd": blkd_accuracy_gain,
        "relative_gain_from_blkd_percent": blkd_relative_gain,
        "T_student": temperature,
        "lambda_student": lambda_student,
        "seed": trial_seed,
    }
    save_trial_result(result)

    # set Optuna trial attributes for easy access to results
    trial.set_user_attr("student_checkpoint", str(student_checkpoint))
    trial.set_user_attr("student_best_epoch", student_best_epoch)
    trial.set_user_attr("accuracy_gain_from_nokd", accuracy_gain)
    trial.set_user_attr("accuracy_gain_from_blkd", blkd_accuracy_gain)

    print(
        f"Trial {trial.number} complete: T={temperature}, lambda={lambda_student}, seed={trial_seed}, "
        f"\nstudent_acc={student_accuracy:.2f}%, "
        f"\ngain_vs_nokd={accuracy_gain:.2f} points, "
        f"\ngain_vs_blkd={blkd_accuracy_gain:.2f} points, "
        f"\nbest_epoch={student_best_epoch}"
    )
    print(f"Saved trial result to: {RESULTS_PATH}")

    return student_accuracy

if __name__ == "__main__":
    config = load_tuning_config()
    seed_everything(config["sampler_seed"]) # for reproducibility of the Optuna sampler

    sampler = optuna.samplers.TPESampler(seed=config["sampler_seed"]) # uses TPE sampler for hyperparameter optimization
    study = optuna.create_study( # creates an Optuna study for hyperparameter tuning
        study_name=config["study_name"],
        direction="maximize", # maximize student accuracy
        sampler=sampler,
        storage=f"sqlite:///{STUDY_DB_PATH}",
        load_if_exists=True,
    )

    study.optimize( # optimize the study by running multiple trials of TAKD hyperparameter tuning
        lambda trial: run_takd_trial(trial, config),
        n_trials=config["n_trials"],
    )

    print("=" * 60)
    print("Best Trial")
    print(f"Best student accuracy: {study.best_value:.2f}%")
    print(f"Best hyperparameters: {study.best_trial.params}")
    print(f"Best trial number: {study.best_trial.number}")
    print(f"Optuna study database: {STUDY_DB_PATH}")
