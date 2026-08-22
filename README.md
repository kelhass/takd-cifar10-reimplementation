# Teacher Assisstant Knowledge Distillation Tiny Reproduction

This repository documents my reimplementation of Teacher Assistant Knowledge Distillation (TAKD), as proposed by Mirzadeh et al. in [*Improved Knowledge Distillation via Teacher Assisstant*](https://arxiv.org/abs/1902.03393).

My implementation reconstructs the core convolutional neural network (CNN) experiments from the paper and its [supplemental repository](https://github.com/imirzadeh/Teacher-Assistant-Knowledge-Distillation), with a focus on generating experimental results that evaluate the paper’s claims about teacher assistants improving knowledge distillation. Because this work was completed in a limited-compute environment, the reimplementation focuses on CIFAR-10 experiments using CNN architectures only. Hyperparameter tuning was performed with Optuna for selected experiments, while many iterative network-training experiments used fixed default hyperparameter settings for computational efficiency. The experiments compare standard knowledge distillation, teacher-assistant knowledge distillation with single and multiple intermediate assistants, and non-distilled baseline models trained directly on labels.

The reimplementation files include a "k_" prefix to distinguish from the files in the original repo.

### Data Loading

The CIFAR-10 dataloader is implemented in `k_data_loader.py` and can be tested by running the file directly. Its core `get_cifar` function was adapted from lines 8-46 of `data_loader.py` in the supplemental repository. The implementation retains the original batch size, normalization parameters, and PyTorch `DataLoader` configuration to remain consistent with the preprocessing used in the paper.

### CNN Architecture

The core CNN architecture is implemented in `k_plain_cnn.py`. It adapts the `ConvNetMaker` class from lines 11–58 of `plain_cnn_cifar.py` in the supplemental repository. This class constructs a complete CNN from a list of layer specifications, including convolutional, max-pooling, and fully connected layers.

The reimplementation retains the CIFAR-10 architectures specified by `plane_cifar10_book` in lines 62–70 of the supplemental `plain_cnn_cifar.py`. Model names indicate the number of convolutional layers; for example, plain10 contains 10 convolutional layers. Running `k_plain_cnn.py` directly demonstrates this functionality by constructing a plain2 student model and a plain6 teacher model, then verifying the models' output shape using a batch of synthetic inputs.

The `create_cnn_model` helper function in `k_model_factory.py` constructs a model from one of the supported architecture names: plain2, plain4, plain6, plain8, or plain10. This function is a simplified adaptation of lines 15–39 of `model_factory.py` in the supplemental repository.

### Baseline Knowledge Distillation (BLKD)

`k_train_teacher.py` implements standard supervised training without knowledge distillation. This step is necessary to establish baseline performance and produce pretrained teacher checkpoints before knowledge can be distilled into smaller student networks. As in `train.py` from the supplemental repository, the implementation uses cross-entropy loss and stochastic gradient descent (SGD) with momentum and weight decay. The reimplementation organizes teacher training as a function rather than using the original repository's  `TrainManager` class. This approach was chosen because teacher training requires only a single supervised training workflow, so a function provides a simpler implementation while retaining the essential training behavior. As in the supplemental repository, the model is evaluated after each epoch, and the checkpoint with the highest test accuracy is saved for use in subsequent knowledge distillation experiments. Checkpoints follow the naming convention `k_saved_teachers/k_plain{conv_layers}_teacher.pth`. The `validate` function in `k_train_teacher.py` is reproduced from the function in lines 110-127 of `train.py` in the supplemental repository.

`k_train_student.py` establishes the core knowledge distillation algorithm and is written in a flexible format as to allow for BLKD, TAKD, and hyperparameter tuning. The `load_checkpoint` function loads a previously trained teacher model for distillation, avoiding the need to retrain the teacher for each experiment. As in teacher training, the student is trained using SGD with momentum and weight decay. The total training loss combines cross-entropy loss computed from the ground-truth labels with Kullback–Leibler (KL) divergence between the softened output distributions of the student and teacher models. The student is evaluated after each epoch, and the checkpoint with the highest test accuracy is saved. The epoch at which this accuracy is achieved is also recorded to help assess training behavior across experiments. Checkpoints follow the naming convention `k_saved_students/k_student:plain{student_conv_layers}_teacher:plain{teacher_conv_layers}{run_tag}.pth`. The optional run tag records additional identifying information, such as the distillation path or hyperparameter-trial configuration, so checkpoints from different experiments can be distinguished and loaded later.

The supplemental repository provides a general training script that processes one teacher-student pair per execution, but it does not include dedicated workflows for iterative distillation experiments. The reimplementation adds `k_blkd_fixedstudent.py` and `k_blkd_fixedteacher.py` which automate the experiments presented in Figure 2 and Figure 3 of the paper. The fixed-student script evaluates one student architecture distilled from teachers of varying sizes, and the fixed-teacher script evaluates students of different sizes distilled from the same teacher. The scripts compare the BLKD results with the no knowledge distillation (NOKD) baseline and saves the results in `blkd_fixedstudent_results.json` and `blkd_fixedteacher_results.json`, respectively.

### Teacher Assistant Knowledge Distillation (TAKD)

The reimplementation includes `k_takd.py` to automate TAKD experiments, specifically, the results presented in Table 1 and Table 2 of the paper. The teacher and student architecturs remain fixed while the teacher assisstant (TA) architecture is varied. The `teacher_checkpoint_name` and `ta_checkpoint_name` helper functions generate the checkpoint names required to load previously trained teacher and TA models. The `train_student` function from `k_train_student.py` receives the appropriate TA checkpoint name, checkpoint directory, and run tag. These arguments ensure that the correct TA serves as the immediate teacher and that the resulting student checkpoints can be distinguished from checkpoints produced by other experiments. The final TAKD student is compared with both the corresponding NOKD and BLKD models to measure the accuracy improvement attributable to TAKD. Results are saved to `takd_results.json`.

Advancing beyond single-step TAKD, the reimplementation automates iterative TAKD using multiple TAs in `k_multiple_takd.py`. Each experiment is defined as an ordered distillation path from the largest teacher to final student. The following paths are evaluated in Figure 5 of the paper.

- plain10 -> plain6 -> plain4 -> plain2
- plain10 -> plain8 -> plain4 -> plain2
- plain10 -> plain8 -> plain6 -> plain2
- plain10 -> plain8 -> plain6 -> plain4 -> plain2

At each step, the student produced by the previous distillation becomes the teacher for the next, progressively reducing the capacity gap between adjacent models. Helper functions generate path specific checkpoint names and identify appropriate checkpoint directories for each stage. The first step reuses the existing BLKD checkpoint, while subsequent steps load the intermediate model produced by the preceding stage. Path-specific checkpoint names prevent checkpoints from overwriting one another, even when they contain the same teacher-student pairs.

The `ensure_step_trained` function orchestrates the loading of the BLKD checkpoint or otherwise student training for the given step in the path. Missing stages are trained with the same `train_student` function from `k_train_student.py`. Results are saved to `multiple_takd_results.json` after every stage, including the models used, checkpoint locations, accuracy, training status, and best epoch during training. The final accuracy and checkpoint for each complete multi-TA path are also recorded for comparison across distillation paths.

### Hyperparameter Tuning

In the original paper, hyperparameters were selected for each training run using NNI and the search space defined in `search_space.json` of the supplemental repository. This search space includes the distillation temperature, loss-weighting coefficient, and random seed. The reimplementation uses Optuna instead of NNI because Optuna provides a lightweight, actively maintained, and straightforward interface for defining and reproducing hyperparameter studies in Python. It also supports SQLite storage, allowing interrupted studies to resume and preserving trial configurations and results for later analysis. The reimplementation uses an abbreviated version of the original hyperparameter search space due to limited compute, which is defined in `k_takd_tuning_config.json`.

Hyperparameter tuning is implemented in `k_hyperparam_tuning.py`, which tunes the final student of the specified TAKD path. Previously trained teachers and TAs are resused for the distillations due to limited compute. Each Optuna trial trains the student using a selected temperature, loss-weighting coefficient, and random seed, then records its accuracy relative to NOKD and BLKD baselines. Trial results are saved in both JSON format and an Optuna SQLite study database.

### Evaluation

`k_evaluate_models.py` provides a helper function to load pretrained checkpoints and evaluate model accuracies. Running `k_evaluate_models.py` as it is now will print the accuricies of all experiments.

`k_figure_generation.py` plots the results, replicating figures from the original paper.

### Running the Code

To run the code from scratch, first install the required Python dependencies listed in `requirements.txt`. The CIFAR-10 dataset is loaded through `k_data_loader.py`; if the dataset is not already available locally, it will be downloaded automatically by torchvision. The recommended workflow is to first run `k_train_teacher.py` to train the NOKD baseline models and save teacher checkpoints in k_saved_teachers. After the teacher checkpoints exist, run the BLKD scripts starting with `k_blkd_fixedstudent.py` and followed by `k_blkd_fixedteacher.py`. The TAKD scripts, including `k_takd.py` and `k_multiple_takd.py`, should be run after the required teacher and intermediate checkpoint files are available, since later distillation stages load previously trained models as teachers. It is recommended to first run `k_takd.py` and then `k_multiple_takd.py`. Note that each individual network training can take up to 4 hours on MPS and would be even longer on CPU. Hyperparameter tuning can be run separately with `k_hyperparam_tuning.py` for distilling students from TAs. Finally, `k_evaluate_models.py` can be used to evaluate saved checkpoints, and `k_figure_generation.py` can be run to regenerate the report figures from teh saved JSON result files.

### Citation and Acknowledgment

This project is a reimplementation of selected experiments from Mirzadeh et al.,
*Improved Knowledge Distillation via Teacher Assistant*. The implementation was
developed with reference to the authors' [original paper](https://arxiv.org/abs/1902.03393) and [supplemental repository](https://github.com/imirzadeh/Teacher-Assistant-Knowledge-Distillation).