import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from pathlib import Path

from k_data_loader import get_cifar, seed_everything
from k_model_factory import create_cnn_model
from k_train_teacher import validate

# defaults from the paper
EPOCHS = 150 # paper uses 150
BATCH_SIZE = 128
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0001
BASE_DIR = Path(__file__).resolve().parent
TEACHER_CHECKPOINT_DIR = BASE_DIR / "k_saved_teachers"
STUDENT_CHECKPOINT_DIR = BASE_DIR / "k_saved_students"
SEED = 31

# temperature softens teacher predictions
TEMPERATURE = 5 # using 5 for default limited compute test
LAMBDA_STUDENT = 0.5 # using 0.5 for default limited compute test
TEACHER_CHECKPOINT = "k_plain6_teacher.pth" # default path to the saved teacher model checkpoint

def load_checkpoint(model_size, checkpoint_name, testloader, device, checkpoint_dir=TEACHER_CHECKPOINT_DIR):
    checkpoint_path = Path(checkpoint_name)

    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_dir / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    model = create_cnn_model(model_size)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()

    acc = validate(model, testloader, device)

    return acc, model

def train_student(
    teacher_size,
    student_size,
    teacher_checkpoint=TEACHER_CHECKPOINT,
    teacher_checkpoint_dir=TEACHER_CHECKPOINT_DIR,
    temperature=TEMPERATURE,
    lambda_student=LAMBDA_STUDENT,
    seed=SEED,
    learning_rate=LEARNING_RATE,
    run_tag="",
    student_checkpoint_dir=STUDENT_CHECKPOINT_DIR,
): # accepts hyperparameters for tuning
    seed_everything(seed) # set random seed for reproducibility
    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
        )
    print(f"Using device: {device}")
    print(
        f"Training student={student_size}, teacher={teacher_size}, "
        f"lr={learning_rate}, T={temperature}, lambda={lambda_student}, "
        f"seed={seed}, run_tag={run_tag or 'none'}"
    )

    print(f"Loading teacher checkpoint: {teacher_checkpoint}")

    trainloader, testloader = get_cifar(batch_size=BATCH_SIZE, seed=seed) # loads CIFAR-10 dataset with specified batch size

    _, teacher_model = load_checkpoint(
        teacher_size,
        teacher_checkpoint,
        testloader,
        device,
        checkpoint_dir=teacher_checkpoint_dir,
    )

    student_model = create_cnn_model(student_size) # creates the student model using the specified architecture (plane2)
    student_model = student_model.to(device)

    classification_loss = nn.CrossEntropyLoss() # defines the loss function for classification tasks (cross-entropy loss)
    distillation_loss = nn.KLDivLoss(reduction="batchmean") # defines the loss function for knowledge distillation (Kullback-Leibler divergence loss)

    optimizer = optim.SGD( # Stochastic Gradient Descent optimizer for training the model
        student_model.parameters(),
        lr=learning_rate,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    best_accuracy = 0
    best_epoch = 0 # stores the epoch number at which the best accuracy was achieved for training evaluation
    run_tag_text = f"_{run_tag}" if run_tag else "" # allows for details about specific run to be saved in checkpoint path for later reference
    student_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    student_checkpoint = student_checkpoint_dir / f"k_student:{student_size}_teacher:{teacher_size}{run_tag_text}.pth" # path to save the best distilled student model checkpoint
    print(f"Saving best student checkpoint to: {student_checkpoint}")

    for epoch in range(EPOCHS):
        student_model.train() # sets the student model to training mode (enables dropout and batch normalization)

        running_loss = 0
        num_examples = 0

        for images, labels in trainloader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            student_outputs = student_model(images) # forward pass through the student model to get predictions

            with torch.no_grad():
                teacher_outputs = teacher_model(images) # forward pass through the teacher model to get predictions (no gradient computation for teacher)

            loss_sl = classification_loss(student_outputs, labels) # standard learning loss (cross-entropy loss between student predictions and true labels)

            loss_kd = distillation_loss( # knowledge distillation loss (KL divergence between softened student and teacher predictions)
                F.log_softmax(student_outputs / temperature, dim=1),
                F.softmax(teacher_outputs / temperature, dim=1),
            )

            loss = ( # combined loss: weighted sum of standard learning loss and knowledge distillation loss
                (1 - lambda_student) * loss_sl
                + lambda_student * temperature * temperature * loss_kd
            )

            loss.backward() # backpropagates the loss to compute gradients for the student model parameters
            optimizer.step() # updates the student model parameters based on the computed gradients and the optimizer's learning rate
            
            batch_size = images.size(0) # gets number of samples in current batch
            running_loss += loss.item() * batch_size # accumulates the loss for reporting purposes
            num_examples += batch_size # accumulates number of examples for reporting purposes

        accuracy = validate(student_model, testloader, device) # validates the student model on the test dataset and calculates accuracy
        avg_loss = running_loss / num_examples # calculates the average loss for the epoch
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"Training loss: {avg_loss:.4f}")
        print(f"Test accuracy: {accuracy:.2f}%")

        if accuracy > best_accuracy: # if the current accuracy is better than the best accuracy seen so far, save the student model checkpoint
            best_accuracy = accuracy
            best_epoch = epoch + 1
            torch.save(
                student_model.state_dict(),
                student_checkpoint,
            )
            print("Saved best distilled student model.")

    print("Finished training distilled student.")

    return best_accuracy, student_checkpoint, best_epoch # returns the best accuracy achieved and the path to the saved distilled student model checkpoint
