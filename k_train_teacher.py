import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from k_data_loader import get_cifar, seed_everything
from k_model_factory import create_cnn_model

# defaults from the paper
EPOCHS = 150 # paper uses 150
BATCH_SIZE = 128
LEARNING_RATE = 0.01 # paper says 0.1, but without hyperparameter optimization, 0.01 seems more stable
MOMENTUM = 0.9 # from the paper
WEIGHT_DECAY = 0.0001 # from the paper
CHECKPOINT_DIR = Path(__file__).resolve().parent / "k_saved_teachers"
SEED = 31

def validate(model, testloader, device): # validates the model on the test dataset and returns accuracy
    model.eval()
    
    with torch.no_grad():
        correct = 0
        total = 0
        acc = 0
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        acc = 100 * correct / total
        
        return acc

def train_teacher(size="plain6"): # default size is "plain6" for the teacher model
    seed_everything(SEED) # set random seed for reproducibility
    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
        )
    print(f"Using device: {device}")
    print(f"Training teacher model of size: {size}")

    trainloader, testloader = get_cifar(batch_size=BATCH_SIZE, seed=SEED) # loads CIFAR-10 dataset with specified batch size

    teacher_model = create_cnn_model(size) # creates the teacher model using the specified architecture (plain6)
    teacher_model = teacher_model.to(device)

    criterion = nn.CrossEntropyLoss() # defines the loss function for classification tasks (cross-entropy loss)

    optimizer = optim.SGD( # Stochastic Gradient Descent optimizer for training the model
        teacher_model.parameters(), 
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    best_accuracy = 0

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True) # creates folder if it doesn't exist already
    checkpoint_path = CHECKPOINT_DIR / f"k_{size}_teacher.pth" # path to save the best teacher model checkpoint

    for epoch in range(EPOCHS): # loops through the specified number of epochs for training
        teacher_model.train() # sets the model to training mode

        running_loss = 0
        num_examples = 0

        for images, labels in trainloader: # loops through batches in train_loader
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = teacher_model(images) # forward pass through the model to get predictions
            loss = criterion(outputs, labels) # calculates the loss between predictions and true labels

            loss.backward() # backpropagates the loss to compute gradients for the model parameters
            optimizer.step() # updates the model parameters based on the computed gradients and the optimizer's learning rate

            batch_size = images.size(0) # gets number of samples in current batch
            running_loss += loss.item() * batch_size # accumulates the loss for reporting purposes
            num_examples += batch_size # accumulates number of examples for reporting purposes
        
        accuracy = validate(teacher_model, testloader, device) # validates the model on the test dataset and calculates accuracy

        # prints the training loss and test accuracy for the current epoch
        avg_loss = running_loss / num_examples
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"Training loss: {avg_loss:.4f}")
        print(f"Test accuracy: {accuracy:.2f}%")
    
        if accuracy > best_accuracy: # checks if the current accuracy is better than the best accuracy seen so far
            best_accuracy = accuracy
            torch.save(
                teacher_model.state_dict(),
                checkpoint_path
            )
            print("Saved best teacher model.")

    print("Finished training teacher.")

    return best_accuracy, checkpoint_path

if __name__ == "__main__":
    train_teacher(size="plain2")
    train_teacher(size="plain4")
    train_teacher(size="plain6")
    train_teacher(size="plain8")
    train_teacher(size="plain10")
